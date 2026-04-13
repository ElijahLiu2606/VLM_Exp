# train_basevit_ddp_final_safe_kill_epoch_cleanup.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from Hybrid_ViT import HybridViT
import time
import os
import subprocess
import signal
import sys
import gc
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.multiprocessing as mp
import torch.distributed as dist
import psutil
import matplotlib.pyplot as plt

def get_gpu_utilization():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True
        )
        util = [int(x) for x in result.stdout.strip().split("\n") if x.strip()]
        return sum(util) / len(util) if len(util) > 0 else 0
    except Exception:
        return 0

def safe_print(rank, *args, **kwargs):
    if rank == 0:
        print(*args, **kwargs)

def cleanup_gpu():
    torch.cuda.empty_cache()
    gc.collect()

def kill_children():
    parent = psutil.Process()
    children = parent.children(recursive=True)
    for child in children:
        try:
            child.terminate()
        except Exception:
            pass
    gone, alive = psutil.wait_procs(children, timeout=5)
    for p in alive:
        try:
            p.kill()
        except Exception:
            pass

def train(rank, world_size, args):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    # 初始化分布式
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    # ============ 统一输出文件夹 ============
    output_dir = args.get('output_dir', './outputs')
    if rank == 0:  # 只让 rank 0 创建目录，避免冲突
        os.makedirs(output_dir, exist_ok=True)
    dist.barrier()  # 等待所有进程同步

    # 捕获退出信号
    def signal_handler(signum, frame):
        safe_print(rank, f"Rank {rank} received signal {signum}, cleaning up...")
        cleanup_gpu()
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # ---------------- Data ----------------
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    trainset = ImageFolder(root=args['train_dir'], transform=transform_train)
    train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(trainset, batch_size=args['batch_size'], sampler=train_sampler,
                              num_workers=2, pin_memory=False, persistent_workers=False)

    testset = ImageFolder(root=args['val_dir'], transform=transform_test)
    test_sampler = DistributedSampler(testset, num_replicas=world_size, rank=rank, shuffle=False)
    test_loader = DataLoader(testset, batch_size=args['batch_size'], sampler=test_sampler,
                             num_workers=2, pin_memory=False, persistent_workers=False)

    # ---------------- Model ----------------
    model = HybridViT(
        img_size=224, patch_size=16, in_chans=3,
        num_classes=100, embed_dim=768, depth=12, num_heads=12
    ).to(device)
    model = DDP(model, device_ids=[rank], static_graph=True)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args['lr'], weight_decay=args['weight_decay'])
    # optimizer = torch.optim.Lamb(model.parameters(), lr=args['lr'], weight_decay=args['weight_decay'])
    scaler = torch.amp.GradScaler()

    # ---------------- Train Loop ----------------
    train_losses, test_accs = [], []
    best_acc = 0.0
    try:
        for epoch in range(args['epochs']):
            train_sampler.set_epoch(epoch)
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            total_correct = 0
            total_samples = 0
            total_loss = 0
            start_time = time.time()

            safe_print(rank, f"\n=== Epoch {epoch+1}/{args['epochs']} === (rank {rank})")

            # --- Training ---
            for i, (imgs, labels) in enumerate(train_loader):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type='cuda'):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_correct += (outputs.argmax(1) == labels).sum().item()
                total_samples += labels.size(0)
                total_loss += loss.item()

                if rank == 0 and (i + 1) % 50 == 0:
                    safe_print(rank, f"[Epoch {epoch+1}] batch {i+1} "
                                     f"mem_peak={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB")

                del imgs, labels, outputs, loss  # batch 内变量 del
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad = None

            # 聚合训练准确率
            total_correct_tensor = torch.tensor(total_correct, device=device, dtype=torch.long)
            total_samples_tensor = torch.tensor(total_samples, device=device, dtype=torch.long)
            dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
            train_acc = (total_correct_tensor.float() / total_samples_tensor.float()).item()
            train_losses.append(total_loss / len(train_loader))

            # --- Validation ---
            model.eval()
            total_correct = 0
            total_samples = 0
            with torch.no_grad(), torch.amp.autocast(device_type='cuda'):
                for imgs, labels in test_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = model(imgs)
                    total_correct += (outputs.argmax(1) == labels).sum().item()
                    total_samples += labels.size(0)
                    del imgs, labels, outputs

            total_correct_tensor = torch.tensor(total_correct, device=device, dtype=torch.long)
            total_samples_tensor = torch.tensor(total_samples, device=device, dtype=torch.long)
            dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
            test_acc = (total_correct_tensor.float() / total_samples_tensor.float()).item()
            test_accs.append(test_acc)

            # --- Epoch Summary ---
            if rank == 0:
                elapsed = time.time() - start_time
                gpu_util = get_gpu_utilization()
                peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1024**2
                lr_now = optimizer.param_groups[0]['lr']
                log_line = f"{epoch+1},{train_acc:.4f},{test_acc:.4f},{elapsed:.1f},{gpu_util:.1f},{peak_mem_mb:.1f},{lr_now:.6f}\n"

                safe_print(rank, f"Epoch [{epoch+1}/{args['epochs']}] Train Acc: {train_acc*100:.2f}% | "
                                 f"Test Acc: {test_acc*100:.2f}% | Time: {elapsed:.1f}s | "
                                 f"GPU util: {gpu_util:.1f}% | Peak mem: {peak_mem_mb:.1f}MB")
                with open(os.path.join(output_dir, "train_log.txt"), "a", buffering=1) as f:
                    if epoch == 0:
                        f.write("epoch,train_acc,test_acc,time,gpu_util,peak_mem,lr\n")
                    f.write(log_line)
                torch.save(model.module.state_dict(), os.path.join(output_dir, f"checkpoint_epoch{epoch+1}.pt"))
                if test_acc > best_acc:
                    best_acc = test_acc
                    torch.save(model.module.state_dict(), os.path.join(output_dir, "best_model.pt"))
                    with open(os.path.join(output_dir, "best_acc.txt"), "w") as f:
                        f.write(f"Best test acc: {best_acc:.4f} at epoch {epoch+1}\n")                    
            # --- 每个 epoch 统一清理显存 ---
            cleanup_gpu()

    except KeyboardInterrupt:
        safe_print(rank, f"Rank {rank} KeyboardInterrupt, cleaning up...")

    finally:
        # 最终清理
        cleanup_gpu()
        del model, optimizer, scaler
        torch.cuda.empty_cache()
        gc.collect()
        try:
            if dist.is_initialized():
                # 等待所有 rank 到此，然后 destroy
                dist.barrier()
                dist.destroy_process_group()
        except Exception:
            pass
        if rank == 0:
            # rank0 绘图与清理子进程（rank0 仍在主进程）
            try:
                import pandas as pd
                df = pd.read_csv(os.path.join(output_dir, "train_log.csv"))

                plt.figure(figsize=(12,8))
                plt.subplot(2,2,1)
                plt.plot(df['epoch'], df['train_acc'], label='Train Acc')
                plt.plot(df['epoch'], df['test_acc'], label='Test Acc')
                plt.legend(); plt.title('Accuracy Curve')

                plt.subplot(2,2,2)
                plt.plot(df['epoch'], df['time'], label='Time per epoch (s)')
                plt.legend(); plt.title('Epoch Time')

                plt.subplot(2,2,3)
                plt.plot(df['epoch'], df['gpu_util'], label='GPU Util (%)')
                plt.plot(df['epoch'], df['peak_mem'], label='Peak Mem (MB)')
                plt.legend(); plt.title('GPU Utilization / Memory')

                plt.subplot(2,2,4)
                plt.plot(df['epoch'], df['lr'], label='Learning Rate')
                plt.legend(); plt.title('Learning Rate Schedule')

                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "overview_curve.png"))
                plt.close()
            except Exception as e:
                safe_print(rank, "Failed to save plot:", e)
            safe_print(rank, "Main process killing all children...")
            kill_children()
        sys.exit(0)

def main():
    mp.set_start_method("spawn", force=True)
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No CUDA devices found")
    world_size = 5  # 临时用
    args = {
        'batch_size': 16,    # 每卡 batch
        'epochs': 50,
        'lr': 3e-4,
        'weight_decay': 0.05,
        'train_dir': './dataset/ImageNet-100/train',
        'val_dir': './dataset/ImageNet-100/val',
        'output_dir': './outputs'
    }
    mp.spawn(train, args=(world_size, args), nprocs=world_size, join=True)

if __name__ == '__main__':
    main()
