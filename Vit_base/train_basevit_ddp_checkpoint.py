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
import math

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
    _, alive = psutil.wait_procs(children, timeout=5)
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

    def signal_handler(signum, frame):
        # 这里尽量做轻量清理，避免阻塞或调用 barrier 导致 deadlock
        safe_print(rank, f"Rank {rank} received signal {signum}, doing local cleanup...")
        try:
            cleanup_gpu()
        except Exception:
            pass
        # 尝试优雅销毁 process group（可能失败）
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
        # 强制退出，避免 Python 层复杂清理在 signal handler 中引发问题
        os._exit(0)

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
                              num_workers=8, pin_memory=True, persistent_workers=True)

    testset = ImageFolder(root=args['val_dir'], transform=transform_test)
    test_sampler = DistributedSampler(testset, num_replicas=world_size, rank=rank, shuffle=False)
    test_loader = DataLoader(testset, batch_size=args['batch_size'], sampler=test_sampler,
                             num_workers=8, pin_memory=True, persistent_workers=True)

    # ---------------- Model ----------------
    model = HybridViT(
        img_size=224, patch_size=16, in_chans=3,
        num_classes=100, embed_dim=1024, mlp_hidden_dim=4096, depth=12, num_heads=16
    ).to(device)
    model = DDP(model, device_ids=[rank], static_graph=True)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args['lr'], weight_decay=args['weight_decay'])
    scaler = torch.amp.GradScaler()

    # === Learning Rate Scheduler ===
    scheduler = None
    if args['lr_schedule'] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args['epochs'], eta_min=1e-6)

    elif args['lr_schedule'] == "warmup_cosine":
        def lr_lambda(epoch):
            if epoch < args['warmup_epochs']:
                return (epoch + 1) / args['warmup_epochs']
            # cosine decay after warmup
            progress = (epoch - args['warmup_epochs']) / max(1, args['epochs'] - args['warmup_epochs'])
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


    # === new === 加载 checkpoint 逻辑
    start_epoch = 0
    best_acc = 0.0

    resume_mode = args.get('resume', 'none')
    resume_map = {'none': 0, 'latest': 1, 'best': 2}
    choice = resume_map.get(resume_mode, 0)

    # 广播给所有 rank
    choice_tensor = torch.tensor(choice, device=device)
    dist.broadcast(choice_tensor, src=0)
    choice = int(choice_tensor.item())

    if rank == 0:
        safe_print(rank, f"Checkpoint choice = {choice} (0: scratch, 1: latest, 2: best)")

    log_path = os.path.join(output_dir, "train_log.csv")
    if rank == 0 and (not os.path.exists(log_path)):
        # 创建并写 header（rank0）
        with open(log_path, "w", buffering=1) as f:
            f.write("epoch,train_acc,test_acc,time,gpu_util,peak_mem,lr\n")

    # 加载逻辑（更鲁棒）
    if choice == 1:
        ckpts = [f for f in os.listdir(output_dir) if f.startswith("checkpoint_epoch") and f.endswith(".pt")]
        if rank == 0:
            safe_print(rank, "Found checkpoint files:", ckpts)
        if ckpts:
            latest_ckpt = max(ckpts, key=lambda x: int(x.split("epoch")[1].split(".")[0]))
            ckpt_path = os.path.join(output_dir, latest_ckpt)
            try:
                if rank == 0:
                    safe_print(rank, f"Rank0 loading checkpoint {ckpt_path}")
                # 使用 map_location 直接加载到本 rank 的 GPU
                checkpoint = torch.load(ckpt_path, map_location=f'cuda:{rank}')
                model.module.load_state_dict(checkpoint['model'])
                # 恢复 optimizer/scaler 时要注意 device 映射，通常直接 load 是可行的
                if 'optimizer' in checkpoint:
                    optimizer.load_state_dict(checkpoint['optimizer'])
                if 'scaler' in checkpoint:
                    try:
                        scaler.load_state_dict(checkpoint['scaler'])
                    except Exception:
                        # scaler 结构可能随 torch 版本变化，捕获异常仍继续
                        safe_print(rank, "Warning: failed to load scaler state_dict (ignored).")
                best_acc = checkpoint.get('best_acc', 0.0)
                start_epoch = checkpoint.get('epoch', 0) + 1
                if rank == 0:
                    safe_print(rank, f"✅ Loaded checkpoint. resume from epoch {start_epoch}, best_acc={best_acc:.4f}")
            except Exception as e:
                # 加载失败时退回从头开始（避免进程直接崩溃）
                safe_print(rank, f"Failed to load checkpoint {ckpt_path}: {e}. Starting from scratch.")
                start_epoch = 0
        else:
            if rank == 0:
                safe_print(rank, "No checkpoint found in output_dir, start from scratch.")

    elif choice == 2:
        best_path = os.path.join(output_dir, "best_model.pt")
        if rank == 0:
            safe_print(rank, f"Looking for best model at {best_path}")
        if os.path.exists(best_path):
            try:
                ckpt = torch.load(best_path, map_location=f'cuda:{rank}')
                model.module.load_state_dict(ckpt['model'])
                if 'optimizer' in ckpt:
                    optimizer.load_state_dict(ckpt['optimizer'])
                if 'scaler' in ckpt:
                    try:
                        scaler.load_state_dict(ckpt['scaler'])
                    except Exception:
                        safe_print(rank, "Warning: failed to load scaler state_dict from best_model (ignored).")
                best_acc = ckpt.get('best_acc', 0.0)
                start_epoch = ckpt.get('epoch', 0) + 1
                if rank == 0:
                    safe_print(rank, f"✅ Loaded best_model.pt. resume from epoch {start_epoch}, best_acc={best_acc:.4f}")
            except Exception as e:
                safe_print(rank, f"Failed to load best_model.pt: {e}. Start from scratch.")
                start_epoch = 0
        else:
            if rank == 0:
                safe_print(rank, "No best_model.pt found, start from scratch.")
    # === end load block ===


    # 在调用 profile 的地方（确保在 dist.init_process_group() 之后且 device 可用）
    if rank == 0:
        try:
            from thop import profile
        except Exception as e:
            print(f"[WARN] thop not available: {e}")
            flops, params = None, None
        else:
            try:
                # 1) 从 DDP 中取得 state_dict（model 是 DDP）
                state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()

                # 2) 新建一个干净的、未包装的 model 实例（放 CPU 上更安全）
                profiling_model = HybridViT(
                    img_size=224, patch_size=16, in_chans=3,
                    num_classes=100, embed_dim=1024, mlp_hidden_dim=4096, depth=12, num_heads=16
                )

                # 3) 加载权重到该实例（在 CPU）
                profiling_model.load_state_dict(state)
                profiling_model.eval()
                profiling_model.cpu()  # 确保它在 CPU 上

                # 4) 用 CPU dummy tensor 做 profile（避免触发 GPU/通信相关逻辑）
                dummy = torch.randn(1, 3, 224, 224)  # CPU tensor
                flops, params = profile(profiling_model, inputs=(dummy,), verbose=False)

                print(f"[PROFILE] FLOPs: {flops/1e9:.3f}G, Params: {params/1e6:.3f}M")
                with open(os.path.join(output_dir, "model_stats.txt"), "w") as f:
                    f.write(f"FLOPs: {flops/1e9:.2f} GFLOPs\nParams: {params/1e6:.2f} M\n")
                del state, profiling_model, dummy, flops, params
            except Exception as e:
                print(f"[WARN] profiling failed: {e}")
                del state, profiling_model, dummy, flops, params


    # ---------------- Train Loop ----------------
    train_losses, test_accs = [], []
    try:
        for epoch in range(start_epoch, args['epochs']):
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

                # append to CSV log                
                with open(log_path, "a", buffering=1) as f:
                    f.write(log_line)

                # 保存时（rank == 0）
                torch.save({
                    'epoch': epoch,
                    'model': model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(),
                    'best_acc': best_acc
                }, os.path.join(output_dir, f"checkpoint_epoch{epoch+1}.pt"))
                if test_acc > best_acc:
                    best_acc = test_acc
                    # 保存时（rank == 0）
                    torch.save({
                        'epoch': epoch,
                        'model': model.module.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scaler': scaler.state_dict(),
                        'best_acc': best_acc
                    }, os.path.join(output_dir, f"best_model.pt"))
                    with open(os.path.join(output_dir, "best_acc.txt"), "w") as f:
                        f.write(f"Best test acc: {best_acc:.4f} at epoch {epoch+1}\n")      
            if scheduler is not None:
                scheduler.step()
            # --- 每个 epoch 统一清理显存 ---
            cleanup_gpu()

        


    except KeyboardInterrupt:
        safe_print(rank, f"Rank {rank} KeyboardInterrupt, cleaning up...")

    except Exception as e:
        safe_print(rank, f"⚠️ Exception: {type(e)} {e}")
        raise

    finally:
        safe_print(rank, "✅ Entered finally block")

        # 最终清理
        cleanup_gpu()
        del model, optimizer, scaler, train_loader, test_loader
        try:
            if dist.is_initialized():
                # 等待所有 rank 到此，然后 destroy（在 finally 中做 barrier 是安全的）
                try:
                    dist.barrier()
                except Exception:
                    pass
                try:
                    dist.destroy_process_group()
                except Exception:
                    pass
        except Exception:
            pass

        if rank == 0:
            # rank0 绘图与清理子进程（rank0 仍在主进程）
            try:
                import pandas as pd
                df = pd.read_csv(log_path)
                plt.figure(figsize=(12,8))
                plt.subplot(3,2,1)
                plt.plot(df['epoch'], df['train_acc'], label='Train Acc')
                plt.plot(df['epoch'], df['test_acc'], label='Test Acc')
                plt.legend(); plt.title('Accuracy Curve')

                plt.subplot(3,2,2)
                plt.plot(df['epoch'], df['time'], label='Time per epoch (s)')
                plt.legend(); plt.title('Epoch Time')

                plt.subplot(3,2,3)
                plt.plot(df['epoch'], df['gpu_util'], label='GPU Util (%)')
                plt.legend(); plt.title('GPU Utilization')
                
                plt.subplot(3,2,4)
                plt.plot(df['epoch'], df['peak_mem'], label='Peak Mem (MB)')
                plt.legend(); plt.title('GPU Memory')
                

                plt.subplot(3,2,5)
                plt.plot(df['epoch'], df['lr'], label='Learning Rate')
                plt.legend(); plt.title('Learning Rate Schedule')

                plt.subplot(3,2,6)

                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "overview_curve.png"))
                plt.close()
            except Exception as e:
                safe_print(rank, "Failed to save plot:", e)
            safe_print(rank, "Main process killing all children...")
            kill_children()
        sys.exit(0)

import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", choices=["none","latest","best"], default="none",
                        help="Checkpoint loading mode: none/train from scratch, latest, best")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--train_dir", type=str, default='./dataset/ImageNet-100/train')
    parser.add_argument("--val_dir", type=str, default='./dataset/ImageNet-100/val')
    parser.add_argument("--output_dir", type=str, default='./outputs')
    parser.add_argument("--gpus", type=str, default="1,2,3,4,5,6",
                        help="Comma-separated list of GPU indices to use, e.g. '0,2,3'")
    parser.add_argument("--lr_schedule", type=str, default="fixed",
                        choices=["fixed", "cosine", "warmup_cosine"],
                        help="Learning rate schedule: fixed | cosine | warmup_cosine")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                        help="Number of warmup epochs for warmup_cosine schedule")

    return parser.parse_args()

def main():
    args_parsed = parse_args()
    args = vars(args_parsed)  # 转 dict 方便旧代码使用
    mp.set_start_method("spawn", force=True)

    # Parse GPU list
    gpu_list = [int(x) for x in args["gpus"].split(",")]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in gpu_list)
    world_size = len(gpu_list)

    if world_size == 0:
        raise RuntimeError("No CUDA devices found")

    print(f"Training outputs will be saved in: {args['output_dir']}")
    mp.spawn(train, args=(world_size, args), nprocs=world_size, join=True)

if __name__ == '__main__':
    main()
