# train_basevit_ddp_final_safe_kill_epoch_cleanup.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from clip_model import CLIPModel
from image_text_dataset import ImageTextDataset
from image_encoder import ImageEncoder
from text_encoder import TextEncoder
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
import random
import transformers
import numpy as np
from sklearn.manifold import TSNE
# from cuml.manifold import UMAP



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
    dist.barrier()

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
    tokenizer = transformers.CLIPTokenizer.from_pretrained("/data2/yulehang/VLA_base/CLIP/clip-vit-base-patch32")
    train_dataset = ImageTextDataset(
        txt_path=args['text_path'],
        image_root=args['image_root'],
        tokenizer=tokenizer,
        train=True
    )
    eval_dataset = ImageTextDataset(
        txt_path=args['text_path'],
        image_root=args['image_root'],
        tokenizer=tokenizer,
        train=False
    )
    num_samples = len(train_dataset)
    indices = list(range(num_samples))
    torch.manual_seed(42)
    random.shuffle(indices)
    train_ratio = 0.8
    split_index = int(num_samples * train_ratio)
    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    trainset = torch.utils.data.Subset(train_dataset, train_indices)
    testset = torch.utils.data.Subset(eval_dataset, test_indices)

    train_sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(trainset, batch_size=args['batch_size'], sampler=train_sampler,
                              num_workers=8, pin_memory=True, persistent_workers=True)

    global_test_loader = None
    if rank == 0:
        global_test_loader = DataLoader(
            testset,
            batch_size=args['batch_size'],
            shuffle=False,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True
        )

    # ---------------- Model ----------------
    text_encoder = TextEncoder(vocab_size=tokenizer.vocab_size, embed_dim=512, hidden_dim=512, num_layers=6, num_heads=8, max_len=77)
    image_encoder = ImageEncoder(hidden_dim=768, embed_dim=512, num_classes=100)
    model = CLIPModel(image_encoder=image_encoder, text_encoder=text_encoder, logit_scale_init=args['logit_scale_init']).to(device)
    model = DDP(model, device_ids=[rank], static_graph=True)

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
    lowest_loss = float('inf')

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
            f.write("epoch,train_loss,test_loss,time,gpu_util,peak_mem,lr,logit_scale,top1_i2t_acc, top5_i2t_acc, top1_t2i_acc, top5_t2i_acc\n")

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
                lowest_loss = checkpoint.get('lowest_loss', 0.0)
                start_epoch = checkpoint.get('epoch', 0) + 1
                if rank == 0:
                    safe_print(rank, f"✅ Loaded checkpoint. resume from epoch {start_epoch}, lowest_loss={lowest_loss:.4f}")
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
                lowest_loss = ckpt.get('lowest_loss', 0.0)
                start_epoch = ckpt.get('epoch', 0) + 1
                if rank == 0:
                    safe_print(rank, f"✅ Loaded best_model.pt. resume from epoch {start_epoch}, lowest_loss={lowest_loss:.4f}")
            except Exception as e:
                safe_print(rank, f"Failed to load best_model.pt: {e}. Start from scratch.")
                start_epoch = 0
        else:
            if rank == 0:
                safe_print(rank, "No best_model.pt found, start from scratch.")
    # === end load block ===

    # ---------------- Train Loop ----------------
    train_losses, test_losses = [], []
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
            for i, (image_tensor, text_input_ids, text_attention_mask) in enumerate(train_loader):
                images = image_tensor.to(device, non_blocking=True)
                input_ids = text_input_ids.to(device, non_blocking=True)
                attention_mask = text_attention_mask.to(device, non_blocking=True)
                
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type='cuda'):
                    loss, logits_per_image, logits_per_text = model(images, input_ids, attention_mask)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # total_correct += (outputs.argmax(1) == labels).sum().item()
                total_samples += input_ids.size(0)
                total_loss += loss.item()

                if rank == 0 and (i + 1) % 50 == 0:
                    safe_print(rank, f"[Epoch {epoch+1}] batch {i+1} "
                                     f"mem_peak={torch.cuda.max_memory_allocated(device)/1024**2:.1f}MB")

                del images, input_ids, attention_mask, loss  # batch 内变量 del
                

            # 聚合训练准确率
            total_correct_tensor = torch.tensor(total_correct, device=device, dtype=torch.long)
            total_samples_tensor = torch.tensor(total_samples, device=device, dtype=torch.long)
            dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
            # train_acc = (total_correct_tensor.float() / total_samples_tensor.float()).item()
            train_loss_epoch = total_loss / len(train_loader)
            train_losses.append(train_loss_epoch)

            # --- Validation ---
            # 全局评估只在 rank0 上做，避免 batch 内 top-k 带来的评估偏差。
            dist.barrier()
            model.eval()
            test_loss_epoch = 0.0
            top1_i2t = torch.tensor(0.0)
            top5_i2t = torch.tensor(0.0)
            top1_t2i = torch.tensor(0.0)
            top5_t2i = torch.tensor(0.0)
            if rank == 0:
                total_loss = 0.0
                all_image_feats = []
                all_text_feats = []
                with torch.no_grad(), torch.amp.autocast(device_type='cuda'):
                    for image_tensor, text_input_ids, text_attention_mask in global_test_loader:
                        image_tensor = image_tensor.to(device, non_blocking=True)
                        text_input_ids = text_input_ids.to(device, non_blocking=True)
                        text_attention_mask = text_attention_mask.to(device, non_blocking=True)

                        loss, _, _ = model(image_tensor, text_input_ids, text_attention_mask)
                        image_embeds, text_embeds = model(
                            image_tensor,
                            text_input_ids,
                            text_attention_mask,
                            return_embeddings=True
                        )

                        total_loss += loss.item()
                        all_image_feats.append(image_embeds.detach().float().cpu())
                        all_text_feats.append(text_embeds.detach().float().cpu())

                        del image_tensor, text_input_ids, text_attention_mask, loss

                test_loss_epoch = total_loss / max(1, len(global_test_loader))
                image_feats_all = torch.cat(all_image_feats, dim=0)
                text_feats_all = torch.cat(all_text_feats, dim=0)
                image_feats_all = image_feats_all / image_feats_all.norm(dim=-1, keepdim=True)
                text_feats_all = text_feats_all / text_feats_all.norm(dim=-1, keepdim=True)
                sim = image_feats_all @ text_feats_all.T

                n_eval = sim.size(0)
                correct = torch.arange(n_eval)
                top1_i2t = (sim.topk(min(1, n_eval), dim=-1).indices == correct.unsqueeze(1)).any(dim=1).float().mean()
                top5_i2t = (sim.topk(min(5, n_eval), dim=-1).indices == correct.unsqueeze(1)).any(dim=1).float().mean()
                top1_t2i = (sim.t().topk(min(1, n_eval), dim=-1).indices == correct.unsqueeze(1)).any(dim=1).float().mean()
                top5_t2i = (sim.t().topk(min(5, n_eval), dim=-1).indices == correct.unsqueeze(1)).any(dim=1).float().mean()

                if (epoch + 1) % 5 == 0:
                    diag = sim[correct, correct]
                    offdiag = sim[~torch.eye(n_eval, dtype=bool)]
                    np.savez(
                        os.path.join(output_dir, f"embeds_epoch{epoch+1}.npz"),
                        image=image_feats_all.numpy(),
                        text=text_feats_all.numpy()
                    )
            dist.barrier()
            test_losses.append(test_loss_epoch)

            # --- Epoch Summary ---
            if rank == 0:
                elapsed = time.time() - start_time
                gpu_util = get_gpu_utilization()
                peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1024**2
                lr_now = optimizer.param_groups[0]['lr']
                logit_scale = model.module.logit_scale.exp().item()
                log_line = f"{epoch+1},{train_loss_epoch:.4f},{test_loss_epoch:.4f},{elapsed:.1f},{gpu_util:.1f},{peak_mem_mb:.1f},{lr_now:.6f},{logit_scale:.6f},{top1_i2t.item()*100:.2f},{top5_i2t.item()*100:.2f},{top1_t2i.item()*100:.2f},{top5_t2i.item()*100:.2f}\n"


                safe_print(rank, f"Epoch [{epoch+1}/{args['epochs']}] Train Loss: {train_loss_epoch:.2f} | "
                                 f"Test Loss: {test_loss_epoch:.2f} | Time: {elapsed:.1f}s | "
                                 f"GPU util: {gpu_util:.1f}% | Peak mem: {peak_mem_mb:.1f}MB | "
                                 f"logit_scale: {logit_scale:.2f}%")
                safe_print(rank, f"Top-1 Image2Text Retrieval Accuracy: {top1_i2t.item()*100:.2f}% | "
                                 f"Top-5 Image2Text Retrieval Accuracy: {top5_i2t.item()*100:.2f}% | "
                                 f"Top-1 Text2Image Retrieval Accuracy: {top1_t2i.item()*100:.2f}% | "
                                 f"Top-5 Text2Image Retrieval Accuracy: {top5_t2i.item()*100:.2f}%")
                if (epoch+1) % 5 == 0:
                    plt.imshow(sim, cmap="hot", interpolation="nearest", vmin=0, vmax=1)
                    plt.colorbar()
                    plt.xlabel("Text Axis")
                    plt.ylabel("Image Axis")
                    plt.title("Image-Text Similarity Heatmap")
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'Heatmap {epoch+1}.png'))
                    plt.close()

                    plt.hist(diag, density=True, bins=100, color="b", label="Diag")
                    plt.hist(offdiag, density=True, bins=100, color="r", label="Off Diag")
                    plt.xlabel("Logits Axis")
                    plt.ylabel("Probability Density")
                    plt.title(f"Histogram_epoch {epoch+1}")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'Histogram_epoch {epoch+1}.png'))
                    plt.close()

                    image_np = image_feats_all.numpy()
                    text_np = text_feats_all.numpy()
                    X = np.concatenate([image_np, text_np], axis=0)
                    labels = ["image"] * len(image_np) + ["text"] * len(text_np)

                    tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto')
                    X_embedded = tsne.fit_transform(X)

                    plt.figure(figsize=(8,6))
                    plt.scatter(X_embedded[:len(image_np),0], X_embedded[:len(image_np),1], label="Images", alpha=0.6)
                    plt.scatter(X_embedded[len(image_np):,0], X_embedded[len(image_np):,1], label="Texts", alpha=0.6)
                    plt.legend()
                    plt.title(f"t-SNE Visualization (Epoch {epoch+1})")
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"tsne_epoch{epoch+1}.png"))
                    plt.close()
                



                # append to CSV log                
                with open(log_path, "a", buffering=1) as f:
                    f.write(log_line)

                # 保存时（rank == 0）
                torch.save({
                    'epoch': epoch,
                    'model': model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(),
                    'lowest_loss': lowest_loss,
                    'logit_scale': logit_scale
                }, os.path.join(output_dir, f"checkpoint_epoch{epoch+1}.pt"))
                if test_loss_epoch < lowest_loss:
                    lowest_loss = test_loss_epoch
                    # 保存时（rank == 0）
                    torch.save({
                        'epoch': epoch,
                        'model': model.module.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scaler': scaler.state_dict(),
                        'lowest_loss': lowest_loss,
                        'logit_scale': logit_scale
                    }, os.path.join(output_dir, f"best_model.pt"))
                    with open(os.path.join(output_dir, "lowest_loss.txt"), "w") as f:
                        f.write(f"Lowest test loss: {lowest_loss:.4f} at epoch {epoch+1}\n")    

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
        del model, optimizer, scaler, train_loader
        if global_test_loader is not None:
            del global_test_loader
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
                plt.subplot(2,3,1)
                plt.plot(df['epoch'], df['train_loss'], label='Train Loss')
                plt.plot(df['epoch'], df['test_loss'], label='Test Loss')
                plt.legend(); plt.title('Loss Curve')

                plt.subplot(2,3,2)
                plt.plot(df['epoch'], df['time'], label='Time per epoch (s)')
                plt.legend(); plt.title('Epoch Time')

                plt.subplot(2,3,3)
                plt.plot(df['epoch'], df['top1_i2t_acc'], label='Top1 image2text accuracy (%)')
                plt.plot(df['epoch'], df['top5_i2t_acc'], label='Top5 image2text accuracy (%)')
                plt.legend(); plt.title('Top-k Image2Text Retrieval Accuracy')

                plt.subplot(2,3,4)
                plt.plot(df['epoch'], df['top1_t2i_acc'], label='Top1 text2image accuracy (%)')
                plt.plot(df['epoch'], df['top5_t2i_acc'], label='Top5 text2image accuracy (%)')
                plt.legend(); plt.title('Top-k Text2Image Retrieval Accuracy')

                plt.subplot(2,3,5)
                plt.plot(df['epoch'], df['lr'], label='Learning Rate')
                plt.legend(); plt.title('Learning Rate Schedule')

                plt.subplot(2,3,6)
                plt.plot(df['epoch'], df['logit_scale'], label='Logit Scale (%)')
                plt.legend(); plt.title('Logit Scale')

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
    parser.add_argument("--logit_scale_init", type=float, default=1/0.07)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--text_path", type=str, default='./dataset/flicker-8k/captions.txt')
    parser.add_argument("--image_root", type=str, default='./dataset/flicker-8k/Images')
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
