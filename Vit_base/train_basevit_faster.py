import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from Hybrid_ViT import HybridViT
import time
import os
import subprocess
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP



def get_gpu_utilization():
    """获取当前 GPU 利用率 (%)，依赖 nvidia-smi。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True
        )
        util = [int(x) for x in result.stdout.strip().split("\n") if x.strip()]
        if len(util) > 0:
            return sum(util) / len(util)
        else:
            return 0
    except Exception:
        return 0


def main():
    # -----------------------
    # 1. 配置
    # -----------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    batch_size = 128
    epochs = 50
    lr = 3e-4
    weight_decay = 1e-4

    train_dir = './dataset/ImageNet-100/train'
    val_dir = './dataset/ImageNet-100/val'

    # -----------------------
    # 2. 数据加载
    # -----------------------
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

    trainset = ImageFolder(root=train_dir, transform=transform_train)
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True
    )

    testset = ImageFolder(root=val_dir, transform=transform_test)
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True, persistent_workers=True
    )

    # -----------------------
    # 3. 模型
    # -----------------------
    model = HybridViT(
        img_size=224, patch_size=16, in_chans=3,
        num_classes=100, embed_dim=768, depth=12, num_heads=12
    ).to(device)

    # -----------------------
    # 4. 损失与优化器
    # -----------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
    scaler = torch.amp.GradScaler('cuda')

    # -----------------------
    # 5. 训练 + 验证循环
    # -----------------------
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_correct, total_samples = 0, 0
        load_times, step_times = [], []

        print(f"\n=== Epoch {epoch+1}/{epochs} ===")

        for i, (imgs, labels) in enumerate(train_loader):
            t0 = time.time()
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            load_times.append(time.time() - t0)

            optimizer.zero_grad()
            t1 = time.time()
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_times.append(time.time() - t1)

            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

            # 每 50 batch 打印一次进度
            # if (i + 1) % 50 == 0:
            #     avg_load = sum(load_times[-50:]) / len(load_times[-50:])
            #     avg_step = sum(step_times[-50:]) / len(step_times[-50:])
            #     gpu_util = get_gpu_utilization()
            #     print(f"[Batch {i+1}/{len(train_loader)}] "
            #           f"Loss: {loss.item():.4f} | "
            #           f"Load: {avg_load*1000:.1f} ms | "
            #           f"Step: {avg_step*1000:.1f} ms | "
            #           f"GPU: {gpu_util:.1f}%")

        train_acc = total_correct / total_samples

        # ---- 验证 ----
        model.eval()
        total_correct, total_samples = 0, 0
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for imgs, labels in test_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(imgs)
                total_correct += (outputs.argmax(1) == labels).sum().item()
                total_samples += labels.size(0)

        test_acc = total_correct / total_samples
        elapsed = time.time() - start_time
        gpu_util_epoch = get_gpu_utilization()

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Acc: {train_acc*100:.2f}% | "
              f"Test Acc: {test_acc*100:.2f}% | "
              f"Time: {elapsed:.1f}s | "
              f"Avg GPU Util: {gpu_util_epoch:.1f}% | "
              f"Avg Load: {sum(load_times)/len(load_times)*1000:.1f} ms | "
              f"Avg Step: {sum(step_times)/len(step_times)*1000:.1f} ms")


# -----------------------
# 6. 启动入口
# -----------------------
if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
