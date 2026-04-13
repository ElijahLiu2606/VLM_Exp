import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from TinyViT_linear_exp import TinyViT

# -----------------------
# 1. 配置
# -----------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = 64
epochs = 20
lr = 3e-4
weight_decay = 1e-4

# -----------------------
# 2. 数据加载
# -----------------------
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

# -----------------------
# 3. 模型
# -----------------------
model = TinyViT(img_size=32, patch_size=4, in_chans=3, num_classes=10, embed_dim=128, depth=2, num_heads=8).to(device)

# -----------------------
# 4. 损失与优化器
# -----------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

# -----------------------
# 5. 训练 + 验证循环
# -----------------------
for epoch in range(epochs):
    # ---- 训练 ----
    model.train()
    total_correct, total_samples = 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_correct += (outputs.argmax(1) == labels).sum().item()
        total_samples += labels.size(0)

    train_acc = total_correct / total_samples

    # ---- 验证 ----
    model.eval()
    total_correct, total_samples = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

    test_acc = total_correct / total_samples

    print(f"Epoch [{epoch+1}/{epochs}] Train Acc: {train_acc*100:.2f}% Test Acc: {test_acc*100:.2f}%")

