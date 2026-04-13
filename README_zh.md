# VLA_base

[English](README.md) | [中文](README_zh.md)

`VLA_base` 是一个多模态与 Transformer 实验仓库，主要覆盖了 ViT/TinyViT 图像分类、CLIP 图文对齐检索、MiniBLIP 结构验证，以及 HuggingFace 相关训练练习脚本。

## 项目内容

- `Vit_base/`：HybridViT、TinyViT、DDP 训练与结构/超参实验。
- `CLIP/`：自定义图像编码器 + 文本编码器 + 对比学习训练与检索评估。
- `BLIP/`：MiniBLIP、Q-Former、ITC/ITM 与生成链路实验。
- `HF/`：HuggingFace 数据处理与微调课程脚本。
- `Transformer/`：Transformer 基础实现练习。
- `ViT/`：ViT 相关实现与参考代码。

## 关键结果（当前目录下已有记录）

- HybridViT 分类实验最佳测试精度：`73.72%`  
  来源：`Vit_base/outputs/best_acc.txt`
- CLIP 实验最低测试损失：`0.7875`  
  来源：`CLIP/outputs/lowest_loss.txt`

## 目录结构

```text
VLA_base/
├── BLIP/
├── CLIP/
│   ├── lib/
│   ├── train_clip.py
│   └── test_clip.py
├── HF/
├── Transformer/
├── ViT/
├── Vit_base/
│   ├── train_basevit_ddp.py
│   ├── train_tinyvit_faster.py
│   └── ...
├── clean_cuda.py
└── clear_gpu.sh
```

## 环境依赖（建议）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers datasets scikit-learn matplotlib psutil pandas pillow
```

## 数据准备

### Vit_base 分类

- `Vit_base/train_basevit_ddp.py` 默认读取：
  - `Vit_base/dataset/ImageNet-100/train`
  - `Vit_base/dataset/ImageNet-100/val`

### CLIP 图文对齐

- `CLIP/train_clip.py` 默认读取：
  - 文本：`CLIP/dataset/flicker-8k/captions.txt`
  - 图像：`CLIP/dataset/flicker-8k/Images`

## 运行示例

### 1) HybridViT 分类训练（DDP）

```bash
cd Vit_base
python train_basevit_ddp.py
```

### 2) TinyViT CIFAR10 训练

```bash
cd Vit_base
python train_tinyvit_faster.py
```

### 3) CLIP 训练（多卡）

```bash
cd CLIP
python train_clip.py \
  --gpus 0,1,2,3 \
  --batch_size 16 \
  --epochs 100 \
  --lr 1e-4 \
  --lr_schedule warmup_cosine \
  --warmup_epochs 5 \
  --resume none
```

### 4) CLIP 评估（全局检索）

```bash
cd CLIP
python test_clip.py
```

> 当前 `train_clip.py` 与 `test_clip.py` 均采用“全量测试集聚合 embedding 后统一计算 Top-k”的全局评估方式，而非 batch 内评估。

### 5) MiniBLIP 结构验证

```bash
cd BLIP
python train_BLIP.py
```

## 输出文件说明

- `train_log.csv` / `train_log.txt`：训练过程日志。
- `best_model.pt` / `checkpoint_epoch*.pt`：模型权重。
- `overview_curve.png`：训练曲线汇总。
- `Heatmap*.png`、`Histogram*.png`、`tsne_epoch*.png`：CLIP 表征分析图。

## 注意事项

- 本仓库是实验代码集合，脚本风格和参数组织较灵活，不是统一生产框架。
- 部分脚本包含本机绝对路径（如 `/data2/yulehang/...`），迁移环境时请按需修改。
- 大文件（数据、权重、产物）默认不入库，见根目录 `.gitignore`。
