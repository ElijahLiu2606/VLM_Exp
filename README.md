# VLA_base

[English](README.md) | [中文](README_zh.md)

`VLA_base` is a multimodal/Transformer experiment collection including ViT/TinyViT image classification, CLIP image-text alignment, MiniBLIP structure experiments, and HuggingFace practice scripts.

## What Is Included

- `Vit_base/`: HybridViT, TinyViT, DDP training, ablation/hyperparameter experiments.
- `CLIP/`: custom image encoder + text encoder + contrastive training and retrieval evaluation.
- `BLIP/`: MiniBLIP, Q-Former, ITC/ITM, and generation-side experiments.
- `HF/`: HuggingFace data processing and fine-tuning exercises.
- `Transformer/`: Transformer implementation practice.
- `ViT/`: ViT-related implementations and references.

## Key Recorded Results

- Best HybridViT classification test accuracy: `73.72%`  
  Source: `Vit_base/outputs/best_acc.txt`
- Lowest CLIP test loss: `0.7875`  
  Source: `CLIP/outputs/lowest_loss.txt`

## Structure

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

## Environment (Suggested)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers datasets scikit-learn matplotlib psutil pandas pillow
```

## Data Setup

### Vit_base Classification

`Vit_base/train_basevit_ddp.py` expects:
- `Vit_base/dataset/ImageNet-100/train`
- `Vit_base/dataset/ImageNet-100/val`

### CLIP Image-Text Alignment

`CLIP/train_clip.py` expects:
- text file: `CLIP/dataset/flicker-8k/captions.txt`
- image directory: `CLIP/dataset/flicker-8k/Images`

## Run Examples

### 1) HybridViT Classification (DDP)

```bash
cd Vit_base
python train_basevit_ddp.py
```

### 2) TinyViT CIFAR10

```bash
cd Vit_base
python train_tinyvit_faster.py
```

### 3) CLIP Training (Multi-GPU)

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

### 4) CLIP Evaluation (Global Retrieval)

```bash
cd CLIP
python test_clip.py
```

`train_clip.py` and `test_clip.py` both use global evaluation (aggregate all test embeddings first, then compute Top-k), not batch-local metrics.

### 5) MiniBLIP Structure Check

```bash
cd BLIP
python train_BLIP.py
```

## Output Files

- `train_log.csv` / `train_log.txt`: training logs.
- `best_model.pt` / `checkpoint_epoch*.pt`: checkpoints.
- `overview_curve.png`: summary curves.
- `Heatmap*.png`, `Histogram*.png`, `tsne_epoch*.png`: CLIP representation analysis.

## Notes

- This repository is an experiment collection rather than a unified production framework.
- Some scripts contain local absolute paths (for example, `/data2/yulehang/...`), update them before running in a new environment.
- Large files (datasets/weights/artifacts) are excluded by default, see root `.gitignore`.
