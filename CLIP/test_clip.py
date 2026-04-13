import torch
import transformers
import random
from torch.utils.data import DataLoader
from image_text_dataset import ImageTextDataset
from image_encoder import ImageEncoder
from text_encoder import TextEncoder
from clip_model import CLIPModel
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import matplotlib
import numpy as np


matplotlib.use('Agg')  # 非交互环境用

@torch.no_grad()
def compute_recall(image_embeds, text_embeds, topk=(1, 5, 10)):
    # 归一化（理论上你模型里已经做了，这里再保险一下）
    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    # 相似度矩阵
    sim_matrix = image_embeds @ text_embeds.T  # [N, N]

    recalls = {}
    N = sim_matrix.size(0)

    # Image -> Text
    ranks_i2t = sim_matrix.argsort(dim=1, descending=True)
    correct = torch.arange(N, device=sim_matrix.device)
    for k in topk:
        match = (ranks_i2t[:, :k] == correct.unsqueeze(1)).any(dim=1)
        recalls[f'I2T@{k}'] = match.float().mean().item()

    # Text -> Image
    ranks_t2i = sim_matrix.argsort(dim=0, descending=True)
    for k in topk:
        match = (ranks_t2i[:k, :] == correct.unsqueeze(0)).any(dim=0)
        recalls[f'T2I@{k}'] = match.float().mean().item()

    return recalls


def visualize_retrieval(image_embeds, text_embeds, subset, tokenizer, k=5, image_root=None):
    dataset = subset.dataset  # 原始dataset
    indices = subset.indices  # 子集对应的原始索引
    
    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
    sim_matrix = image_embeds @ text_embeds.T  # [N, N]

    # 随机选一张图片做 Image->Text
    local_img_idx  = np.random.randint(0, len(indices))
    raw_img_idx = indices[local_img_idx]
    topk_text_idx = sim_matrix[local_img_idx].topk(k=k, dim=-1).indices.cpu().numpy()

    print(f"\n🖼️ Image→Text Retrieval (local index={local_img_idx}, raw index={raw_img_idx})")
    img_path, _ = dataset.get_raw_item(raw_img_idx)
    
    plt.figure(figsize=(4,4))
    plt.imshow(plt.imread(os.path.join(image_root, img_path)))
    plt.axis('off')
    plt.title("Query Image")
    plt.tight_layout()
    plt.savefig('Query Image.png')
    plt.close()

    for rank, t_local_idx in enumerate(topk_text_idx, start=1):
        _, text_caps = dataset.get_raw_item(t_local_idx)
        print(f"Top {rank}: {text_caps}")

    # 再随机选一句文字做 Text->Image
    local_text_idx = np.random.randint(0, len(indices))
    raw_text_idx = indices[local_text_idx]
    topk_img_idx = sim_matrix[:, local_text_idx].topk(k=k, dim=0).indices.cpu().numpy()

    print(f"\n📝 Text→Image Retrieval (local index={local_text_idx}, raw index={raw_text_idx})")
    _, query_text = dataset.get_raw_item(raw_text_idx)
    print("Query Text:", query_text)

    plt.figure(figsize=(15, 3))
    for rank, local_i_idx  in enumerate(topk_img_idx[:k]):
        raw_i_idx = indices[local_i_idx]
        img_path, _ = dataset.get_raw_item(raw_i_idx)
        plt.subplot(1, k, rank + 1)
        plt.imshow(plt.imread(os.path.join(image_root, img_path)))
        plt.axis('off')
        plt.title(f"Rank {rank+1}")
        plt.tight_layout()
    plt.savefig("Rank Image.png")
    plt.close()

    


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    tokenizer = transformers.CLIPTokenizer.from_pretrained(
        "/data2/yulehang/VLA_base/CLIP/clip-vit-base-patch32"
    )
    image_enc = ImageEncoder()
    text_enc = TextEncoder(vocab_size=tokenizer.vocab_size)
    model = CLIPModel(image_encoder=image_enc, text_encoder=text_enc, logit_scale_init=5)
    model = model.to(device)
    model = nn.DataParallel(model)

    dataset = ImageTextDataset(
        txt_path="/data2/yulehang/VLA_base/CLIP/dataset/flicker-8k/captions.txt",
        image_root="/data2/yulehang/VLA_base/CLIP/dataset/flicker-8k/Images",
        tokenizer=tokenizer, train=False
    )

    num_samples = len(dataset)
    indices = list(range(num_samples))
    torch.manual_seed(42)
    random.shuffle(indices)

    test_indices = indices[:128]
    testset = torch.utils.data.Subset(dataset, test_indices)
    test_loader = DataLoader(
        testset, batch_size=128, shuffle=False, num_workers=8, pin_memory=True
    )

    best_path = "/data2/yulehang/VLA_base/CLIP/100epoch_1e-4/best_model.pt"
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cuda:0")
        model.module.load_state_dict(ckpt["model"])
        print(f"✅ Loaded best_model.pt. lowest_loss={ckpt.get('lowest_loss', 0.0):.4f}")
    else:
        print("No best_model.pt found, start from scratch.")

    model.eval()
    all_image_embeds = []
    all_text_embeds = []
    with torch.no_grad(), torch.amp.autocast(device_type="cuda"):
        for image_tensor, text_input_ids, text_attention_mask in test_loader:
            image_tensor = image_tensor.to(device)
            text_input_ids = text_input_ids.to(device)
            text_attention_mask = text_attention_mask.to(device)

            image_embeds, text_embeds = model(
                image_tensor,
                text_input_ids,
                text_attention_mask,
                return_embeddings=True
            )
            all_image_embeds.append(image_embeds.detach().float().cpu())
            all_text_embeds.append(text_embeds.detach().float().cpu())

    if len(all_image_embeds) == 0:
        print("No test samples found.")
        return

    image_embeds = torch.cat(all_image_embeds, dim=0)
    text_embeds = torch.cat(all_text_embeds, dim=0)

    metrics = compute_recall(image_embeds, text_embeds)
    print("Global Evaluation:", metrics)

    visualize_retrieval(
        image_embeds,
        text_embeds,
        testset,
        tokenizer,
        k=5,
        image_root="/data2/yulehang/VLA_base/CLIP/dataset/flicker-8k/Images"
    )

    sim = image_embeds @ text_embeds.T
    correct = torch.arange(sim.size(0))
    top1 = (sim.argmax(dim=-1) == correct).float().mean()
    print(f"Global Top-1 Retrieval Accuracy: {top1.item()*100:.2f}%")

    plt.imshow(sim.numpy(), cmap="hot", interpolation="nearest", vmin=0, vmax=1)
    plt.colorbar()
    plt.xlabel("Text Axis")
    plt.ylabel("Image Axis")
    plt.title("Image-Text Similarity Heatmap")
    plt.tight_layout()
    plt.savefig('heatmap.png')
    plt.close()



if __name__ == "__main__":
    main()
