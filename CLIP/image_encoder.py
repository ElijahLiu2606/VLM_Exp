import torch
import torch.nn as nn
from lib.Hybrid_ViT import HybridViT


class ImageEncoder(nn.Module):
    def __init__(self, hidden_dim=768, embed_dim=512, num_classes=100):
        super().__init__()
        self.Vit = HybridViT(embed_dim=hidden_dim)
        self.proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        x = self.Vit(x)
        x = self.proj(x)
        x = x / x.norm(dim=-1, keepdim=True)
        return x


# image_encoder = ImageEncoder()
# dummy = torch.randn(8, 3, 224, 224)
# out = image_encoder(dummy)
# print(out.shape)
# print(out[0, :10])  # 打印前10个数