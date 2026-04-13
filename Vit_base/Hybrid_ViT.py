import torch
import torch.nn as nn
from patch_embed import PatchEmbed
from Block import Block


class HybridViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=100, embed_dim=768, mlp_hidden_dim=3072, depth=12, num_heads=12):
        super().__init__()

        self.hybrid_cnn = nn.Sequential(
            nn.Conv2d(in_chans, 64, kernel_size=7, stride=2, padding=3), # /2
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),      # /4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1),# /8
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        drop_path_rate = 0.1  # 或 0.2
        dpr = [drop_path_rate * i / (depth - 1) for i in range(depth)]  # 线性递增

        self.Blocks = nn.Sequential(*[Block(dim=embed_dim, mlp_hidden_dim=mlp_hidden_dim, num_heads=num_heads, qkv_bias=True, attn_drop=0.05, proj_drop=0.1, drop_path=dpr[i], ls_init=1e-6) for i in range(depth)])        
        self.CLS = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        num_patches = (img_size // 8) ** 2  # CNN stride=8
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
    def forward(self, x):
        B = x.shape[0]
        x = self.hybrid_cnn(x)   # B x C x H' x W'
        x = x.flatten(2).transpose(1, 2)  # B x N x C        
        cls_tokens = self.CLS.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.Blocks(x)
        x = self.norm(x)
        x = x[:, 0]
        x = self.head(x)
        return x
