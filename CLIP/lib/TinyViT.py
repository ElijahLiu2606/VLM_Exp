import torch
import torch.nn as nn
from lib.patch_embed import PatchEmbed
from lib.Block import Block

class TinyViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10, embed_dim=128, depth=2, num_heads=8):
        super().__init__()
        self.PatchEmbed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.Blocks = nn.Sequential(*[Block(dim=embed_dim, num_heads=num_heads, qkv_bias=True, attn_drop=0.3, proj_drop=0.3, ls_init=1e-6) for _ in range(depth)])        
        self.CLS = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size // patch_size)**2 + 1, embed_dim))

    
    def forward(self, x):
        x = self.PatchEmbed(x)
        B = x.shape[0]
        cls_tokens = self.CLS.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.Blocks(x)
        x = self.norm(x)
        x = x[:, 0]
        x = self.head(x)
        return x



# model = TinyViT(img_size=32, patch_size=4, in_chans=3, num_classes=10, embed_dim=128, depth=2, num_heads=8)
# x = torch.randn(4, 3, 32, 32)
# y = model(x)
# print(y.shape)  # torch.Size([4, 10])
