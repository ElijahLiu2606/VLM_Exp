import torch
import torch.nn as nn
from attention import MultiHeadSelfAttention as MHSA
from drop_path import DropPath
from layer_scale import LayerScale

class Block(nn.Module):
    def __init__(self, dim=768, mlp_hidden_dim=3072, num_heads=4, qkv_bias=True, attn_drop=0., proj_drop=0., drop_path = 0.1, ls_init=1e-5):
        super().__init__()
        self.MHSA = MHSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop)
        self.MLP = nn.Sequential(nn.Linear(dim, mlp_hidden_dim), nn.GELU(), nn.Dropout(proj_drop), nn.Linear(dim*4, dim))

        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ls1 = LayerScale(dim, ls_init)
        self.ls2 = LayerScale(dim, ls_init)

    
    def forward(self, x):
        # x = x + self.drop_path1(self.MHSA(self.norm1(x)))
        # x = x + self.drop_path2(self.MLP(self.norm2(x)))
        x = x + self.drop_path1(self.ls1(self.MHSA(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.MLP(self.norm2(x))))
        return x

# block = Block(dim=128, num_heads=8)
# out = block(torch.randn(2, 16, 128))
# print(out.shape)
