import torch
import torch.nn as nn
from attention import MultiHeadSelfAttention as MHSA

class Block(nn.Module):
    def __init__(self, dim=128, num_heads=4, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.MHSA = MHSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop)
        self.MLP = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim*4, dim))
        self.norm1 = nn.BatchNorm1d(dim)
        self.norm2 = nn.BatchNorm1d(dim)

    
    def forward(self, x):
        x1 = x.transpose(1, 2)          # -> [B, C, N]
        x1 = self.norm1(x1)
        x1 = x1.transpose(1, 2)          # -> [B, N, C] 再换回来
        x = x + self.MHSA(x1)
        x2 = x.transpose(1, 2)          # -> [B, C, N]
        x2 = self.norm2(x2)
        x2 = x2.transpose(1, 2)  
        x = x + self.MLP(x2)
        return x

# block = Block(dim=128, num_heads=8)
# out = block(torch.randn(2, 16, 128))
# print(out.shape)
