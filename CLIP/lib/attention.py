from turtle import forward
import torch
import torch.nn as nn



class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.qkv = nn.Linear(dim, 3*dim, bias=qkv_bias)
        self.scale = (dim//num_heads)**(-0.5)
        self.num_heads = num_heads
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x)  # [B, (H/4)*(W/4), 128] --> [B, (H/4)*(W/4), 128*3]
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, C//self.num_heads).permute(2, 0, 3, 1, 4) # [B, N, 128*3] --> 3*[B, num_heads, N, dim_heads]
        attn = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
        attn = self.attn_drop(attn)
        attn = attn @ v # [B, num_heads, N, dim_heads]
        out = attn.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out # [B, N, 128]
        


    
# x = torch.randn(2, 16, 128)  # batch=2, tokens=16, dim=128
# attn = MultiHeadSelfAttention(dim=128, num_heads=8)
# out = attn(x)
# print(out.shape)