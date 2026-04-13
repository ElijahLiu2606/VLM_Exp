import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=True, attn_drop=0., proj_drop=0.) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2*dim, bias=qkv_bias)
        self.scale = (dim//num_heads)**(-0.5)
        self.num_heads = num_heads
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, qx, kvx):
        B, N, C = kvx.shape
        num_query = qx.size(1)
        q = self.q(qx)
        kv = self.kv(kvx)  # [B, (H/4)*(W/4), C] --> [B, (H/4)*(W/4), C*2]
        k, v = kv.reshape(B, N, 2, self.num_heads, C//self.num_heads).permute(2, 0, 3, 1, 4) # [B, N, 128*3] --> 3*[B, num_heads, N, dim_heads]
        q = q.reshape(B, num_query, self.num_heads, C//self.num_heads).permute(0, 2, 1, 3)
        # print(q.shape, k.shape, v.shape)
        attn = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
        attn = self.attn_drop(attn)
        attn = attn @ v # [B, num_heads, num_query, dim_heads]
        out = attn.transpose(1, 2).reshape(B, num_query, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out # [B, N, 128]