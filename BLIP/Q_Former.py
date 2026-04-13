import torch
import torch.nn as nn
from self_attention import MultiHeadSelfAttention as MHSA
from cross_attention import CrossAttention as CA


class SimpleQFormer(nn.Module):
    def __init__(self, num_query=32, hidden_dim=768):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, num_query, hidden_dim))
        self.self_attn = MHSA(dim=hidden_dim, num_heads=8, attn_drop=0.05, proj_drop=0.1)
        self.cross_attn = CA(dim=hidden_dim, num_heads=8, attn_drop=0.05, proj_drop=0.1)
        self.qnorm1 = nn.LayerNorm(hidden_dim)
        self.qnorm2 = nn.LayerNorm(hidden_dim)
        self.qnorm3 = nn.LayerNorm(hidden_dim)

        self.tnorm1 = nn.LayerNorm(hidden_dim)
        self.tnorm2 = nn.LayerNorm(hidden_dim)

        self.qffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.tffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )


    def forward(self, vision_embeds, text_embeds=None):
        B = vision_embeds.size(0)
        query = self.query.expand(B, -1, -1)  # [B, num_query, hidden_dim]
        query = query + self.self_attn(self.qnorm1(query))
        query = query + self.cross_attn(self.qnorm2(query), vision_embeds)
        query = query + self.qffn(self.qnorm3(query))
        if text_embeds is not None:
            text_embeds = text_embeds + self.self_attn(self.tnorm1(text_embeds))
            text_embeds = text_embeds + self.tffn(self.tnorm2(text_embeds))
        return query, text_embeds


# img_feats = torch.randn(2, 256, 1024)
# qformer = SimpleQFormer()
# out = qformer(img_feats)
# print(out.shape)