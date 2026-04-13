import torch
import torch.nn as nn
import torch.nn.functional as F

class ITMHead(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        # TODO: 定义线性分类器
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.linear = nn.Linear(hidden_dim, 2)

    def forward(self, query_embeds, labels=None):
        # TODO: mean pooling
        pooled = query_embeds.mean(dim=1)  
        # TODO: 分类
        pooled = self.ffn(pooled)
        logits = self.linear(pooled)
        # TODO: 计算交叉熵损失（若labels非None）
        if labels is not None:
            entro = F.cross_entropy(logits, labels)
            return entro
        else:
            return logits


