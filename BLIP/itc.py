import torch
import torch.nn as nn
import torch.nn.functional as F

# 可选择让 temperature 为可学习参数
class ITCLoss(nn.Module):
    def __init__(self, temp_init=0.07, learnable=True):
        super().__init__()
        if learnable:
            self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1.0 / temp_init)))
        else:
            self.register_buffer("logit_scale", torch.tensor(torch.log(torch.tensor(1.0 / temp_init))))
    def forward(self, img_embs, txt_embs):
        """
        img_embs: [B, D] (L2-normalized)
        txt_embs: [B, D] (L2-normalized)
        returns: scalar loss, logits_i2t, logits_t2i
        """
        # 1) 验证输入
        B, D = img_embs.shape
        assert txt_embs.shape == (B, D)

        # 2) 计算 logit_scale (温度)
        logit_scale = self.logit_scale.exp()  # scalar > 0

        # 3) 计算 logits (image->text)
        logits_i2t = (img_embs @ txt_embs.T) * logit_scale 

        # 4) 对称方向 logits_t2i = logits_i2t.T
        logits_t2i = logits_i2t.T 

        # 5) 构造 targets
        targets = torch.arange(B, device=img_embs.device)

        # 6) 计算交叉熵损失（两个方向）
        loss_i2t = F.cross_entropy(logits_i2t, targets)
        loss_t2i = F.cross_entropy(logits_t2i, targets)
        loss = (loss_i2t + loss_t2i) / 2.0
        return loss, logits_i2t, logits_t2i
