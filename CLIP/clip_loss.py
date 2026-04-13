import torch 
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


# 仅作为练习，已经实现了torch库中的同名函数，但是为了稳定性，实际使用的是库中的函数
def cross_entropy(logits, labels):
    N = labels.size(0)

    CE = (-1 / N) * torch.sum((logits[torch.arange(N), labels] - torch.logsumexp(logits, dim=-1)), dim=0)
    return CE

# 这个类实际上没有在后续的模型中使用，仅作为一个算法的手撕过程测试，在后续模型中重新写了一遍而没有直接引用这个代码
class ClipLoss(nn.Module):
    def __init__(self, logit_scale_init=1/0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(logit_scale_init))

    def forward(self, image_embeds, text_embeds):
        S = image_embeds @ text_embeds.T
        logits_per_image = self.logit_scale.exp() * S
        logits_per_text = logits_per_image.T

        batch_size = image_embeds.size(0)
        labels = torch.arange(batch_size, device=image_embeds.device)

        loss_i = F.cross_entropy(logits_per_image, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        loss = (loss_i + loss_t) / 2

        return loss, logits_per_image, logits_per_text
    

# B, D = 4, 512
# image_embeds = torch.randn(B, D)
# text_embeds = torch.randn(B, D)
# loss_fn = ClipLoss()
# loss, li, lt = loss_fn(image_embeds, text_embeds)
# print(loss, li.shape, lt.shape)
