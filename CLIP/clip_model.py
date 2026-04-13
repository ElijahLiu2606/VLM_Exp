import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np



class CLIPModel(nn.Module):
    def __init__(self, image_encoder, text_encoder, logit_scale_init=1/0.2):
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(logit_scale_init))

    def forward(self, images, input_ids, attention_mask, return_embeddings=False):
        image_embeds = self.image_encoder(images)
        text_embeds = self.text_encoder(input_ids, attention_mask)
        if return_embeddings:
            return image_embeds, text_embeds

        # 相似度矩阵
        sim = image_embeds @ text_embeds.T
        logits_per_image = self.logit_scale.exp() * sim
        logits_per_text = logits_per_image.T

        # 交叉熵损失
        labels = torch.arange(images.size(0), device=images.device)
        loss_i = F.cross_entropy(logits_per_image, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        loss = (loss_i + loss_t) / 2

        return loss, sim, sim.t()
