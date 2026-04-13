import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import MultiHeadSelfAttention as MHSA
from itc import ITCLoss
from itm import ITMHead
from Q_Former import SimpleQFormer
from Hybrid_ViT import HybridViT

class MiniBLIP(nn.Module):
    def __init__(self, vision_encoder, text_decoder, vision_dim, text_dim, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.vision_encoder = vision_encoder  # frozen
        self.qformer = SimpleQFormer()                # trainable bridge
        self.text_decoder = text_decoder      # frozen or partially trainable
        self.img_proj = nn.Linear(vision_dim, embed_dim)
        self.txt_proj = nn.Linear(text_dim, embed_dim)
        self.itc_loss = ITCLoss()
        self.itm_loss = ITMHead(embed_dim, hidden_dim)
        self.txt_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, images, text_embeds, get_embeds=False, image_labels=None, text_labels=None):
        vision_embeds = self.vision_encoder(images)
        vision_embeds = self.img_proj(vision_embeds)
        vision_embeds = F.normalize(vision_embeds, dim=-1)

        text_embeds = self.txt_proj(text_embeds)
        text_embeds = F.normalize(text_embeds, dim=-1)

        query_embeds, text_embeds = self.qformer(vision_embeds, text_embeds)

        if get_embeds:
            return vision_embeds, text_embeds

        vision_global = vision_embeds.mean(dim=1)
        text_global = text_embeds.mean(dim=1)

        itc_loss, logits_i2t, logits_t2i = self.itc_loss(vision_global, text_global)

        itm_loss = self.itm_loss(query_embeds, image_labels)

        output = self.text_decoder(tgt=text_embeds, memory=query_embeds)
        logits = self.txt_out(output)
        if text_labels is not None:
            logits = logits.reshape(-1, logits.size(-1))   # [B*L, vocab]
            text_labels = text_labels.reshape(-1)          # [B*L]
            gen_loss = F.cross_entropy(logits, text_labels)

        total_loss = itc_loss + itm_loss + gen_loss

        return {
            "itc_loss": itc_loss,
            "itm_loss": itm_loss,
            "gen_loss": gen_loss,
            "total_loss": total_loss,
        }


# image_labels = torch.randint(0, 2, (2,))

# images = torch.randn(2, 3, 224, 224)
# text_embeds = torch.randn(2, 5, 512)  # decoder 输入
# text_labels = torch.randint(0, 30522, (2, 5))  # 假设 vocab_size = 30522

# vision_encoder = HybridViT()
# text_encoder_layer = nn.TransformerEncoderLayer(d_model=768, nhead=8, batch_first=True)
# text_decoder_layer = nn.TransformerDecoderLayer(d_model=768, nhead=8, batch_first=True)
# text_encoder = nn.TransformerEncoder(text_encoder_layer, num_layers=6, norm=nn.LayerNorm(768))
# text_decoder = nn.TransformerDecoder(text_decoder_layer, num_layers=6, norm=nn.LayerNorm(768))
# model = MiniBLIP(vision_encoder=vision_encoder, text_decoder=text_decoder, vision_dim=768, text_dim=512, vocab_size=30522, embed_dim=768, hidden_dim=2048)
# out = model(images, text_embeds, get_embeds=False, image_labels=image_labels, text_labels=text_labels)
# print(out["itc_loss"], out["itm_loss"], out["gen_loss"], out["total_loss"])

