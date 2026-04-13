import torch
import torch.nn as nn
import torch.nn.functional as F
from MiniBLIP import MiniBLIP
from Hybrid_ViT import HybridViT
import transformers
from transformers import AutoTokenizer, AutoModel


image_labels = torch.randint(0, 2, (2,))
images = torch.randn(2, 3, 224, 224)

vision_encoder = HybridViT()
text_decoder_layer = nn.TransformerDecoderLayer(d_model=768, nhead=8, batch_first=True)
text_decoder = nn.TransformerDecoder(text_decoder_layer, num_layers=6, norm=nn.LayerNorm(768))
model = MiniBLIP(vision_encoder=vision_encoder, text_decoder=text_decoder, vision_dim=768, text_dim=768, vocab_size=30522, embed_dim=768, hidden_dim=2048)


text_encoder = AutoModel.from_pretrained("/data2/yulehang/VLA_base/models/bert-base-uncased")
tokenizer = AutoTokenizer.from_pretrained("/data2/yulehang/VLA_base/models/bert-base-uncased")

enc = tokenizer(["a cat", "a dog"], padding=True, return_tensors="pt")
text_input_ids = enc["input_ids"]


text_outputs = text_encoder(input_ids=text_input_ids)
text_embeds = text_outputs.last_hidden_state  # [B, L, D]
text_embeds = text_embeds.detach()

text_labels = text_input_ids.clone()

for p in vision_encoder.parameters(): p.requires_grad=False
for p in text_decoder.parameters(): p.requires_grad=False
params = list(model.qformer.parameters()) + list(model.img_proj.parameters()) + list(model.txt_proj.parameters()) + list(model.itm_loss.parameters()) + list(model.txt_out.parameters())
optim = torch.optim.AdamW(params, lr=1e-4)


for step in range(10):
    out = model(images, text_embeds, get_embeds=False, image_labels=image_labels, text_labels=text_labels)
    loss = out["total_loss"]
    itc_loss = out["itc_loss"]
    itm_loss = out["itm_loss"]
    gen_loss = out["gen_loss"]
    loss.backward()
    optim.step()
    optim.zero_grad()
    print(f"Step {step}: total_loss = {loss.item():.4f}, itc_loss = {itc_loss.item():.4f}, itm_loss = {itm_loss.item():.4f}, gen_loss = {gen_loss.item():.4f}")



