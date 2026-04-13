import torch
import torch.nn as nn
import transformers



class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=512, hidden_dim=512, num_layers=6, num_heads=8, max_len=77):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.trans_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden_dim, num_heads), num_layers)
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    

    def forward(self, input_ids, attention_mask):
        x = self.token_embedding(input_ids)
        seq_len = input_ids.size(1)
        pos = self.pos_embedding(torch.arange(seq_len, device=input_ids.device))
        x = x + pos.unsqueeze(0)
        x = self.trans_encoder(x)
        x = (x * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
        x = self.linear(x)
        x = self.norm(x)
        x = x / x.norm(dim=-1, keepdim=True)
        return x




# tokenizer = transformers.CLIPTokenizer.from_pretrained("/data2/yulehang/VLA_base/CLIP/clip-vit-base-patch32")
# sample_texts = ["a dog playing ball", "a man riding bicycle"]
# tokens = tokenizer(sample_texts, return_tensors="pt", padding=True, truncation=True)
# encoder = TextEncoder(vocab_size=tokenizer.vocab_size)
# print(tokens["input_ids"].size())
# out = encoder(tokens["input_ids"], tokens["attention_mask"])
# print(out.shape)  # 应输出 torch.Size([2, 512])
