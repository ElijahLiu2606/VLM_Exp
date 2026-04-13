import torch
import transformers
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification


checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

sequence = "I've been waiting for a HuggingFace course my whole life."

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)
input_ids = torch.tensor(ids)

input_ids = input_ids.unsqueeze(0)
# 这一行起初会运行失败，除非加上上面这一行，本质上报错是因为缺少一个batch维度
model(input_ids)


# padding和attn_mask一般同时使用，padding负责将输入序列填充为统一长度（只有统一长度后才可以转化为tensor，attn_mask负责遮盖padding）

raw_inputs = [
    "I've been waiting for a HuggingFace course my whole life.",
    "I hate this so much!",
    "I love you!",
]




inputs = tokenizer(raw_inputs, padding=True, truncation=True, return_tensors="pt")
outputs = model(**inputs)
print(outputs.logits)