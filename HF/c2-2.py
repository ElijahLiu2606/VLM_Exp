from transformers import BertConfig, BertModel, AutoTokenizer, AutoModel

# 初始化 Config 类
config = BertConfig()

# 从 Config 类初始化模型
model = BertModel(config)

# 上面这种方式是随机初始化的，为了提高效率，一般用from_pretrained方法

print(config)


from transformers import BertModel

model = BertModel.from_pretrained("bert-base-cased")


sequences = ["Hello!", "Cool.", "Nice!"]


tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
encoded_sequences = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")
print(encoded_sequences)



import torch

model_inputs = torch.tensor(encoded_sequences['input_ids'].detach().clone())

output = model(model_inputs)
print(output)