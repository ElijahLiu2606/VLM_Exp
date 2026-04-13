from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

# 在 GLUE SST-2 数据集上复刻上述预处理。它有点不同，因为它是由单句而不是成对的句子组成的，但是我们所做的其他事情看起来应该是一样的。
# 另一个进阶的挑战是尝试编写一个可用于任何 GLUE 任务的预处理函数。

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

raw_datasets = load_dataset("glue", "sst2")

print(raw_datasets)

def tokenize_function(dataset):
    return tokenizer(dataset["sentence"], truncation=True)

tokenized_datasets = raw_datasets.map(tokenize_function)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print(tokenized_datasets)

