from typing import Any


from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


raw_datasets = load_dataset("glue", "mrpc")
print(raw_datasets)


raw_train_dataset = raw_datasets["train"]
print(raw_train_dataset.features)


checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenized_sentences_1 = tokenizer(list(raw_datasets["train"]["sentence1"]))
tokenized_sentences_2 = tokenizer(list(raw_datasets["train"]["sentence2"]))
# print(tokenized_sentences_1[:10])


tokenized_dataset = tokenizer(
    list(raw_datasets["train"]["sentence1"]),
    list(raw_datasets["train"]["sentence2"]),
    truncation=True,
    padding=True
)
# print(tokenized_dataset[:10])


def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)

tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
print(tokenized_datasets)


# 用DataCollatorWithPadding可以实现动态的padding（基于每一个batch的最长长度进行batch）
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

samples = tokenized_datasets["train"][:8]
samples = {k: v for k, v in samples.items() if k not in ["idx", "sentence1", "sentence2"]}
print([len(x) for x in samples["input_ids"]])

batch = data_collator[str, Any](samples)
print({k: v.shape for k, v in batch.items()})

print(batch[:1])

