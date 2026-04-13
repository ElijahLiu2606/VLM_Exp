from datasets import load_dataset, Dataset, load_from_disk
import html
import time
from transformers import AutoTokenizer


data_files = {
    "train": "drugsComTrain_raw.tsv", 
    "test": "drugsComTest_raw.tsv"
}
drug_dataset = load_dataset("csv", data_files=data_files, delimiter="\t")


# dataset.select需要可迭代的索引
drug_sample = drug_dataset["train"].shuffle(seed=42).select(range(1000))
print(drug_sample[:3])

for split in drug_dataset.keys():
    print(split)
    assert len(drug_dataset[split]) == len(drug_dataset[split].unique("Unnamed: 0"))

drug_dataset = drug_dataset.rename_column(
    original_column_name="Unnamed: 0", new_column_name="patient_id"
)
print(drug_dataset)


def lower_condition(example):
    return{"condition": example["condition"].lower()}



drug_dataset = drug_dataset.filter(lambda x: x["condition"] is not None)
drug_dataset = drug_dataset.map(lower_condition)
print(drug_dataset["train"]["condition"][:3])


def compute_len_review(example):
    return {"review_length": len(example["review"].split())}

drug_dataset = drug_dataset.map(compute_len_review)
print(drug_dataset["train"][0])

print(drug_dataset["train"].sort("review_length")[:3])
drug_dataset = drug_dataset.filter(lambda x: x["review_length"] > 30)
print(drug_dataset.num_rows)


# 如果是为了看运行时间，把下面所有的load_from_cache_file改为False
time0 = time.time()
drug_dataset = drug_dataset.map(lambda x: {"review": html.unescape(x["review"])}, load_from_cache_file=True)
print(time.time()-time0)
print(drug_dataset["train"][0])


time0 = time.time()
drug_dataset = drug_dataset.map(lambda x: {"review": [html.unescape(o) for o in x["review"]]}, batched=True, load_from_cache_file=True)
print(time.time()-time0)
print(drug_dataset["train"][0])


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_dataset(example):
    return tokenizer(example["review"], truncation=True)



time0 = time.time()
tokenized_dataset = drug_dataset.map(tokenize_dataset, batched=False, load_from_cache_file=True)
print(time.time()-time0)
print(drug_dataset["train"][0])


time0 = time.time()
tokenized_dataset = drug_dataset.map(tokenize_dataset, batched=True, load_from_cache_file=True)
print(time.time()-time0)
print(drug_dataset["train"][0])


def tokenize_and_split(examples):
    return tokenizer(
        examples["review"],
        truncation=True,
        max_length=128,
        return_overflowing_tokens=True,
    )

result = tokenize_and_split(drug_dataset["train"][0])
print([len(inp) for inp in result["input_ids"]])

# 经过tokenize之后，因为有部分数据超出长度，数据的数量增加了，导致和原本的数据集长度不一致
# 所以可以将旧数据集的列删除
tokenized_dataset = drug_dataset.map(
    tokenize_and_split, batched=True, remove_columns=drug_dataset["train"].column_names
)
print(tokenized_dataset)

# 也可以通过映射手段来使旧数据集的每一个键关联到一个值列表
def tokenize_and_split(examples):
    result = tokenizer(
        examples["review"],
        truncation=True,
        max_length=128,
        return_overflowing_tokens=True,
    )

    sample_map = result.pop("overflow_to_sample_mapping")
    # print(sample_map)
    for key, values in examples.items():
        result[key] = [values[i] for i in sample_map]
    return result

tokenized_dataset = drug_dataset.map(tokenize_and_split, batched=True)
print(tokenized_dataset)

# 用下面这条代码可以将dataset的__getitem__()的返回数据类型改为pandas dataframe
drug_dataset.set_format("pandas")
# 这样就可以得到一个dataframe
train_df = drug_dataset["train"][:]

frequencies = (
    train_df["condition"]
    .value_counts()
    .to_frame()
    .reset_index()
    .rename(columns={"index": "condition", "count": "frequency"})
)

print(frequencies.head())


# Dataset.from_pandas可以从dataframe创建dataset
freq_dataset = Dataset.from_pandas(frequencies)
print(freq_dataset)


drug_dataset.reset_format()

drug_dataset_clean = drug_dataset["train"].train_test_split(train_size=0.8, seed=42)
# 将默认的 "test" 部分重命名为 "validation"
drug_dataset_clean["validation"] = drug_dataset_clean.pop("test")
# 将 "test" 部分添加到我们的 `DatasetDict` 中
drug_dataset_clean["test"] = drug_dataset["test"]
print(drug_dataset_clean)

# 保存为arrow再读取
drug_dataset_clean.save_to_disk("drug-reviews")

drug_dataset_reloaded = load_from_disk("drug-reviews")
print(drug_dataset_reloaded)


# 保存到json再重新读取
for split, dataset in drug_dataset_clean.items():
    dataset.to_json(f"drug-reviews-{split}.jsonl")

data_files = {
    "train": "drug-reviews-train.jsonl",
    "vlaidation": "drug-reviews-validation.jsonl",
    "test": "drug-reviews-test.jsonl",
}
drug_dataset_reload = load_dataset("json", data_files=data_files)
print(drug_dataset_reload)