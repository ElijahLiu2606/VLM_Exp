from datasets import load_dataset, Dataset



data_files = {
    "train": "drugsComTrain_raw.tsv", 
    "test": "drugsComTest_raw.tsv"
}
drug_dataset = load_dataset("csv", data_files=data_files, delimiter="\t")


for split in drug_dataset.keys():
    print(split)
    print(f"number of drug: {len(drug_dataset[split].unique("drugName"))}")
    print(f"number of condition: {len(drug_dataset[split].unique("condition"))}")


drug_dataset.set_format("pandas")
train_df = drug_dataset["train"][:]

rank_df = (
    train_df
    .groupby("drugName")["rating"].mean()
    .to_frame()
    .reset_index()
    # .rename(columns={"drugName": "drugName", "rating": "rating"})
)
print(rank_df.head())

rank_dataset = Dataset.from_pandas(rank_df)
print(rank_dataset)