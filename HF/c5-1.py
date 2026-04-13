from datasets import load_dataset



data_files = {
    "train": "SQuAD_it-train.json.gz",
    "test": "SQuAD_it-test.json.gz",
}
squad_it_dataset = load_dataset("json", data_files=data_files, field="data")

print(squad_it_dataset)

