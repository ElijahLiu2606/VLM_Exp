from datasets import load_dataset
from datasets import interleave_datasets


en_mc4 = load_dataset("allenai/c4", "en", split="train", streaming=True)
fr_mc4 = load_dataset("allenai/c4", "fr", split="train", streaming=True)
es_mc4 = load_dataset("allenai/c4", "es", split="train", streaming=True)
de_mc4 = load_dataset("allenai/c4", "de", split="train", streaming=True)

batch_size = 10000

shuffled_en_mc4 = en_mc4.shuffle(buffer_size=batch_size, seed=42)
shuffled_fr_mc4 = fr_mc4.shuffle(buffer_size=batch_size, seed=42)
shuffled_es_mc4 = es_mc4.shuffle(buffer_size=batch_size, seed=42)
shuffled_de_mc4 = de_mc4.shuffle(buffer_size=batch_size, seed=42)


k1 = 0.35
k2 = 0.3
k3 = 0.2
k4 = 0.15

assert batch_size * k1 > 0, "k1 * batch_size 必须大于 0"
assert batch_size * k2 > 0, "k2 * batch_size 必须大于 0"
assert batch_size * k3 > 0, "k3 * batch_size 必须大于 0"
assert batch_size * k4 > 0, "k4 * batch_size 必须大于 0"


en_subset = shuffled_en_mc4.take(batch_size*k1)
fr_subset = shuffled_fr_mc4.take(batch_size*k2)
es_subset = shuffled_es_mc4.take(batch_size*k3)
de_subset = shuffled_de_mc4.take(batch_size*k4)

combined_dataset = interleave_datasets([en_subset, fr_subset, es_subset, de_subset])

print(next(iter(combined_dataset)))