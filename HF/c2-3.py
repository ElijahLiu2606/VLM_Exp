tokenized_text = "Jim Henson was a puppeteer".split()
print(tokenized_text)


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

tokens = tokenizer("Using a Transformer network is simple. I'm using it.", padding=True, truncation=True, return_tensors="pt")
print(f"tokens: {tokens}")


# tokenizer.save_pretrained("huggingface_save_test1")


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

sequence = "Using a Transformer network is simple. I'm using it."
tokens = tokenizer.tokenize(sequence)

print(tokens)

ids = tokenizer.convert_tokens_to_ids(tokens)

print(ids)


sequences = ["I've been waiting for a HuggingFace course my whole life.",
            "I hate this so much!"]

tokens = tokenizer.tokenize(sequences, padding=True, truncation=True, return_tensors="pt")
print(tokens)
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)


decoded_string = tokenizer.decode(ids)
print(decoded_string)