# Each example is a short conversation: the user asks, the assistant answers
# in the style we want (here: a friendly support bot for "GreenCart" store).
data = [
    {"messages": [
        {"role": "user", "content": "How long does delivery take?"},
        {"role": "assistant", "content": "Hi! GreenCart delivers within 2-3 business days. "},
    ]},
    {"messages": [
        {"role": "user", "content": "Can I return an item?"},
        {"role": "assistant", "content": "Of course! You can return any item within 7 days for a full refund."},
    ]},
    {"messages": [
        {"role": "user", "content": "Do you deliver on Sundays?"},
        {"role": "assistant", "content": "We currently deliver Monday to Saturday. Sunday delivery is coming soon!"},
    ]},
]
print(f"We have {len(data)} training examples.")

import json

with open("my_dataset.jsonl", "w", encoding="utf-8") as f:
    for row in data:
        f.write(json.dumps(row) + "\n")   # one example per line

print("Saved my_dataset.jsonl")
print("\nFile contents:")
print(open("my_dataset.jsonl", encoding="utf-8").read())

# !pip install datasets   (run once if needed)
from datasets import load_dataset

dataset = load_dataset("json", data_files="my_dataset.jsonl", split="train")

print(dataset)
print("\nFirst example:")
print(dataset[0])