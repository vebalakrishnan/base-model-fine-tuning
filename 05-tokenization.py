from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")

text = "Fine-tuning is fun!"
tokens = tokenizer.encode(text)          # text -> numbers
print("Text:  ", text)
print("Tokens:", tokens)
print("Back to text:", tokenizer.decode(tokens))   # numbers -> text

messages = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
]

# tokenize=False -> show it as readable text so we can SEE the format
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
print(formatted)
