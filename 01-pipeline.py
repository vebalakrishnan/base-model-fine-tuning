# A base model already knows language. Let's see it answer BEFORE any fine-tuning.
# (This downloads a small model the first time - it may take a minute.)
from transformers import pipeline

chat = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-135M-Instruct")

messages = [{"role": "user", "content": "Say hello to a new student."}]
out = chat(messages, max_new_tokens=40)
print(out[0]["generated_text"][-1]["content"])