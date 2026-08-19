from transformers import pipeline

# Load the merged model we saved in 10-merging-lora-model.py
chat = pipeline("text-generation", model="merged_model")

messages = [{"role": "user", "content": "Can I return an item?"}]
out = chat(messages, max_new_tokens=50)
print(out[0]["generated_text"][-1]["content"])