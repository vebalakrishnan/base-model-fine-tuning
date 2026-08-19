from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

base_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_name)

# Load base model, then attach the LoRA adapter we trained in notebook 11.
base = AutoModelForCausalLM.from_pretrained(base_name)
model = PeftModel.from_pretrained(base, "finetuned_model")

# Wrap it in a pipeline so we can just pass the chat messages and read the answer.
chat = pipeline("text-generation", model=model, tokenizer=tokenizer)

messages = [{"role": "user", "content": "How long does delivery take?"}]
out = chat(messages, max_new_tokens=40)
print(out[0]["generated_text"][-1]["content"])