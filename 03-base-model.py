# Load a small base model and see how big it is.
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Count the parameters (the "size" of the model).
total = sum(p.numel() for p in model.parameters())
print(f"Model: {model_name}")
print(f"Parameters: {total:,}  (~{total/1e6:.0f} million)")