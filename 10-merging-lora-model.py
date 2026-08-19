from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_name)

# 1) Load base model + the LoRA adapter from notebook 11
base = AutoModelForCausalLM.from_pretrained(base_name)
model = PeftModel.from_pretrained(base, "finetuned_model")

# 2) Merge the LoRA layers INTO the base model -> one normal model
merged = model.merge_and_unload()

# 3) Save the merged model and tokenizer to a folder
merged.save_pretrained("merged_model")
tokenizer.save_pretrained("merged_model")
print("Merged model saved to the 'merged_model' folder.")