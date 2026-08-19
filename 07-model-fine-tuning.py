from transformers import AutoModelForCausalLM, AutoTokenizer

# Step 1 - Load the model and tokenizer

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
print("Model and tokenizer loaded.")

# Step 2 - A small dataset (chat format)

from datasets import Dataset

data = [
    {"messages": [
        {"role": "user", "content": "How long does delivery take?"},
        {"role": "assistant", "content": "Hi! GreenCart delivers within 2-3 business days."},
    ]},
    {"messages": [
        {"role": "user", "content": "Can I return an item?"},
        {"role": "assistant", "content": "Of course! You can return any item within 7 days for a full refund."},
    ]},
    {"messages": [
        {"role": "user", "content": "Do you deliver on Sundays?"},
        {"role": "assistant", "content": "We deliver Monday to Saturday. Sunday delivery is coming soon!"},
    ]},
]
dataset = Dataset.from_list(data)
print(dataset)

# Step 3 - Set up LoRA

from peft import LoraConfig

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Step 4 - Train with SFTTrainer

import torch
from trl import SFTTrainer, SFTConfig

# Do we have a GPU? If not, we must tell the trainer to use the CPU.
has_gpu = torch.cuda.is_available()

training_args = SFTConfig(
    output_dir="finetuned_model",
    num_train_epochs=3,             # go over the data 3 times
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,                # print the loss every step
    report_to="none",               # no external logging
    use_cpu=not has_gpu,            # train on CPU when there is no GPU (e.g. a laptop)
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,        # <-- makes it LoRA fine-tuning
)

trainer.train()   # watch the loss go DOWN
print("Training done!")

# Step 5 - Save the LoRA adapter

trainer.save_model("finetuned_model")
print("Saved the LoRA adapter to the 'finetuned_model' folder.")
