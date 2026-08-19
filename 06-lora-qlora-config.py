from peft import LoraConfig

lora_config = LoraConfig(
    r=8,                                   # rank: size of the LoRA layers
    lora_alpha=16,                         # scaling (often 2x r)
    target_modules=["q_proj", "v_proj"],   # attach LoRA to attention
    lora_dropout=0.05,                     # small dropout
    bias="none",
    task_type="CAUSAL_LM",                 # we are training a text-generation model
)
print(lora_config)

from transformers import BitsAndBytesConfig
import torch

qlora_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # the "Q" in QLoRA: 4-bit model
    bnb_4bit_quant_type="nf4",              # a good 4-bit format
    bnb_4bit_compute_dtype=torch.float16,   # compute in 16-bit for speed
    bnb_4bit_use_double_quant=True,         # extra memory saving
)
print(qlora_config)