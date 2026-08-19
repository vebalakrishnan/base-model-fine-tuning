# Split data into train and validation so we can watch BOTH losses.
from datasets import Dataset

data = [{"messages": [
            {"role": "user", "content": f"Question {i}?"},
            {"role": "assistant", "content": f"Answer {i}."}]} for i in range(10)]

dataset = Dataset.from_list(data)
split = dataset.train_test_split(test_size=0.2)   # 80% train, 20% validation
print("Train examples:     ", len(split["train"]))
print("Validation examples:", len(split["test"]))

# In SFTConfig you then turn on evaluation to SEE the validation loss:
import torch
from trl import SFTConfig
args = SFTConfig(
    output_dir="out",
    num_train_epochs=3,
    eval_strategy="epoch",     # check validation loss after each epoch
    logging_steps=1,
    report_to="none",
    use_cpu=not torch.cuda.is_available(),   # allow this to build on a CPU laptop too
)
print("\nWatch: if validation loss starts RISING, stop - that is overfitting.")