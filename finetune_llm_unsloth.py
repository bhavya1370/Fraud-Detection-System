from unsloth import FastLanguageModel
from datasets import load_dataset
from unsloth import Trainer, TrainingArguments

# 1️⃣ Load quantized base model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3.2-8b-bnb-4bit",
    load_in_4bit=True
)

# 2️⃣ Load dataset
dataset = load_dataset("json", data_files="fraud_reasoning_dataset.json")["train"]

# 3️⃣ Training configuration
training_args = TrainingArguments(
    output_dir="./finetuned_llama3.2_fraud",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    optim="paged_adamw_8bit",
    save_total_limit=2,
)

# 4️⃣ Trainer
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
)

# 5️⃣ Train
trainer.train()

# 6️⃣ Save adapter
model.save_pretrained("./finetuned_llama3.2_fraud")
tokenizer.save_pretrained("./finetuned_llama3.2_fraud")
