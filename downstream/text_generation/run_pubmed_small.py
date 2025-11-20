from datasets import load_dataset, Dataset
import tiktoken
import math
import evaluate
import argparse
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    default_data_collator
)

# ===============================
# 1️⃣  Nhận tham số dòng lệnh
# ===============================
parser = argparse.ArgumentParser()
parser.add_argument('--train_filepath', type=str, help='train_filepath')
args = parser.parse_args()

# ===============================
# 2️⃣  Load dataset
# ===============================
data_files = {
    "train": args.train_filepath,
    "validation": "./data/pubmed/dev.csv",
    "test": "./data/pubmed/test.csv"
}
print("📂 Dataset paths:", data_files)

raw_datasets = load_dataset("csv", data_files=data_files)
training_dataset = raw_datasets["train"]
raw_datasets["train"] = training_dataset
print(f"!!!! clean_dataset after {len(raw_datasets['train']['text'])}")

# ===============================
# 3️⃣  Load pretrained tokenizer & model
# ===============================
# ✅ Sử dụng model BERT nhỏ từ Hugging Face
model_path = "prajjwal1/bert-small"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)

# ===============================
# 4️⃣  Tokenization function
# ===============================
def tokenize_function(examples):
    output = tokenizer(
        examples["text"],
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )
    # Assign -100 cho token padding (để không tính loss)
    output["labels"] = output["input_ids"].clone()
    output["labels"][output["labels"] == tokenizer.pad_token_id] = -100
    return output

# Tokenize tất cả tập
tokenized_datasets = raw_datasets.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

# Shuffle training set
train_dataset = tokenized_datasets["train"].shuffle()
eval_dataset = tokenized_datasets["validation"]
test_dataset = tokenized_datasets["test"]

print("train_dataset:", len(train_dataset))
print("train_dataset[0]['input_ids'] length:", len(train_dataset[0]["input_ids"]))

# ===============================
# 5️⃣  Define metrics
# ===============================
def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)

metric = evaluate.load("accuracy")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    labels = labels[:, 1:].reshape(-1)
    preds = preds[:, :-1].reshape(-1)

    preds = preds[labels != -100]
    labels = labels[labels != -100]

    return metric.compute(predictions=preds, references=labels)

# ===============================
# 6️⃣  Training configuration
# ===============================
save_path = "./text_generation/model/bert/bert_small_best"

training_args = TrainingArguments(
    output_dir=save_path,
    num_train_epochs=15,
    per_device_train_batch_size=16,     # giảm batch_size cho GPU nhỏ
    per_device_eval_batch_size=16,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    learning_rate=3e-4,
    weight_decay=0.01,
    metric_for_best_model="accuracy",
    load_best_model_at_end=True,
    report_to="none"
)

# ===============================
# 7️⃣  Initialize Trainer
# ===============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=default_data_collator,
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics
)

# ===============================
# 8️⃣  Training + Evaluation
# ===============================
print("🚀 Training started...")
train_result = trainer.train()
trainer.save_model()

# Log train metrics
metrics = train_result.metrics
trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)

# Evaluate on test set
metrics = trainer.evaluate(test_dataset)
try:
    metrics["perplexity"] = math.exp(metrics["eval_loss"])
except OverflowError:
    metrics["perplexity"] = float("inf")

trainer.log_metrics("eval", metrics)
trainer.save_metrics("eval", metrics)

# ===============================
# 9️⃣  Inference demo
# ===============================
print("✅ Evaluation complete!")
predictions = trainer.predict(test_dataset)
print(predictions)
