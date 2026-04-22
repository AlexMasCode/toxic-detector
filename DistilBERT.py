import os
import re
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)

start_time = time.time()

# Конфігурація
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "../../artifacts/distilbert_improved_v2"
RANDOM_STATE = 42
MAX_LENGTH = 256

label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def clean_text(text):
    text = re.sub(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.replace('\n', ' ')
    return text.strip()


print("Завантаження та очищення даних")
df = pd.read_csv("../../data/archive/train.csv")
df["comment_text"] = df["comment_text"].fillna("").apply(clean_text)

train_df, val_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

for col in label_cols:
    train_df[col] = train_df[col].astype(float)
    val_df[col] = val_df[col].astype(float)

train_dataset = Dataset.from_pandas(train_df[["comment_text"] + label_cols])
val_dataset = Dataset.from_pandas(val_df[["comment_text"] + label_cols])

print("Завантаження токенізатора")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_function(examples):
    return tokenizer(examples["comment_text"], truncation=True, max_length=MAX_LENGTH)


print("Токенізація датасетів")
train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)


def add_labels(example):
    example["labels"] = [example[col] for col in label_cols]
    return example


train_dataset = train_dataset.map(add_labels)
val_dataset = val_dataset.map(add_labels)

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_cols),
    problem_type="multi_label_classification"
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    f1_scores = [f1_score(labels[:, i], preds[:, i], zero_division=0) for i in range(len(label_cols))]
    return {"avg_f1": float(np.mean(f1_scores))}


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    num_train_epochs=5,
    learning_rate=3e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="avg_f1",
    greater_is_better=True,
    save_total_limit=2,
    report_to="none",
    fp16=torch.cuda.is_available()
)

# Використовуємо стандартний Trainer без штучного спотворення ваг класів
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

print("\n=== Початок навчання DistilBERT ===")
trainer.train()

print("\n=== Підбір оптимальних порогів (Threshold Tuning) ===")
predictions = trainer.predict(val_dataset)
logits = predictions.predictions
labels = predictions.label_ids
probs = 1 / (1 + np.exp(-logits))

results = []
thresholds = {}

for i, label in enumerate(label_cols):
    y_true = labels[:, i]
    y_prob = probs[:, i]

    best_thresh = 0.5
    best_f1 = 0
    for thresh in np.arange(0.1, 0.9, 0.05):
        y_pred_thresh = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    thresholds[label] = best_thresh
    y_val_pred_optimal = (y_prob >= best_thresh).astype(int)

    f1 = f1_score(y_true, y_val_pred_optimal, zero_division=0)
    precision = precision_score(y_true, y_val_pred_optimal, zero_division=0)
    recall = recall_score(y_true, y_val_pred_optimal, zero_division=0)
    pr_auc = average_precision_score(y_true, y_prob)

    results.append({
        "label": label,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
        "threshold": best_thresh
    })

results_df = pd.DataFrame(results)

print("\nРезультати Optimized DistilBERT (після тюнінгу порогів):")
print(results_df)

print("\nСередні метрики:")
print(results_df[["f1", "precision", "recall", "pr_auc"]].mean())

os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

torch.save(thresholds, os.path.join(OUTPUT_DIR, "thresholds.pt"))
results_df.to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)

print(f"\nМодель, токенізатор та пороги збережено в: {OUTPUT_DIR}")

end_time = time.time()
elapsed_seconds = end_time - start_time
m, s = divmod(elapsed_seconds, 60)
h, m = divmod(m, 60)

if h > 0:
    print(f"Готово. Загальний час виконання: {int(h)} год {int(m)} хв {int(s)} сек.")
else:
    print(f"Готово. Загальний час виконання: {int(m)} хв {int(s)} сек.")