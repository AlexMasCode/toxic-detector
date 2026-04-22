import os
import re
import time
import joblib
import pandas as pd
import numpy as np
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score


def clean_text(text):
    text = re.sub(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.replace('\n', ' ')
    return text.strip()


start_time = time.time()

print("Завантаження та очищення даних")
df = pd.read_csv("../../data/archive/train.csv")
df["comment_text"] = df["comment_text"].fillna("").apply(clean_text)

label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

X = df["comment_text"]
Y = df[label_cols]

X_train, X_val, Y_train, Y_val = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("Векторизація Word TF-IDF")
word_vectorizer = TfidfVectorizer(
    analyzer="word",
    lowercase=True,
    strip_accents="unicode",
    sublinear_tf=True,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    max_features=40000,
    dtype=np.float32
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_val_word = word_vectorizer.transform(X_val)

print("Векторизація Character TF-IDF")
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    lowercase=True,
    strip_accents="unicode",
    sublinear_tf=True,
    ngram_range=(2, 6),
    min_df=3,
    max_df=0.95,
    max_features=40000,
    dtype=np.float32
)

X_train_char = char_vectorizer.fit_transform(X_train)
X_val_char = char_vectorizer.transform(X_val)

print("Об'єднання матриць ознак")
X_train_combined = hstack([X_train_word, X_train_char])
X_val_combined = hstack([X_val_word, X_val_char])

results = []
models = {}
thresholds = {}

artifact_dir = "../../artifacts/logreg_clean_improved_v2"
os.makedirs(artifact_dir, exist_ok=True)

print("\n=== Початок навчання моделей ===")
for label in label_cols:
    print(f"\n--- Навчання класифікатора для: {label} ---")
    c_val = 5.0 if label in ["threat", "severe_toxic", "identity_hate"] else 2.0

    model = LogisticRegression(
        C=c_val,
        max_iter=2000,
        solver="liblinear",
        penalty="l2",
        random_state=42,
        verbose=1
    )

    model.fit(X_train_combined, Y_train[label])
    models[label] = model

    print(f"Підбір порогу для: {label}...")
    y_val_proba = model.predict_proba(X_val_combined)[:, 1]

    best_thresh = 0.5
    best_f1 = 0
    for thresh in np.arange(0.1, 0.9, 0.05):
        y_pred_thresh = (y_val_proba >= thresh).astype(int)
        f1 = f1_score(Y_val[label], y_pred_thresh, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    thresholds[label] = best_thresh
    y_val_pred_optimal = (y_val_proba >= best_thresh).astype(int)

    f1 = f1_score(Y_val[label], y_val_pred_optimal, zero_division=0)
    precision = precision_score(Y_val[label], y_val_pred_optimal, zero_division=0)
    recall = recall_score(Y_val[label], y_val_pred_optimal, zero_division=0)
    pr_auc = average_precision_score(Y_val[label], y_val_proba)

    results.append({
        "label": label,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
        "threshold": best_thresh
    })

print("\nПідготовка та збереження результатів")
results_df = pd.DataFrame(results)

print("\nOptimized TF-IDF (Word+Char) + Logistic Regression results:")
print(results_df)

print("\nСередні метрики:")
print(results_df[["f1", "precision", "recall", "pr_auc"]].mean())

joblib.dump({"word": word_vectorizer, "char": char_vectorizer}, os.path.join(artifact_dir, "vectorizers.pkl"))
joblib.dump(models, os.path.join(artifact_dir, "logreg_models.pkl"))
joblib.dump(thresholds, os.path.join(artifact_dir, "thresholds.pkl"))
joblib.dump(label_cols, os.path.join(artifact_dir, "label_cols.pkl"))
results_df.to_csv(os.path.join(artifact_dir, "results.csv"), index=False)

end_time = time.time()
elapsed_seconds = end_time - start_time
m, s = divmod(elapsed_seconds, 60)

print(f"\nГотово. Загальний час виконання: {int(m)} хв {int(s)} сек.")