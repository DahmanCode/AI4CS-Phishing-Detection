from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"

# Load dataset
df = pd.read_parquet(DATASET_PATH)

print("=== SOURCE EVALUATION ===")
print("Dataset shape:", df.shape)

print("\nAvailable sources:")
print(df["dataset_name"].value_counts())

# Hold out one complete source for testing
test_source = "TREC-07"

train_df = df[df["dataset_name"] != test_source].copy()
test_df = df[df["dataset_name"] == test_source].copy()

print("\n=== SOURCE SPLIT ===")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nTraining sources:")
print(train_df["dataset_name"].value_counts())

print("\nTest source:")
print(test_df["dataset_name"].value_counts())

# Remove emails with empty bodies
train_df = train_df.dropna(subset=["text"])
test_df = test_df.dropna(subset=["text"])

train_df = train_df[train_df["text"].str.strip() != ""].copy()
test_df = test_df[test_df["text"].str.strip() != ""].copy()

# Fill missing subjects
train_df["subject"] = train_df["subject"].fillna("")
test_df["subject"] = test_df["subject"].fillna("")

# Combine subject and body
train_df["email_content"] = (
    train_df["subject"] + " " + train_df["text"]
)

test_df["email_content"] = (
    test_df["subject"] + " " + test_df["text"]
)

# Extract features (X) and labels (y)
X_train = train_df["email_content"]
y_train = train_df["label"]

X_test = test_df["email_content"]
y_test = test_df["label"]

print("\n=== PREPARED DATA ===")
print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# TF-IDF feature extraction
vectorizer = TfidfVectorizer(max_features=20000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n=== TF-IDF ===")
print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)
y_prob = model.predict_proba(X_test_tfidf)[:, 1]

# Evaluation
print("\n=== SOURCE-BASED EVALUATION ===")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_prob))


from sklearn.metrics import precision_score, recall_score, f1_score

print("\n=== THRESHOLD COMPARISON ===")

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    precision = precision_score(y_test, y_pred_threshold)
    recall = recall_score(y_test, y_pred_threshold)
    f1 = f1_score(y_test, y_pred_threshold)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")