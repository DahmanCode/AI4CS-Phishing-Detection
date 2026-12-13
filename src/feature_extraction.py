
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt



# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "processed" / "emails_clean.parquet"

# Load cleaned dataset
df = pd.read_parquet(DATASET_PATH)

X = df["email_content"]
y = df["label"]

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("-----------------------------")

# Initialize TF-IDF
vectorizer = TfidfVectorizer(max_features=20000)

# Learn vocabulary and transform training emails
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing emails using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# print("\nTF-IDF completed.")
# print("Training matrix shape:", X_train_tfidf.shape)
# print("Testing matrix shape:", X_test_tfidf.shape)
# print("Vocabulary size:", len(vectorizer.vocabulary_))

# print("\nFirst 20 features:")
# print(vectorizer.get_feature_names_out()[:20])

# print("Matrix type:", type(X_train_tfidf))
# print("Non-zero values:", X_train_tfidf.nnz)
# print("Density:", X_train_tfidf.nnz / (
#     X_train_tfidf.shape[0] * X_train_tfidf.shape[1]
# ))

# # Inspect vocabulary
# print("\nTotal vocabulary:", len(vectorizer.vocabulary_))

# # Inspect some selected words
# print("\nSelected words:")
# print(vectorizer.get_feature_names_out()[:50])

# # Inspect a specific word
# word = "password"

# if word in vectorizer.vocabulary_:
#     print(f"\n'{word}' is in the vocabulary.")
# else:
#     print(f"\n'{word}' is not in the vocabulary.")



model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("Model training completed!")

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n=== MODEL EVALUATION ===")
print("Accuracy:", accuracy)
print("Accuracy (%):", accuracy * 100)

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# Get probabilities for class 1
y_prob = model.predict_proba(X_test_tfidf)[:, 1]

# Compare different classification thresholds
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

for threshold in thresholds:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    precision = precision_score(y_test, y_pred_threshold)
    recall = recall_score(y_test, y_pred_threshold)
    f1 = f1_score(y_test, y_pred_threshold)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_threshold))


# Calculate ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)

# Calculate ROC curve points
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)

print("\n=== ROC-AUC ===")
print(f"ROC-AUC: {roc_auc:.4f}")


plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {roc_auc:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)

plt.show()