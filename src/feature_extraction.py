
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix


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