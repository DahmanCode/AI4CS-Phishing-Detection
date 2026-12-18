
from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "emails_clean.parquet"
)

RANDOM_STATE = 42
MAX_FEATURES = 20000

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

GRAPHICS_DIR = PROJECT_ROOT / "presentation" / "graphics"
GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = PROJECT_ROOT / "results" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "email_classifier.pkl"


# ==================================================
# 2. DATA LOADING
# ==================================================

def load_dataset():
    """Load the cleaned email dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_parquet(DATASET_PATH)

    if not {"email_content", "label"}.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    return df


# ==================================================
# 3. DATA SPLITTING
# ==================================================

def split_dataset(X, y):
    """Split data into training, validation and testing sets."""

    # First split: 80% temporary training, 20% testing
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Second split: 60% training, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val
    )

    print("\n=== DATA SPLITTING ===")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test


# ==================================================
# 4. FEATURE EXTRACTION
# ==================================================

def extract_features(X_train, X_val, X_test):
    """Convert email text into TF-IDF numerical features."""

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    print("\n=== TF-IDF COMPLETED ===")
    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("Training matrix:", X_train_tfidf.shape)
    print("Validation matrix:", X_val_tfidf.shape)
    print("Testing matrix:", X_test_tfidf.shape)

    return vectorizer, X_train_tfidf, X_val_tfidf, X_test_tfidf


# ==================================================
# 5. MODEL TRAINING
# ==================================================

def train_model(X_train_tfidf, y_train):
    """Train the Logistic Regression classifier."""

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_tfidf, y_train)

    print("\nModel training completed!")

    return model

# ==================================================
# 6. MODEL FEATURE IMPORTANCE
# ==================================================

def plot_feature_importance(model, vectorizer, top_n=15):
    """Visualize the strongest positive and negative TF-IDF coefficients."""

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]

    # Strongest positive coefficients: Class 1
    positive_indices = coefficients.argsort()[-top_n:][::-1]

    # Strongest negative coefficients: Class 0
    negative_indices = coefficients.argsort()[:top_n]

    positive_words = feature_names[positive_indices]
    positive_values = coefficients[positive_indices]

    negative_words = feature_names[negative_indices]
    negative_values = coefficients[negative_indices]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].barh(positive_words[::-1], positive_values[::-1])
    axes[0].set_title("Words associated with Class 1")
    axes[0].set_xlabel("Positive coefficient")

    axes[1].barh(negative_words, negative_values)
    axes[1].set_title("Words associated with Class 0")
    axes[1].set_xlabel("Negative coefficient")

    fig.suptitle("Logistic Regression — Feature Importance")
    plt.tight_layout()

    output_path = GRAPHICS_DIR / "feature_importance.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Feature importance saved to: {output_path}")

    plt.show()


# ==================================================
# 6. THRESHOLD ANALYSIS
# ==================================================


def analyze_thresholds(model, X_val_tfidf, y_val):
    """Compare thresholds and select the best one using validation data."""

    y_val_prob = model.predict_proba(X_val_tfidf)[:, 1]

    print("\n=== VALIDATION: THRESHOLD ANALYSIS ===")

    best_threshold = None
    best_f1 = -1

    for threshold in THRESHOLDS:

        y_pred = (y_val_prob >= threshold).astype(int)

        precision = precision_score(
            y_val, y_pred, zero_division=0
        )

        recall = recall_score(
            y_val, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_val, y_pred, zero_division=0
        )

        print(f"\nThreshold: {threshold}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")

        print("Confusion Matrix:")
        print(confusion_matrix(y_val, y_pred))

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("\nSelected threshold:", best_threshold)
    print("Best validation F1-score:", round(best_f1, 4))

    return best_threshold


# ==================================================
# 7. FINAL MODEL EVALUATION
# ==================================================


def evaluate_model(model, X_test_tfidf, y_test, threshold):
    """Evaluate the model on the untouched test dataset."""

    y_prob = model.predict_proba(X_test_tfidf)[:, 1]

    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n=== FINAL TEST EVALUATION ===")
    print("Selected threshold:", threshold)
    print("Accuracy:", accuracy)
    print("Accuracy (%):", accuracy * 100)

    print("\n=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    return y_prob


# ==================================================
# 8. ROC CURVE AND ROC-AUC
# ==================================================

def plot_roc_curve(y_test, y_prob):
    """Calculate ROC-AUC and display the ROC curve."""

    roc_auc = roc_auc_score(y_test, y_prob)

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    print("\n=== ROC-AUC ===")
    print(f"ROC-AUC: {roc_auc:.4f}")

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC = {roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_path = GRAPHICS_DIR / "roc_curve.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"ROC curve saved to: {output_path}")

    plt.show()


# ==================================================
# 9. PRECISION-RECALL CURVE
# ==================================================

def plot_precision_recall_curve(y_test, y_prob):
    """Calculate Average Precision and save the Precision-Recall curve."""

    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    average_precision = average_precision_score(y_test, y_prob)

    print("\n=== PRECISION-RECALL ===")
    print(f"Average Precision: {average_precision:.4f}")

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall,
        precision,
        label=f"Logistic Regression (AP = {average_precision:.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    output_path = GRAPHICS_DIR / "precision_recall_curve.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Precision-Recall curve saved to: {output_path}")

    plt.show()

def save_model(model, vectorizer, threshold):
    """Save the trained model, vectorizer and threshold."""

    artifacts = {
        "model": model,
        "vectorizer": vectorizer,
        "threshold": threshold
    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(artifacts, file)

    print(f"\nModel artifacts saved to: {MODEL_PATH}")

# ==================================================
# 9. MAIN EXECUTION
# ==================================================

def main():

    print("=== EMAIL CLASSIFICATION PIPELINE ===")

    df = load_dataset()

    print("Dataset shape:", df.shape)

    X = df["email_content"]
    y = df["label"]

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_dataset(X, y)

    (
        vectorizer,
        X_train_tfidf,
        X_val_tfidf,
        X_test_tfidf
    ) = extract_features(X_train, X_val, X_test)

    model = train_model(X_train_tfidf, y_train)

    plot_feature_importance(model, vectorizer)

    selected_threshold = analyze_thresholds(
        model,
        X_val_tfidf,
        y_val
    )

    save_model(model, vectorizer, selected_threshold)

    y_prob = evaluate_model(
        model,
        X_test_tfidf,
        y_test,
        selected_threshold
    )

    plot_roc_curve(y_test, y_prob)

    plot_precision_recall_curve(y_test, y_prob)

    print("\n=== PIPELINE COMPLETED ===")


if __name__ == "__main__":
    main()
