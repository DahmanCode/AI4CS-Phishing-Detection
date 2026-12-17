
from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"
)

GRAPHICS_DIR = PROJECT_ROOT / "presentation" / "graphics"
GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SPLIT_ACCURACY = 0.9758019826

TEST_SOURCE = "TREC-07"

RANDOM_STATE = 42
MAX_FEATURES = 20000

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


# ==================================================
# 2. DATA LOADING
# ==================================================

def load_dataset():
    """Load the original email dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_parquet(DATASET_PATH)

    required_columns = {
        "text",
        "subject",
        "label",
        "dataset_name"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    return df


# ==================================================
# 3. DATA PREPARATION
# ==================================================

def prepare_dataset(df):
    """Clean email text and combine subject with body."""

    df = df.copy()

    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["subject"] = (
        df["subject"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Remove emails with empty bodies
    df = df[df["text"].ne("")].copy()

    # Combine subject and body
    df["email_content"] = (
        "Subject: " + df["subject"]
        + "\n"
        + df["text"]
    )

    return df


# ==================================================
# 4. SOURCE-BASED SPLITTING
# ==================================================

def split_by_source(df):
    """Keep one complete source exclusively for final testing."""

    if TEST_SOURCE not in df["dataset_name"].unique():
        raise ValueError(
            f"Test source not found: {TEST_SOURCE}"
        )

    train_df = df[
        df["dataset_name"] != TEST_SOURCE
    ].copy()

    test_df = df[
        df["dataset_name"] == TEST_SOURCE
    ].copy()

    print("\n=== SOURCE SPLIT ===")

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    print("\nTraining sources:")
    print(train_df["dataset_name"].value_counts())

    print("\nTest source:")
    print(test_df["dataset_name"].value_counts())

    return train_df, test_df


# ==================================================
# 5. VALIDATION SPLIT
# ==================================================

def split_training_data(train_df):
    """Create training and validation subsets."""

    X = train_df["email_content"]
    y = train_df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n=== TRAINING / VALIDATION SPLIT ===")
    print("Training emails:", len(X_train))
    print("Validation emails:", len(X_val))

    return X_train, X_val, y_train, y_val


# ==================================================
# 6. THRESHOLD SELECTION
# ==================================================

def select_threshold(X_train, X_val, y_train, y_val):
    """Select a classification threshold using validation data."""

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_tfidf, y_train)

    y_val_prob = model.predict_proba(X_val_tfidf)[:, 1]

    print("\n=== VALIDATION: THRESHOLD COMPARISON ===")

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

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("\nSelected threshold:", best_threshold)
    print("Validation F1-score:", round(best_f1, 4))

    return best_threshold


# ==================================================
# 7. FINAL MODEL TRAINING
# ==================================================

def train_final_model(train_df):
    """Train the final model using all non-test sources."""

    X_train = train_df["email_content"]
    y_train = train_df["label"]

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_tfidf, y_train)

    print("\nFinal model training completed!")
    print("Training samples:", len(X_train))
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    return vectorizer, model


# ==================================================
# 8. VISUALIZATION FUNCTIONS
# ==================================================

def plot_source_confusion_matrix(y_test, y_pred):
    """Generate and save the TREC-07 confusion matrix."""

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Legitimate", "Positive"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Confusion Matrix - TREC-07 Unseen Source")
    plt.tight_layout()

    output_path = GRAPHICS_DIR / "confusion_matrix_trec07.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nConfusion matrix saved to: {output_path}")

    plt.show()
    plt.close(fig)


def plot_accuracy_comparison(source_accuracy):
    """Compare random-split and unseen-source accuracy."""

    experiments = [
        "Random Split",
        "Unseen Source (TREC-07)"
    ]

    accuracies = [
        RANDOM_SPLIT_ACCURACY * 100,
        source_accuracy * 100
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        experiments,
        accuracies,
        width=0.55
    )

    ax.set_title("Model Accuracy Comparison")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()

    output_path = GRAPHICS_DIR / "accuracy_comparison.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nAccuracy comparison saved to: {output_path}")

    plt.show()
    plt.close(fig)


# ==================================================
# 8. FINAL SOURCE EVALUATION
# ==================================================

def evaluate_on_unseen_source(
    vectorizer,
    model,
    test_df,
    threshold
):
    """Evaluate the model on the unseen test source."""

    X_test = test_df["email_content"]
    y_test = test_df["label"]

    X_test_tfidf = vectorizer.transform(X_test)

    y_prob = model.predict_proba(X_test_tfidf)[:, 1]

    y_pred = (y_prob >= threshold).astype(int)

    plot_source_confusion_matrix(y_test, y_pred)

    print("\n=== FINAL SOURCE-BASED EVALUATION ===")

    print("Test source:", TEST_SOURCE)
    print("Selected threshold:", threshold)

    source_accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:", source_accuracy)

    plot_accuracy_comparison(source_accuracy)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, y_prob)
    )


# ==================================================
# 9. MAIN EXECUTION
# ==================================================

def main():

    print("=== SOURCE-BASED EMAIL CLASSIFICATION ===")

    df = load_dataset()

    print("Original dataset shape:", df.shape)

    print("\nAvailable sources:")
    print(df["dataset_name"].value_counts())

    df = prepare_dataset(df)

    train_df, test_df = split_by_source(df)

    X_train, X_val, y_train, y_val = (
        split_training_data(train_df)
    )

    selected_threshold = select_threshold(
        X_train,
        X_val,
        y_train,
        y_val
    )

    vectorizer, model = train_final_model(train_df)

    evaluate_on_unseen_source(
        vectorizer,
        model,
        test_df,
        selected_threshold
    )

    print("\n=== SOURCE EVALUATION COMPLETED ===")


if __name__ == "__main__":
    main()
