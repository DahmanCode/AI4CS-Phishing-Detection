
from pathlib import Path
import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"

REQUIRED_COLUMNS = [
    "text",
    "subject",
    "label",
    "sender",
    "receiver",
    "date",
    "urls",
    "dataset_name"
]

VALID_LABELS = {0, 1}


# ==================================================
# 2. DATA LOADING
# ==================================================

def load_dataset():
    """Load the raw email dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_parquet(DATASET_PATH)


# ==================================================
# 3. DATA VALIDATION
# ==================================================

def validate_columns(df):
    """Check whether all required columns exist."""

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("Required columns: OK")


def validate_labels(df):
    """Check missing and unexpected label values."""

    if df["label"].isna().any():
        raise ValueError("Missing label values detected!")

    labels = set(df["label"].unique())

    if not labels.issubset(VALID_LABELS):
        raise ValueError(
            f"Unexpected label values: {labels}"
        )

    print("Labels: OK")
    print("Available labels:", labels)


def inspect_data_quality(df):
    """Display missing values, empty bodies and duplicates."""

    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum())

    empty_bodies = (
        df["text"].fillna("").astype(str).str.strip().eq("").sum()
    )

    print("\nEmpty email bodies:", empty_bodies)

    duplicates = df.duplicated().sum()
    print("Duplicate rows:", duplicates)


def display_dataset_information(df):
    """Display general dataset information."""

    print("\nDataset shape:", df.shape)

    print("\nLabel distribution:")
    print(df["label"].value_counts())


# ==================================================
# 4. MAIN EXECUTION
# ==================================================

def main():

    print("=== DATASET VALIDATION ===")

    df = load_dataset()

    validate_columns(df)
    validate_labels(df)
    inspect_data_quality(df)
    display_dataset_information(df)

    print("\n=== VALIDATION COMPLETED ===")


if __name__ == "__main__":
    main()
