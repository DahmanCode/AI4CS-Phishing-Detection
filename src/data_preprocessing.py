
from pathlib import Path
import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"

OUTPUT_PATH = OUTPUT_DIR / "emails_clean.parquet"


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
# 3. DATA CLEANING
# ==================================================

def remove_empty_bodies(df):
    """Remove emails with missing or empty bodies."""

    original_count = len(df)

    df = df.copy()

    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df = df[df["text"].ne("")].copy()

    removed_count = original_count - len(df)

    print("Emails removed:", removed_count)

    return df


def clean_subjects(df):
    """Replace missing subjects with empty strings."""

    df = df.copy()

    df["subject"] = (
        df["subject"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return df


def combine_email_content(df):
    """Combine the subject and body into one text column."""

    df = df.copy()

    df["email_content"] = (
        "Subject: " + df["subject"]
        + "\n"
        + df["text"]
    )

    return df


# ==================================================
# 4. DATASET PREPARATION
# ==================================================

def prepare_clean_dataset(df):
    """Keep only the columns required for modeling."""

    df_clean = df[["email_content", "label"]].copy()

    return df_clean


# ==================================================
# 5. SAVE PROCESSED DATASET
# ==================================================

def save_dataset(df):
    """Create the output directory and save the dataset."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_parquet(OUTPUT_PATH, index=False)

    print("\nSaved to:", OUTPUT_PATH)


# ==================================================
# 6. MAIN EXECUTION
# ==================================================

def main():

    print("=== DATA PREPROCESSING ===")

    df = load_dataset()

    print("Original dataset:", df.shape)

    df = remove_empty_bodies(df)

    df = clean_subjects(df)

    df = combine_email_content(df)

    df_clean = prepare_clean_dataset(df)

    print("\nPreprocessing completed.")

    print("Cleaned dataset:", df_clean.shape)

    print("\nLabel distribution:")
    print(df_clean["label"].value_counts())

    save_dataset(df_clean)

    print("\n=== PREPROCESSING COMPLETED ===")


if __name__ == "__main__":
    main()
