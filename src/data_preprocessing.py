
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "emails_clean.parquet"

# Load dataset
df = pd.read_parquet(DATASET_PATH)

print("Original dataset:", df.shape)

# 1. Remove emails with empty bodies
df = df[df["text"].str.strip().ne("")].copy()

# 2. Replace missing subjects with empty strings
df["subject"] = df["subject"].fillna("")

# 3. Combine subject and body
df["email_content"] = (
    "Subject: " + df["subject"].str.strip()
    + "\n"
    + df["text"].str.strip()
)

# 4. Keep the columns needed for our first model
df_clean = df[["email_content", "label"]].copy()

# 5. Create output directory and save
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df_clean.to_parquet(OUTPUT_PATH, index=False)

print("\nPreprocessing completed.")
print("Cleaned dataset:", df_clean.shape)
print("Saved to:", OUTPUT_PATH)
print("\nLabel distribution:")
print(df_clean["label"].value_counts())
