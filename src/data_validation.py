
from pathlib import Path
import pandas as pd

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "emails.parquet"

# Load the dataset
df = pd.read_parquet(DATASET_PATH)

print("=== DATASET VALIDATION ===")

# 1. Check required columns
required_columns = [
    "text", "subject", "label", "sender",
    "receiver", "date", "urls", "dataset_name"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("\nRequired columns: OK")

# 2. Check label values
valid_labels = {0, 1}
labels = set(df["label"].dropna().unique())

print("\nLabel values:", labels)

if not labels.issubset(valid_labels):
    raise ValueError("Unexpected label values!")

print("Labels: OK")

# 3. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 4. Check empty email bodies
empty_bodies = df["text"].str.strip().eq("").sum()
print("\nEmpty email bodies:", empty_bodies)

# 5. Check duplicate rows
duplicates = df.duplicated().sum()
print("Duplicate rows:", duplicates)

# 6. Display dataset information
print("\nDataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\n=== VALIDATION COMPLETED ===")
