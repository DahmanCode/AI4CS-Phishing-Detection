
from datasets import load_dataset

# Download the dataset
dataset = load_dataset(
    "puyang2025/seven-phishing-email-datasets",
    split="train"
)

# Save it locally in Parquet format
dataset.to_parquet("datasets/raw/emails.parquet")

print("Dataset downloaded successfully!")
print("Number of emails:", len(dataset))
print("Available columns:", dataset.column_names)

