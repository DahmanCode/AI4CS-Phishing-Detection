
import pandas as pd

# 1. Load the dataset
file_path = "datasets/raw/emails.parquet"
df = pd.read_parquet(file_path)

# 2. Dataset dimensions
print("\n===== DATASET SHAPE =====")
print(df.shape)

# 3. Column names
print("\n===== COLUMNS =====")
print(df.columns.tolist())

# 4. First five records
print("\n===== FIRST 5 ROWS =====")
print(df.head())

# 5. Data types
print("\n===== DATA TYPES =====")
print(df.dtypes)

# 6. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 7. Duplicate records
print("\n===== DUPLICATES =====")
print(df.duplicated().sum())

# 8. Statistical overview
print("\n===== DATASET INFORMATION =====")
df.info()


# 9. Distribution of labels
print("\n===== LABEL DISTRIBUTION =====")
print(df["label"].value_counts())

# 10. Distribution in percentage
print("\n===== LABEL PERCENTAGES =====")
print(df["label"].value_counts(normalize=True) * 100)

# 11. Unique label values
print("\n===== UNIQUE LABELS =====")
print(df["label"].unique())

# 12. URL column examples
print("\n===== URL COLUMN EXAMPLES =====")
print(df["urls"].head(15))


# 13. Analyze URL values
print("\n===== URL VALUE COUNTS =====")
print(df["urls"].value_counts(dropna=False))

# 14. Check empty email text
print("\n===== EMPTY EMAIL TEXT =====")
print((df["text"].str.strip() == "").sum())

# 15. Check empty subjects
print("\n===== EMPTY SUBJECTS =====")
print((df["subject"].str.strip() == "").sum())

# 16. Compare labels by dataset source
print("\n===== LABELS BY DATASET SOURCE =====")
print(pd.crosstab(df["dataset_name"], df["label"]))


# 13. Inspect sample emails for each label
print("\n===== EXAMPLES: LABEL 0 =====")

for _, row in df[df["label"] == 0].head(3).iterrows():
    print("\nSubject:", row["subject"][:150])
    print("Text:", row["text"][:300])

print("\n===== EXAMPLES: LABEL 1 =====")

for _, row in df[df["label"] == 1].head(3).iterrows():
    print("\nSubject:", row["subject"][:150])
    print("Text:", row["text"][:300])


# 14. Class distribution by dataset source (%)
print("\n===== LABEL PERCENTAGES BY SOURCE =====")

print(
    pd.crosstab(
        df["dataset_name"],
        df["label"],
        normalize="index"
    ) * 100
)
