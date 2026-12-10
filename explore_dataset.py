import pandas as pd

# Load the dataset
df = pd.read_parquet("datasets/raw/emails.parquet")

# Display basic information
print("Dataset shape:", df.shape)

print("\nFirst 5 emails:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nDuplicate rows:")
print(df.duplicated().sum())

# Missing values as percentages
print("\nMissing values (%):")
print((df.isnull().mean() * 100).round(2))

# Email text length
df["text_length"] = df["text"].str.len()

print("\nEmail text length:")
print(df["text_length"].describe())

# Distribution by dataset source
print("\nEmails by source:")
print(df["dataset_name"].value_counts())

# Labels by dataset source
print("\nLabels by source:")
print(pd.crosstab(df["dataset_name"], df["label"]))

# Average email length by label
print("\nAverage email length by label:")
print(df.groupby("label")["text_length"].mean())

# 1. Empty email bodies
empty_text = df["text"].str.strip().eq("").sum()

print("\nEmpty email bodies:", empty_text)

# 2. Extremely long emails
print("\nEmail length percentiles:")
print(df["text_length"].quantile([0.90, 0.95, 0.99, 0.999]))

# Count emails longer than 10,000 characters
long_emails = (df["text_length"] > 10000).sum()

print("\nEmails longer than 10,000 characters:", long_emails)

# 3. Label percentages by source
print("\nLabel percentages by source:")
print(
    pd.crosstab(
        df["dataset_name"],
        df["label"],
        normalize="index"
    ).round(3) * 100
)




