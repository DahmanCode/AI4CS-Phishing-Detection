
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


# Load saved errors
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "results" / "validation_errors.csv"

df = pd.read_csv(DATASET_PATH)


def analyze_group(df, error_type):

    emails = df.loc[
        df["error_type"] == error_type,
        "email_content"
    ].dropna().astype(str)

    print(f"\n========== {error_type.upper()} ==========")
    print("Number of emails:", len(emails))

    if len(emails) == 0:
        return

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=100,
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(emails)

    frequencies = matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()

    results = pd.DataFrame({
        "word": words,
        "frequency": frequencies
    })

    results = results.sort_values(
        "frequency",
        ascending=False
    )

    print("\nTop 20 frequent words and expressions:")
    print(results.head(20).to_string(index=False))


# Analyze both error categories
analyze_group(df, "False Positive")
analyze_group(df, "False Negative")

print("\n=== PATTERN ANALYSIS COMPLETED ===")
