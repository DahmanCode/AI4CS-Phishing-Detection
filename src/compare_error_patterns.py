
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


# ==================================================
# 1. LOAD VALIDATION PREDICTIONS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ERROR_DIR = PROJECT_ROOT / "results" / "error_analysis"

DATASET_PATH = ERROR_DIR / "validation_predictions.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Total validation emails:", len(df))


# ==================================================
# 2. COMPARE ERROR GROUPS WITH CORRECT PREDICTIONS
# ==================================================

def compare_groups(error_name, actual_a, predicted_a,
     correct_name, actual_b, predicted_b):

    # Select emails belonging to each group
    group_a = df[
        (df["actual"] == actual_a) &
        (df["predicted"] == predicted_a)
    ]["email_content"].dropna().astype(str)

    group_b = df[
        (df["actual"] == actual_b) &
        (df["predicted"] == predicted_b)
    ]["email_content"].dropna().astype(str)

    print(f"\n========== {error_name} vs {correct_name} ==========")

    print(error_name, ":", len(group_a))
    print(correct_name, ":", len(group_b))

    # Ignore common email and URL terms
    stop_words = [
        "subject", "email", "mail", "message",
        "http", "https", "www", "com"
    ]

    vectorizer = CountVectorizer(
        stop_words=stop_words,
        binary=True,
        max_features=5000,
        ngram_range=(1, 2)
    )

    # Combine both groups for feature extraction
    combined = pd.concat([group_a, group_b])

    matrix = vectorizer.fit_transform(combined)

    # Separate the resulting matrices
    a_matrix = matrix[:len(group_a)]
    b_matrix = matrix[len(group_a):]

    words = vectorizer.get_feature_names_out()

    # Percentage of emails containing each term
    a_frequency = a_matrix.mean(axis=0).A1 * 100
    b_frequency = b_matrix.mean(axis=0).A1 * 100

    # Compare term frequencies
    results = pd.DataFrame({
        "word": words,
        "error_percentage": a_frequency,
        "correct_percentage": b_frequency,
        "difference": a_frequency - b_frequency
    })

    results = results.sort_values(
        "difference",
        ascending=False
    )

    # Display terms more common in errors
    print("\nTerms more common in errors:")

    print(
        results.head(15).to_string(index=False)
    )

    # Display terms more common in correct predictions
    print("\nTerms more common in correct predictions:")

    print(
        results.sort_values("difference")
        .head(15)
        .to_string(index=False)
    )

    # Save comparison results
    output_file = ERROR_DIR / f"{error_name.lower().replace(' ', '_')}_comparison.csv"

    results.to_csv(output_file, index=False)

    print("\nComparison saved to:", output_file)


# ==================================================
# 3. FALSE POSITIVES VS TRUE NEGATIVES
# ==================================================

compare_groups(
    "False Positives", 0, 1,
    "True Negatives", 0, 0
)


# ==================================================
# 4. FALSE NEGATIVES VS TRUE POSITIVES
# ==================================================

compare_groups(
    "False Negatives", 1, 0,
    "True Positives", 1, 1
)


print("\n=== COMPARATIVE ANALYSIS COMPLETED ===")
