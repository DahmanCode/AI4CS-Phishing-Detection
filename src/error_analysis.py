
# Error Analysis - AI4CS Phishing Detection

from pathlib import Path

import pandas as pd

from feature_extraction import (
    load_dataset,
    split_dataset,
    extract_features,
    train_model,
    analyze_thresholds
)


# ==================================================
# 1. ERROR ANALYSIS
# ==================================================

def analyze_errors(X_val, y_val, model, X_val_tfidf, threshold):
    """Identify and inspect false positives and false negatives."""

    # Generate predictions and probabilities
    probabilities = model.predict_proba(X_val_tfidf)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Create a DataFrame containing validation results
    errors = {
        "email_content": X_val.reset_index(drop=True),
        "actual": y_val.reset_index(drop=True),
        "predicted": predictions,
        "probability": probabilities
    }

    errors_df = pd.DataFrame(errors)

    # Create the error analysis output directory
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "results" / "error_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Identify error types
    errors_df["error_type"] = "Correct"

    errors_df.loc[
        (errors_df["actual"] == 0) &
        (errors_df["predicted"] == 1),
        "error_type"
    ] = "False Positive"

    errors_df.loc[
        (errors_df["actual"] == 1) &
        (errors_df["predicted"] == 0),
        "error_type"
    ] = "False Negative"

    # Keep only misclassified emails
    mistakes = errors_df[
        errors_df["error_type"] != "Correct"
    ].copy()

    # Separate false positives and false negatives
    false_positives = errors_df[
        errors_df["error_type"] == "False Positive"
    ].copy()

    false_negatives = errors_df[
        errors_df["error_type"] == "False Negative"
    ].copy()

    # Save all validation predictions
    all_predictions_file = output_dir / "validation_predictions.csv"
    errors_df.to_csv(all_predictions_file, index=False)

    # Save all misclassified emails
    errors_file = output_dir / "validation_errors.csv"
    mistakes.to_csv(errors_file, index=False)

    # Save false positives separately
    fp_file = output_dir / "false_positives.csv"
    false_positives.to_csv(fp_file, index=False)

    # Save false negatives separately
    fn_file = output_dir / "false_negatives.csv"
    false_negatives.to_csv(fn_file, index=False)

    print("\n=== SAVED ERROR ANALYSIS FILES ===")
    print("Validation predictions:", all_predictions_file)
    print("All errors:", errors_file)
    print("False positives:", fp_file)
    print("False negatives:", fn_file)

    # Display error statistics
    print("\n=== ERROR ANALYSIS ===")
    print("False Positives:", len(false_positives))
    print("False Negatives:", len(false_negatives))
    print("Total Errors:", len(mistakes))

    # Display false positive examples
    print("\n=== FALSE POSITIVE EXAMPLES ===")

    for _, email in false_positives.head(5).iterrows():
        print("\nEmail:", email["email_content"][:500])
        print("Actual:", email["actual"])
        print("Predicted:", email["predicted"])
        print("Probability:", round(email["probability"], 4))

    # Display false negative examples
    print("\n=== FALSE NEGATIVE EXAMPLES ===")

    for _, email in false_negatives.head(5).iterrows():
        print("\nEmail:", email["email_content"][:500])
        print("Actual:", email["actual"])
        print("Predicted:", email["predicted"])
        print("Probability:", round(email["probability"], 4))


# ==================================================
# 2. MAIN EXECUTION
# ==================================================

def main():

    print("=== AI4CS ERROR ANALYSIS ===")

    # Load dataset
    df = load_dataset()

    X = df["email_content"]
    y = df["label"]

    # Split dataset
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_dataset(X, y)

    # Extract TF-IDF features
    (
        vectorizer,
        X_train_tfidf,
        X_val_tfidf,
        X_test_tfidf
    ) = extract_features(X_train, X_val, X_test)

    # Train model
    model = train_model(X_train_tfidf, y_train)

    # Select threshold using validation data
    selected_threshold = analyze_thresholds(
        model,
        X_val_tfidf,
        y_val
    )

    # Analyze validation errors
    analyze_errors(
        X_val,
        y_val,
        model,
        X_val_tfidf,
        selected_threshold
    )

    print("\n=== ERROR ANALYSIS COMPLETED ===")


if __name__ == "__main__":
    main()
