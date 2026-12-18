
from pathlib import Path
import pickle
import sys

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "results" / "models" / "email_classifier.pkl"
)


def load_model():
    """Load the trained model, vectorizer and threshold."""

    with open(MODEL_PATH, "rb") as file:
        artifacts = pickle.load(file)

    return (
        artifacts["model"],
        artifacts["vectorizer"],
        artifacts["threshold"]
    )


def predict_email(subject, body):
    """Classify one email."""

    model, vectorizer, threshold = load_model()

    # Reproduce the training preprocessing format
    email_content = "Subject: " + subject.strip() + "\n" + body.strip()

    # Convert email text into TF-IDF features
    email_tfidf = vectorizer.transform([email_content])

    # Calculate probability of class 1
    probability = model.predict_proba(email_tfidf)[0][1]

    # Apply the selected threshold
    prediction = int(probability >= threshold)

    print("\n========== EMAIL ANALYSIS ==========")

    print("Prediction:", 
          "PHISHING / SPAM" if prediction == 1 else "LEGITIMATE")

    print(f"Phishing/Spam probability: {probability:.2%}")
    print(f"Decision threshold: {threshold:.2f}")

    print("====================================")


if __name__ == "__main__":

    print("=== EMAIL TEST ===")

    subject = input("\nEmail subject: ")

    print("\nPaste the complete email body.")
    print("Press Ctrl + Z, then Enter, when finished:\n")

    body = sys.stdin.read()

    predict_email(subject, body)