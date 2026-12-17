from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHICS_DIR = PROJECT_ROOT / "presentation" / "graphics"
GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)


def plot_sigmoid():
    """Visualize the sigmoid function used in Logistic Regression."""

    z = np.linspace(-10, 10, 500)
    probability = 1 / (1 + np.exp(-z))

    plt.figure(figsize=(9, 5))

    plt.plot(z, probability, label="Sigmoid function")
    plt.axhline(0.5, linestyle="--", label="Decision threshold (0.5)")
    plt.axvline(0, linestyle=":", alpha=0.7)

    plt.xlabel("Model score (z)")
    plt.ylabel("Probability P(y = 1)")
    plt.title("Sigmoid Function - Logistic Regression")

    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()

    output_path = GRAPHICS_DIR / "sigmoid_function.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Graphic saved to: {output_path}")

    plt.show()
    plt.close()


def plot_tfidf():
    """Visualize how TF-IDF converts email text into numerical features."""

    emails = [
        "Congratulations you won a prize click here",
        "Your university examination results are available",
        "Click here to claim your free prize"
    ]

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(emails)

    words = vectorizer.get_feature_names_out()
    values = matrix.toarray()

    fig, ax = plt.subplots(figsize=(11, 5))

    image = ax.imshow(values, aspect="auto", cmap="Blues")

    ax.set_xticks(range(len(words)))
    ax.set_xticklabels(words, rotation=45, ha="right")

    ax.set_yticks(range(len(emails)))
    ax.set_yticklabels(["Email 1", "Email 2", "Email 3"])

    ax.set_title("TF-IDF - Email Text Representation")
    ax.set_xlabel("Words (Features)")
    ax.set_ylabel("Emails")

    fig.colorbar(image, ax=ax, label="TF-IDF score")

    plt.tight_layout()

    output_path = GRAPHICS_DIR / "tfidf_visualization.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Graphic saved to: {output_path}")

    plt.show()
    plt.close(fig)


def plot_model_pipeline():
    """Visualize the AI4CS email classification pipeline."""

    fig, ax = plt.subplots(figsize=(13, 4))

    steps = [
        ("Email Input", "Subject + Body"),
        ("Preprocessing", "Text cleaning"),
        ("TF-IDF", "Numerical features"),
        ("Logistic Regression", "Classification"),
        ("Prediction", "Class 0 or Class 1")
    ]

    x_positions = [0, 2.6, 5.2, 7.8, 10.4]

    for i, (title, description) in enumerate(steps):
        x = x_positions[i]

        ax.text(
            x, 0.5,
            f"{title}\n\n{description}",
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.8",
                facecolor="lightblue",
                edgecolor="steelblue"
            )
        )

        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.85, 0.5),
                xytext=(x + 0.85, 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.8)
            )

    ax.set_title(
        "AI4CS - Email Classification Pipeline",
        fontsize=14,
        pad=25
    )

    ax.set_xlim(-1.5, 12)
    ax.set_ylim(-0.5, 1.5)
    ax.axis("off")

    plt.tight_layout()

    output_path = GRAPHICS_DIR / "model_pipeline.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Graphic saved to: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_sigmoid()
    plot_tfidf()
    plot_model_pipeline()