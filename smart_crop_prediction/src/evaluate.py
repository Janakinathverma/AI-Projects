from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.preprocess import get_train_test_data


def evaluate_model(
    model_path: str | Path = "models/crop_knn_pipeline.joblib",
    data_path: str | Path = "data/raw/Crop_recommendation.csv",
    figures_dir: str | Path = "reports/figures",
) -> dict:
    """Saved pipeline ko test set pe evaluate karke confusion matrix save karta hai."""
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(
            f"Model nahi mila: '{m_path}'. Pehle 'python -m src.train' run karein."
        )

    model = joblib.load(m_path)
    _, X_test, _, y_test = get_train_test_data(data_path)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n" + "=" * 50)
    print(f"Final Test Accuracy : {acc:.4f}")
    print(f"Final Test Macro-F1 : {macro_f1:.4f}")
    print("=" * 50)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix Heatmap
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title("Confusion Matrix — Smart Crop Recommendation (k-NN)")
    plt.xlabel("Predicted Crop")
    plt.ylabel("Actual Crop")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"[Evaluate] Confusion matrix saved in: {(fig_dir / 'confusion_matrix.png').resolve()}")

    return {"accuracy": acc, "macro_f1": macro_f1}


if __name__ == "__main__":
    evaluate_model()
