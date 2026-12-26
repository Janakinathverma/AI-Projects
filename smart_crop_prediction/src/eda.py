from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_data(data_path: str | Path = "data/raw/Crop_recommendation.csv") -> pd.DataFrame:
    """Dataset load karta hai aur basic path check karta hai."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset nahi mila: '{path}'. Kaggle se 'Crop_recommendation.csv' "
            f"download karke 'data/raw/' folder mein rakhein."
        )
    return pd.read_csv(path)


def run_eda(
    data_path: str | Path = "data/raw/Crop_recommendation.csv",
    figures_dir: str | Path = "reports/figures",
) -> None:
    """Basic EDA summary print karta hai aur plots save karta hai."""
    df = load_data(data_path)
    fig_dir = Path(figures_dir)
    # Safety net: folder tabhi banega jab exist na karta ho
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print(f"Dataset Shape: {df.shape}")
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDuplicate Rows:", df.duplicated().sum())
    print("\nClass Balance (Crop Counts):")
    print(df["label"].value_counts())
    print("\nStatistical Summary:")
    print(df.describe().round(2))
    print("=" * 50)

    numeric_cols = df.drop(columns=["label"]).columns

    # 1. Correlation Heatmap
    plt.figure(figsize=(9, 7))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 2. Feature Distributions (Histograms)
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="teal")
        axes[i].set_title(f"Distribution of {col}")
    # Extra subplots hide kar do
    for j in range(len(numeric_cols), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_distributions.png", dpi=150)
    plt.close()

    # 3. Boxplots for Outlier Inspection
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.boxplot(y=df[col], ax=axes[i], color="skyblue")
        axes[i].set_title(f"Outliers in {col}")
    for j in range(len(numeric_cols), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_boxplots.png", dpi=150)
    plt.close()

    print(f"[EDA] Plots saved in: {fig_dir.resolve()}")


if __name__ == "__main__":
    run_eda()
