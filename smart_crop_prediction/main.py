from pathlib import Path

from src.eda import run_eda
from src.evaluate import evaluate_model
from src.train import train_and_tune


def save_output_to_md(
    metrics: dict,
    figures_dir: Path,
    md_path: Path,
) -> None:
    """Final metrics aur relative plot links ko output.md mein save karta hai."""
    if md_path.exists():
        print(f"\n[MD] '{md_path}' pehle se exist karti hai, skip kar raha hoon.")
        return

    lines = [
        "# Smart Crop Recommendation (k-NN) — Run Report",
        "",
        "## Final Metrics",
        f"- **Final Test Accuracy:** `{metrics['accuracy']:.4f}`",
        f"- **Final Test Macro-F1:** `{metrics['macro_f1']:.4f}`",
        "",
    ]

    if figures_dir.exists():
        png_files = sorted(figures_dir.glob("*.png"))
        if png_files:
            lines.append("## Generated Plots")
            lines.append("")
            for img_path in png_files:
                title = img_path.stem.replace("_", " ").title()
                # Relative path only (no personal/absolute directory path)
                rel_path = img_path.as_posix()
                lines.append(f"### {title}")
                lines.append(f"![{title}]({rel_path})")
                lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[MD] Saved to: {md_path}")


def main() -> None:
    data_path = Path("data/raw/Crop_recommendation.csv")
    model_path = Path("models/crop_knn_pipeline.joblib")
    figures_dir = Path("reports/figures")
    output_md = Path("output.md")

    # Safety net: dataset check
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset nahi mila: '{data_path}'.\n"
            "Kaggle se 'Crop_recommendation.csv' download karke 'data/raw/' mein rakhein."
        )

    # Required output folders (agar pehle se bane hain to skip ho jayega)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/3] Running Exploratory Data Analysis (EDA)...")
    run_eda(data_path=data_path, figures_dir=figures_dir)

    print("\n[2/3] Training & Tuning k-NN Pipeline...")
    train_and_tune(
        data_path=data_path,
        model_path=model_path,
        figures_dir=figures_dir,
    )

    print("\n[3/3] Evaluating Final Model on Test Set...")
    metrics = evaluate_model(
        model_path=model_path,
        data_path=data_path,
        figures_dir=figures_dir,
    )

    # Markdown report tabhi banegi jab output.md pehle se na bani ho
    save_output_to_md(
        metrics=metrics,
        figures_dir=figures_dir,
        md_path=output_md,
    )


if __name__ == "__main__":
    main()
