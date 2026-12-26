from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocess import get_scaler, get_train_test_data


def compare_scaling(X_train, X_test, y_train, y_test, n_neighbors: int = 5) -> dict:
    """Unscaled vs StandardScaler vs MinMaxScaler performance compare karta hai."""
    print("\n--- Scaling Impact Comparison (k=5, euclidean, uniform) ---")
    results = {}

    for name in ["none", "standard", "minmax"]:
        scaler = get_scaler(name)
        steps = [("knn", KNeighborsClassifier(n_neighbors=n_neighbors))]
        if scaler is not None:
            steps.insert(0, ("scaler", scaler))

        pipe = Pipeline(steps)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        results[name] = {"accuracy": acc, "macro_f1": macro_f1}
        print(f"Scaler: {name:<10} | Test Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")

    return results


def plot_elbow_curve(
    X_train,
    y_train,
    figures_dir: str | Path = "reports/figures",
    k_range: range = range(1, 31),
) -> None:
    """K = 1 se 30 tak CV error rate aur accuracy plot karta hai."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mean_acc = []
    mean_err = []

    for k in k_range:
        pipe = Pipeline([
            ("scaler", get_scaler("standard")),
            ("knn", KNeighborsClassifier(n_neighbors=k)),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        acc = scores.mean()
        mean_acc.append(acc)
        mean_err.append(1.0 - acc)

    best_k = list(k_range)[int(np.argmax(mean_acc))]

    plt.figure(figsize=(10, 5))
    plt.plot(list(k_range), mean_err, marker="o", linestyle="-", color="crimson", label="CV Error Rate")
    plt.axvline(best_k, color="navy", linestyle="--", label=f"Best K = {best_k}")
    plt.title("k-NN Elbow Curve (Error Rate vs. Number of Neighbors K)")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Mean 5-Fold CV Error Rate")
    plt.xticks(list(k_range))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "elbow_curve.png", dpi=150)
    plt.close()
    print(f"[Train] Elbow curve saved in: {(fig_dir / 'elbow_curve.png').resolve()}")


def train_and_tune(
    data_path: str | Path = "data/raw/Crop_recommendation.csv",
    model_path: str | Path = "models/crop_knn_pipeline.joblib",
    figures_dir: str | Path = "reports/figures",
):
    """Scaling compare karta hai, elbow plot banata hai, GridSearchCV se best model save karta hai."""
    X_train, X_test, y_train, y_test = get_train_test_data(data_path)

    # 1. Scaling comparison
    compare_scaling(X_train, X_test, y_train, y_test)

    # 2. Elbow curve (K = 1..30)
    plot_elbow_curve(X_train, y_train, figures_dir=figures_dir)

    # 3. GridSearchCV with Stratified K-Fold
    print("\n--- Running GridSearchCV ---")
    pipeline = Pipeline([
        ("scaler", get_scaler("standard")),
        ("knn", KNeighborsClassifier()),
    ])

    param_grid = {
        "scaler": [get_scaler("standard"), get_scaler("minmax")],
        "knn__n_neighbors": list(range(1, 31)),
        "knn__metric": ["euclidean", "manhattan"],
        "knn__weights": ["uniform", "distance"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print("\nBest Parameters:", grid_search.best_params_)
    print(f"Best 5-Fold CV Macro-F1: {grid_search.best_score_:.4f}")

    # Safety net: models folder tabhi banega jab exist na karta ho
    save_path = Path(model_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, save_path)
    print(f"[Train] Best model pipeline saved to: {save_path.resolve()}")

    return best_model, X_test, y_test


if __name__ == "__main__":
    train_and_tune()
