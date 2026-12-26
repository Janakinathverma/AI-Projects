from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


def get_train_test_data(
    data_path: str | Path = "data/raw/Crop_recommendation.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Dataset load karke stratified train-test split return karta hai."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset nahi mila: '{path}'. Pehle 'data/raw/Crop_recommendation.csv' add karein."
        )

    df = pd.read_csv(path)
    missing_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset mein ye expected columns missing hain: {missing_cols}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # Saari 22 classes ka ratio preserve rahega
    )

    return X_train, X_test, y_train, y_test


def get_scaler(scaler_name: str):
    """Name ke hisaab se sklearn scaler return karta hai."""
    scalers = {
        "none": None,
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    key = scaler_name.lower()
    if key not in scalers:
        raise ValueError(f"Unknown scaler '{scaler_name}'. Choose from: {list(scalers.keys())}")
    return scalers[key]
