# Smart Crop Recommendation System (k-NN)

A modular machine learning project that recommends the most suitable crop based on soil nutrients and local weather conditions using a **k-Nearest Neighbors (k-NN)** classifier trained on a real-world Kaggle dataset.

> **Note:** Please make sure to check **`output.md`** for the detailed evaluation metrics and generated visualization plots.

---

## Project Overview

Choosing the right crop for specific soil and climatic conditions helps maximize yield and minimize resource waste. This project implements an end-to-end classification pipeline across **22 distinct crop classes** using 7 numeric features:

| Feature | Description | Unit |
| :--- | :--- | :--- |
| `N` | Nitrogen content ratio in soil | ratio |
| `P` | Phosphorous content ratio in soil | ratio |
| `K` | Potassium content ratio in soil | ratio |
| `temperature` | Ambient temperature | °C |
| `humidity` | Relative humidity | % |
| `ph` | Soil pH level | pH |
| `rainfall` | Rainfall | mm |
| `label` | Target variable (recommended crop) | categorical (22 classes) |

---

## Project Structure

```text
smart-crop-knn/
├── data/
│   └── raw/                  # Place Crop_recommendation.csv here
├── src/
│   ├── __init__.py
│   ├── eda.py                # Dataset verification, stats, correlation heatmap & plots
│   ├── preprocess.py         # Stratified 80/20 split & scaler factory
│   ├── train.py              # Scaling comparison, elbow curve & GridSearchCV tuning
│   └── evaluate.py           # Classification report, Macro-F1 & confusion matrix
├── models/                   # Auto-created; stores saved joblib pipeline
├── reports/
│   └── figures/              # Auto-created; stores generated PNG charts
├── app.py                    # Interactive Streamlit web application
├── main.py                   # End-to-end pipeline entrypoint
├── output.md                 # Auto-generated summary report (check this for details!)
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

*(On Ubuntu, if `ensurepip is not available` appears, install `python3-venv` first via `sudo apt install python3-venv`.)*

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the Dataset

1. Download the **Crop Recommendation Dataset** (`atharvaingle/crop-recommendation-dataset`) from Kaggle.
2. Place the CSV file inside `data/raw/` as:

```text
data/raw/Crop_recommendation.csv
```

*(The `models/` and `reports/figures/` folders are created automatically when you run the pipeline.)*

---

## Usage

### Run the Full Pipeline

Executes EDA → Feature Scaling Comparison & GridSearchCV Tuning → Evaluation → `output.md` generation:

```bash
python main.py
```

*(Be sure to check **`output.md`** after running the pipeline for detailed metrics and plots.)*

### Run Individual Modules (Optional)

```bash
python -m src.eda
python -m src.train
python -m src.evaluate
```

### Launch the Streamlit Web App

Once the model is trained and saved in `models/crop_knn_pipeline.joblib`:

```bash
streamlit run app.py
```

---

## Methodology & Artifacts

1. **Exploratory Data Analysis (`src/eda.py`)**
   * Checks missing values, duplicates, class balance, and summary statistics.
   * Saves `correlation_heatmap.png`, `feature_distributions.png`, and `feature_boxplots.png`.
2. **Preprocessing (`src/preprocess.py`)**
   * Uses a **Stratified 80/20 Train-Test Split** to preserve class balance across all 22 crops.
3. **Training & Hyperparameter Tuning (`src/train.py`)**
   * Compares unscaled vs. `StandardScaler` vs. `MinMaxScaler`.
   * Generates an error-rate **Elbow Curve** for $K = 1$ to $30$.
   * Runs `GridSearchCV` with 5-fold `StratifiedKFold` over scaler, `n_neighbors`, `metric` (`euclidean`/`manhattan`), and `weights` (`uniform`/`distance`).
   * Saves the best pipeline to `models/crop_knn_pipeline.joblib`.
4. **Evaluation (`src/evaluate.py`)**
   * Computes Test Accuracy, Macro-F1 Score, full Classification Report, and saves `confusion_matrix.png`.
5. **Summary Report (`main.py`)**
   * Writes final metrics and relative plot links to `output.md` (skipped automatically if `output.md` already exists). **Make sure to check `output.md` for full details and visual results.**