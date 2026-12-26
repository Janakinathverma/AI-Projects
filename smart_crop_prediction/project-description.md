# Smart Crop Recommendation System using k-NN Classifier

## 1. Project Overview

Selecting the right crop for a given set of soil and weather conditions is critical for maximizing agricultural yield and reducing resource waste. This project builds a **Smart Crop Recommendation System** using a **k-Nearest Neighbors (k-NN)** classifier trained on a real-world Kaggle dataset. By analyzing soil nutrient levels and local environmental parameters, the model predicts the most suitable crop to cultivate.

## 2. Dataset Details

* **Source:** Kaggle — *Crop Recommendation Dataset* (`atharvaingle/crop-recommendation-dataset`)
* **Problem Type:** Multi-class Classification (22 distinct crop classes)
* **Features (7 Numeric Inputs):**
  * `N`: Ratio of Nitrogen content in soil
  * `P`: Ratio of Phosphorous content in soil
  * `K`: Ratio of Potassium content in soil
  * `temperature`: Temperature in degrees Celsius (°C)
  * `humidity`: Relative humidity (%)
  * `ph`: pH value of the soil
  * `rainfall`: Rainfall in millimeters (mm)
* **Target Variable:** `label` (Recommended crop name, e.g., rice, maize, chickpea, coffee, etc.)

## 3. Objectives

1. **Exploratory Data Analysis (EDA):** Inspect feature distributions, class balance, correlations, and potential outliers across all 22 crop types.
2. **Preprocessing & Feature Scaling:** Demonstrate the impact of feature scaling (`StandardScaler` vs. `MinMaxScaler` vs. unscaled data) on distance-based classification using k-NN.
3. **Hyperparameter Tuning:** Use `GridSearchCV` with stratified k-fold cross-validation to find the optimal:
   * Number of neighbors ($K$) via an error-rate/accuracy elbow curve ($K = 1$ to $30$)
   * Distance metric (`euclidean` vs. `manhattan`)
   * Weighting scheme (`uniform` vs. `distance`)
4. **Model Evaluation:** Evaluate the final model using Accuracy, Precision, Recall, Macro-F1 Score, and a Confusion Matrix heatmap.
5. **Interactive Deployment (Optional):** Wrap the trained `scikit-learn` pipeline (`joblib`) in a lightweight **Streamlit** web interface where users can enter soil/weather values and receive instant crop predictions along with neighbor confidence scores.

## 4. Tech Stack

* **Language:** Python 3.x
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`
* **Optional UI:** `streamlit`

## 5. Methodology & Workflow

```text
Kaggle CSV Dataset
      │
      ▼
EDA & Data Verification (missing values, class balance, correlation heatmap)
      │
      ▼
Stratified Train-Test Split (80% Train / 20% Test)
      │
      ▼
Scikit-Learn Pipeline: Feature Scaling (StandardScaler / MinMaxScaler) → k-NN
      │
      ▼
Hyperparameter Tuning (GridSearchCV + Cross-Validation for K, metric, weights)
      │
      ▼
Evaluation (Classification Report, Confusion Matrix, Unscaled vs. Scaled comparison)
      │
      ▼
Model Persistence (joblib) & Interactive Streamlit Demo
```

## 6. Expected Outcomes

* A reproducible, clean Python codebase demonstrating end-to-end k-NN classification on a real-world Kaggle dataset.
* Quantitative comparison proving how proper feature scaling and hyperparameter tuning improve distance-based model performance.
* Visual artifacts (elbow plot, correlation heatmap, and confusion matrix) suitable for academic reports or portfolio presentation.
* A ready-to-demo prediction pipeline for real-time crop recommendations.