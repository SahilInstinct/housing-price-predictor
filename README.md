# 🏠 California Housing Price Predictor

A machine learning pipeline that predicts median house values using the California Housing dataset. Built with scikit-learn, this project focuses on clean preprocessing, stratified splitting, and model persistence for reusable inference.

---

## 📌 What It Does

- Trains a **Random Forest Regressor** on the California Housing dataset
- Uses a **sklearn Pipeline** with median imputation, standard scaling, and one-hot encoding
- Applies **Stratified Shuffle Split** on income categories to ensure representative train/test splits
- Persists the trained model and preprocessing pipeline using **joblib**
- Runs **inference** on new data from `input.csv` and saves predictions to `output.csv`

---

## 🗂️ Project Structure

```
├── housing.csv        # Training dataset
├── input.csv          # New data for inference (must match training features)
├── output.csv         # Predictions saved here after inference
├── model.pkl          # Saved Random Forest model (generated after first run)
├── pipeline.pkl       # Saved preprocessing pipeline (generated after first run)
└── main.py            # Single script — handles both training and inference
```

---

## ⚙️ How It Works

The script auto-detects which phase to run:

- **First run** (`model.pkl` doesn't exist) → trains the model and saves it
- **Subsequent runs** (`model.pkl` exists) → loads the saved model and runs inference on `input.csv`

### Preprocessing Pipeline

| Step | Numerical Features | Categorical Features |
|---|---|---|
| Missing Values | Median Imputation | — |
| Scaling | Standard Scaler | — |
| Encoding | — | One-Hot Encoding |

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Train the model

Place `housing.csv` in the project directory, then run:

```bash
python main.py
```

This generates `model.pkl` and `pipeline.pkl`.

### 3. Run inference

Create an `input.csv` with the same columns as the training features (excluding `median_house_value`), then run:

```bash
python main.py
```

Predictions will be saved to `output.csv`.

---

## 📦 Dependencies

- Python 3.8+
- pandas
- numpy
- scikit-learn
- joblib

---

## 🧠 What I Learned

- Building end-to-end sklearn `Pipeline` and `ColumnTransformer` for clean preprocessing
- Stratified train/test splitting to preserve income category distribution
- Persisting and reloading ML models with `joblib` for reusable inference
- Structuring a script to handle both training and inference modes cleanly

---

## 📝 Dataset

[California Housing Dataset](https://www.kaggle.com/datasets/camnugent/california-housing-prices) — commonly used for regression benchmarking.

---

## 🔮 Planned Improvements

- [ ] Add evaluation metrics (RMSE, MAE, R²)
- [ ] Compare multiple models (Linear Regression, Decision Tree, Random Forest)
- [ ] Hyperparameter tuning with `RandomizedSearchCV`
- [ ] Feature engineering (rooms per household, population per household)
- [ ] EDA notebook with visualizations
