# US Accidents — Accident Duration Prediction

## Project Overview

This project builds a Machine Learning regression model to predict the duration of traffic accidents in the United States, using the [US Accidents (2016–2023) dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) by Sobhan Moosavi.

**Target variable:** `Duration_Minutes` = `End_Time − Start_Time` (in minutes)

**Algorithms compared:** Linear Regression · Decision Tree Regressor · Random Forest Regressor

---

## Dataset

| Property | Value |
|---|---|
| Source | Kaggle — US Accidents (2016–2023) |
| File | `data/US_Accidents_March23.csv` |
| Size | ~2.9 GB |
| Rows | ~7.7 million |
| Columns | 46 |
| Period | February 2016 – March 2023 |

> The dataset is **not committed** to this repository (see `.gitignore`). Download it from Kaggle and place it at `data/US_Accidents_March23.csv`.

---

## Project Structure

```
uni/
├── data/                             # Raw dataset (not in Git)
├── notebooks/
│   ├── 01_data_understanding.ipynb   # Stage 2 — Dataset exploration
│   ├── 02_exploratory_data_analysis.ipynb  # Stage 3 — EDA
│   ├── 03_data_preprocessing.ipynb   # Stages 4–6 — Cleaning & feature engineering
│   ├── 04_model_training.ipynb       # Stages 7–8 — Split & train
│   └── 05_model_evaluation.ipynb     # Stages 9–10 — Evaluate & improve
├── src/
│   ├── preprocessing.py              # Reusable preprocessing functions
│   ├── feature_engineering.py        # Reusable feature engineering functions
│   └── evaluation.py                 # Reusable evaluation functions
├── models/                           # Saved model files (not in Git)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter lab
```

---

## Development Stages

| # | Stage | Notebook |
|---|---|---|
| 1 | Environment Setup | — |
| 2 | Dataset Understanding | `01_data_understanding.ipynb` |
| 3 | Exploratory Data Analysis | `02_exploratory_data_analysis.ipynb` |
| 4 | Target Variable Creation | `03_data_preprocessing.ipynb` |
| 5 | Data Preprocessing | `03_data_preprocessing.ipynb` |
| 6 | Feature Engineering & Encoding | `03_data_preprocessing.ipynb` |
| 7 | Train / Test Split | `04_model_training.ipynb` |
| 8 | Model Training | `04_model_training.ipynb` |
| 9 | Model Evaluation | `05_model_evaluation.ipynb` |
| 10 | Model Improvement | `05_model_evaluation.ipynb` |
| 11 | Final Conclusions | `05_model_evaluation.ipynb` |

---

## Results Summary (Chronological 80/20 Test Set — 93,039 Accidents)

| Model | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| Linear Regression (Baseline) | 62.54 | 105.24 | 0.0109 |
| Decision Tree (`max_depth=10`) | 69.28 | 118.28 | -0.2495 |
| Random Forest (Raw Target) | 69.94 | 106.48 | -0.0127 |
| Random Forest (Top 30 Features) | 68.63 | 106.18 | -0.0070 |
| Random Forest (Tuned) | 67.97 | 106.24 | -0.0081 |
| **Random Forest (Log Target)** | **53.09** | **103.07** | **0.0511** |

- **Best model:** `Random Forest (Log Target)` (`log1p` / `expm1`), reducing MAE by ~16.9 min vs. raw Random Forest and ~9.5 min vs. Linear Regression.
- **Top predictors:** `Distance(mi)`, `Year`, `Severity`, `Start_Lat`, `Hour`, `Month`.

---

## University Assignment Notes

- This is a university assignment. All code includes explanations of what, why, and how.
- Data leakage is explicitly prevented (`End_Time` is never used as a feature).
- A chronological train/test split is used to simulate real-world deployment.
- All decisions are documented with justifications.
# ML_project
