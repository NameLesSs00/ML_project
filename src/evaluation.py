"""
evaluation.py
-------------
Reusable evaluation and visualisation utilities for the US Accidents project.
Imported by notebooks after model training.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# Metric calculation
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Compute MAE, MSE, RMSE, and R² for a model's predictions.
    Returns a dict and prints a formatted summary.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    metrics = {"Model": model_name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R²": r2}

    print(f"\n{'='*45}")
    print(f"  {model_name}")
    print(f"{'='*45}")
    print(f"  MAE  (mean abs error):        {mae:>10.2f} min")
    print(f"  RMSE (root mean sq error):    {rmse:>10.2f} min")
    print(f"  R²   (explained variance):    {r2:>10.4f}")

    return metrics


def build_comparison_table(all_metrics: list) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a list of metric dicts.
    Usage: build_comparison_table([lr_metrics, dt_metrics, rf_metrics])
    """
    df = pd.DataFrame(all_metrics).set_index("Model")
    df = df[["MAE", "RMSE", "R²"]]
    df = df.round({"MAE": 2, "RMSE": 2, "R²": 4})
    return df


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(y_true, y_pred, model_name: str, ax=None):
    """Scatter plot of actual vs predicted values with a perfect-fit reference line."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(y_true, y_pred, alpha=0.3, s=5, color="steelblue")
    lim = max(y_true.max(), np.max(y_pred))
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Duration (min)")
    ax.set_ylabel("Predicted Duration (min)")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend()


def plot_residuals(y_true, y_pred, model_name: str, ax=None):
    """Histogram of residuals (actual − predicted)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    residuals = np.array(y_true) - np.array(y_pred)
    ax.hist(residuals, bins=60, color="coral", edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="black", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Residual (Actual − Predicted) in minutes")
    ax.set_ylabel("Count")
    ax.set_title(f"Residual Distribution — {model_name}")


def plot_error_by_duration_bucket(y_true, y_pred, model_name: str):
    """
    Show mean absolute error broken down by actual duration bucket.
    Reveals whether the model struggles on long-duration accidents.
    """
    df = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    df["bucket"] = pd.cut(
        df["actual"],
        bins=[0, 30, 60, 120, 240, 1440],
        labels=["0–30", "30–60", "60–120", "120–240", "240+"],
        right=False
    )
    df["abs_error"] = (df["actual"] - df["predicted"]).abs()
    bucket_mae = df.groupby("bucket", observed=True)["abs_error"].mean()
    bucket_counts = df.groupby("bucket", observed=True)["abs_error"].count()

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(bucket_mae.index.astype(str), bucket_mae.values,
                  color="steelblue", edgecolor="white")
    for bar, count in zip(bars, bucket_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"n={count:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Actual Duration Bucket (minutes)")
    ax.set_ylabel("Mean Absolute Error (minutes)")
    ax.set_title(f"MAE by Duration Bucket — {model_name}")
    plt.tight_layout()
    plt.show()
