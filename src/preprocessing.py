"""
preprocessing.py
----------------
Reusable preprocessing utilities for the US Accidents duration prediction project.
Imported by notebooks to keep notebook code clean.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CSV_PATH = "../data/US_Accidents_March23.csv"

# Columns that contain post-incident information → must never be features
LEAKAGE_COLUMNS = ["End_Time", "End_Lat", "End_Lng", "Duration_Minutes"]

# Columns dropped due to low utility or extreme cardinality
DROP_COLUMNS = [
    "ID",           # Unique identifier — no signal
    "Source",       # Data source — not predictive
    "Description",  # Free text — NLP out of scope
    "Airport_Code", # High cardinality; redundant
    "Country",      # Always 'US' — zero variance
    "Zipcode",      # Very high cardinality
    "Weather_Timestamp",  # Slightly different timestamp; redundant
    "Turning_Loop", # Near-zero variance (almost always False)
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sample(nrows: int = 100_000) -> pd.DataFrame:
    """Load an initial sample of the dataset for exploration."""
    df = pd.read_csv(CSV_PATH, nrows=nrows, low_memory=False)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    return df


def load_spread_sample(every_nth: int = 15) -> pd.DataFrame:
    """
    Load a time-spread sample by keeping every Nth row.
    With 7.7M rows and every_nth=15, returns ~513K rows covering all years.
    This is better for EDA than the first 100K rows (which cover only Feb 2016).
    """
    df = pd.read_csv(
        CSV_PATH,
        skiprows=lambda i: i != 0 and i % every_nth != 0,
        low_memory=False
    )
    print(f"Spread sample: {len(df):,} rows × {df.shape[1]} columns")
    print(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    return df


# ---------------------------------------------------------------------------
# Target variable
# ---------------------------------------------------------------------------

def create_duration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse timestamps and create Duration_Minutes from End_Time - Start_Time.
    Reports invalid records but does not drop them — caller decides.
    """
    df = df.copy()

    df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    df["End_Time"]   = pd.to_datetime(df["End_Time"],   errors="coerce")

    df["Duration_Minutes"] = (
        (df["End_Time"] - df["Start_Time"]).dt.total_seconds() / 60
    )

    n_total      = len(df)
    n_missing    = df["Duration_Minutes"].isna().sum()
    n_negative   = (df["Duration_Minutes"] < 0).sum()
    n_zero       = (df["Duration_Minutes"] == 0).sum()
    n_very_long  = (df["Duration_Minutes"] > 1440).sum()   # > 24 hours

    print(f"Duration_Minutes created for {n_total:,} records.")
    print(f"  Missing (NaT timestamps):  {n_missing:,} ({n_missing/n_total:.1%})")
    print(f"  Negative (data error):     {n_negative:,} ({n_negative/n_total:.1%})")
    print(f"  Zero:                      {n_zero:,} ({n_zero/n_total:.1%})")
    print(f"  > 24 hours:                {n_very_long:,} ({n_very_long/n_total:.1%})")

    return df


def filter_valid_duration(df: pd.DataFrame,
                           min_minutes: float = 1.0,
                           max_minutes: float = 1440.0) -> pd.DataFrame:
    """
    Remove records with invalid durations.
    Default: keep durations between 1 minute and 24 hours.
    Adjust thresholds based on your EDA findings.
    """
    before = len(df)
    df = df[
        df["Duration_Minutes"].notna() &
        (df["Duration_Minutes"] >= min_minutes) &
        (df["Duration_Minutes"] <= max_minutes)
    ].copy()
    after = len(df)
    print(f"Duration filter: kept {after:,} of {before:,} rows "
          f"({before - after:,} removed, {(before-after)/before:.1%})")
    return df
