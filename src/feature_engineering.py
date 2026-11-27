"""
feature_engineering.py
----------------------
Time-based and categorical feature engineering for the US Accidents project.
Imported by notebooks after preprocessing is complete.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Feature lists (populated after feature selection; update as needed)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Distance(mi)",
    "Start_Lat",
    "Start_Lng",
    "Hour",
    "DayOfWeek",
    "Month",
    "Year",
    "IsWeekend",
    "IsRushHour",
    "Season",
]

CATEGORICAL_FEATURES = [
    "Severity",           # ordinal 1–4, treated as categorical here
    "Weather_Condition",  # grouped categories
    "Wind_Direction",
    "State",
    "Sunrise_Sunset",
]

BOOLEAN_FEATURES = [
    "Amenity", "Bump", "Crossing", "Give_Way",
    "Junction", "No_Exit", "Railway", "Roundabout",
    "Station", "Stop", "Traffic_Calming", "Traffic_Signal",
]


# ---------------------------------------------------------------------------
# Time feature extraction
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from Start_Time.
    Requires Start_Time to already be parsed as datetime.
    """
    df = df.copy()
    df["Hour"]       = df["Start_Time"].dt.hour
    df["DayOfWeek"]  = df["Start_Time"].dt.dayofweek   # 0 = Monday, 6 = Sunday
    df["Month"]      = df["Start_Time"].dt.month
    df["Year"]       = df["Start_Time"].dt.year
    df["IsWeekend"]  = df["DayOfWeek"].isin([5, 6]).astype(int)
    df["IsRushHour"] = df["Hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

    # Season: 0=Winter, 1=Spring, 2=Summer, 3=Autumn
    season_map = {
        12: 0, 1: 0, 2: 0,
        3: 1, 4: 1, 5: 1,
        6: 2, 7: 2, 8: 2,
        9: 3, 10: 3, 11: 3,
    }
    df["Season"] = df["Month"].map(season_map)

    print("Time features added: Hour, DayOfWeek, Month, Year, "
          "IsWeekend, IsRushHour, Season")
    return df


# ---------------------------------------------------------------------------
# Weather condition grouping (reduces ~100 categories to ~10)
# ---------------------------------------------------------------------------

WEATHER_GROUP_MAP = {
    # Clear
    "Fair": "Clear",
    "Clear": "Clear",
    "Fair / Windy": "Clear",
    # Cloudy
    "Cloudy": "Cloudy",
    "Mostly Cloudy": "Cloudy",
    "Partly Cloudy": "Cloudy",
    "Overcast": "Cloudy",
    "Mostly Cloudy / Windy": "Cloudy",
    "Partly Cloudy / Windy": "Cloudy",
    # Rain
    "Light Rain": "Rain",
    "Rain": "Rain",
    "Heavy Rain": "Rain",
    "Light Drizzle": "Rain",
    "Drizzle": "Rain",
    "Light Rain / Windy": "Rain",
    "Heavy Rain / Windy": "Rain",
    # Snow
    "Light Snow": "Snow",
    "Snow": "Snow",
    "Heavy Snow": "Snow",
    "Light Snow / Windy": "Snow",
    "Blowing Snow": "Snow",
    # Fog
    "Fog": "Fog",
    "Light Fog": "Fog",
    "Haze": "Fog",
    "Mist": "Fog",
    "Shallow Fog": "Fog",
    # Thunderstorm
    "Thunderstorm": "Thunderstorm",
    "Thunder": "Thunderstorm",
    "Light Thunderstorms and Rain": "Thunderstorm",
    "Heavy Thunderstorms and Rain": "Thunderstorm",
    # Wintry Mix
    "Wintry Mix": "Wintry Mix",
    "Sleet": "Wintry Mix",
    "Ice Pellets": "Wintry Mix",
    "Freezing Rain": "Wintry Mix",
    "Light Freezing Rain": "Wintry Mix",
    # Wind
    "Windy": "Windy",
    "Breezy": "Windy",
}


def group_weather_conditions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map the ~100 raw Weather_Condition values to ~10 broad groups.
    Unknown / rare values are assigned 'Other'.
    """
    df = df.copy()
    df["Weather_Condition"] = (
        df["Weather_Condition"]
        .map(WEATHER_GROUP_MAP)
        .fillna("Other")
    )
    print("Weather_Condition grouped. Value counts:")
    print(df["Weather_Condition"].value_counts())
    return df


# ---------------------------------------------------------------------------
# Boolean cast
# ---------------------------------------------------------------------------

def cast_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Cast boolean columns from True/False to 1/0 int."""
    df = df.copy()
    for col in BOOLEAN_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(int)
    print(f"Cast {len(BOOLEAN_FEATURES)} boolean columns to int.")
    return df
