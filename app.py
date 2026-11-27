import json
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "linear_regression_weights.json")


def load_model(path=WEIGHTS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Run notebooks/accident_duration_linear_regression.ipynb first."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "features": data["features"],
        "weights": np.array(data["weights"], dtype=np.float64),
        "bias": float(data["bias"]),
        "mean": np.array(data["mean"], dtype=np.float64),
        "std": np.array(data["std"], dtype=np.float64),
    }


def predict_duration(model, values_dict):
    x = np.array([values_dict[f] for f in model["features"]], dtype=np.float64)
    x_scaled = (x - model["mean"]) / model["std"]
    pred = float(x_scaled @ model["weights"] + model["bias"])
    return max(1.0, pred)


def format_duration(minutes):
    total_min = int(round(minutes))
    hours = total_min // 60
    rem_min = total_min % 60
    if hours > 0:
        return f"{minutes:.1f} minutes ({hours} hr {rem_min} min)"
    return f"{minutes:.1f} minutes"


class AccidentDurationApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Accident Duration Predictor")
        self.root.resizable(False, False)

        main = ttk.Frame(root, padding=16)
        main.grid(row=0, column=0, sticky="nsew")

        ttk.Label(
            main,
            text="US Accidents — Duration Predictor",
            font=("Segoe UI", 13, "bold"),
        ).grid(row=0, column=0, columnspan=4, pady=(0, 12), sticky="w")

        self.entries = {}
        self.checks = {}

        numeric_fields = [
            ("Severity", "Severity (1-4)", "2"),
            ("Distance(mi)", "Distance (mi)", "0.5"),
            ("Start_Lat", "Latitude", "34.05"),
            ("Start_Lng", "Longitude", "-118.24"),
            ("Hour", "Hour (0-23)", "8"),
            ("DayOfWeek", "Day of Week (0=Mon..6=Sun)", "2"),
            ("Month", "Month (1-12)", "6"),
            ("Temperature(F)", "Temperature (F)", "70.0"),
            ("Humidity(%)", "Humidity (%)", "60.0"),
            ("Pressure(in)", "Pressure (in)", "29.9"),
            ("Visibility(mi)", "Visibility (mi)", "10.0"),
            ("Wind_Speed(mph)", "Wind Speed (mph)", "6.0"),
            ("Precipitation(in)", "Precipitation (in)", "0.0"),
        ]

        # Left & middle columns: numeric inputs
        for idx, (key, label, default) in enumerate(numeric_fields):
            row = 1 + (idx % 7)
            col_offset = 0 if idx < 7 else 2
            ttk.Label(main, text=label).grid(
                row=row, column=col_offset, sticky="w", padx=(0, 8), pady=3
            )
            var = tk.StringVar(value=default)
            entry = ttk.Entry(main, textvariable=var, width=12)
            entry.grid(row=row, column=col_offset + 1, sticky="w", padx=(0, 18), pady=3)
            self.entries[key] = var

        # Checkboxes for binary flags
        flags_frame = ttk.LabelFrame(main, text="Conditions & Road Features", padding=10)
        flags_frame.grid(row=9, column=0, columnspan=4, sticky="ew", pady=(12, 10))

        flag_fields = [
            ("IsDay", "Daytime", True),
            ("IsRain", "Rain", False),
            ("IsSnow", "Snow", False),
            ("IsFog", "Fog", False),
            ("Junction", "Junction", False),
            ("Traffic_Signal", "Traffic Signal", False),
            ("Crossing", "Crossing", False),
            ("Stop", "Stop Sign", False),
        ]

        for idx, (key, label, default) in enumerate(flag_fields):
            var = tk.BooleanVar(value=default)
            chk = ttk.Checkbutton(flags_frame, text=label, variable=var)
            chk.grid(row=idx // 4, column=idx % 4, sticky="w", padx=10, pady=3)
            self.checks[key] = var

        # Predict button + result label
        btn = ttk.Button(main, text="Predict Duration", command=self.on_predict)
        btn.grid(row=10, column=0, columnspan=4, pady=(6, 8))

        self.result_var = tk.StringVar(value="Enter details and click Predict Duration.")
        ttk.Label(
            main,
            textvariable=self.result_var,
            font=("Segoe UI", 11, "bold"),
            foreground="#1f4e79",
        ).grid(row=11, column=0, columnspan=4, pady=(4, 0))

    def on_predict(self):
        try:
            values = {k: float(v.get()) for k, v in self.entries.items()}
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numbers in all fields.")
            return

        hour = int(values["Hour"])
        dow = int(values["DayOfWeek"])
        values["IsWeekend"] = 1.0 if dow in (5, 6) else 0.0
        values["IsRushHour"] = 1.0 if hour in (7, 8, 9, 16, 17, 18) else 0.0

        for k, var in self.checks.items():
            values[k] = 1.0 if var.get() else 0.0

        pred = predict_duration(self.model, values)
        self.result_var.set(f"Predicted Duration: {format_duration(pred)}")


def main():
    model = load_model()

    if "--test" in sys.argv:
        sample = {
            "Severity": 2, "Start_Lat": 34.05, "Start_Lng": -118.24, "Distance(mi)": 0.5,
            "Temperature(F)": 70.0, "Humidity(%)": 60.0, "Pressure(in)": 29.9,
            "Visibility(mi)": 10.0, "Wind_Speed(mph)": 6.0, "Precipitation(in)": 0.0,
            "Hour": 8, "DayOfWeek": 2, "Month": 6, "IsWeekend": 0, "IsRushHour": 1,
            "IsDay": 1, "IsRain": 0, "IsSnow": 0, "IsFog": 0,
            "Junction": 0, "Traffic_Signal": 0, "Crossing": 0, "Stop": 0,
        }
        pred = predict_duration(model, sample)
        print("Test prediction:", format_duration(pred))
        return

    root = tk.Tk()
    AccidentDurationApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
