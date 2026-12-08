"""
AI-Based Patient Demand Prediction Module
Trains a baseline Scikit-learn Linear Regression model on aggregated daily patient arrivals.
Uses chronological 80/20 split (no shuffling) and compares against a previous-day baseline.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import load_and_preprocess_data


FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "prev_day_arrivals",
    "prev_7day_avg_arrivals",
]


def prepare_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate department-level records into daily hospital-wide totals and build lag features."""
    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            total_arrivals=("Patient arrivals", "sum"),
            total_discharges=("Patient discharges", "sum"),
            total_beds=("Total beds", "sum"),
            occupied_beds=("Occupied beds", "sum"),
            available_beds=("Available beds", "sum"),
            emergency_cases=("Emergency cases", "sum"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    daily["day_of_week"] = daily["Date"].dt.dayofweek
    daily["month"] = daily["Date"].dt.month
    daily["prev_day_arrivals"] = daily["total_arrivals"].shift(1)
    daily["prev_7day_avg_arrivals"] = daily["total_arrivals"].shift(1).rolling(window=7).mean()

    # Drop initial rows without complete lag history
    daily_clean = daily.dropna(subset=FEATURE_COLUMNS + ["total_arrivals"]).reset_index(drop=True)
    return daily_clean


def train_and_evaluate(
    csv_path: str = "data/healthcare_data.csv",
    model_path: str = "models/patient_demand_model.pkl",
) -> dict:
    """Train Linear Regression model chronologically and save artifact with metrics."""
    df, _ = load_and_preprocess_data(csv_path)
    daily = prepare_daily_features(df)

    if len(daily) < 20:
        raise ValueError("Insufficient daily records to train and evaluate the prediction model.")

    # Chronological 80/20 split
    split_idx = int(len(daily) * 0.8)
    train_df = daily.iloc[:split_idx].copy()
    test_df = daily.iloc[split_idx:].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["total_arrivals"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["total_arrivals"]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    baseline_pred = test_df["prev_day_arrivals"].values

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    baseline_r2 = float(r2_score(y_test, baseline_pred))

    # Next-day forecast using the latest available day's data
    last_date = daily["Date"].iloc[-1]
    next_date = last_date + pd.Timedelta(days=1)
    next_features = pd.DataFrame(
        [
            {
                "day_of_week": next_date.dayofweek,
                "month": next_date.month,
                "prev_day_arrivals": float(daily["total_arrivals"].iloc[-1]),
                "prev_7day_avg_arrivals": float(daily["total_arrivals"].tail(7).mean()),
            }
        ]
    )
    next_day_prediction = max(0, int(round(float(model.predict(next_features)[0]))))

    test_comparison = [
        {
            "date": row["Date"].strftime("%Y-%m-%d"),
            "actual": int(row["total_arrivals"]),
            "predicted": int(round(pred)),
            "baseline": int(round(base)),
        }
        for (_, row), pred, base in zip(test_df.iterrows(), y_pred, baseline_pred)
    ]

    artifact = {
        "model": model,
        "model_name": "Linear Regression (Baseline)",
        "feature_columns": FEATURE_COLUMNS,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "metrics": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "baseline_mae": round(baseline_mae, 2),
            "baseline_rmse": round(baseline_rmse, 2),
            "baseline_r2": round(baseline_r2, 4),
        },
        "next_day_date": next_date.strftime("%Y-%m-%d"),
        "next_day_prediction": next_day_prediction,
        "test_comparison": test_comparison,
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(base_dir, "data", "healthcare_data.csv")
    pkl_file = os.path.join(base_dir, "models", "patient_demand_model.pkl")
    result = train_and_evaluate(csv_file, pkl_file)
    m = result["metrics"]
    print(f"Model trained ({result['model_name']})")
    print(f"Train samples: {result['train_size']}, Test samples: {result['test_size']}")
    print(f"Linear Regression -> MAE: {m['mae']}, RMSE: {m['rmse']}, R2: {m['r2']}")
    print(f"Previous-Day Baseline -> MAE: {m['baseline_mae']}, RMSE: {m['baseline_rmse']}, R2: {m['baseline_r2']}")
    print(f"Next-Day Forecast ({result['next_day_date']}): {result['next_day_prediction']} arrivals")
