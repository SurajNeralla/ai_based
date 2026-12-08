"""
Data Preprocessing Module
Loads, cleans, validates, and summarizes the synthetic healthcare dataset using Pandas and NumPy.
"""

import os
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "Record ID",
    "Date",
    "Department",
    "Patient arrivals",
    "Patient discharges",
    "Total beds",
    "Occupied beds",
    "Available beds",
    "Available doctors",
    "Available nurses",
    "Emergency cases",
    "Resource utilization percentage",
]

NUMERIC_COLUMNS = [
    "Patient arrivals",
    "Patient discharges",
    "Total beds",
    "Occupied beds",
    "Available beds",
    "Available doctors",
    "Available nurses",
    "Emergency cases",
    "Resource utilization percentage",
]


def load_and_preprocess_data(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """
    Load the CSV dataset, clean missing/duplicate/invalid records,
    extract date features, and return the cleaned DataFrame with a summary dict.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    initial_rows = len(raw_df)
    missing_values_count = int(raw_df.isna().sum().sum())

    # Remove duplicate rows
    df = raw_df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)

    # Drop rows with missing critical fields
    df = df.dropna(subset=["Date", "Department", "Patient arrivals", "Total beds", "Occupied beds"]).copy()

    # Convert Date to datetime and drop invalid dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()

    # Validate numerical columns
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Patient arrivals", "Total beds", "Occupied beds"]).copy()

    # Handle inconsistent or invalid records:
    # - Non-negative counts
    # - Total beds > 0
    # - Occupied beds <= Total beds
    invalid_mask = (
        (df["Patient arrivals"] < 0)
        | (df["Patient discharges"] < 0)
        | (df["Total beds"] <= 0)
        | (df["Occupied beds"] < 0)
        | (df["Occupied beds"] > df["Total beds"])
    )
    invalid_records_removed = int(invalid_mask.sum())
    df = df[~invalid_mask].copy()

    # Recalculate consistent fields
    df["Available beds"] = (df["Total beds"] - df["Occupied beds"]).astype(int)
    df["Bed occupancy percentage"] = np.round((df["Occupied beds"] / df["Total beds"]) * 100.0, 2)
    df["Resource utilization percentage"] = df["Bed occupancy percentage"]

    # Sort chronologically
    df = df.sort_values(by=["Date", "Department"]).reset_index(drop=True)

    # Extract date features
    df["Day"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month
    df["Day of week"] = df["Date"].dt.dayofweek
    df["Day name"] = df["Date"].dt.day_name()

    summary = {
        "total_records": int(len(df)),
        "total_fields": int(len(df.columns)),
        "initial_records": int(initial_rows),
        "missing_values_detected": missing_values_count,
        "duplicates_removed": int(duplicates_removed),
        "invalid_records_removed": invalid_records_removed,
        "date_start": df["Date"].min().strftime("%Y-%m-%d") if not df.empty else "N/A",
        "date_end": df["Date"].max().strftime("%Y-%m-%d") if not df.empty else "N/A",
        "departments": sorted(df["Department"].unique().tolist()) if not df.empty else [],
        "avg_daily_arrivals_per_dept": round(float(df["Patient arrivals"].mean()), 2) if not df.empty else 0.0,
        "avg_bed_occupancy_pct": round(float(df["Bed occupancy percentage"].mean()), 2) if not df.empty else 0.0,
        "total_patient_arrivals": int(df["Patient arrivals"].sum()) if not df.empty else 0,
    }

    return df, summary
