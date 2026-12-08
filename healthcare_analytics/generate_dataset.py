"""
Synthetic Healthcare Dataset Generator
Generates 365 days of synthetic hospital operational data across 6 departments.
No real patient data or personally identifiable information (PII) is used.
"""

import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


DEPARTMENTS = {
    "General Medicine": {"base_arrivals": 38, "total_beds": 80, "doctors": 12, "nurses": 28, "emergency_ratio": 0.15},
    "Emergency": {"base_arrivals": 45, "total_beds": 50, "doctors": 10, "nurses": 26, "emergency_ratio": 0.75},
    "Cardiology": {"base_arrivals": 20, "total_beds": 45, "doctors": 8, "nurses": 18, "emergency_ratio": 0.25},
    "Orthopedics": {"base_arrivals": 18, "total_beds": 40, "doctors": 7, "nurses": 15, "emergency_ratio": 0.20},
    "Pediatrics": {"base_arrivals": 24, "total_beds": 45, "doctors": 8, "nurses": 20, "emergency_ratio": 0.18},
    "Neurology": {"base_arrivals": 14, "total_beds": 35, "doctors": 6, "nurses": 14, "emergency_ratio": 0.22},
}


def generate_healthcare_dataset(output_path: str = "data/healthcare_data.csv", days: int = 365) -> pd.DataFrame:
    """Generate synthetic daily department-level healthcare operational records."""
    rng = np.random.default_rng(42)
    start_date = datetime(2025, 1, 1)

    records = []
    record_id = 1

    # Track previous day's occupied beds per department for realistic continuity
    occupied_state = {dept: int(cfg["total_beds"] * 0.65) for dept, cfg in DEPARTMENTS.items()}

    for day_offset in range(days):
        current_date = start_date + timedelta(days=day_offset)
        month = current_date.month
        weekday = current_date.weekday()  # 0=Mon, 6=Sun

        # Seasonal multiplier (higher in winter/monsoon months, moderate in summer)
        seasonal_factor = 1.0 + 0.14 * np.cos(2 * np.pi * (month - 1) / 12.0)

        # Weekday multiplier (Mon/Tue busier for scheduled departments; weekends slightly lower except Emergency)
        is_weekend = weekday >= 5

        for dept, cfg in DEPARTMENTS.items():
            dept_weekday_factor = 1.08 if (dept == "Emergency" and is_weekend) else (0.86 if is_weekend else 1.04)
            if weekday == 0 and dept != "Emergency":
                dept_weekday_factor = 1.12

            expected_arrivals = cfg["base_arrivals"] * seasonal_factor * dept_weekday_factor
            arrivals = max(1, int(rng.poisson(expected_arrivals)))

            emergency_cases = min(
                arrivals,
                max(0, int(rng.binomial(arrivals, cfg["emergency_ratio"]))),
            )

            # Discharges roughly balance arrivals with slight random variation
            discharges = max(0, int(arrivals + rng.integers(-4, 5)))

            total_beds = cfg["total_beds"]
            prev_occupied = occupied_state[dept]
            # Update occupied beds and clamp to [0, total_beds]
            new_occupied = max(5, min(total_beds, prev_occupied + (arrivals - discharges) // 2 + int(rng.integers(-2, 3))))
            occupied_state[dept] = new_occupied
            available_beds = total_beds - new_occupied

            # Staff availability varies slightly on weekends
            doc_shift = max(2, cfg["doctors"] - (1 if is_weekend else 0) + int(rng.integers(-1, 2)))
            nurse_shift = max(4, cfg["nurses"] - (2 if is_weekend else 0) + int(rng.integers(-2, 3)))
            available_doctors = min(cfg["doctors"] + 2, doc_shift)
            available_nurses = min(cfg["nurses"] + 3, nurse_shift)

            utilization_pct = round((new_occupied / total_beds) * 100.0, 2)

            records.append(
                {
                    "Record ID": record_id,
                    "Date": current_date.strftime("%Y-%m-%d"),
                    "Department": dept,
                    "Patient arrivals": arrivals,
                    "Patient discharges": discharges,
                    "Total beds": total_beds,
                    "Occupied beds": new_occupied,
                    "Available beds": available_beds,
                    "Available doctors": available_doctors,
                    "Available nurses": available_nurses,
                    "Emergency cases": emergency_cases,
                    "Resource utilization percentage": utilization_pct,
                }
            )
            record_id += 1

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "healthcare_data.csv")
    df_generated = generate_healthcare_dataset(csv_path)
    print(f"Generated synthetic dataset with {len(df_generated)} records at {csv_path}")
