# AI-Driven Predictive Analytics for Healthcare Resource Optimization and Patient Care Management

## 1. Project Introduction

This web application is an academic MTech dissertation mid-semester prototype designed to help hospital administrators analyze historical healthcare operational data, monitor bed occupancy, and forecast daily patient demand using a baseline machine learning model.

> **Disclaimer:** All data in this prototype is 100% synthetic operational data. The application provides operational planning support only and does not provide medical diagnosis, treatment recommendations, or automated clinical decisions.

## 2. Objectives

- Provide a centralized, authenticated dashboard for hospital administrators.
- Preprocess and validate synthetic historical healthcare operational data.
- Forecast daily hospital-wide patient arrivals using Scikit-learn Linear Regression.
- Monitor bed occupancy and staff availability across departments with illustrative rule-based indicators.
- Support basic filtering, trend visualization, and CSV report export.

## 3. System Architecture

- **Presentation Layer:** HTML5, CSS3, JavaScript, and Chart.js
- **Application Layer:** Python 3.12 with Flask (session-based authentication, routing, and API/view rendering)
- **Data Processing & ML Layer:** Pandas, NumPy, Scikit-learn (Linear Regression), and Joblib
- **Persistence Layer:** SQLite (`instance/healthcare.db`) with parameterized SQL queries

## 4. Technologies Used

- **Frontend:** HTML5, CSS3, JavaScript, Chart.js
- **Backend:** Python, Flask, Werkzeug (password hashing)
- **Database:** SQLite
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`LinearRegression`), Joblib
- **Testing:** Pytest

## 5. Installation Steps

```bash
cd healthcare_analytics
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python app.py
```

Access the application at: `http://127.0.0.1:5000`

## 6. Database Structure

SQLite database (`instance/healthcare.db`) contains:

- **`users`**: `id`, `username`, `password_hash`, `role`
- **`healthcare_records`**: `id`, `date`, `department`, `patient_arrivals`, `patient_discharges`, `total_beds`, `occupied_beds`, `available_beds`, `available_doctors`, `available_nurses`, `emergency_cases`
- **`predictions`**: `id`, `prediction_date`, `predicted_patient_arrivals`, `model_name`, `created_at`

## 7. Dataset Description

`data/healthcare_data.csv` contains 2,190 synthetic records (365 days across 6 departments: General Medicine, Emergency, Cardiology, Orthopedics, Pediatrics, Neurology) with weekday and seasonal variations. Occupied beds are constrained to never exceed total beds.

## 8. Machine Learning Methodology

- **Target:** Daily hospital-wide patient arrivals (aggregated from department-level records).
- **Features:** `day_of_week`, `month`, `prev_day_arrivals`, `prev_7day_avg_arrivals`.
- **Split:** Chronological 80% training / 20% testing (no random shuffling).
- **Model:** Scikit-learn `LinearRegression` compared against a simple previous-day prediction baseline using MAE, RMSE, and $R^2$.

## 9. Demonstration Login Credentials

- **Username:** `admin`
- **Password:** `admin123`

*(Local demonstration account only; keep separate from production credentials.)*

## 10. Implemented Features (Mid-Semester Scope)

- Administrator login/logout with Werkzeug password hashing and Flask sessions
- Synthetic 365-day dataset generator and Pandas/NumPy preprocessing pipeline
- SQLite initialization and duplicate-free CSV import
- Healthcare Dashboard with summary cards and 5 Chart.js visualizations
- Linear Regression demand prediction with chronological evaluation and custom forecast form
- Resource Management with illustrative occupancy thresholds (`<70%` Normal, `70%–<90%` Moderate, `>=90%` High)
- Department Management with filter and search
- Reports & Analytics with date/department filters and CSV download
- Dataset Information and About Project pages

## 11. Pending Features (Final Phase)

- Advanced machine learning model comparison and improved forecasting accuracy
- Multi-user role-based access control
- Automated email notifications
- Real-time hospital data integration
- Advanced staffing demand prediction and automated resource optimization
- Advanced PDF report generation
- Comprehensive security, performance, scalability, and user acceptance testing
- Production deployment

## 12. Known Limitations

- Uses synthetic operational data rather than live hospital EHR/HIS feeds.
- Linear Regression is a baseline model and may not capture complex non-linear surges.
- Occupancy thresholds are illustrative demonstration values, not clinically validated standards.
