"""
Preliminary Automated Test Suite
Tests authentication, dataset preprocessing, ML training/prediction,
database connectivity, dashboard calculations, and department filtering.
"""

import os
import sys
import tempfile
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app
from database import get_connection, init_db
from generate_dataset import generate_healthcare_dataset
from preprocessing import load_and_preprocess_data
from train_model import train_and_evaluate


@pytest.fixture
def client():
    """Create a Flask test client with an isolated temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_healthcare.db")
        csv_path = os.path.join(tmpdir, "test_data.csv")
        model_path = os.path.join(tmpdir, "test_model.pkl")

        generate_healthcare_dataset(csv_path, days=60)
        train_and_evaluate(csv_path, model_path)

        app = create_app(
            {
                "TESTING": True,
                "DATABASE": db_path,
                "DATASET_PATH": csv_path,
                "MODEL_PATH": model_path,
            }
        )
        with app.test_client() as test_client:
            yield test_client, db_path, tmpdir


def login_admin(client):
    return client.post("/login", data={"username": "admin", "password": "admin123"}, follow_redirects=True)


def test_login_validation_success(client):
    test_client, _, _ = client
    resp = login_admin(test_client)
    assert resp.status_code == 200
    assert b"Executive Healthcare Dashboard" in resp.data


def test_invalid_login_credentials(client):
    test_client, _, _ = client
    resp = test_client.post("/login", data={"username": "admin", "password": "wrongpassword"})
    assert resp.status_code == 401
    assert b"Invalid username or password" in resp.data


def test_logout_functionality(client):
    test_client, _, _ = client
    login_admin(test_client)
    resp = test_client.get("/logout", follow_redirects=True)
    assert resp.status_code == 200
    assert b"Hospital Admin Login" in resp.data

    # Dashboard should be restricted after logout
    dash_resp = test_client.get("/dashboard")
    assert dash_resp.status_code == 302


def test_dataset_loading_and_preprocessing(client):
    _, _, tmpdir = client
    csv_path = os.path.join(tmpdir, "test_data.csv")
    df, summary = load_and_preprocess_data(csv_path)
    assert len(df) == 60 * 6
    assert summary["total_records"] == 360
    assert "Bed occupancy percentage" in df.columns


def test_missing_value_and_invalid_occupancy_handling(client):
    _, _, tmpdir = client
    bad_csv = os.path.join(tmpdir, "bad_data.csv")
    df = pd.DataFrame(
        [
            {
                "Record ID": 1,
                "Date": "2025-01-01",
                "Department": "Cardiology",
                "Patient arrivals": 20,
                "Patient discharges": 18,
                "Total beds": 40,
                "Occupied beds": 30,
                "Available beds": 10,
                "Available doctors": 6,
                "Available nurses": 14,
                "Emergency cases": 4,
                "Resource utilization percentage": 75.0,
            },
            {
                # Missing Patient arrivals
                "Record ID": 2,
                "Date": "2025-01-02",
                "Department": "Cardiology",
                "Patient arrivals": None,
                "Patient discharges": 18,
                "Total beds": 40,
                "Occupied beds": 30,
                "Available beds": 10,
                "Available doctors": 6,
                "Available nurses": 14,
                "Emergency cases": 4,
                "Resource utilization percentage": 75.0,
            },
            {
                # Invalid: Occupied beds > Total beds
                "Record ID": 3,
                "Date": "2025-01-03",
                "Department": "Cardiology",
                "Patient arrivals": 22,
                "Patient discharges": 18,
                "Total beds": 40,
                "Occupied beds": 55,
                "Available beds": -15,
                "Available doctors": 6,
                "Available nurses": 14,
                "Emergency cases": 4,
                "Resource utilization percentage": 137.5,
            },
        ]
    )
    df.to_csv(bad_csv, index=False)
    cleaned, summary = load_and_preprocess_data(bad_csv)
    assert len(cleaned) == 1
    assert summary["missing_values_detected"] >= 1
    assert summary["invalid_records_removed"] == 1


def test_database_connectivity(client):
    _, db_path, _ = client
    init_db(db_path)
    conn = get_connection(db_path)
    count = conn.execute("SELECT COUNT(*) AS cnt FROM healthcare_records").fetchone()["cnt"]
    conn.close()
    assert count == 360


def test_dashboard_calculations(client):
    test_client, _, _ = client
    login_admin(test_client)
    resp = test_client.get("/dashboard")
    assert resp.status_code == 200
    assert b"Total Patient Arrivals" in resp.data
    assert b"Predicted Patient Demand" in resp.data


def test_ml_model_training_and_prediction(client):
    test_client, _, tmpdir = client
    csv_path = os.path.join(tmpdir, "test_data.csv")
    model_path = os.path.join(tmpdir, "test_model2.pkl")
    artifact = train_and_evaluate(csv_path, model_path)
    assert "mae" in artifact["metrics"]
    assert artifact["next_day_prediction"] >= 0

    login_admin(test_client)
    resp = test_client.post(
        "/prediction",
        data={
            "day_of_week": 2,
            "month": 3,
            "prev_day_arrivals": 150,
            "prev_7day_avg_arrivals": 148.5,
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Forecast generated:" in resp.data


def test_department_filtering(client):
    test_client, _, _ = client
    login_admin(test_client)
    resp = test_client.get("/departments?department=Cardiology")
    assert resp.status_code == 200
    assert b"Cardiology" in resp.data
