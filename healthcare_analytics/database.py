"""
SQLite Database Module
Handles schema initialization, demonstration user seeding, synthetic record import,
and parameterized queries for the healthcare analytics application.
"""

import os
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash
import pandas as pd


def get_connection(db_path: str) -> sqlite3.Connection:
    """Create and return a SQLite connection with Row factory enabled."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    """Initialize required SQLite tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin'
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS healthcare_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                department TEXT NOT NULL,
                patient_arrivals INTEGER NOT NULL,
                patient_discharges INTEGER NOT NULL,
                total_beds INTEGER NOT NULL,
                occupied_beds INTEGER NOT NULL,
                available_beds INTEGER NOT NULL,
                available_doctors INTEGER NOT NULL,
                available_nurses INTEGER NOT NULL,
                emergency_cases INTEGER NOT NULL,
                UNIQUE(date, department)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                predicted_patient_arrivals INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        # Seed local demonstration administrator account if not present
        demo_username = os.environ.get("DEMO_ADMIN_USER", "admin")
        demo_password = os.environ.get("DEMO_ADMIN_PASS", "admin123")
        existing = cursor.execute(
            "SELECT id FROM users WHERE username = ?", (demo_username,)
        ).fetchone()
        if existing is None:
            cursor.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (demo_username, generate_password_hash(demo_password), "admin"),
            )

        conn.commit()
    finally:
        conn.close()


def import_synthetic_records(db_path: str, df: pd.DataFrame) -> int:
    """
    Import preprocessed synthetic healthcare records into SQLite without creating duplicates.
    Returns the number of newly inserted rows.
    """
    if df.empty:
        return 0

    conn = get_connection(db_path)
    inserted = 0
    try:
        cursor = conn.cursor()
        rows = [
            (
                row["Date"].strftime("%Y-%m-%d") if hasattr(row["Date"], "strftime") else str(row["Date"]),
                str(row["Department"]),
                int(row["Patient arrivals"]),
                int(row["Patient discharges"]),
                int(row["Total beds"]),
                int(row["Occupied beds"]),
                int(row["Available beds"]),
                int(row["Available doctors"]),
                int(row["Available nurses"]),
                int(row["Emergency cases"]),
            )
            for _, row in df.iterrows()
        ]
        cursor.executemany(
            """
            INSERT OR IGNORE INTO healthcare_records (
                date, department, patient_arrivals, patient_discharges,
                total_beds, occupied_beds, available_beds,
                available_doctors, available_nurses, emergency_cases
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        inserted = cursor.rowcount
        conn.commit()
    finally:
        conn.close()
    return inserted


def save_prediction(db_path: str, prediction_date: str, predicted_arrivals: int, model_name: str) -> None:
    """Store a generated prediction in the predictions table."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO predictions (prediction_date, predicted_patient_arrivals, model_name, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (prediction_date, int(predicted_arrivals), model_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
    finally:
        conn.close()


def get_user_by_username(db_path: str, username: str):
    """Fetch a user record by username using a parameterized query."""
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT id, username, password_hash, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    finally:
        conn.close()


def get_recent_predictions(db_path: str, limit: int = 10) -> list[dict]:
    """Return recent prediction records."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, prediction_date, predicted_patient_arrivals, model_name, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
