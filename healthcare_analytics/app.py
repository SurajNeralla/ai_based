"""
Main Flask Application
AI-Driven Predictive Analytics for Healthcare Resource Optimization and Patient Care Management
"""

import io
import os
import shutil
from functools import wraps
import joblib
import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash

from database import (
    get_connection,
    get_recent_predictions,
    get_user_by_username,
    import_synthetic_records,
    init_db,
    save_prediction,
)
from generate_dataset import generate_healthcare_dataset
from preprocessing import load_and_preprocess_data
from train_model import train_and_evaluate


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-academic-prototype-secret-key")
    db_path = os.path.join(base_dir, "instance", "healthcare.db")
    if os.environ.get("VERCEL"):
        tmp_db = "/tmp/healthcare.db"
        if not os.path.exists(tmp_db) and os.path.exists(db_path):
            shutil.copy2(db_path, tmp_db)
        db_path = tmp_db
    app.config["DATABASE"] = db_path
    app.config["DATASET_PATH"] = os.path.join(base_dir, "data", "healthcare_data.csv")
    app.config["MODEL_PATH"] = os.path.join(base_dir, "models", "patient_demand_model.pkl")

    if test_config:
        app.config.update(test_config)

    # Ensure dataset exists
    if not os.path.exists(app.config["DATASET_PATH"]):
        generate_healthcare_dataset(app.config["DATASET_PATH"])

    # Initialize database and import synthetic records without duplicates
    init_db(app.config["DATABASE"])
    df_clean, dataset_summary = load_and_preprocess_data(app.config["DATASET_PATH"])
    import_synthetic_records(app.config["DATABASE"], df_clean)

    # Ensure baseline ML model exists
    if not os.path.exists(app.config["MODEL_PATH"]):
        train_and_evaluate(app.config["DATASET_PATH"], app.config["MODEL_PATH"])

    def login_required(view):
        @wraps(view)
        def wrapped_view(*args, **kwargs):
            if "user_id" not in session:
                flash("Please log in to access the healthcare dashboard.", "warning")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped_view

    def get_occupancy_status(pct: float) -> dict:
        """Return illustrative demonstration status indicator and planning message."""
        if pct < 70.0:
            return {
                "label": "Normal",
                "color": "green",
                "message": "Bed availability is sufficient.",
            }
        elif pct < 90.0:
            return {
                "label": "Moderate",
                "color": "orange",
                "message": "Bed occupancy requires monitoring.",
            }
        return {
            "label": "High",
            "color": "red",
            "message": "High bed occupancy detected. Review staffing requirements if patient demand is expected to increase.",
        }

    def load_model_artifact() -> dict:
        return joblib.load(app.config["MODEL_PATH"])

    @app.route("/")
    def index():
        if "user_id" in session:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if "user_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            if not username or not password:
                flash("Please enter both username and password.", "danger")
                return render_template("login.html"), 400

            user = get_user_by_username(app.config["DATABASE"], username)
            if user is None or not check_password_hash(user["password_hash"], password):
                flash("Invalid username or password.", "danger")
                return render_template("login.html"), 401

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        conn = get_connection(app.config["DATABASE"])
        try:
            latest_row = conn.execute("SELECT MAX(date) AS max_date FROM healthcare_records").fetchone()
            latest_date = latest_row["max_date"] if latest_row and latest_row["max_date"] else None

            totals = conn.execute(
                """
                SELECT
                    COALESCE(SUM(patient_arrivals), 0) AS total_arrivals
                FROM healthcare_records
                """
            ).fetchone()

            latest_stats = conn.execute(
                """
                SELECT
                    COALESCE(SUM(total_beds), 0) AS total_beds,
                    COALESCE(SUM(occupied_beds), 0) AS occupied_beds,
                    COALESCE(SUM(available_beds), 0) AS available_beds,
                    COALESCE(SUM(available_doctors), 0) AS available_doctors,
                    COALESCE(SUM(available_nurses), 0) AS available_nurses,
                    COALESCE(SUM(emergency_cases), 0) AS emergency_cases
                FROM healthcare_records
                WHERE date = ?
                """,
                (latest_date,),
            ).fetchone()

            latest_dept_rows = conn.execute(
                """
                SELECT
                    department, total_beds, occupied_beds, available_beds,
                    available_doctors, available_nurses
                FROM healthcare_records
                WHERE date = ?
                ORDER BY department ASC
                """,
                (latest_date,),
            ).fetchall()

            daily_rows = conn.execute(
                """
                SELECT date, SUM(patient_arrivals) AS arrivals
                FROM healthcare_records
                GROUP BY date
                ORDER BY date DESC
                LIMIT 30
                """
            ).fetchall()
            daily_rows = list(reversed(daily_rows))

            dept_rows = conn.execute(
                """
                SELECT
                    department,
                    SUM(patient_arrivals) AS total_arrivals,
                    SUM(CASE WHEN date = ? THEN occupied_beds ELSE 0 END) AS latest_occupied,
                    SUM(CASE WHEN date = ? THEN available_beds ELSE 0 END) AS latest_available
                FROM healthcare_records
                GROUP BY department
                ORDER BY total_arrivals DESC
                """,
                (latest_date, latest_date),
            ).fetchall()
        finally:
            conn.close()

        total_beds = int(latest_stats["total_beds"]) if latest_stats else 0
        occupied_beds = int(latest_stats["occupied_beds"]) if latest_stats else 0
        available_beds = int(latest_stats["available_beds"]) if latest_stats else 0
        occupancy_pct = round((occupied_beds / total_beds) * 100.0, 2) if total_beds > 0 else 0.0
        status_info = get_occupancy_status(occupancy_pct)

        artifact = load_model_artifact()
        next_day_pred = artifact["next_day_prediction"]
        test_comp = artifact["test_comparison"][-14:]

        chart_data = {
            "daily_dates": [r["date"] for r in daily_rows],
            "daily_arrivals": [int(r["arrivals"]) for r in daily_rows],
            "occupied_beds": occupied_beds,
            "available_beds": available_beds,
            "dept_labels": [r["department"] for r in dept_rows],
            "dept_arrivals": [int(r["total_arrivals"]) for r in dept_rows],
            "dept_occupied": [int(r["latest_occupied"]) for r in dept_rows],
            "dept_available": [int(r["latest_available"]) for r in dept_rows],
            "pred_dates": [c["date"] for c in test_comp],
            "pred_actual": [c["actual"] for c in test_comp],
            "pred_values": [c["predicted"] for c in test_comp],
        }

        summary_cards = {
            "total_arrivals": int(totals["total_arrivals"]),
            "available_beds": available_beds,
            "occupied_beds": occupied_beds,
            "total_beds": total_beds,
            "occupancy_pct": occupancy_pct,
            "available_doctors": int(latest_stats["available_doctors"]) if latest_stats else 0,
            "available_nurses": int(latest_stats["available_nurses"]) if latest_stats else 0,
            "emergency_cases": int(latest_stats["emergency_cases"]) if latest_stats else 0,
            "predicted_next_day": next_day_pred,
            "next_day_date": artifact["next_day_date"],
            "status": status_info,
            "latest_date": latest_date,
        }

        dept_overview = []
        high_depts = []
        for r in latest_dept_rows:
            t_b = int(r["total_beds"])
            o_b = int(r["occupied_beds"])
            pct = round((o_b / t_b) * 100.0, 2) if t_b > 0 else 0.0
            st = get_occupancy_status(pct)
            if pct >= 70.0:
                high_depts.append(f"{r['department']} ({pct}%)")
            dept_overview.append(
                {
                    "department": r["department"],
                    "total_beds": t_b,
                    "occupied_beds": o_b,
                    "available_beds": int(r["available_beds"]),
                    "doctors": int(r["available_doctors"]),
                    "nurses": int(r["available_nurses"]),
                    "occupancy_pct": pct,
                    "status": st,
                }
            )

        insights = [
            {"title": "Overall Bed Capacity", "detail": f"{available_beds} of {total_beds} beds are currently available ({occupancy_pct}% occupied)."},
            {"title": "Next-Day Demand Forecast", "detail": f"Baseline Linear Regression predicts {next_day_pred} arrivals for {artifact['next_day_date']}."},
            {"title": "Departments to Monitor", "detail": ", ".join(high_depts) if high_depts else "All departments are currently below 70% occupancy."},
        ]

        return render_template("dashboard.html", cards=summary_cards, chart_data=chart_data, dept_overview=dept_overview, insights=insights)

    @app.route("/prediction", methods=["GET", "POST"])
    @login_required
    def prediction():
        artifact = load_model_artifact()
        custom_prediction = None

        if request.method == "POST":
            try:
                day_of_week = int(request.form.get("day_of_week", 0))
                month = int(request.form.get("month", 1))
                prev_day = float(request.form.get("prev_day_arrivals", 150))
                prev_7day = float(request.form.get("prev_7day_avg_arrivals", 150))

                if not (0 <= day_of_week <= 6) or not (1 <= month <= 12) or prev_day < 0 or prev_7day < 0:
                    flash("Please enter valid non-negative values for prediction inputs.", "danger")
                else:
                    input_df = pd.DataFrame(
                        [
                            {
                                "day_of_week": day_of_week,
                                "month": month,
                                "prev_day_arrivals": prev_day,
                                "prev_7day_avg_arrivals": prev_7day,
                            }
                        ]
                    )
                    pred_val = max(0, int(round(float(artifact["model"].predict(input_df)[0]))))
                    custom_prediction = pred_val
                    save_prediction(
                        app.config["DATABASE"],
                        artifact["next_day_date"],
                        pred_val,
                        artifact["model_name"],
                    )
                    flash(f"Forecast generated: {pred_val} predicted patient arrivals.", "success")
            except (ValueError, TypeError):
                flash("Invalid numeric input for prediction.", "danger")

        recent_preds = get_recent_predictions(app.config["DATABASE"], limit=8)
        return render_template(
            "prediction.html",
            artifact=artifact,
            custom_prediction=custom_prediction,
            recent_predictions=recent_preds,
        )

    @app.route("/resources")
    @login_required
    def resources():
        conn = get_connection(app.config["DATABASE"])
        try:
            latest_row = conn.execute("SELECT MAX(date) AS max_date FROM healthcare_records").fetchone()
            latest_date = latest_row["max_date"] if latest_row else None

            dept_rows = conn.execute(
                """
                SELECT
                    department, patient_arrivals, total_beds, occupied_beds,
                    available_beds, available_doctors, available_nurses, emergency_cases
                FROM healthcare_records
                WHERE date = ?
                ORDER BY department ASC
                """,
                (latest_date,),
            ).fetchall()
        finally:
            conn.close()

        departments_data = []
        total_beds = 0
        occupied_beds = 0
        available_beds = 0
        total_doctors = 0
        total_nurses = 0

        for row in dept_rows:
            t_beds = int(row["total_beds"])
            o_beds = int(row["occupied_beds"])
            a_beds = int(row["available_beds"])
            pct = round((o_beds / t_beds) * 100.0, 2) if t_beds > 0 else 0.0
            status = get_occupancy_status(pct)

            total_beds += t_beds
            occupied_beds += o_beds
            available_beds += a_beds
            total_doctors += int(row["available_doctors"])
            total_nurses += int(row["available_nurses"])

            departments_data.append(
                {
                    "department": row["department"],
                    "arrivals": int(row["patient_arrivals"]),
                    "total_beds": t_beds,
                    "occupied_beds": o_beds,
                    "available_beds": a_beds,
                    "occupancy_pct": pct,
                    "doctors": int(row["available_doctors"]),
                    "nurses": int(row["available_nurses"]),
                    "emergency_cases": int(row["emergency_cases"]),
                    "status": status,
                }
            )

        overall_pct = round((occupied_beds / total_beds) * 100.0, 2) if total_beds > 0 else 0.0
        overall_status = get_occupancy_status(overall_pct)
        artifact = load_model_artifact()

        return render_template(
            "resources.html",
            latest_date=latest_date,
            total_beds=total_beds,
            occupied_beds=occupied_beds,
            available_beds=available_beds,
            overall_pct=overall_pct,
            overall_status=overall_status,
            total_doctors=total_doctors,
            total_nurses=total_nurses,
            predicted_demand=artifact["next_day_prediction"],
            departments=departments_data,
        )

    @app.route("/departments")
    @login_required
    def departments():
        selected_dept = request.args.get("department", "").strip()
        search_query = request.args.get("search", "").strip()

        conn = get_connection(app.config["DATABASE"])
        try:
            latest_row = conn.execute("SELECT MAX(date) AS max_date FROM healthcare_records").fetchone()
            latest_date = latest_row["max_date"] if latest_row else None

            all_depts_rows = conn.execute(
                "SELECT DISTINCT department FROM healthcare_records ORDER BY department ASC"
            ).fetchall()
            all_departments = [r["department"] for r in all_depts_rows]

            query = """
                SELECT
                    department, patient_arrivals, total_beds, occupied_beds,
                    available_beds, available_doctors, available_nurses
                FROM healthcare_records
                WHERE date = ?
            """
            params: list = [latest_date]

            if selected_dept:
                query += " AND department = ?"
                params.append(selected_dept)
            if search_query:
                query += " AND LOWER(department) LIKE ?"
                params.append(f"%{search_query.lower()}%")

            query += " ORDER BY department ASC"
            rows = conn.execute(query, tuple(params)).fetchall()
        finally:
            conn.close()

        dept_list = []
        for r in rows:
            t_beds = int(r["total_beds"])
            o_beds = int(r["occupied_beds"])
            pct = round((o_beds / t_beds) * 100.0, 2) if t_beds > 0 else 0.0
            dept_list.append(
                {
                    "department": r["department"],
                    "patient_arrivals": int(r["patient_arrivals"]),
                    "total_beds": t_beds,
                    "occupied_beds": o_beds,
                    "available_beds": int(r["available_beds"]),
                    "available_doctors": int(r["available_doctors"]),
                    "available_nurses": int(r["available_nurses"]),
                    "occupancy_pct": pct,
                    "status": get_occupancy_status(pct),
                }
            )

        return render_template(
            "departments.html",
            departments=dept_list,
            all_departments=all_departments,
            selected_dept=selected_dept,
            search_query=search_query,
            latest_date=latest_date,
        )

    @app.route("/reports")
    @login_required
    def reports():
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        selected_dept = request.args.get("department", "").strip()

        conn = get_connection(app.config["DATABASE"])
        try:
            date_bounds = conn.execute(
                "SELECT MIN(date) AS min_d, MAX(date) AS max_d FROM healthcare_records"
            ).fetchone()
            min_date = date_bounds["min_d"]
            max_date = date_bounds["max_d"]

            if not start_date:
                start_date = min_date
            if not end_date:
                end_date = max_date

            all_depts = [
                r["department"]
                for r in conn.execute(
                    "SELECT DISTINCT department FROM healthcare_records ORDER BY department ASC"
                ).fetchall()
            ]

            where_clause = "WHERE date BETWEEN ? AND ?"
            params: list = [start_date, end_date]
            if selected_dept:
                where_clause += " AND department = ?"
                params.append(selected_dept)

            daily_rows = conn.execute(
                f"""
                SELECT date, SUM(patient_arrivals) AS arrivals,
                       ROUND(AVG(CAST(occupied_beds AS FLOAT) / total_beds * 100.0), 2) AS avg_occupancy
                FROM healthcare_records
                {where_clause}
                GROUP BY date
                ORDER BY date ASC
                """,
                tuple(params),
            ).fetchall()

            dept_rows = conn.execute(
                f"""
                SELECT department, SUM(patient_arrivals) AS arrivals
                FROM healthcare_records
                {where_clause}
                GROUP BY department
                ORDER BY arrivals DESC
                """,
                tuple(params),
            ).fetchall()

            stats_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS record_count,
                    COALESCE(SUM(patient_arrivals), 0) AS total_arrivals,
                    ROUND(COALESCE(AVG(CAST(occupied_beds AS FLOAT) / total_beds * 100.0), 0), 2) AS avg_occupancy
                FROM healthcare_records
                {where_clause}
                """,
                tuple(params),
            ).fetchone()
        finally:
            conn.close()

        # Compute weekly trends using pandas
        weekly_labels = []
        weekly_arrivals = []
        if daily_rows:
            df_daily = pd.DataFrame([dict(r) for r in daily_rows])
            df_daily["date_dt"] = pd.to_datetime(df_daily["date"])
            df_daily["week"] = df_daily["date_dt"].dt.to_period("W").astype(str)
            weekly = df_daily.groupby("week", as_index=False)["arrivals"].sum()
            weekly_labels = weekly["week"].tolist()
            weekly_arrivals = [int(x) for x in weekly["arrivals"].tolist()]

        artifact = load_model_artifact()
        test_comp = artifact["test_comparison"][-20:]

        report_charts = {
            "daily_dates": [r["date"] for r in daily_rows],
            "daily_arrivals": [int(r["arrivals"]) for r in daily_rows],
            "weekly_labels": weekly_labels,
            "weekly_arrivals": weekly_arrivals,
            "dept_labels": [r["department"] for r in dept_rows],
            "dept_arrivals": [int(r["arrivals"]) for r in dept_rows],
            "pred_dates": [c["date"] for c in test_comp],
            "pred_actual": [c["actual"] for c in test_comp],
            "pred_values": [c["predicted"] for c in test_comp],
        }

        return render_template(
            "reports.html",
            start_date=start_date,
            end_date=end_date,
            min_date=min_date,
            max_date=max_date,
            selected_dept=selected_dept,
            all_departments=all_depts,
            stats=dict(stats_row),
            report_charts=report_charts,
        )

    @app.route("/reports/download")
    @login_required
    def download_report_csv():
        start_date = request.args.get("start_date", "").strip()
        end_date = request.args.get("end_date", "").strip()
        selected_dept = request.args.get("department", "").strip()

        conn = get_connection(app.config["DATABASE"])
        try:
            query = """
                SELECT date, department, patient_arrivals, patient_discharges,
                       total_beds, occupied_beds, available_beds,
                       available_doctors, available_nurses, emergency_cases
                FROM healthcare_records
                WHERE 1=1
            """
            params: list = []
            if start_date and end_date:
                query += " AND date BETWEEN ? AND ?"
                params.extend([start_date, end_date])
            if selected_dept:
                query += " AND department = ?"
                params.append(selected_dept)
            query += " ORDER BY date ASC, department ASC"
            rows = conn.execute(query, tuple(params)).fetchall()
        finally:
            conn.close()

        df_out = pd.DataFrame([dict(r) for r in rows])
        csv_buffer = io.StringIO()
        df_out.to_csv(csv_buffer, index=False)

        return Response(
            csv_buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=healthcare_report.csv"},
        )

    @app.route("/dataset")
    @login_required
    def dataset():
        df_current, summary = load_and_preprocess_data(app.config["DATASET_PATH"])
        sample_rows = df_current.head(15).to_dict(orient="records")
        return render_template("dataset.html", summary=summary, sample_rows=sample_rows)

    @app.route("/model-performance")
    @login_required
    def model_performance():
        artifact = load_model_artifact()
        return render_template("model_performance.html", artifact=artifact)

    @app.route("/staff")
    @login_required
    def staff():
        conn = get_connection(app.config["DATABASE"])
        try:
            latest_row = conn.execute("SELECT MAX(date) AS max_date FROM healthcare_records").fetchone()
            latest_date = latest_row["max_date"] if latest_row else None
            rows = conn.execute(
                """
                SELECT department, patient_arrivals, available_doctors, available_nurses
                FROM healthcare_records
                WHERE date = ?
                ORDER BY department ASC
                """,
                (latest_date,),
            ).fetchall()
        finally:
            conn.close()

        depts = []
        total_doctors = 0
        total_nurses = 0
        total_arrivals = 0
        for r in rows:
            docs = int(r["available_doctors"])
            nurses = int(r["available_nurses"])
            arr = int(r["patient_arrivals"])
            total_staff = docs + nurses
            total_doctors += docs
            total_nurses += nurses
            total_arrivals += arr
            depts.append(
                {
                    "department": r["department"],
                    "doctors": docs,
                    "nurses": nurses,
                    "arrivals": arr,
                    "workload_ratio": round(arr / total_staff, 2) if total_staff > 0 else 0.0,
                }
            )

        return render_template(
            "staff.html",
            latest_date=latest_date,
            departments=depts,
            total_doctors=total_doctors,
            total_nurses=total_nurses,
            total_arrivals=total_arrivals,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
