# Software Testing Log

**Project:** AI-Driven Predictive Analytics for Healthcare Resource Optimization and Patient Care Management  
**Test Suite:** `tests/test_app.py` (executed via `python -m pytest -v`)  
**Execution Result:** 9 passed in 4.32s

| Test Case ID | Module Name | Test Description | Expected Result | Actual Result | Test Status | Known Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| TC-01 | Login & Authentication | Valid administrator login (`admin` / `admin123`) | Redirects to `/dashboard` with HTTP 200 | Redirected to `/dashboard` (HTTP 200) | Passed | Single demo admin role only |
| TC-02 | Login & Authentication | Invalid login credentials | Returns HTTP 401 with error message | Returned HTTP 401 with `Invalid username or password` | Passed | No account lockout in prototype |
| TC-03 | Login & Authentication | Logout and session restriction | Clears session and redirects `/dashboard` to `/login` (302) | Session cleared; `/dashboard` returned 302 | Passed | None |
| TC-04 | Data Preprocessing | Dataset loading and preprocessing | Loads 360 test rows and computes occupancy % | Loaded 360 rows with `Bed occupancy percentage` | Passed | Synthetic CSV data only |
| TC-05 | Data Preprocessing | Missing value and invalid occupancy (`occupied > total`) handling | Drops missing/invalid rows and records counts | Retained 1 valid row; removed 1 invalid row | Passed | Drops invalid rows rather than imputing |
| TC-06 | Database | SQLite connectivity and record import | Connects to SQLite and queries 360 imported rows | Connected and returned 360 rows | Passed | Local SQLite file only |
| TC-07 | Healthcare Dashboard | Dashboard metric calculations | Renders `/dashboard` with calculated totals and forecast | Rendered HTTP 200 with totals and next-day forecast | Passed | Uses synthetic data |
| TC-08 | AI Prediction | Linear Regression training and custom forecast POST | Trains model, computes MAE/RMSE/R2, saves forecast | Trained model; POST `/prediction` returned HTTP 200 | Passed | Baseline Linear Regression only |
| TC-09 | Department Management | Department filtering (`?department=Cardiology`) | Filters table to Cardiology | Rendered HTTP 200 with Cardiology data | Passed | Single-day snapshot view |
| TC-10 | Performance & Security | Comprehensive security, load, and UAT testing | Full production readiness | Not executed | Pending | Scheduled for final phase |
