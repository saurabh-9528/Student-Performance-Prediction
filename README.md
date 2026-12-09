# Student Performance Prediction System

An end-to-end Machine Learning web application that predicts a student's academic performance (final exam score and risk level) based on academic and behavioral inputs.

## Project Structure

```
student-performance-prediction/
├── backend/
│   ├── __init__.py             # Backend package marker
│   ├── app.py                  # Flask application factory (create_app) & V2 inference
│   ├── train_model.py          # V2 training pipeline (train_candidate / persist_v2_model)
│   └── model_artifact.py       # V2 schema, manifest, atomic persistence & activation
├── frontend/
│   ├── templates/
│   │   ├── base.html           # Base layout (Bootstrap 5)
│   │   ├── index.html          # Single student prediction form
│   │   ├── result.html         # Prediction result page
│   │   ├── batch.html          # Batch CSV upload & results table
│   │   └── dashboard.html      # Analytics dashboard (Chart.js)
│   └── static/
│       └── css/style.css       # Custom styles
├── scripts/
│   └── generate_data.py        # Generates the synthetic training dataset
├── data/
│   └── student_data.csv        # Synthetic training dataset (3,000 records)
├── model/
│   ├── model.joblib            # Legacy V1 artifact (preserved untouched)
│   └── v2/                     # V2 generation root (CURRENT -> 20261208T183906Z-04c93455-870c5601)
├── tests/                      # Automated pytest suite
├── docs/                       # PRD, Architecture, Schema, Decisions, Model Card, Tasks, Changelog
├── pyproject.toml              # Pytest configuration
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Features & Architecture

- **Regression-Only V2 ML Pipeline** (`train_model.py`, `model_artifact.py`)
  - Preprocessing: missing-value imputation, categorical encoding, numerical scaling via `scikit-learn` `ColumnTransformer` + `Pipeline`
  - Regression: `RandomForestRegressor` predicts `Final Score` (0–100)
  - Risk Level: derived solely from predicted `Final Score` via `score_to_risk()` using provisional thresholds (`High Performer` / `Average` / `At-Risk`)
  - Explainability: returns up to 3 factors from validated, genuine global model-level feature importances (`RandomForestRegressor.feature_importances_`) with heuristic descriptions; when genuine importance metadata is missing or invalid, no artificial/uniform weights are fabricated and an explicit unavailability message is returned (SHAP/LIME not implemented)
  - Lifecycle separation: candidate training (`train_candidate()`) is separated from V2 generation persistence (`persist_v2_model(..., activate=False)`) and explicit activation (`activate_artifact_generation()`); legacy `model/model.joblib` (V1) is preserved untouched
- **Flask Application Factory** (`app.py` `create_app()`)
  - Loads V2 artifacts only from `model/v2/` via `load_artifact_generation()`, with fail-closed startup when `model/v2/CURRENT` is missing or invalid (no V1 fallback and no automatic recovery)
  - Strict server-side validation of all 7 required inputs (`validate_prediction_input()`) before inference
- **Single Student Prediction** — form / JSON endpoint (`/predict`) with risk badge and genuine feature-importance explanation (or explicit unavailability notice)
- **Batch Prediction (CSV Upload)** — validates required columns, isolates invalid rows as `"Error"`, caps at 500 rows, exports `"Download Results CSV"`
- **Analytics Dashboard** — per-instance in-memory KPI cards, score-distribution histogram, attendance-vs-score scatter, risk breakdown donut chart
- Fully responsive UI (Bootstrap 5) on desktop and mobile

## Prototype Evaluation, Activation & Limitations (Synthetic Data Only)

**Current Artifact State (Local Prototype Activated — Not Production Deployment):**
- **Active V2 generation:** `20261208T183906Z-04c93455-870c5601` (`model/v2/CURRENT` exists and points to this sole V2 generation; `strict=True` loading succeeded post-activation).
- **Hashes:** V2 `model.joblib` SHA-256 `383E9B65C4A77C7B90010016E9BBC59F6ACDCFE65C680E8EC1A34E5430136DE3`; V2 `model_manifest.json` SHA-256 `5E9EE12FDBE48BA371E865CD6CCB319365D066F3E905A6FC8B10B75FB999A72D`; legacy V1 `model/model.joblib` preserved untouched (`0B531E1BC9035CFC29CFE9D21CE5D125C2CB34F3AC45AD321BAE50C7559BC05A`).
- **Status distinction:** Local V2 prototype activation (`P8-T01`) and local Flask smoke verification (`7/7` HTTP endpoints passed on `127.0.0.1` with `debug=False`) are **COMPLETE**; production deployment, real-world validation, and real student data integration are **NOT PERFORMED**.

**Synthetic-Data Candidate Metrics (`data/student_data.csv`, controlled candidate run):**

| Metric | Value |
|---|---:|
| Held-out R² (prototype threshold `>= 0.70`) | 0.872179 |
| Held-out RMSE | 3.529786 |
| Held-out MAE | 2.805014 |
| 5-Fold CV R² mean | 0.868640 |
| 5-Fold CV R² std | 0.011166 |
| At-Risk precision (derived) | 0.864286 |
| At-Risk recall (derived) | 0.765823 |
| At-Risk F1 (derived) | 0.812081 |
| Train-test R² gap | ~0.0947 |

- **Synthetic-only provenance (`real_world_valid=False`):** `data/student_data.csv` is synthetically generated (`generate_data.py`). These metrics evaluate the synthetic prototype only and **do not establish real-world predictive validity**.
- **FD-05 Real-Data Governance:** Authorized, properly labeled real student data is required for real-world validation and requires institutional authorization, appropriate consent, privacy protection, and anonymization. Synthetic and real datasets must not be combined without validation.
- **Model limitations:** Derived At-Risk recall (`~76.58%`) and the train-test R² generalization gap (`~0.0947`) remain limitations to monitor.
- **Operational & artifact boundaries:** Only one V2 generation exists (previous-generation rollback is unavailable), activation assumes a single writer, and `joblib.load()` requires a trusted artifact source.
- **Automated test baseline (latest reported):** `227 passed, 0 failed, 2 skipped` (`python -m pytest -v`, with 2 Windows symlink-escape tests skipped due to OS privilege restrictions).
- **Local HTTP smoke-test verification (P8-T01, `7/7` passed):** `GET /` (200), `GET /batch` (200), `POST /predict` valid JSON (200; sample score `79.2`, risk `"Average"`, 3 genuine contributing factors), `POST /predict` invalid attendance `150%` (400), `GET /dashboard` (200), `POST /batch_predict` (200), and `GET /download_results` (200), run on `127.0.0.1` with `debug=False` and an ephemeral in-memory `FLASK_SECRET_KEY`.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment variables
`backend/app.py` does **not** automatically load `.env` files; `FLASK_SECRET_KEY` must be set in the process environment before calling `create_app()` (or running `python -m backend.app`).

For example, in PowerShell:
```powershell
$env:FLASK_SECRET_KEY = "<your-own-random-secret>"
```
`.env.example` provides a reference variable name only — its placeholder value is **not** a production secret. Never commit `.env` or real secrets to version control.

### 3. Candidate training vs. V2 persistence
```bash
# Default: candidate training only (does NOT persist any artifact)
python -m backend.train_model
python -m backend.train_model --mode candidate

# Explicit persistence: writes a new V2 generation under model/v2/generations/
# (never overwrites legacy model/model.joblib)
python -m backend.train_model --mode persist
```
Candidate training (`train_candidate()`), V2 persistence (`persist_v2_model()`), and activation (`activate_artifact_generation()`) are separate steps.

### 4. Run the web app locally (requires `FLASK_SECRET_KEY` and active `model/v2/CURRENT`)
`create_app()` loads V2 artifacts only and **fails closed** (`ArtifactValidationError`) if `model/v2/CURRENT` is missing or invalid (there is no V1 fallback or automatic recovery). With `model/v2/CURRENT` now pointing to `20261208T183906Z-04c93455-870c5601` and `FLASK_SECRET_KEY` set in the process environment:
```bash
python -m backend.app
```
Then open: **http://127.0.0.1:5000/** (`debug=False`, local `127.0.0.1` prototype only — not a production deployment).

### 5. Run the test suite
```bash
python -m pytest -v
```
Latest reported result: `227 passed, 0 failed, 2 skipped` (2 Windows symlink tests skipped on unprivileged Windows).

### Navigation
- **Home** — Single student prediction form
- **Batch CSV Upload** — Upload a CSV with the 7 required columns; download results
- **Dashboard** — Analytics KPIs and charts

## Required CSV Columns (batch upload)

`Attendance Percentage`, `Study Hours per Week`, `Previous Exam Score`, `Assignments Completed (%)`, `Sleep Hours per Night`, `Extracurricular Activities`, `Internet Access at Home`

Categorical columns accept `Yes` or `No`. Maximum 500 rows per file.

## Risk Thresholds

| Final Score | Risk Level |
|---|---|
| score >= 80 | High Performer |
| 60 <= score < 80 | Average |
| score < 60 | At-Risk |

## Tech Stack

- Python 3.10+ (per `requirements.txt`)
- Flask >= 3.0.0, scikit-learn >= 1.4.0, joblib >= 1.3.0, pandas >= 2.1.0, numpy >= 1.24.0, werkzeug >= 3.0.0 (per `requirements.txt`)
- joblib (model serialization)
- pandas, numpy
- Bootstrap 5, Chart.js, Font Awesome (frontend, via CDN)

## Notes

- Predictions are stored in-memory per app instance (`app.extensions["model_state"]["predictions_store"]`); restarting the app clears the dashboard history.
- No authentication/OAuth is implemented (out of scope per PRD).
- `scripts/generate_data.py` (`python scripts/generate_data.py`) generates synthetic data only; `backend/train_model.py` defaults to non-persisting candidate mode.
