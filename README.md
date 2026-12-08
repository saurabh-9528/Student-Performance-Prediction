# Student Performance Prediction System

An end-to-end Machine Learning web application that predicts a student's academic performance (final exam score and pass/fail/at-risk status) based on academic, behavioral, and demographic inputs.

## Project Structure

```
student-performance-prediction/
├── app.py                      # Flask web application
├── train_model.py              # Trains & saves the scikit-learn pipeline (model.joblib)
├── generate_data.py            # Generates the synthetic training dataset
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   └── student_data.csv        # Synthetic training dataset (3,000 records)
├── model/
│   └── model.joblib            # Trained scikit-learn pipeline bundle
├── templates/
│   ├── base.html               # Base layout (Bootstrap 5)
│   ├── index.html              # Single student prediction form
│   ├── result.html             # Prediction result page
│   ├── batch.html              # Batch CSV upload & results table
│   └── dashboard.html          # Analytics dashboard (Chart.js)
└── static/
    ├── css/style.css           # Custom styles
    └── (js is inline in templates)
```

## Features (v1.0)

- **Machine Learning Pipeline** (`model.joblib`)
  - Preprocessing: missing-value imputation, categorical encoding, numerical scaling via `scikit-learn` `ColumnTransformer` + `Pipeline`
  - Regression: predicts Final Score (0–100) — **R² = 0.871, RMSE = 3.45**
  - Classification: risk level (`High Performer` / `Average` / `At-Risk`)
  - Explainability: returns top 3 contributing factors per prediction
- **Single Student Prediction** — form with instant AJAX result, risk badge, and personalized recommendations
- **Batch Prediction (CSV Upload)** — validate required columns, results table, "Download Results CSV" (max 500 rows)
- **Analytics Dashboard** — KPI cards (total predictions, average score, at-risk count, high performers), score-distribution histogram, attendance-vs-score scatter, risk breakdown donut chart
- Fully responsive UI (Bootstrap 5) on desktop and mobile

## Success Criteria (met)

| Criterion | Target | Achieved |
|---|---|---|
| Regression R² | ≥ 0.80 | **0.871** |
| Regression RMSE | ≤ 6.0 | **3.45** |
| Single-prediction latency | < 300 ms | **~150–190 ms** |
| Batch rows | ≤ 500 | enforced |

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and set your own secret key:

```bash
copy .env.example .env
```

Edit `.env` and replace `your-secret-key-here` with a strong secret value.  
The application will fail to start if `FLASK_SECRET_KEY` is not set.

> **Never commit `.env` to version control.** It is listed in `.gitignore`.

### 3. Generate data and train the model
```bash
python generate_data.py
python train_model.py
```
This creates `data/student_data.csv` and `model/model.joblib`.

### 4. Run the web app
```bash
python app.py
```
Then open: **http://127.0.0.1:5000/**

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
| ≥ 80 | High Performer |
| 60 – 79 | Average |
| < 60 | At-Risk |

## Tech Stack

- Python 3.14, Flask 3.0
- scikit-learn 1.9 (RandomForest regressor + classifier, ColumnTransformer pipeline)
- joblib (model serialization)
- pandas, numpy
- Bootstrap 5, Chart.js, Font Awesome (frontend, via CDN)

## Notes

- Predictions are stored in-memory; restarting the app clears the dashboard history.
- No authentication/OAuth is implemented (out of scope for v1 per PRD).
- Model is retrainable: edit `generate_data.py`/`train_model.py` and re-run.
