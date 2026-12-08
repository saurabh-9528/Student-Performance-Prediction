# PRD — Student Performance Prediction

## 1. Overview

**Product:** Student Performance Prediction  
**Purpose:** Predict a student's final exam score / performance level from tabular student data so educators can identify at-risk students early and intervene.  
**Status:** Documentation complete — implementation-ready. No application or ML code changes should be made without first updating this document and the sibling docs/ files.

## 2. Problem Statement

Students who are struggling often go unnoticed until final grades are posted, by which time remediation is too late. Instructors and administrators need an early-warning signal based on available student data (attendance, study hours, previous exam scores, assignment completion, sleep, extracurricular participation, internet access) so they can offer targeted support before it impacts outcomes.

The system provides:
- Single-student prediction via web form or JSON API
- Batch CSV prediction with row limits and column validation
- An analytics dashboard with KPI cards and Chart.js visualizations
- CSV export of batch predictions
- Model training pipeline that persists a serialized model bundle

## 3. User Personas

| Persona | Role | Goals | Needs |
|---------|------|-------|-------|
| Instructor / Teacher | Individual classroom educator | Identify at-risk students early; understand which factors drive a prediction | Single-student prediction form; predicted score + risk band; top-3 contributing factors; fast response (< 2 seconds) |
| Administrator | School or district admin | View aggregate risk across cohorts; export at-risk student lists | Batch CSV upload; dashboard with KPIs and charts; download predictions as CSV |
| Student (optional, future) | Learner | View own predicted performance; get improvement recommendations | (Not in v1 — read-only self-service view may be added later) |

## 4. Functional Requirements

| ID | Requirement | Description |
|----|-------------|-------------|
| FR-01 | Single-student prediction | Instructor submits 7 features via web form or JSON; receives predicted `Final Score` (0–100), `Risk Level` band, and top-3 contributing factors |
| FR-02 | Batch CSV prediction | Instructor uploads a CSV; system validates required columns, caps at 500 rows, returns predictions for each row |
| FR-03 | Batch CSV export | Predictions from a batch run can be downloaded as a CSV file |
| FR-04 | Analytics dashboard | Dashboard displays total predictions, average score, at-risk count, high-performer count, score distribution histogram, risk breakdown doughnut, and attendance-vs-score scatter plot |
| FR-05 | Model training | `train_model.py` loads `data/student_data.csv`, preprocesses features, trains `RandomForestRegressor` + `RandomForestClassifier`, evaluates on held-out test set, saves bundle to `model/model.joblib` |
| FR-06 | Synthetic data generation | `generate_data.py` creates a labeled `data/student_data.csv` matching the schema for development/demo |

## 5. Non-Functional Requirements

| Category | Requirement |
|----------|-------------|
| Performance | Single prediction responds in < 2 seconds; batch capped at 500 rows per upload |
| Deployment | Local Flask web app, single-user / small team, CPU-only, no GPU required |
| Data privacy | No PII leaves the local machine; no raw student data logged to external services; all data and artifacts under `data/` and `model/` |
| Reliability | Required-column validation for batch uploads; numeric range validation for single predictions; graceful error messages |
| Maintainability | Single-table flat CSV (`data/student_data.csv`); no multi-table joins; model metadata embedded in `model.joblib` bundle |

## 6. Risk Band Definitions

| Risk Band | Score Range | Interpretation |
|-----------|-------------|----------------|
| `High Performer` | score >= 80 | Student expected to perform well; routine support |
| `Average` | 60 <= score < 80 | Student expected to perform adequately; monitor |
| `At-Risk` | score < 60 | Student expected to struggle; prioritize intervention |

## 7. Batch CSV Rules

- File must be `.csv`
- Required columns: `Attendance Percentage`, `Study Hours per Week`, `Previous Exam Score`, `Assignments Completed (%)`, `Sleep Hours per Night`, `Extracurricular Activities`, `Internet Access at Home`
- Categorical columns accept only `Yes` or `No`
- Maximum 500 rows per file; files with more rows are truncated to the first 500 with a warning
- Results are displayed in a table and available for CSV download

## 8. Success Criteria

| Goal | Metric | Target |
|------|--------|--------|
| Predict final performance accurately | R² on held-out test set | >= 0.70 (tuning target) |
| Predict final performance accurately | RMSE on held-out test set | Within acceptable threshold for the 0–100 scale |
| Identify at-risk students early | Classification accuracy on held-out test set | Measured and reported; no production claim without held-out evaluation |
| Provide interpretable predictions | Top-3 contributing factors shown per prediction | Always present for single and batch predictions |
| Serve predictions quickly | Response time for single prediction | < 2 seconds |

## 9. Out of Scope (v1)

- Real-time integration with a school's SIS/LMS (Canvas, PowerSchool, etc.)
- Authentication / multi-tenant user accounts
- Email or SMS alerts to students/parents
- Longitudinal tracking across semesters
- Deep learning or neural network models
- Separate `model.pkl`, `metrics.json`, or `features.json` artifacts (all metadata is embedded in `model.joblib`)

## 10. Open Questions

- Is there an existing labeled dataset, or will synthetic data be generated via `generate_data.py`?
- What performance threshold defines "at risk"? (Currently < 60)
