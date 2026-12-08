# ARCHITECTURE — Student Performance Prediction

## 1. System Overview

A Flask web application that serves a student performance prediction model. The app trains on tabular student data, persists model artifacts, and exposes a web UI for uploading student records, generating predictions, and viewing explainability.

```
+----------------+      +----------------+      +-----------------+
|   Web Browser  |<===> |  Flask App     |<===> |  Model Artifacts |
+----------------+      +----------------+      +-----------------+
                                    |
                                    v
                           +-----------------+
                           |   data/ (CSV)   |
                           +-----------------+
```

## 2. Tech Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Language | Python 3.10+ | Data science ecosystem |
| Web framework | Flask | Lightweight, easy to deploy locally |
| ML library | scikit-learn | Tabular regression/classification, interpretable |
| Data handling | pandas / numpy | CSV I/O and feature preprocessing |
| Model persistence | joblib | Serialize trained pipeline bundle |
| Frontend | Jinja2 templates + vanilla CSS/JS + Bootstrap 5 + Chart.js (CDN) | No build step; runs in `templates/` and `static/css/` |
| Explainability | sklearn `feature_importances_` | Interpretability for predictions |

## 2.1 Project Objectives and Scope

**Primary objective:** Serve a trained scikit-learn model through a local Flask web application that predicts student final scores (0–100) and risk levels (`High Performer`, `Average`, `At-Risk`) from 7 tabular features, with single-student and batch CSV prediction, explainability (top-3 contributing factors), and an analytics dashboard.

**Scope boundaries:**
- Single-table flat CSV dataset (`data/student_data.csv`); no multi-table joins or external data sources
- Local deployment only (`http://127.0.0.1:5000`); single-user / small team; CPU-only
- Synthetic data generation via `generate_data.py`; no real student data ingestion pipeline
- Web UI only; `/predict` accepts JSON but is not a formal public REST API
- No authentication, authorization, database, model registry, or containerization in v1

Full requirements are documented in `docs/PRD.md`.

## 3. Folder Structure

```
<root>/
├── docs/                          # All project documentation
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── SCHEMA.md
│   ├── CLAUDE.md
│   └── TASKS.md
├── README.md                      # Project overview (kept in root)
├── requirements.txt               # Python dependencies
├── app.py                         # Flask web application
├── train_model.py                 # Training pipeline
├── generate_data.py               # Synthetic data generator
│
├── data/                          # CSV datasets
│   └── student_data.csv
│
├── model/                         # Trained model artifacts
│   └── model.joblib               # Serialized model bundle
│
├── static/                        # Static assets
│   └── css/
│       └── style.css
│
└── templates/                     # Jinja2 HTML templates
    ├── base.html
    ├── index.html
    ├── result.html
    ├── batch.html
    └── dashboard.html
```

## 4. Components

### 4.1 `app.py` — Flask Web Application
- Loads the trained model bundle from `model/model.joblib` at startup; raises `RuntimeError` if missing
- Maintains an in-memory `PREDICTIONS_STORE` list for dashboard analytics
- Defines `EXPECTED_COLUMNS` and `REQUIRED_COLUMNS` for batch validation
- Defines `score_to_risk()` mapping score to `High Performer` / `Average` / `At-Risk`
- Defines `explain_prediction()` returning up to 3 human-readable contributing factors
- Serves all routes listed in Section 5

### 4.2 `train_model.py` — Training Pipeline
- Loads `data/student_data.csv` via pandas
- Defines `NUMERIC_FEATURES` (5 columns) and `CATEGORICAL_FEATURES` (2 columns)
- Targets: `Final Score` (regressor), `Risk Level` (classifier)
- Splits data into train/test (80/20, random_state=42)
- Preprocesses with `ColumnTransformer`:
  - Numeric: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- Trains `RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)`
- Trains `RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)`
- Evaluates regression (R², RMSE) and classification (accuracy) on held-out test set only
- Train/test split only (80/20, `random_state=42`); no separate validation set for hyperparameter tuning
- Preprocessing is fit on training data only via scikit-learn `Pipeline`, preventing data leakage from test data into imputation/scaling/encoding statistics
- All random operations use `random_state=42` for reproducibility
- `RandomForestRegressor` uses `max_depth=None` and `n_estimators=500`, which may overfit on small datasets; no early stopping, pruning, or max-depth constraint is applied
- `RandomForestClassifier` uses the same hyperparameters; no class-weight balancing for imbalanced risk categories
- Saves model bundle to `model/model.joblib` containing: regressor, classifier, numeric_features, categorical_features, all_feature_names, feature_importances, r2, rmse, accuracy

### 4.3 `generate_data.py` — Synthetic Data Generator
- Generates 3000 synthetic student records with `np.random.seed(42)`
- Features: attendance (normal, 0–100), study hours (normal, 0–40), previous score (normal, 0–100), assignments (normal, 0–100), sleep (normal clipped 4–12), extracurricular (Yes/No), internet (Yes/No)
- Target `Final Score` computed as weighted combination + noise, clipped to 0–100
- Derives `Risk Level` from `Final Score` using the same thresholds as `score_to_risk()`
- Writes `data/student_data.csv`

### 4.4 Model Artifacts (`model/`)
- `model.joblib` — fitted model bundle containing:
  - `regressor`: fitted `RandomForestRegressor` pipeline
  - `classifier`: fitted `RandomForestClassifier` pipeline
  - `numeric_features`: list of numeric column names
  - `categorical_features`: list of categorical column names
  - `all_feature_names`: feature names after one-hot encoding
  - `feature_importances`: array of importance scores from the regressor
  - `r2`, `rmse`, `accuracy`: evaluation metrics
- No version field or checksum in the bundle; each `train_model.py` run overwrites `model/model.joblib`; no rollback capability

### 4.5 Data (`data/`)
- `student_data.csv` — raw or cleaned student dataset with columns matching `docs/SCHEMA.md`

### 4.6 Machine Learning Architecture Review

| ML Lifecycle Area | Status | Details |
|-------------------|--------|---------|
| Input features and target variable | Documented | 7 features + `Final Score` target; see `docs/SCHEMA.md` |
| Dataset source and data quality | Implemented | Synthetic data via `generate_data.py`; no real data source |
| Missing-value handling | Implemented | `SimpleImputer` (median for numeric, most_frequent for categorical) |
| Duplicate/inconsistent data handling | Not implemented | No deduplication or inconsistency detection logic |
| Categorical encoding and numerical scaling | Implemented | `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler()` |
| Train/validation/test separation | Partial | Train/test split (80/20) only; no separate validation set |
| Prevention of data leakage | Implemented | Preprocessing fit on training data only via `Pipeline` |
| Feature engineering | None | Features used as-is; no derived or transformed features beyond encoding |
| Feature selection | None | All 7 features are used; no feature selection applied |
| Baseline model and candidate strategy | Not implemented | Only RandomForest; no baseline comparison or candidate evaluation |
| Model selection justification | Partial | RandomForest chosen for interpretability and tabular performance; no comparative analysis documented |
| Evaluation metrics | Partial | R², RMSE (regression); accuracy (classification); no precision/recall/F1, no cross-validation |
| Overfitting/underfitting considerations | Not documented | `max_depth=None` and `n_estimators=500` may overfit; no constraints applied |
| Prediction pipeline | Implemented | Preprocess → regressor.predict() + classifier.predict() → risk band → explain |
| Model persistence and loading | Implemented | `joblib` serialization/deserialization of pipeline bundle |
| Reproducibility and random-state | Implemented | `random_state=42` across data generation, train/test split, and both models |
| Prediction output interpretation | Implemented | Score clamped to 0–100; risk band via `score_to_risk()`; top-3 factors via `explain_prediction()` |
| Limitations and responsible use | Documented | See Section 17 (Limitations and Future Enhancements) |

**Key ML architectural notes:**
- The preprocessing `Pipeline` is embedded inside both the regressor and classifier pipelines, ensuring identical preprocessing at training and inference time and preventing data leakage.
- Feature importances are extracted from the regressor only (`RandomForestRegressor.feature_importances_`) and used for explainability in `explain_prediction()`.
- The classifier's `Risk Level` prediction is overridden by `score_to_risk(predicted_score)` at inference time (Section 4.1), so the classifier output is not directly used for the final risk label.

### 4.7 Backend Architecture Details

| Aspect | Implementation | Notes |
|--------|---------------|-------|
| Application instance | Single Flask app object (`app = Flask(__name__)`) | No application factory pattern |
| WSGI server | Flask built-in development server (`app.run(debug=True)`) | Not suitable for production traffic |
| Request handling | Synchronous, blocking | No async/await or task queue |
| Content negotiation | Form data (`request.form`) or JSON (`request.get_json`) | `/predict` accepts both; other routes are form/HTML only |
| Secret key | Hardcoded: `"student-performance-prediction-v1"` | Used for Flask flash messages only; not for authentication |
| Session management | None | No server-side sessions or client-side cookies beyond Flask's default |
| Configuration | Relative paths from project root; no environment variables | `MODEL_PATH = os.path.join("model", "model.joblib")` |
| In-memory state | `PREDICTIONS_STORE` list; `app.config["LAST_BATCH_RESULTS"]` | Ephemeral; cleared on application restart |

## 5. Flask Routes

| Route | Methods | Description |
|-------|---------|-------------|
| `/` | GET | Home page — single-student prediction form |
| `/predict` | POST | Single-student prediction. Accepts form data or JSON. Returns predicted score, risk level, and top-3 contributing factors. Renders `result.html` or returns JSON. |
| `/batch` | GET | Batch CSV prediction upload page |
| `/batch_predict` | POST | CSV batch prediction. Validates required columns, caps at 500 rows, runs predictions row-by-row, stores results in `app.config["LAST_BATCH_RESULTS"]`, renders `batch.html` with results table |
| `/download_results` | GET | Downloads the last batch results as a CSV attachment (`prediction_results.csv`) |
| `/dashboard` | GET | Analytics dashboard with KPI cards and Chart.js charts (score histogram, risk breakdown, attendance-vs-score scatter) |

## 6. Templates

| Template | Description |
|----------|-------------|
| `base.html` | Base layout with Bootstrap 5 (CDN), Font Awesome (CDN), navigation bar, flash message area, footer |
| `index.html` | Single-student prediction form with 7 inputs; AJAX POST to `/predict`; injects result into page |
| `result.html` | Single-student prediction result page showing score, risk badge, and top contributing factors |
| `batch.html` | CSV upload form showing required columns; batch results table with download button |
| `dashboard.html` | Analytics dashboard with KPI cards (total, avg score, at-risk, high performers) and 3 Chart.js charts |

## 7. Static Assets

| Asset | Description |
|-------|-------------|
| `static/css/style.css` | Custom styles for cards, forms, badges, result card, responsive tweaks, and a simple fade-in animation fallback |

## 8. Data Flow Diagrams (Text-Based)

### Training Flow
```
generate_data.py  -->  data/student_data.csv
                                     |
                                     v
                           train_model.py
                                     |
                  +------------------+------------------+
                  |                                     |
                  v                                     v
        Preprocessing (ColumnTransformer)      Train/Test Split (80/20)
                  |                                     |
                  v                                     v
        RandomForestRegressor              RandomForestClassifier
                  |                                     |
                  +------------------+------------------+
                                     |
                                     v
                             Evaluate (R², RMSE, accuracy)
                                     |
                                     v
                             Save model/model.joblib
```

### Single Prediction Flow
```
Web Form / JSON  -->  /predict (POST)
                                     |
                                     v
                            Load model/model.joblib
                                     |
                                     v
                            Preprocess input features
                                     |
                                     v
              Regressor.predict()  +  Classifier.predict()
                                     |
                                     v
                            score_to_risk() (fallback)
                                     |
                                     v
                            explain_prediction() (top 3 factors)
                                     |
                                     v
                            Render result.html / return JSON
                                     |
                                     v
                            Append to PREDICTIONS_STORE
```

### Batch Prediction Flow
```
CSV Upload  -->  /batch_predict (POST)
                                     |
                                     v
                          Validate .csv extension
                                     |
                                     v
                          Read CSV via pandas
                                     |
                                     v
                          Validate required columns
                                     |
                                     v
                          Cap at 500 rows (warning if exceeded)
                                     |
                                     v
                          Row-by-row prediction
                                     |
                                     v
                          Store results in app.config
                                     |
                                     v
                          Render batch.html table
                                     |
                                     v
                          /download_results -> CSV export
```

### Dashboard Flow
```
User visits /dashboard
                                     |
                                     v
                   Read PREDICTIONS_STORE (in-memory)
                                     |
                                     v
              Compute KPIs: total, avg score, at-risk, high, average
              Compute score histogram bins (0–100, step 10)
              Compute scatter points (attendance vs score, limit 300)
                                     |
                                     v
              Render dashboard.html with Chart.js charts
```

## 9. Error Handling

| Scenario | Handling |
|----------|----------|
| Model file missing at startup | `app.py` raises `RuntimeError` with message to run `train_model.py` first |
| Invalid numeric input (single prediction) | Flash error message and redirect to `/`; JSON endpoint returns 400 with error detail |
| Missing file in batch upload | Flash "No file uploaded" and redirect to `/batch` |
| Non-CSV file in batch upload | Flash "Please upload a .csv file" and redirect to `/batch` |
| Missing required columns in batch CSV | Flash missing column names and redirect to `/batch` |
| Batch CSV exceeds 500 rows | Truncate to first 500 rows with warning flash |
| Row-level prediction error in batch | Score set to `None`, risk set to `"Error"`, continues processing remaining rows |
| No batch results for download | Flash "No batch results available" and redirect to `/batch` |
| Empty predictions store for dashboard | All KPIs show 0; empty chart arrays; "No predictions yet" message |
| Logging | `print()`-based in `train_model.py`; no structured logging, log files, or error tracking service is configured |

## 10. Deployment

- Local development: `python app.py`, then open `http://127.0.0.1:5000`
- Runs on Flask's built-in development server (`app.run(debug=True, host="0.0.0.0", port=5000)`); not suitable for production traffic
- No containerization, authentication, or cloud deployment in v1
- All state lives on the local filesystem
- No environment variable configuration; all paths are relative to the project root

## 11. Non-Goals for Architecture

- No real-time streaming or event-driven pipeline
- No model registry or experiment tracking (MLflow, etc.)
- No REST API for external systems (web UI only; `/predict` accepts JSON but is not a formal public API)
- No GPU acceleration
- No separate `model.pkl`, `metrics.json`, or `features.json` files — all metrics and feature metadata are embedded in `model.joblib`

## 12. Database Architecture

**Status: NOT APPLICABLE**

This project does not use a database. Data is stored as a flat CSV file (`data/student_data.csv`) and model artifacts are serialized with joblib (`model/model.joblib`). Prediction history is maintained in an in-memory Python list (`PREDICTIONS_STORE`) that is ephemeral and cleared on application restart.

No database schema, migrations, or connection pooling are required or implemented for v1.

## 13. Entity Relationship Design

**Status: NOT APPLICABLE**

The dataset is a single flat table with no relationships between entities. No entity-relationship design is applicable for v1.

## 14. Authentication and Authorization

**Status: NOT APPLICABLE**

No authentication or authorization is implemented. The application is a single-user, local Flask web app with no user accounts, roles, or access controls. This is explicitly listed as out of scope in Section 11 and `docs/PRD.md`.

The Flask `secret_key` is hardcoded as `"student-performance-prediction-v1"` for flash message support only; it is not used for authentication.

## 15. Model Monitoring and Retraining Strategy

**Status: MISSING / Not implemented**

No automated model monitoring, drift detection, or retraining strategy is implemented. The model is retrained manually by re-running `generate_data.py` and `train_model.py`.

- **Model staleness**: No policy for detecting when the model becomes stale
- **Prediction drift**: No monitoring of input feature distribution or prediction output distribution over time
- **Retraining trigger**: Manual only; no automated thresholds or schedules
- **Model versioning**: No version field in the `model.joblib` bundle; each `train_model.py` run overwrites `model/model.joblib`

These are identified as future enhancements in `docs/TASKS.md`.

## 16. Testing Architecture

**Status: MISSING / Not implemented**

No automated testing architecture is currently implemented.

- **Unit tests**: None exist for `score_to_risk`, `explain_prediction`, or route handlers
- **Integration tests**: None exist for end-to-end prediction workflows
- **Test framework**: No test framework (e.g., pytest) is listed in `requirements.txt`
- **Test coverage**: Not measured

Testing tasks are listed as optional enhancements in `docs/TASKS.md` Phase 4.

## 17. Limitations and Future Enhancements

**Known limitations:**

1. **In-memory state**: `PREDICTIONS_STORE` and `app.config["LAST_BATCH_RESULTS"]` are ephemeral; all prediction history is lost on application restart
2. **Single-user assumption**: No multi-user support, session isolation, or concurrent user handling
3. **Synthetic data only**: `data/student_data.csv` is synthetically generated; no real student data pipeline exists
4. **No model versioning**: Each training run overwrites `model/model.joblib`; no rollback capability
5. **No validation set**: Training uses train/test split only (80/20); no separate validation set for hyperparameter tuning
6. **Local deployment only**: Designed for `http://127.0.0.1:5000`; no production deployment configuration
7. **CPU-only**: No GPU acceleration; RandomForest with `n_jobs=-1` uses all available CPU cores

**Future enhancements (planned, not implemented):**
- Separate `model/metrics.json` and `model/features.json` sidecar files
- `student_id` column in dataset and prediction output schema
- Sortable/filterable student list on dashboard
- SHAP-based explainability alongside sklearn `feature_importances_`
- Unit tests for `score_to_risk`, `explain_prediction`, and route handlers
- Final review against `docs/PRD.md` success criteria
