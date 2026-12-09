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
| Explainability | sklearn `feature_importances_` | Global model-level feature importance with heuristic descriptions; not per-student local attribution (SHAP/LIME not implemented) |

## 2.1 Project Objectives and Scope

**Primary objective:** Serve a trained scikit-learn model through a local Flask web application that predicts student final scores (0–100) and risk levels (`High Performer`, `Average`, `At-Risk`) from 7 tabular features, with single-student and batch CSV prediction, explainability (top-3 factors from global model-level feature importance, not per-student local attribution), and an analytics dashboard.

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
│   ├── TASKS.md
│   ├── DECISIONS.md               # Read-only founder decisions (FD-01 to FD-05)
│   ├── CHANGELOG.md
│   └── ML_MODEL_CARD.md
├── README.md                      # Project overview (kept in root)
├── requirements.txt               # Python dependencies
├── backend/
│   ├── __init__.py
│   ├── app.py                     # Flask application factory (create_app) & V2 inference
│   ├── train_model.py             # Training pipeline (train_candidate / persist_v2_model)
│   └── model_artifact.py          # V2 schema, manifest, atomic persistence & activation
├── scripts/
│   └── generate_data.py           # Synthetic data generator
├── data/                          # CSV datasets
│   └── student_data.csv
├── model/                         # Trained model artifacts
│   ├── model.joblib               # Legacy V1 artifact (preserved untouched)
│   └── v2/                        # V2 generation root (CURRENT -> 20261208T183906Z-04c93455-870c5601)
├── tests/                         # Automated pytest suite (227 passed, 2 skipped)
└── frontend/
    ├── static/                    # Static assets
    │   └── css/
    │       └── style.css
    └── templates/                 # Jinja2 HTML templates
        ├── base.html
        ├── index.html
        ├── result.html
        ├── batch.html
        └── dashboard.html
```

## 4. Components

### 4.1 `app.py` — Flask Web Application
- Implements `create_app(config=None)` application factory (Phase 6 P6-T02); importing `app.py` does not load any model or require `FLASK_SECRET_KEY`
- Default V2 artifact root resolves deterministically to `<project_root>/model/v2/` (`DEFAULT_V2_ARTIFACT_ROOT`); legacy `model/model.joblib` is preserved untouched with **no silent fallback** if V2 is missing or invalid
- Loads and verifies the V2 bundle at startup via `model_artifact.load_artifact_generation()`, storing regressor, feature metadata, and isolated per-instance `predictions_store` in `app.extensions["model_state"]`
- Removes all dependency on `model_bundle["classifier"]`; derives risk solely via `score_to_risk()` (per FD-01)
- Defines `explain_prediction()` returning up to 3 factors selected from genuine, validated global model-level feature importances (`_validate_feature_importances()`); when importances are missing or invalid, no artificial uniform weights are generated and an explicit unavailability message (`"Feature-level explanations are currently unavailable for this model."`) is returned in JSON and rendered honestly in `templates/result.html`
- Serves all routes listed in Section 5; centralized `validate_prediction_input()` enforces required fields, finite numeric domain bounds (`docs/SCHEMA.md`), and exact `Yes`/`No` categoricals for both `/predict` and `/batch_predict` (P6-T03). Missing or invalid `CURRENT` causes fail-closed `ArtifactValidationError` on default startup (no V1 fallback or auto-recovery). In `P8-T01`, generation `20261208T183906Z-04c93455-870c5601` was activated (`model/v2/CURRENT` present) and `create_app()` passed `7/7` local HTTP smoke tests on `127.0.0.1` with `debug=False` and an ephemeral in-memory `FLASK_SECRET_KEY` (local prototype only; production deployment remains NOT PERFORMED).

### 4.2 `train_model.py` — Training Pipeline
- Loads `data/student_data.csv` via pandas
- Defines `NUMERIC_FEATURES` (5 columns) and `CATEGORICAL_FEATURES` (2 columns)
- Target: `Final Score` (regressor only, per FD-01)
- Splits data into train/test (80/20, random_state=42)
- Preprocesses with `ColumnTransformer`:
  - Numeric: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- Tunes `RandomForestRegressor(random_state=42, n_jobs=-1)` inside `Pipeline` via `RandomizedSearchCV(n_iter=10, refit="rmse", n_jobs=-1, random_state=42)` using 5-fold `StratifiedKFold` (or `KFold` fallback when any training risk band has < 5 samples) on `X_train` only (FD-03, FD-04)
- No separate classifier is trained; risk category is derived from predicted `Final Score` using `score_to_risk()` thresholds (per FD-01)
- Evaluates best estimator on held-out test set only: regression (R², MAE, RMSE) and derived risk-category metrics (At-Risk precision, At-Risk recall, At-Risk F1, confusion matrix) (per FD-02), plus 5-fold CV mean/std across folds
- Preprocessing is fit on training data only via scikit-learn `Pipeline`, preventing data leakage from test data into imputation/scaling/encoding statistics
- All random operations use `random_state=42` for reproducibility
- `param_distributions` includes `max_depth: [None, 10, 20, 30]`; final estimator depth depends on `RandomizedSearchCV` selection
- Separates candidate training (`train_candidate()`) from persistence (`persist_v2_model(..., activate=False|True)` → `model_artifact.persist_artifact_generation()` to `<project_root>/model/v2/`), with `main()` CLI defaulting to `--mode candidate` (non-persisting; `--mode persist` required to write a V2 generation). `_guard_against_legacy_v1_overwrite()` blocks any write to `model/model.joblib`. `train_candidate()` returns `{"bundle", "metrics", "synthetic_prototype_evaluation", "provenance", "persisted": False}` including Decision B's `R² >= 0.70` synthetic prototype evaluation (`real_world_valid: False`). Controlled V2 generation `20261208T183906Z-04c93455-870c5601` was persisted with `activate=False` (`R² = 0.872179`, `CURRENT` absent).

### 4.3 `generate_data.py` — Synthetic Data Generator
- Generates 3000 synthetic student records with `np.random.seed(42)`
- Features: attendance (normal, 0–100), study hours (normal, 0–40), previous score (normal, 0–100), assignments (normal, 0–100), sleep (normal clipped 4–12), extracurricular (Yes/No), internet (Yes/No)
- Target `Final Score` computed as weighted combination + noise, clipped to 0–100
- Derives `Risk Level` from `Final Score` using the same thresholds as `score_to_risk()`
- Writes `data/student_data.csv`

### 4.4 Model Artifacts (`model/`)
- `model.joblib` — fitted model bundle containing:
  - `regressor`: fitted `RandomForestRegressor` pipeline
  - `classifier`: fitted `RandomForestClassifier` pipeline (present in current bundle; will be removed per FD-01)
  - `numeric_features`: list of numeric column names
  - `categorical_features`: list of categorical column names
  - `all_feature_names`: feature names after one-hot encoding
  - `feature_importances`: array of importance scores from the regressor
  - `r2`, `rmse`, `mae`, `accuracy`: evaluation metrics (regression); `accuracy` for derived risk categories
- No version field or checksum in the current legacy v1 bundle; each `train_model.py` run overwrites `model/model.joblib`; no rollback capability
- **Phase 5 v2 Artifact Contract & Persistence (`model_artifact.py`, P5-T01 to P5-T03):**
  - **Schema & Metadata (P5-T01, P5-T02, P6-T04-T05C):** Defines `schema_version = "2.0.0"` (structural contract, distinct from per-run `model_version`), `REQUIRED_BUNDLE_KEYS`, `OPTIONAL_BUNDLE_KEYS` (`feature_importances`, `synthetic_prototype_evaluation` with strict type/range/provenance validators `validate_feature_importances()` and `validate_synthetic_prototype_evaluation()`), FD-05 dataset provenance, runtime environment versions, `build_v2_bundle()`, `build_manifest()`, and `verify_bundle_manifest_consistency()`. Unknown keys are rejected in `strict=True` mode.
  - **Generation-Based Persistence, Separation & Activation (P5-T03, P5-T03-C1, P6-T04-T05A):** `serialize_bundle()` serializes the V2 bundle once to bytes; `generate_model_version()` appends an 8-hex random suffix (`<UTC>-<dataset_sha8>-<uuid8>`) to prevent same-second generation ID collisions, and `persist_artifact_generation()` rejects existing generation directories. `validate_artifact_filename()` restricts `artifact_filename` strictly to `"model.joblib"` (rejecting traversal, separators, drive prefixes, and unexpected names), and `_verify_generation_dir()` enforces symlink rejection and resolved path containment inside the generation directory before checking byte size and SHA-256 without deserializing `joblib`. `persist_artifact_generation(..., activate=False)` stages in `generations/.staging-*` using temp-file writes + `flush()` + `os.fsync()` + `os.replace()`, verifies before renaming to `generations/<gen_id>`, and returns without creating/modifying `CURRENT` or invoking `enforce_retention_policy()`. Explicit activation via `activate_artifact_generation(artifact_root, generation_id)` validates `generation_id`, runs `load_artifact_generation(..., strict=True)`, and atomically writes `CURRENT` only after all checks pass (without invoking `enforce_retention_policy()`). `recover_previous_generation()` is explicit-only and never triggered implicitly by loading or activation.
  - **Verified Artifact Loading (P5-T04):** `load_artifact_generation(artifact_root, generation_id=None, strict=False)` resolves the target generation (`CURRENT` or explicit `generation_id`), validates `generation_id` and directory containment (rejecting symlinks and traversal), parses and validates `model_manifest.json` (`schema_version = "2.0.0"`, `artifact_filename == "model.joblib"`), reads raw artifact bytes, verifies byte size and SHA-256 **before** calling `joblib.load(io.BytesIO(artifact_bytes))`, validates the deserialized V2 bundle (`validate_v2_bundle()` — rejecting legacy v1 `"classifier"` bundles), and enforces full bundle/manifest consistency (`verify_bundle_manifest_consistency()`). Integrity or deserialization failures raise `ArtifactValidationError` without silently falling back to another generation.
  - **Current Active Prototype State & Security/OS Limitations:** Exactly one V2 generation (`20261208T183906Z-04c93455-870c5601`; `model.joblib` SHA-256 `383E9B65C4A77C7B90010016E9BBC59F6ACDCFE65C680E8EC1A34E5430136DE3`; `model_manifest.json` SHA-256 `5E9EE12FDBE48BA371E865CD6CCB319365D066F3E905A6FC8B10B75FB999A72D`) exists under `model/v2/generations/`, and `model/v2/CURRENT` points to it (`P8-T01` `strict=True` post-activation load passed; multi-generation rollback is unavailable while only one generation exists). Legacy `model/model.joblib` (V1, `0B531E1B...`) remains preserved untouched. `joblib.load()` executes pickle deserialization, so **only artifacts produced by a trusted training/persistence pipeline may be loaded**. SHA-256 and manifest checks detect accidental corruption against a trusted manifest but do not protect against malicious replacement of both artifact and manifest. Persistence and activation assume a **single writer** (no multi-writer file locking is implemented). On Windows, `os.replace()` uses `MoveFileExW` without directory `fsync` or cross-file OS transactions.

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
| Train/validation/test separation | Partial | Train/test split (80/20) only; stratified by temporary risk-band labels where band counts permit (per FD-03); no separate validation set |
| Prevention of data leakage | Confirmed for preprocessing | Preprocessing fit on training data only via `Pipeline`; target leakage, temporal leakage, student-level leakage, and split leakage for real-world data are unverified |
| Feature engineering | None | Features used as-is; no derived or transformed features beyond encoding |
| Feature selection | None | All 7 features are used; no feature selection applied |
| Baseline model and candidate strategy | Not implemented | Only RandomForestRegressor; no baseline comparison or candidate evaluation |
| Model selection justification | Partial | RandomForest chosen for interpretability and tabular performance; no comparative analysis documented |
| Evaluation metrics | Implemented (Phase 4) | R², RMSE, MAE, 5-fold CV mean/std (regression); At-Risk precision, recall, F1, confusion matrix (derived risk categories) |
| Overfitting/underfitting considerations | Not documented | `max_depth=None` and `n_estimators=500` may overfit; no constraints applied |
| Prediction pipeline | Implemented | Preprocess → regressor.predict() → score clamp [0,100] → score_to_risk() risk band → explain |
| Model persistence and loading | Implemented | `joblib` serialization/deserialization of pipeline bundle |
| Reproducibility and random-state | Implemented | `random_state=42` across data generation, train/test split, and model |
| Prediction output interpretation | Implemented | Score clamped to 0–100; risk band via `score_to_risk()`; top-3 factors from global model-level feature importance via `explain_prediction()`; not per-student local attribution |
| Limitations and responsible use | Documented | See Section 17 (Limitations and Future Enhancements) |

**Key ML architectural notes:**
- The preprocessing `Pipeline` is embedded inside the regressor pipeline, ensuring identical preprocessing at training and inference time and preventing data leakage.
- Global feature importances are extracted from the regressor only (`RandomForestRegressor.feature_importances_`) and used for explainability in `explain_prediction()`; these are model-level, not per-student local attributions
- Risk category is derived solely from predicted `Final Score` using `score_to_risk()` thresholds; no separate classifier is used as the final risk decision source (per FD-01)

### 4.7 Approved Training & Evaluation Architecture (FD-02, FD-03, FD-04)

Per founder decisions FD-01 through FD-04, the approved training architecture (implemented in `train_model.py`) is regression-only:

**Stratified 80/20 train-test split:**
- Temporary risk-band labels are derived from `Final Score` using FD-01 boundaries (At-Risk: score < 60; Average: 60 <= score < 80; High Performer: score >= 80)
- Each risk band must have at least 2 samples in the full dataset for stratification
- Each risk band must be represented in both train (80%) and test (20%) partitions
- If requirements are not met, use unstratified `train_test_split(test_size=0.2, random_state=42)` with documented fallback

**5-fold cross-validation on training data:**
- Temporary risk-band labels are derived from `y_train` only
- Each risk band must have at least 5 samples in the training subset for stratified CV
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` generates precomputed split indices:
  `cv_splits = list(cv_splitter.split(X_train, temporary_risk_labels))`
- Precomputed indices are passed to `RandomizedSearchCV` via `cv=cv_splits`
- Continuous `y_train` remains the only regression target; temporary labels are never used as a predictive target
- If any training risk band has fewer than 5 samples, use ordinary `KFold(n_splits=5, shuffle=True, random_state=42)` fallback

**RandomizedSearchCV configuration:**
- Primary selection metric: `neg_root_mean_squared_error`
- Also report: R², MAE
- Hyperparameter tuning uses training data only; held-out test set is never involved in CV construction or tuning
- Preprocessing is inside the estimator pipeline to prevent fold-level preprocessing leakage

**Evaluation framework:**
- Regression: R², MAE, RMSE on held-out test set; cross-validation results; actual-versus-predicted analysis
- Derived risk category: At-Risk precision, At-Risk recall, confusion matrix on held-out test set
- Comparison: categories derived from actual held-out target values vs. categories derived from regression predictions

### 4.8 Backend Architecture Details

| Aspect | Implementation | Notes |
|--------|---------------|-------|
| Application instance | Flask application factory (`create_app(config=None)`) | No model loading or `FLASK_SECRET_KEY` check on module import |
| WSGI server | Flask built-in development server (`application.run(debug=False, host="127.0.0.1", port=5000)`) | Not suitable for production traffic |
| Request handling | Synchronous, blocking | No async/await or task queue |
| Content negotiation | Form data (`request.form`) or JSON (`request.get_json`) | `/predict` accepts both; other routes are form/HTML only |
| Secret key | `SECRET_KEY` config or `FLASK_SECRET_KEY` environment variable via `os.environ.get()` | `create_app()` raises `RuntimeError` if missing; not used for authentication |
| Session management | None | No server-side sessions or client-side cookies beyond Flask's default |
| Configuration | `DEFAULT_V2_ARTIFACT_ROOT` (`<project_root>/model/v2/`) plus `FLASK_SECRET_KEY` | Fail-closed V2-only loading via `load_artifact_generation()`; no V1 fallback; `.env` not auto-loaded |
| In-memory state | `app.extensions["model_state"]["predictions_store"]` list; `app.config["LAST_BATCH_RESULTS"]` | Per-instance, ephemeral; cleared on application restart |

## 5. Flask Routes

| Route | Methods | Description |
|-------|---------|-------------|
| `/` | GET | Home page — single-student prediction form |
| `/predict` | POST | Single-student prediction. Accepts form data or JSON. Returns predicted `Final Score`, derived `Risk Level` band (via `score_to_risk()`), and top-3 factors from global model-level feature importance (not per-student local attribution). Renders `result.html` or returns JSON. |
| `/batch` | GET | Batch CSV prediction upload page |
| `/batch_predict` | POST | CSV batch prediction. Validates required columns, caps at 500 rows, runs predictions row-by-row, stores results in `app.config["LAST_BATCH_RESULTS"]`, renders `batch.html` with results table |
| `/download_results` | GET | Downloads the last batch results as a CSV attachment (`prediction_results.csv`) |
| `/dashboard` | GET | Analytics dashboard with KPI cards and Chart.js charts (score histogram, risk breakdown, attendance-vs-score scatter) |

## 6. Templates

| Template | Description |
|----------|-------------|
| `base.html` | Base layout with Bootstrap 5 (CDN), Font Awesome (CDN), navigation bar, flash message area, footer |
| `index.html` | Single-student prediction form with 7 inputs; AJAX POST to `/predict`; injects result into page |
| `result.html` | Single-student prediction result page showing score, risk badge, and top-3 factors from global model-level feature importance (not per-student local attribution) |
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
                   |                                     | (stratified by
                   v                                     | temporary risk bands
         RandomForestRegressor                         | where counts permit)
                   |                                     |
                   +------------------+------------------+
                                      |
                                      v
                              Evaluate (R^2, MAE, RMSE,
                              derived risk-category metrics)
                                      |
                                      v
                 persist_v2_model(..., activate=False) -> model/v2/generations/<gen_id>/
                 (explicit activate_artifact_generation() updates model/v2/CURRENT)
```

### Single Prediction Flow
```
Web Form / JSON  -->  /predict (POST) -> validate_prediction_input()
                                     |
                                     v
                   V2 Regressor from create_app() (load_artifact_generation(model/v2/))
                                     |
                                     v
                            Preprocess input features
                                     |
                                     v
               Regressor.predict() -> predicted_score
                                     |
                                     v
               Score clamped to [0, 100]
                                     |
                                     v
               score_to_risk(predicted_score) -> risk band
                                     |
                                     v
               Final risk band: >=80 High Performer / 60<=score<80 Average / score<60 At-Risk
                                     |
                                     v
               explain_prediction() (genuine global importances or unavailability message)
                                     |
                                     v
                            Render result.html / return JSON
                                     |
                                     v
                            Append to model_state["predictions_store"]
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
                   Read model_state["predictions_store"] (in-memory)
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
| V2 artifact or `CURRENT` missing/invalid at startup | `create_app()` fails closed by raising `ArtifactValidationError` (no V1 fallback) |
| Invalid numeric/categorical input (single prediction) | Flash error message and redirect to `/`; JSON endpoint returns 400 with error detail; excluded from `predictions_store` |
| Missing file in batch upload | Flash "No file uploaded" and redirect to `/batch` |
| Non-CSV file in batch upload | Flash "Please upload a .csv file" and redirect to `/batch` |
| Missing required columns or empty CSV in batch upload | Flash error message and redirect to `/batch` |
| Batch CSV exceeds 500 rows | Truncate to first 500 rows with warning flash |
| Row-level prediction/validation error in batch | Score set to `"Error"`, risk set to `"Error"`, excluded from `predictions_store`, continues processing remaining rows |
| No batch results for download | Flash "No batch results available" and redirect to `/batch` |
| Empty predictions store for dashboard | All KPIs show 0; empty chart arrays; "No predictions yet" message |
| Logging | `print()`-based in `train_model.py`; no structured logging, log files, or error tracking service is configured |

## 10. Deployment

- Local development: `python -m backend.app` (with `FLASK_SECRET_KEY` set and an active `model/v2/CURRENT`), then open `http://127.0.0.1:5000`
- Runs on Flask's built-in development server (`application.run(debug=False, host="127.0.0.1", port=5000)`); not suitable for production traffic
- No containerization, authentication, or cloud deployment in v1
- All state lives on the local filesystem
- Configuration uses relative paths from the project root plus the `FLASK_SECRET_KEY` environment variable

## 11. Non-Goals for Architecture

- No real-time streaming or event-driven pipeline
- No model registry or experiment tracking (MLflow, etc.)
- No REST API for external systems (web UI only; `/predict` accepts JSON but is not a formal public API)
- No GPU acceleration
- No separate `model.pkl`, `metrics.json`, or `features.json` files — bundle metadata is embedded in `model.joblib` (a lightweight `model/v2/generations/<gen_id>/model_manifest.json` sidecar is defined in `model_artifact.py` for V2 generation integrity/version inspection)

## 12. Database Architecture

**Status: NOT APPLICABLE**

This project does not use a database. Data is stored as a flat CSV file (`data/student_data.csv`) and model artifacts are serialized with joblib (`model/v2/generations/<gen_id>/model.joblib`, with legacy `model/model.joblib` preserved). Prediction history is maintained in an in-memory per-app-instance list (`app.extensions["model_state"]["predictions_store"]`) that is ephemeral and cleared on application restart.

No database schema, migrations, or connection pooling are required or implemented for v1.

## 13. Entity Relationship Design

**Status: NOT APPLICABLE**

The dataset is a single flat table with no relationships between entities. No entity-relationship design is applicable for v1.

## 14. Authentication and Authorization

**Status: NOT APPLICABLE**

No authentication or authorization is implemented. The application is a single-user, local Flask web app with no user accounts, roles, or access controls. This is explicitly listed as out of scope in Section 11 and `docs/PRD.md`.

The Flask `secret_key` is set from the `FLASK_SECRET_KEY` environment variable at application startup. If the variable is missing, the application raises a `RuntimeError` and does not start. The secret key is used for Flask flash message support only; it is not used for authentication.

## 15. Model Monitoring and Retraining Strategy

**Status: MISSING / Not implemented**

No automated model monitoring, drift detection, or retraining strategy is implemented. The model is retrained manually by re-running `generate_data.py` and `train_model.py`.

- **Model staleness**: No policy for detecting when the model becomes stale
- **Prediction drift**: No monitoring of input feature distribution or prediction output distribution over time
- **Retraining trigger**: Manual only; no automated thresholds or schedules
- **Model versioning**: V2 generation-based versioning and manifest SHA-256 verification are implemented in `model_artifact.py`; generation `20261208T183906Z-04c93455-870c5601` is active via `model/v2/CURRENT` (`P8-T01`).

These are identified as future enhancements in `docs/TASKS.md`.

## 16. Testing Architecture

**Status: Implemented for Phases 3–6 (`227 passed, 0 failed, 2 skipped` in `python -m pytest -v`)**

- **Phase 3 & 4 regression suite (`tests/`):** `test_architecture.py` (5), `test_score_to_risk.py` (5), `test_train_test_split.py` (8), `test_regression_metrics.py` (5), `test_risk_metrics.py` (7), and `test_cross_validation.py` (18) verify regression-only architecture, risk boundaries, train/test split, metrics, and CV/`RandomizedSearchCV` behavior.
- **Phase 5 & 6 artifact/schema/lifecycle suite (`tests/`):** `test_artifact_schema.py`, `test_artifact_metadata.py`, `test_artifact_persistence.py`, `test_artifact_loading.py`, `test_artifact_integration.py`, `test_artifact_generation_activation_separation.py` (22), `test_strict_bundle_schema.py` (32), and `test_training_v2_persistence.py` (8, using `_snapshot_tree()` isolation).
- **Phase 6 Flask integration & validation suite (`tests/`):** `test_flask_v2_loading.py` (9), `test_flask_validation_and_templates.py` (21), and `test_feature_explanation_integrity.py` (13) verify `create_app()`, V2 loading, fail-closed missing `CURRENT`, strict 7-feature validation, template rendering, and honest feature-importance unavailability using isolated `tmp_path` V2 fixtures.
- **Platform-specific skips & coverage tooling:** 2 symlink-escape tests (`tests/test_artifact_persistence.py::test_symlink_escape_rejected`, `tests/test_artifact_loading.py::test_load_rejects_symlink_escape`) skip on Windows when unprivileged symlink creation is disallowed by the OS. `coverage`/`pytest-cov` is not installed in `requirements.txt`.
- **Remaining untested / unverified areas:** Multi-writer concurrency (unsupported), Windows NTFS crash-atomicity guarantees, and multi-generation rollback (only one V2 generation exists). Note: local `create_app()` startup and `7/7` HTTP smoke checks against `model/v2/CURRENT` passed in `P8-T01` (`GET /` 200, `GET /batch` 200, `POST /predict` valid `200` / invalid `400`, `GET /dashboard` 200, `POST /batch_predict` 200, `GET /download_results` 200); the full `227`-test pytest suite was not re-run in `P8-T01`–`P8-T03`.

## 17. Limitations and Future Enhancements

**Known limitations:**

1. **In-memory state**: `app.extensions["model_state"]["predictions_store"]` and `app.config["LAST_BATCH_RESULTS"]` are ephemeral; all prediction history is lost on application restart
2. **Single-user assumption**: No multi-user support, session isolation, or concurrent user handling; activation assumes a single writer
3. **Synthetic data only (`real_world_valid=False`)**: `data/student_data.csv` is synthetically generated (FD-05); synthetic candidate metrics (`Test R² = 0.8722`, `At-Risk recall ~76.58%`, `Train/test R² gap ~0.0947`) do not establish real-world predictive validity
4. **Activated V2 prototype (not production deployment)**: Generation `20261208T183906Z-04c93455-870c5601` is active via `model/v2/CURRENT` (`P8-T01` local smoke checks `7/7` passed; legacy `model/model.joblib` preserved untouched), while only one V2 generation exists (rollback to a prior V2 generation is unavailable) and production deployment / real-world validation remain NOT PERFORMED.
5. **5-fold CV on training data**: `train_model.py` uses 5-fold CV inside `RandomizedSearchCV` on training data (80%) rather than a separate fixed validation split; held-out test data (20%) remains isolated
6. **Local deployment only**: Designed for `http://127.0.0.1:5000`; no production deployment configuration
7. **CPU-only**: No GPU acceleration; RandomForest with `n_jobs=-1` uses all available CPU cores

**Future enhancements (planned, not implemented):**
- Separate `model/metrics.json` and `model/features.json` sidecar files
- `student_id` column in dataset and prediction output schema
- Sortable/filterable student list on dashboard
- SHAP-based explainability alongside sklearn `feature_importances_`
- Unit tests for `score_to_risk`, `explain_prediction`, and route handlers
- Final review against `docs/PRD.md` success criteria
