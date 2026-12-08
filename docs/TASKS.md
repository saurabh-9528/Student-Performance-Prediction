# TASKS — Student Performance Prediction

## Status
**Phase 0 — Documentation** (complete): All 5 files in `docs/` (PRD.md, ARCHITECTURE.md, SCHEMA.md, CLAUDE.md, TASKS.md) created and expanded to be implementation-ready. Awaiting explicit user approval before any code implementation begins.

---

## Phase 0 — Documentation (complete)

- [x] Create `docs/` folder and move all `.md` files into it
- [x] `docs/PRD.md` — problem statement, user personas, functional/non-functional requirements, risk-band thresholds, 500-row CSV batch rules, success criteria
- [x] `docs/ARCHITECTURE.md` — system design, folder structure, data flow diagrams, Flask routes, ML pipeline, error handling
- [x] `docs/SCHEMA.md` — dataset schema, feature types, valid ranges, preprocessing rules, JSON request/response payload schemas
- [x] `docs/CLAUDE.md` — strict coding rules, directory conventions referencing `docs/`, validation standards, never-skip-documentation rule
- [x] `docs/TASKS.md` — this task list
- [x] Update all internal cross-references to point to `docs/...`
- [ ] Wait for explicit user approval of all `docs/` files before implementing code

---

## Phase 1 — Data Validation & Model Training

- [ ] Verify `requirements.txt` lists Flask, scikit-learn, joblib, pandas, numpy, werkzeug
- [ ] Run `generate_data.py` to regenerate/verify `data/student_data.csv` matches `docs/SCHEMA.md`
- [ ] Verify CSV columns, data types, and value ranges (sleep 4–12, study 0–40, attendance/score/assignments 0–100, categorical Yes/No)
- [ ] Run `train_model.py` to train `RandomForestRegressor` + `RandomForestClassifier` and save `model/model.joblib`
- [ ] Verify model bundle loads successfully in `app.py` (regressor, classifier, features, importances, metrics)
- [ ] Record baseline metrics (R², RMSE, accuracy) from training run
- [ ] Confirm no separate `model.pkl`, `metrics.json`, or `features.json` files are needed (all embedded in `model.joblib`)

---

## Phase 2 — API & UI Route Verification

- [ ] Confirm Flask app starts and `/` route renders `index.html` single-student form
- [ ] Confirm `/predict` (POST) accepts form data and JSON; returns score, risk level, top-3 factors
- [ ] Confirm `/predict` handles invalid numeric input with 400 (JSON) or flash + redirect (form)
- [ ] Confirm `/batch` route renders CSV upload page with required columns listed
- [ ] Confirm `/batch_predict` validates required columns, caps at 500 rows, processes row-by-row
- [ ] Confirm `/batch_predict` handles missing columns, wrong file type, empty file, row-level errors gracefully
- [ ] Confirm `/download_results` serves last batch results as CSV attachment
- [ ] Confirm `/dashboard` renders KPI cards + 3 Chart.js charts (score histogram, risk breakdown, attendance-vs-score scatter)
- [ ] Confirm all routes respond without server errors

---

## Phase 3 — Edge-Case Testing

- [ ] Test single prediction with boundary values (min/max for each numeric field)
- [ ] Test single prediction with missing form fields
- [ ] Test batch upload with 0 rows, 1 row, exactly 500 rows, and 501+ rows
- [ ] Test batch upload with missing required columns
- [ ] Test batch upload with invalid categorical values (not Yes/No)
- [ ] Test dashboard with empty `PREDICTIONS_STORE` (no predictions yet)
- [ ] Test dashboard with mixed risk bands
- [ ] Test model file missing at startup (expected `RuntimeError`)
- [ ] Test CSV download after batch prediction

---

## Phase 4 — Polish & Optional Enhancements

- [ ] Update `README.md` with setup, run instructions, and example usage (may link to `docs/`)
- [ ] Add separate `model/metrics.json` and `model/features.json` sidecar files (requires `docs/ARCHITECTURE.md` and `docs/SCHEMA.md` updates first)
- [ ] Add `student_id` column to dataset and prediction output schema (requires `docs/SCHEMA.md` update first)
- [ ] Add sortable/filterable student list to dashboard
- [ ] Add input range validation messages in UI matching `docs/SCHEMA.md` value ranges
- [ ] Add SHAP-based explainability alongside sklearn `feature_importances_`
- [ ] Add unit tests for `score_to_risk`, `explain_prediction`, and route handlers
- [ ] Final review against `docs/PRD.md` success criteria

---

## Notes
- Do not modify `app.py`, `train_model.py`, `generate_data.py`, `data/student_data.csv`, `model/model.joblib`, templates, or CSS without explicit discussion.
- Documentation-only changes are permitted at any time.
- When code changes, update affected `docs/` files before or immediately after (see `docs/CLAUDE.md` rule c).
- Mark each item `[x]` only when the work is done and verified.
