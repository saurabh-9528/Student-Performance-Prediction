# TASKS — Student Performance Prediction

## Status
- **Phase 5 — Model Artifact Versioning:** `COMPLETE` (accepted by Founder).
- **Phase 6 — Flask Integration & V2 Artifact Activation:** `CLOSED WITH CONDITIONS` (initial V2 activation was deferred at Phase 6 closure, then executed in `P8-T01`).
- **Phase 7 — Documentation & Release Hygiene:** `COMPLETE` (`P7-T01` through `P7-T10`; commit `83ed95fcce3515a12e542e5587556f8d545d535c` pushed to `origin/main`).
- **Phase 8 — Post-Activation Verification & Monitoring:** `IN PROGRESS` (`P8-T01` `ACTIVATION AND SMOKE TEST PASS`; `P8-T02` `PASS WITH CONDITIONS`; `P8-T03` `COMPLETE`; `P8-T04` `COMPLETE`; `P8-T05` `IN PROGRESS` — final documentation and release-readiness review awaiting formal acceptance).
- **Active V2 Prototype State:** `model/v2/CURRENT` exists and points to `20261208T183906Z-04c93455-870c5601` (sole V2 generation; `strict=True` load verified). Legacy `model/model.joblib` (V1) remains preserved untouched. Local prototype activation is **not** production deployment or real-world validation.

---

## Phase 0 — Documentation Baseline (complete)

- [x] Create `docs/` folder and move all `.md` files into it
- [x] `docs/PRD.md` — problem statement, user personas, functional/non-functional requirements, risk-band thresholds, 500-row CSV batch rules, success criteria
- [x] `docs/ARCHITECTURE.md` — system design, folder structure, data flow diagrams, Flask routes, ML pipeline, error handling
- [x] `docs/SCHEMA.md` — dataset schema, feature types, valid ranges, preprocessing rules, JSON request/response payload schemas
- [x] `docs/CLAUDE.md` — strict coding rules, directory conventions referencing `docs/`, validation standards, never-skip-documentation rule
- [x] `docs/TASKS.md` — this task list
- [x] Update all internal cross-references to point to `docs/...`
- [ ] Wait for explicit user approval of all `docs/` files before implementing code

---

## Phase 1 — Documentation Consistency Correction (complete)

- [x] Correct Flask secret key documentation (hardcoded → `FLASK_SECRET_KEY` environment variable)
- [x] Correct configuration documentation (environment variable usage)
- [x] Correct ML prediction flow documentation (classifier output overwritten by `score_to_risk()`)
- [x] Correct explainability documentation (global feature importance, not local attribution; SHAP/LIME not implemented)
- [x] Correct model evaluation documentation (80/20 train/test split, random_state=42, no separate validation set, no cross-validation)
- [x] Correct model persistence documentation (model bundle contents, no versioning)
- [x] Correct development server documentation (Flask built-in, not production-ready)
- [x] Correct README claims (removed "pass/fail", "demographic inputs", "personalized recommendations", unverified metric values, incorrect Python/scikit-learn versions)

---

## ML-01 — Read-Only ML Architecture Audit (complete)

- [x] Dataset quality audit — synthetic data, no real data source, target leakage unverified
- [x] ML training pipeline audit — preprocessing, train/test split, model configuration, model selection
- [x] Regression model quality audit — R², RMSE, MAE availability, residual analysis
- [x] Classification and at-risk detection audit — classifier inference overwritten, accuracy-only metrics
- [x] Risk threshold and prediction reliability audit — score thresholds, boundary conditions
- [x] Explainability audit — global feature importance, not local attribution, SHAP/LIME not implemented
- [x] Model artifact and lifecycle audit — serialization, versioning, integrity, rollback
- [x] Prediction and application integration audit — routes, input validation, batch processing
- [x] Testing and monitoring audit — no tests, no monitoring, no drift detection
- [x] Security and educational reliability considerations — synthetic data limitations, false negative risk

---

## Founder Decisions FD-01 to FD-05 (approved)

- [x] FD-01: Regression-based risk classification (`RandomForestRegressor` only; risk from `score_to_risk()`)
- [x] FD-02: Comprehensive evaluation framework (R², MAE, RMSE, CV, actual-vs-predicted, At-Risk precision/recall, confusion matrix)
- [x] FD-03: Stratified 80/20 split and 5-Fold CV (temporary risk-band labels, precomputed CV splits)
- [x] FD-04: RandomizedSearchCV (`neg_root_mean_squared_error` primary, training data only, precomputed `cv_splits`)
- [x] FD-05: Hybrid dataset strategy (synthetic for dev, real for validation, never combine without validation)
- [ ] FD-06: NOT approved — do not introduce or represent

---

## Phase 2A — Architecture Reconciliation (complete)

- [x] Git preflight reconciliation (local main and origin/main at identical commit ba347d5)
- [x] Regression-only stratification design with corrected sample-count requirements (≥2 per band for split, ≥5 per band for CV)
- [x] Prediction target temporal definition (concurrent synthetic prototype; future temporal prediction unverified)
- [x] Data leakage claim precision (preprocessing leakage confirmed prevented; other types unverified)
- [x] Monitoring evidence (confirmed absent after source inspection)
- [x] CV integration clarification (precomputed stratified split indices for RandomizedSearchCV)

---

## Phase 2B — Documentation Finalization & Architecture Baseline (complete)

- [x] `docs/DECISIONS.md` — FD-01 through FD-05 recorded
- [x] `docs/ML_MODEL_CARD.md` — model purpose, limitations, responsible-use considerations
- [x] `docs/CHANGELOG.md` — project milestones
- [x] `README.md` — corrected risk-band notation, risk level derivation, success criteria targets
- [x] `docs/PRD.md` — FR-05 regression-only, expanded success criteria per FD-02, dataset strategy per FD-05
- [x] `docs/ARCHITECTURE.md` — regression-only pipeline, FD-02/03/04, corrected data flow diagrams, ML review table
- [x] `docs/CLAUDE.md` — testing/validation expectations per FD-02
- [x] Cross-document consistency audit (Section 8 requirements)
- [x] Await explicit user approval before any code implementation

---

## Implementation Phases

- [x] Phase 3 — Data Validation & Model Training (regression-only per FD-01) — complete
  - [x] Remove RandomForestClassifier from training pipeline
  - [ ] Run train_model.py (blocked: model.joblib artifact update reserved for Phase 5 coordination)
  - [x] Add MAE and derived risk-category evaluation metrics
  - [x] Implement stratified 80/20 train-test split with temporary risk-band labels
  - [x] Phase 3 unit tests created and passing (30 tests)
- [x] Phase 4 — Cross-Validation and RandomizedSearchCV (per FD-02 to FD-04) — complete
  - [x] Add RandomizedSearchCV with precomputed CV splits (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `KFold` fallback when any training band has < 5 samples)
  - [x] Add multi-metric scoring (`neg_root_mean_squared_error`, `r2`, `neg_mean_absolute_error`) with `refit="rmse"`, `n_jobs=-1`, `random_state=42`
  - [x] Add CV metrics reporting (mean and std across 5 folds; negative RMSE/MAE converted to positive, negative R² preserved)
  - [x] Add best estimator evaluation on held-out test set after model selection (separate from CV)
  - [x] Add 18 Phase 4 unit tests in `tests/test_cross_validation.py` exercising `train_model.py` (48 total tests passing: 30 Phase 3 + 18 Phase 4; `model/model.joblib` untouched)
- [x] Phase 5 — Model Artifact Versioning (complete; accepted by founder)
  - [x] P5-T01 — Model Artifact Schema Design & Contract (`model_artifact.py`, `schema_version = "2.0.0"`, bundle/manifest contracts, legacy v1 vs. v2 distinction, 12 tests in `tests/test_artifact_schema.py`)
  - [x] P5-T02 — Metadata and Manifest Generation (`build_v2_bundle`, `build_dataset_provenance`, `build_manifest`, `verify_bundle_manifest_consistency`, `train_model.py` V2 bundle construction, 21 tests in `tests/test_artifact_metadata.py`; no filesystem manifest persistence yet)
  - [x] P5-T03 — Integrity and Atomic Persistence (`serialize_bundle`, `persist_artifact_generation`, `verify_artifact_generation`, `recover_previous_generation`, `enforce_retention_policy`, `validate_artifact_filename`, path-containment & symlink guards, unique `model_version` suffix in `model_artifact.py`; 22 tests in `tests/test_artifact_persistence.py`; single-writer assumption; legacy `model/model.joblib` untouched)
  - [x] P5-T04 — Artifact Validation & Loading Safeguards (`load_artifact_generation` in `model_artifact.py`, pre-deserialization SHA-256/size/path/symlink verification, post-deserialization V2 & manifest-consistency checks, legacy v1 rejection; 15 tests in `tests/test_artifact_loading.py`; legacy `model/model.joblib` and `app.py` untouched)
  - [x] P5-T05 — Automated Testing & Quality Assurance (cross-phase QA audit, end-to-end artifact lifecycle integration & negative edge-case tests in `tests/test_artifact_integration.py`; 122 passed, 2 skipped on unprivileged Windows symlinks; `coverage`/`pytest-cov` not installed)
  - [x] P5-T06 — Documentation & Final Audit (consistency audit across PRD, Architecture, Model Card, Tasks, Changelog, CLAUDE.md; accepted by founder)
- [x] Phase 6 — Flask Integration & V2 Artifact Activation (`CLOSED WITH CONDITIONS — ACTIVATION DEFERRED`)
  - [x] P6-T01 — Flask V2 Integration Compatibility Audit (complete)
  - [x] P6-T02 — Flask V2 Loading & Application Factory (`create_app(config=None)` in `app.py`, `DEFAULT_V2_ARTIFACT_ROOT = model/v2/`, `load_artifact_generation()`, `classifier` removed, per-instance `app.extensions["model_state"]`, 9 tests in `tests/test_flask_v2_loading.py`; legacy `model/model.joblib` preserved)
  - [x] P6-T03 — Strict Input Validation & Template Defect Fixes (centralized `validate_prediction_input()` in `app.py`, `templates/result.html` & `templates/batch.html` Jinja2 fixes, empty CSV rejection, 21 tests in `tests/test_flask_validation_and_templates.py`)
  - [x] P6-T03-C2 — Feature Explanation Integrity Correction (validated genuine bundle/regressor `feature_importances`, removed artificial uniform `[1.0]` fallback, honest JSON/HTML unavailability state, 13 tests in `tests/test_feature_explanation_integrity.py`)
  - [x] P6-T04-T01 — Training & Artifact Readiness Audit (complete; `READY WITH CONDITIONS`)
  - [x] P6-T04-T02 — V2 Persistence Integration (`train_model.py` wired to `persist_artifact_generation()` targeting `model/v2/`, `_guard_against_legacy_v1_overwrite()`, Decision B `R² >= 0.70` synthetic prototype policy, 6 tests in `tests/test_training_v2_persistence.py`)
  - [x] P6-T04-T03 — Training/Persistence Separation (`train_candidate()`, `persist_v2_model()`, `main()` CLI defaulting to `--mode candidate`, 2 new tests in `tests/test_training_v2_persistence.py`)
  - [x] P6-T04-T04 — Controlled Candidate Training & Evaluation (in-memory candidate run on synthetic `data/student_data.csv`: Test `R² = 0.872179`, `RMSE = 3.529786`, `MAE = 2.805014`, CV `R² = 0.868640 ± 0.011166`, At-Risk recall `0.765823`, Train `R² = 0.9669`)
  - [x] P6-T04-T05A — V2 Generation & Activation Separation (`activate=False` generation-only mode on `persist_artifact_generation()` / `persist_v2_model()`, explicit `activate_artifact_generation()`, retention cleanup excluded from generation-only & activation paths; 22 tests in `tests/test_artifact_generation_activation_separation.py`)
  - [x] P6-T04-T05B — Controlled V2 Artifact Generation (persisted single generation `20261208T183906Z-04c93455-870c5601` via `activate=False` without `CURRENT`; identified `strict=True` schema mismatch)
  - [x] P6-T04-T05C — Strict Bundle Schema Compatibility Fix (`OPTIONAL_BUNDLE_KEYS` + `validate_feature_importances()` + `validate_synthetic_prototype_evaluation()` in `model_artifact.py`; 32 tests in `tests/test_strict_bundle_schema.py`; `20261208T183906Z-04c93455-870c5601` passed `strict=True` load)
  - [x] P6-T04-T05D — V2 Persistence Test Isolation Correction (`_snapshot_tree()` isolation in `tests/test_training_v2_persistence.py`; `227 passed, 0 failed, 2 skipped` full suite)
  - [x] P6-T05-T06 — V2 Activation Readiness Audit (`ACTIVATION READY WITH CONDITIONS`)
  - [x] P6-T06 — Phase 6 Final Closure Audit (`CLOSED WITH CONDITIONS`; activation initially deferred at Phase 6 close and later completed in `P8-T01`)
- [x] Phase 7 — Documentation & Release Hygiene (`COMPLETE`, `P7-T01`–`P7-T10`)
  - [x] P7-T01 — Documentation Synchronization Audit
  - [x] P7-T02 — Controlled Documentation Corrections
  - [x] P7-T03 / P7-T03-C1 — Documentation Integrity Audit & Minor Corrections
  - [x] P7-T04 / P7-T04-C1 / C2 / C3 — Release Readiness Audit, `.gitignore` Hardening & `README.md` Synchronization
  - [x] P7-T05 / P7-T06 / P7-T07 / P7-T08 / P7-T09 / P7-T10 — Release Candidate Audit, Selective Staging (31 files), Commit (`83ed95f`), Push to `origin/main`, & Post-Push Audit
- [ ] Phase 8 — Post-Activation Verification & Monitoring (`IN PROGRESS`)
  - [x] P8-T01 — Controlled V2 Prototype Activation & Live Smoke Verification (`ACTIVATION AND SMOKE TEST PASS`; `model/v2/CURRENT` -> `20261208T183906Z-04c93455-870c5601`; `7/7` local HTTP smoke tests passed on `127.0.0.1` with `debug=False`)
  - [x] P8-T02 — Post-Activation Stability & Documentation Audit (`PASS WITH CONDITIONS`; initial P8-T01 exit-code-1 traced to PowerShell `\"` inline quoting, not app code)
  - [x] P8-T03 — Post-Activation Documentation Synchronization (COMPLETE)
  - [x] P8-T04 — Post-Documentation Integrity & Cross-Reference Audit — COMPLETE (initial P8-T04 audit execution exited with code 1 [precise cause not established in the supplied report]; subsequent audit execution completed and returned `PASS` with zero critical, high, medium, or low severity documentation defects and two informational observations: P8-T03 awaiting Founder acceptance at audit time, and historical Phase 5 `model/model_manifest.json` references retained as historical records)
  - [ ] Model monitoring, drift detection, and multi-generation rollback validation (deferred)
  - [ ] FD-05 real labeled student data collection, consent/privacy review, and real-world validation (deferred; pending Founder authorization)

---

## Notes
- Do not modify `backend/app.py`, `scripts/generate_data.py`, `data/student_data.csv`, `model/model.joblib`, `frontend/templates/`, or `frontend/static/css/` without explicit discussion.
- Documentation-only changes are permitted at any time.
- When code changes, update affected `docs/` files before or immediately after (see `docs/CLAUDE.md` rule c).
- Mark each item `[x]` only when the work is done and verified.
- Founder decisions FD-01 to FD-05 are approved and must not be changed without re-approval.
- FD-06 is NOT approved.
- Synthetic-data validity limitation: `data/student_data.csv` is synthetically generated and cannot establish real-world predictive validity (FD-05).
- Active V2 prototype state: `model/v2/CURRENT` points to `20261208T183906Z-04c93455-870c5601` (sole V2 generation; `strict=True` verified; `7/7` P8-T01 local HTTP smoke tests passed), legacy `model/model.joblib` remains preserved, and production deployment / real-world validation are NOT performed.
