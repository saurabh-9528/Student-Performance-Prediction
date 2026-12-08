# CHANGELOG — Student Performance Prediction

## Unreleased

### Phase 3 — Regression-Only Model Training (complete)
- Removed RandomForestClassifier from train_model.py (FD-01)
- Train target is Final Score (regressor only)
- Added MAE to regression evaluation metrics (FD-02)
- Added derived risk-category evaluation: At-Risk precision, recall, F1, confusion matrix (FD-02)
- Implemented stratified 80/20 train-test split with temporary risk-band labels (FD-03)
- Added 30 unit tests covering score_to_risk(), train/test split, regression metrics, risk metrics, and architecture constraints
- Model artifact (model.joblib) NOT regenerated — reserved for Phase 5 coordinated release
- Flask app (app.py) NOT modified — reserved for Phase 6 coordinated update
- Added `docs/DECISIONS.md` recording founder decisions FD-01 through FD-05
- Added `docs/ML_MODEL_CARD.md` documenting model purpose, limitations, and responsible-use considerations
- Added `docs/CHANGELOG.md` recording project milestones
- Updated `README.md`: corrected risk-band notation (`60 <= score < 80`), clarified risk level derivation, renamed "Success Criteria (met)" to "Success Criteria (targets)"
- Updated `docs/PRD.md`: FR-05 regression-only per FD-01; expanded success criteria per FD-02 (R², MAE, RMSE, CV, At-Risk precision/recall, confusion matrix); updated open questions per FD-05
- Updated `docs/ARCHITECTURE.md`: regression-only training pipeline per FD-01; comprehensive evaluation metrics per FD-02; stratified 80/20 split with temporary risk-band labels per FD-03; precomputed CV split indices for RandomizedSearchCV per FD-04; corrected data flow diagrams; corrected ML Architecture Review table
- Updated `docs/CLAUDE.md`: testing/validation expectations per FD-02

### Phase 8 — Post-Activation Verification & Monitoring (in progress)
- **P8-T03 — Post-Activation Documentation Synchronization (in progress):**
  - Synchronized `README.md`, `docs/TASKS.md`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/PRD.md`, `docs/CLAUDE.md`, and `docs/ML_MODEL_CARD.md` with the verified post-activation V2 prototype state (`20261208T183906Z-04c93455-870c5601`), P8-T01 smoke-test evidence, and P8-T02 audit findings
- **P8-T02 — Post-Activation Stability & Documentation Audit (complete; PASS WITH CONDITIONS):**
  - Confirmed `model/v2/CURRENT` -> `20261208T183906Z-04c93455-870c5601`, `strict=True` load, and all protected hashes unchanged; traced initial P8-T01 exit-code-1 to PowerShell `\"` inline quoting (not application code) and cataloged pre-activation doc updates
- **P8-T01 — Controlled V2 Prototype Activation & Live Smoke Verification (complete; ACTIVATION AND SMOKE TEST PASS):**
  - Activated V2 generation `20261208T183906Z-04c93455-870c5601` via `activate_artifact_generation("model/v2", "20261208T183906Z-04c93455-870c5601")`, creating `model/v2/CURRENT` (`strict=True` post-activation load passed; V1 `model/model.joblib` untouched)
  - Started Flask locally via `create_app()` (`127.0.0.1`, `debug=False`, ephemeral in-memory `FLASK_SECRET_KEY`), passed `7/7` HTTP smoke tests (`GET /` 200, `GET /batch` 200, `POST /predict` valid JSON 200 [`79.2`, `"Average"`, 3 genuine factors], `POST /predict` invalid attendance `150%` 400, `GET /dashboard` 200, `POST /batch_predict` 200, `GET /download_results` 200), and cleanly shut down the server (production deployment and real-world validation remain NOT PERFORMED)

### Phase 7 — Documentation & Release Hygiene (complete)
- **P7-T08 / P7-T09 / P7-T10 — Push Readiness, GitHub Push & Post-Push Audit (complete):**
  - Audited remote ancestry (`1` ahead, `0` behind), pushed `83ed95fcce3515a12e542e5587556f8d545d535c` to `origin/main` (`ba347d5..83ed95f`), and verified post-push repository and artifact integrity (`POST-PUSH AUDIT PASS`; `docs/DECISIONS.md` untracked and untouched)
- **P7-T05 / P7-T06 / P7-T07 — Release Candidate Audit, Selective Staging & Commit (complete):**
  - Audited release manifest, selectively staged `31` approved files (excluding `docs/DECISIONS.md`, `model/`, `data/`), and created commit `83ed95fcce3515a12e542e5587556f8d545d535c` (`feat: complete student performance prediction V2 pipeline`)
- **P7-T01 / P7-T02 / P7-T03 / P7-T03-C1 / P7-T04 / P7-T04-C1 / C2 / C3 — Documentation & `.gitignore` Hygiene (complete):**
  - Synchronized `docs/*.md` and `README.md` with Phase 6 state, hardened `.gitignore` (`model/v2/`, `data/*.csv`, `.pytest_cache/`, `.coverage*`, `htmlcov/`, `*.log`, `*.db`, `*.sqlite*`, `.env.*`, `!.env.example`), and resolved all audit findings

### Phase 6 — Flask Integration & V2 Artifact Activation (closed with conditions — activation initially deferred, later completed in P8-T01)
- **P6-T06 — Phase 6 Final Closure Audit (complete):**
  - Formally closed Phase 6 with conditions (`PHASE 6 CLOSED WITH CONDITIONS — ACTIVATION DEFERRED`)
  - Preserved staged V2 generation `20261208T183906Z-04c93455-870c5601` with `model/v2/CURRENT` absent per Founder decision; live `CURRENT`-based Flask startup remains unverified until activation is authorized
- **P6-T05-T06 — V2 Activation Readiness Audit (complete):**
  - Read-only readiness audit of generation `20261208T183906Z-04c93455-870c5601`, `activate_artifact_generation()`, `app.py` compatibility, and `227 passed, 0 failed, 2 skipped` suite (`ACTIVATION READY WITH CONDITIONS`); no activation performed
- **P6-T04-T05D — V2 Persistence Test Isolation Correction (complete):**
  - Replaced `assert not DEFAULT_V2_ARTIFACT_ROOT.exists()` in `tests/test_training_v2_persistence.py` with `_snapshot_tree()` invariance checks so tests run independently of staged V2 artifacts (`227 passed, 0 failed, 2 skipped`)
- **P6-T04-T05C — Strict Bundle Schema Compatibility Fix (complete):**
  - Added `OPTIONAL_BUNDLE_KEYS` (`feature_importances`, `synthetic_prototype_evaluation`), `validate_feature_importances()`, and `validate_synthetic_prototype_evaluation()` in `model_artifact.py` so `strict=True` validates legitimate optional metadata while rejecting unknown keys
  - Added 32 tests in `tests/test_strict_bundle_schema.py` and strictly verified existing generation `20261208T183906Z-04c93455-870c5601` (`load_artifact_generation(..., strict=True)`)
- **P6-T04-T05B — Controlled V2 Artifact Generation (complete):**
  - Executed `train_candidate()` + `persist_v2_model(..., artifact_root="model/v2", activate=False)` producing single generation `20261208T183906Z-04c93455-870c5601` (`42,035,526` bytes) without creating `model/v2/CURRENT`
  - Identified strict-mode key rejection of `feature_importances` and `synthetic_prototype_evaluation`, resolved in P6-T04-T05C
- **P6-T04-T05A — V2 Generation & Activation Separation (complete):**
  - Added `activate=False` generation-only mode to `persist_artifact_generation()` and `persist_v2_model()` (skips `CURRENT` and retention cleanup)
  - Added explicit `activate_artifact_generation(artifact_root, generation_id)` validating strictly before atomic `CURRENT` write (without retention cleanup)
  - Added 22 tests in `tests/test_artifact_generation_activation_separation.py` (`195 passed, 2 skipped`)
- **P6-T04-T04 — Controlled Candidate Training & Evaluation (complete):**
  - Executed in-memory `train_candidate(data_path="data/student_data.csv", data_source="synthetic")` (`persisted=False`): Test `R² = 0.872179` (`>= 0.70` synthetic prototype threshold), `RMSE = 3.529786`, `MAE = 2.805014`, CV `R² = 0.868640 ± 0.011166`, CV `RMSE = 3.591003 ± 0.166368`, CV `MAE = 2.865910 ± 0.147103`, At-Risk Precision `0.864286`, Recall `0.765823`, F1 `0.812081`, Train `R² = 0.9669` (generalization gap `~0.0947`)
- **P6-T04-T03 — Training/Persistence Separation (complete):**
  - Separated non-persisting `train_candidate()` from explicit `persist_v2_model()` in `train_model.py`
  - Added `main()` CLI (`argparse`) defaulting to `--mode candidate` (requiring explicit `--mode persist` to write a V2 generation)
  - Added 2 tests in `tests/test_training_v2_persistence.py` (173 passed, 2 skipped on unprivileged Windows symlink creation); no real training or V2 activation executed
- **P6-T04-T02 — V2 Persistence Integration (complete):**
  - Integrated `train_model.py` with `model_artifact.persist_artifact_generation()` via `persist_v2_model()` targeting `DEFAULT_V2_ARTIFACT_ROOT` (`<project_root>/model/v2/`)
  - Added `_guard_against_legacy_v1_overwrite()` to prevent overwriting `model/model.joblib`
  - Added `evaluate_synthetic_prototype_policy()` recording Decision B's `R² >= 0.70` synthetic prototype target (`real_world_valid: False`)
  - Added 6 tests in `tests/test_training_v2_persistence.py` (171 passed, 2 skipped on unprivileged Windows symlink creation); no real training or V2 activation executed
- **P6-T04-T01 — Training & Artifact Readiness Audit (complete):**
  - Completed read-only readiness audit of `train_model.py`, `model_artifact.py`, `app.py`, and `data/student_data.csv`
- **P6-T03-C2 — Feature Explanation Integrity Correction (complete):**
  - Replaced artificial uniform `[1.0]` fallback in `_resolve_feature_importances()` with `_validate_feature_importances()` (requiring finite, non-negative, positive-sum weights matching `all_feature_names`)
  - Updated `explain_prediction()` and `templates/result.html` to report `"Feature-level explanations are currently unavailable for this model."` when importances are missing or invalid, without claiming top contributing factors
  - Added 13 tests in `tests/test_feature_explanation_integrity.py` (165 passed, 2 skipped on unprivileged Windows symlink creation)
- **P6-T03 — Strict Input Validation & Template Defect Fixes (complete):**
  - Added centralized `validate_prediction_input()` and `InputValidationError` in `app.py` enforcing required fields, non-boolean finite numeric bounds (`docs/SCHEMA.md` Section 4), and exact `Yes`/`No` categoricals for both `/predict` and `/batch_predict`
  - Rejected empty CSV uploads in `/batch_predict` and prevented invalid inputs/rows from reaching `regressor.predict()` or `predictions_store`
  - Fixed invalid Jinja2 `? :` ternary syntax in `templates/result.html` and unsafe float formatting on `"Error"` batch rows in `templates/batch.html`
  - Added 22 tests in `tests/test_flask_validation_and_templates.py` (153 passed, 2 skipped on unprivileged Windows symlink creation)
- **P6-T02 — Flask V2 Loading & Application Factory (complete):**
  - Refactored `app.py` into `create_app(config=None)` application factory; module import no longer loads models or checks `FLASK_SECRET_KEY`
  - Integrated `model_artifact.load_artifact_generation()` with default root `<project_root>/model/v2/`, fail-closed startup, and no silent fallback to legacy `model/model.joblib`
  - Removed `classifier` dependency from `app.py`; risk derived solely via `score_to_risk()`; per-instance `predictions_store` and model metadata isolated in `app.extensions["model_state"]`
  - Added 9 tests in `tests/test_flask_v2_loading.py` (131 passed, 2 skipped on unprivileged Windows symlink creation)
  - Strict input validation / template fixes (P6-T03) and V2 artifact generation / activation (P6-T04) remain pending founder approval
- **P6-T01 — Flask V2 Integration Compatibility Audit (complete):**
  - Completed read-only compatibility audit of `app.py` against `model_artifact.py` V2 contracts

### Phase 5 — Model Artifact Versioning (complete)
- **P5-T06 — Documentation & Final Audit (complete):**
  - Conducted cross-document consistency audit across `README.md`, `docs/PRD.md`, `docs/ARCHITECTURE.md`, `docs/TASKS.md`, `docs/CHANGELOG.md`, `docs/ML_MODEL_CARD.md`, and `docs/CLAUDE.md`
  - Corrected stale Phase 2B/pre-Phase-4 text in `docs/TASKS.md`, `docs/ARCHITECTURE.md`, `docs/ML_MODEL_CARD.md`, `docs/PRD.md`, and `docs/CLAUDE.md`
  - Verified FD-01 through FD-05 compliance, FD-06 unapproved status, protected-file SHA-256 invariance, and full pytest suite (`122 passed, 2 skipped`)
  - Corrected P5-T06 requirements traceability statuses for `NFR-Privacy` and `FR-06` to `PARTIAL` (awaiting runtime/logging tests for `app.py` and execution-based tests for `generate_data.py`, while preserving synthetic-data limitations)
- **P5-T05 — Automated Testing & Quality Assurance (complete):**
  - Conducted cross-phase test quality audit across all Phase 3, Phase 4, and Phase 5 test modules
  - Added `tests/test_artifact_integration.py` (6 tests) covering the full end-to-end V2 artifact lifecycle (`build` → `serialize` → `persist` → `verify` → `load` → `predict` → `corrupt` → `recover` → `retain`), invalid `confusion_matrix` shapes/types, boolean/out-of-range metric rejection, and import-time zero-side-effect verification
  - Updated `docs/ARCHITECTURE.md` Section 16 (Testing Architecture) to reflect the implemented Phase 3–5 test suite, isolation rules, Windows symlink skips, and absence of `coverage`/`pytest-cov`
  - Verified 122 passed, 2 skipped (unprivileged Windows symlink creation) with all protected files unchanged
- **P5-T04 — Artifact Validation & Loading Safeguards (complete):**
  - Implemented `load_artifact_generation()` and `_verify_generation_dir_and_read()` in `model_artifact.py` with `strict` validation support
  - Enforces pre-deserialization generation ID, path containment, symlink, manifest schema (`2.0.0`), byte-size, and SHA-256 checks before `joblib.load(io.BytesIO(artifact_bytes))`, followed by `validate_v2_bundle()` and `verify_bundle_manifest_consistency()`
  - Rejects legacy v1 bundles (`classifier` key), wraps deserialization errors in `ArtifactValidationError`, and never silently falls back on integrity failure
  - Added 15 execution-based tests in `tests/test_artifact_loading.py` (116 passed, 2 skipped on unprivileged Windows symlink creation)
- **P5-T03-C1 — Artifact Path Safety and Crash-Recovery Corrections (complete):**
  - Added `validate_artifact_filename()` restricting `artifact_filename` strictly to `"model.joblib"` (rejecting `..`, separators, drive paths, absolute paths, and unexpected names)
  - Added symlink rejection and `resolve().is_relative_to()` path-containment checks in `_verify_generation_dir()`
  - Added 8-hex random suffix in `generate_model_version()` to prevent same-second generation ID collisions
  - Added 12 tests in `tests/test_artifact_persistence.py` covering filename traversal, symlink escape, same-second uniqueness, existing-generation collision, post-rename/pre-`CURRENT` crash recovery, and retention with missing/malformed `CURRENT` (102 passed, 1 skipped on unprivileged Windows symlink creation)
- **P5-T03 — Integrity and Atomic Persistence (complete):**
  - Implemented `serialize_bundle()`, `persist_artifact_generation()`, `verify_artifact_generation()`, `recover_previous_generation()`, and `enforce_retention_policy()` in `model_artifact.py`
  - Generation-based layout (`<artifact_root>/CURRENT` + `<artifact_root>/generations/<gen_id>/`) with staging verification before publication, pre-deserialization SHA-256/size verification, bounded retention (`max_generations=3`), and fallback recovery
  - Added 10 unit/crash-safety tests in `tests/test_artifact_persistence.py` (91 total tests passing)
  - Legacy `model/model.joblib` and `app.py` remain untouched; verified artifact loading for inference deferred to P5-T04
- **P5-T02 — Metadata and Manifest Generation (complete):**
  - Implemented `generate_utc_timestamp()`, `generate_model_version()`, `collect_environment_metadata()`, `compute_sha256_bytes()`, `build_dataset_provenance()`, `build_v2_bundle()`, `build_manifest()`, and `verify_bundle_manifest_consistency()` in `model_artifact.py`
  - Integrated `build_dataset_provenance()` and `build_v2_bundle()` into `train_model.py` (in-memory V2 bundle construction; no real training or active artifact replacement)
  - Added 21 unit tests in `tests/test_artifact_metadata.py` (81 total tests passing)
  - Atomic persistence, `model/model_manifest.json` file writing, backup/rollback, and load-time verification remain deferred to P5-T03 and P5-T04
- **P5-T01 — Model Artifact Schema Design & Contract (complete):**
  - Added `model_artifact.py` defining formal v2 regression-only artifact contract (`SCHEMA_VERSION = "2.0.0"`), distinct from per-model `model_version`
  - Defined required bundle keys (model info, feature schema, training config, FD-05 dataset provenance, environment versions, regression/CV metrics, derived risk metrics) and manifest contract (`model/model_manifest.json`, generation deferred to P5-T02)
  - Added validation rules (`validate_v2_bundle`, `validate_manifest`, `identify_bundle_version`) and explicit legacy v1 (`1.0.0`) vs. v2 (`2.0.0`) distinction
  - Added 12 unit tests in `tests/test_artifact_schema.py` (60 total tests passing)

### Phase 4 — Cross-Validation and RandomizedSearchCV (complete)
- Added RandomizedSearchCV with precomputed stratified CV splits (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `KFold` fallback when any training risk band has < 5 samples) (FD-03, FD-04)
- Primary scoring metric: `neg_root_mean_squared_error` (`refit="rmse"`); also reports R² and MAE (`neg_mean_absolute_error`), with `n_jobs=-1` and `random_state=42`
- Added CV metrics reporting (mean and std across 5 folds; negative RMSE/MAE converted to positive, negative R² preserved)
- Best estimator (`best_estimator_`) evaluated on untouched held-out test set after model selection
- Fixed `preprocessor` definition ordering, removed duplicate `random_search.fit()` block, and fixed binary one-vs-rest `At-Risk` precision/recall/F1 computation in `train_model.py`
- Added 18 Phase 4-specific unit tests in `tests/test_cross_validation.py` exercising `train_model.py` with mocked `RandomizedSearchCV` and `joblib.dump` (48 total tests passing: 30 Phase 3 + 18 Phase 4)
- Model artifact (`model/model.joblib`) and `app.py` NOT modified — reserved for Phase 5 (Model Artifact Versioning) and Phase 6 (Flask Integration) coordinated updates
- Preserved FD-01 through FD-05, kept FD-06 unapproved, and preserved synthetic-data validity limitation and `app.py`/`model.joblib` compatibility risk documentation

### Phase 1 — Documentation Corrections (Completed)
- Corrected Flask secret key documentation (hardcoded → `FLASK_SECRET_KEY` environment variable)
- Corrected configuration documentation (environment variable usage)
- Corrected ML prediction flow documentation (classifier output overwritten by `score_to_risk()`)
- Corrected explainability documentation (global feature importance, not local attribution; SHAP/LIME not implemented)
- Corrected model evaluation documentation (80/20 train/test split, random_state=42, no separate validation set, no cross-validation)
- Corrected model persistence documentation (model bundle contents, no versioning)
- Corrected development server documentation (Flask built-in, not production-ready)
- Corrected README claims (removed "pass/fail", "demographic inputs", "personalized recommendations", unverified metric values, incorrect Python/scikit-learn versions)

## Phase 0 — Documentation Baseline (Completed)
- Created `docs/` folder with PRD.md, ARCHITECTURE.md, SCHEMA.md, CLAUDE.md, TASKS.md
- Moved all `.md` files into `docs/`
- Updated all internal cross-references to point to `docs/...`

## ML-01 — Read-Only ML Architecture Audit (Completed)
- Comprehensive audit of ML architecture, dataset, training pipeline, regression/classification, risk thresholds, explainability, model lifecycle, application integration, testing, and monitoring
- Risk register with 8 identified issues (ID-01 through ID-08, with ID-10 removed as duplicate of ID-02)

## Phase 2A — Architecture Reconciliation (Completed)
- Git preflight reconciliation (local main and origin/main at identical commit ba347d5)
- Regression-only stratification design with corrected sample-count requirements
- Prediction target temporal definition (concurrent synthetic prototype; future temporal prediction unverified)
- Data leakage claim precision (preprocessing leakage confirmed prevented; other leakage types unverified)
- Monitoring evidence (confirmed absent after source inspection)
- CV integration clarification (precomputed stratified split indices for RandomizedSearchCV)

## Initial Commit
- `ba347d5` — Initial commit: Student Performance Prediction System
