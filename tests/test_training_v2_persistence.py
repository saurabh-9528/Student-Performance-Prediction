"""Unit tests for Phase 6 Task P6-T04-T02 V2 persistence integration in train_model.py.

Uses dummy bundles/estimators and tmp_path; never runs RandomizedSearchCV
training, never creates model/v2/ in the project root, and never modifies model/model.joblib.
"""

import hashlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from backend.model_artifact import (
    ArtifactValidationError,
    build_dataset_provenance,
    build_v2_bundle,
    load_artifact_generation,
    validate_manifest,
)
from backend import train_model
from backend.train_model import (
    CATEGORICAL_FEATURES,
    DEFAULT_V2_ARTIFACT_ROOT,
    LEGACY_V1_MODEL_PATH,
    NUMERIC_FEATURES,
    SYNTHETIC_PROTOTYPE_R2_THRESHOLD,
    TARGET_REGRESSOR,
    evaluate_synthetic_prototype_policy,
    persist_v2_model,
)


class _PicklableDummyRegressor(BaseEstimator):
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return [75.0] * len(X)


def _make_dummy_v2_bundle(r2=0.85):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n80,80\n",
        dataset_rows=1,
        dataset_identifier="dummy_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": r2,
        "rmse": 3.5,
        "mae": 2.7,
        "cv_rmse_mean": 3.6,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.83,
        "cv_r2_std": 0.03,
        "cv_mae_mean": 2.8,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.9,
        "at_risk_recall": 0.85,
        "at_risk_f1": 0.87,
        "confusion_matrix": [[10, 1, 0], [1, 20, 1], [0, 1, 16]],
    }
    bundle = build_v2_bundle(
        regressor=_PicklableDummyRegressor(),
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        all_feature_names=NUMERIC_FEATURES
        + [
            "Extracurricular Activities_No",
            "Extracurricular Activities_Yes",
            "Internet Access at Home_No",
            "Internet Access at Home_Yes",
        ],
        feature_importances=[0.4, 0.2, 0.2, 0.1, 0.05, 0.01, 0.01, 0.01, 0.02],
        target_name=TARGET_REGRESSOR,
        random_state=42,
        best_params={"regressor__n_estimators": 100},
        provenance=prov,
        metrics=metrics,
        created_at_utc="2026-12-08T12:00:00Z",
        model_version="gen-p6-t04-t02",
    )
    bundle["synthetic_prototype_evaluation"] = evaluate_synthetic_prototype_policy(bundle)
    return bundle


def _snapshot_tree(root: Path):
    """Return a deterministic snapshot of files under root, or None if root is absent."""
    if not root.exists():
        return None
    snapshot = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            snapshot[str(path.relative_to(root))] = (
                len(data),
                hashlib.sha256(data).hexdigest(),
            )
    return snapshot


def test_import_train_model_does_not_train_or_write():
    """1, 11, 12. Importing train_model does not trigger training or write to model/v2/."""
    before_hash = hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest()
    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", "from backend import train_model"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2
    assert hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest() == before_hash


def test_persist_v2_model_uses_default_v2_root_and_never_v1(tmp_path):
    """2, 3. Default destination is DEFAULT_V2_ARTIFACT_ROOT; V1 legacy path is rejected."""
    assert DEFAULT_V2_ARTIFACT_ROOT == Path(train_model.__file__).resolve().parent.parent / "model" / "v2"
    assert DEFAULT_V2_ARTIFACT_ROOT != LEGACY_V1_MODEL_PATH

    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    bundle = _make_dummy_v2_bundle()
    with patch.object(train_model, "persist_artifact_generation", return_value={"generation_id": "g", "generation_dir": "d"}) as mock_persist:
        persist_v2_model(bundle)
        mock_persist.assert_called_once_with(bundle, DEFAULT_V2_ARTIFACT_ROOT, max_generations=3)

    with pytest.raises(ValueError, match="legacy V1"):
        persist_v2_model(bundle, artifact_root=LEGACY_V1_MODEL_PATH)
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2


def test_persist_v2_model_failure_propagates_without_fallback(tmp_path):
    """4, 6, 12. Persistence failure raises cleanly with no fallback to V1 or elsewhere."""
    before_hash = hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest()
    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    bundle = _make_dummy_v2_bundle()
    isolated_root = tmp_path / "v2_fail"

    with patch.object(train_model, "persist_artifact_generation", side_effect=OSError("disk error")):
        with pytest.raises(OSError, match="disk error"):
            persist_v2_model(bundle, artifact_root=isolated_root)

    assert not isolated_root.exists()
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2
    assert hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest() == before_hash


def test_persist_v2_model_rejects_invalid_and_missing_metric_bundles(tmp_path):
    """5, 10. Invalid bundles and bundles with missing metrics are rejected before persistence."""
    bundle = _make_dummy_v2_bundle()
    del bundle["mae"]

    with patch.object(train_model, "persist_artifact_generation") as mock_persist:
        with pytest.raises(ArtifactValidationError, match="Missing required bundle keys"):
            persist_v2_model(bundle, artifact_root=tmp_path)
        mock_persist.assert_not_called()


def test_persist_v2_model_roundtrip_manifest_and_synthetic_policy(tmp_path):
    """8, 9. Persisted bundle/manifest metadata and Decision B synthetic threshold match."""
    bundle_pass = _make_dummy_v2_bundle(r2=0.70)
    assert bundle_pass["synthetic_prototype_evaluation"] == {
        "r2_threshold": SYNTHETIC_PROTOTYPE_R2_THRESHOLD,
        "r2_actual": 0.70,
        "passed": True,
        "real_world_valid": False,
        "data_source": "synthetic",
    }

    bundle_fail = _make_dummy_v2_bundle(r2=0.69)
    assert bundle_fail["synthetic_prototype_evaluation"]["passed"] is False
    assert bundle_fail["synthetic_prototype_evaluation"]["real_world_valid"] is False

    res = persist_v2_model(bundle_pass, artifact_root=tmp_path)
    validate_manifest(res["manifest"])
    loaded = load_artifact_generation(tmp_path)
    assert loaded["bundle"]["synthetic_prototype_evaluation"]["passed"] is True
    assert loaded["manifest"]["metrics"]["r2"] == 0.70


def test_train_model_calls_persist_v2_model_and_preserves_return_contract(tmp_path):
    """2, 7. train_model() persists via persist_v2_model when model_path is None and returns V2 bundle."""
    rng = np.random.default_rng(42)
    scores = [50.0] * 10 + [70.0] * 10 + [90.0] * 10
    n = len(scores)
    df = pd.DataFrame({
        "Attendance Percentage": rng.uniform(50, 100, n),
        "Study Hours per Week": rng.uniform(2, 30, n),
        "Previous Exam Score": rng.uniform(40, 100, n),
        "Assignments Completed (%)": rng.uniform(40, 100, n),
        "Sleep Hours per Night": rng.uniform(5, 9, n),
        "Extracurricular Activities": rng.choice(["Yes", "No"], n),
        "Internet Access at Home": rng.choice(["Yes", "No"], n),
        TARGET_REGRESSOR: scores,
    })
    csv_path = tmp_path / "train.csv"
    df.to_csv(csv_path, index=False)

    class _FakeSearch:
        def __init__(self, **kwargs):
            self.estimator = kwargs["estimator"]

        def fit(self, X, y):
            # Fit only preprocessor + dummy regressor (no RandomizedSearchCV fitting)
            pre = self.estimator.named_steps["preprocessor"]
            pipe = Pipeline([
                ("preprocessor", pre),
                ("regressor", _PicklableDummyRegressor()),
            ])
            pipe.fit(X, y)
            self.best_estimator_ = pipe
            self.best_params_ = {"regressor__n_estimators": 100}
            self.best_score_ = -5.0
            self.best_index_ = 0
            self.cv_results_ = {
                "mean_test_rmse": np.array([-5.0]),
                "std_test_rmse": np.array([0.2]),
                "mean_test_r2": np.array([0.85]),
                "std_test_r2": np.array([0.02]),
                "mean_test_mae": np.array([-4.0]),
                "std_test_mae": np.array([0.1]),
            }
            return self

    # _PicklableDummyRegressor doesn't have feature_importances_, so supply a tiny mock attribute
    _PicklableDummyRegressor.feature_importances_ = np.array([0.1] * 9)
    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    v2_root = tmp_path / "v2_out"
    with patch.object(train_model, "RandomizedSearchCV", _FakeSearch):
        returned = train_model.train_model(data_path=str(csv_path), artifact_root=str(v2_root))

    assert "synthetic_prototype_evaluation" in returned
    loaded = load_artifact_generation(v2_root)
    assert loaded["generation_id"] == returned["model_version"]
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2


def _make_fake_search_cls():
    class _FakeSearch:
        def __init__(self, **kwargs):
            self.estimator = kwargs["estimator"]

        def fit(self, X, y):
            pre = self.estimator.named_steps["preprocessor"]
            pipe = Pipeline([
                ("preprocessor", pre),
                ("regressor", _PicklableDummyRegressor()),
            ])
            pipe.fit(X, y)
            self.best_estimator_ = pipe
            self.best_params_ = {"regressor__n_estimators": 100}
            self.best_score_ = -5.0
            self.best_index_ = 0
            self.cv_results_ = {
                "mean_test_rmse": np.array([-5.0]),
                "std_test_rmse": np.array([0.2]),
                "mean_test_r2": np.array([0.85]),
                "std_test_r2": np.array([0.02]),
                "mean_test_mae": np.array([-4.0]),
                "std_test_mae": np.array([0.1]),
            }
            return self

    return _FakeSearch


def _write_dummy_csv(tmp_path):
    rng = np.random.default_rng(42)
    scores = [50.0] * 10 + [70.0] * 10 + [90.0] * 10
    n = len(scores)
    df = pd.DataFrame({
        "Attendance Percentage": rng.uniform(50, 100, n),
        "Study Hours per Week": rng.uniform(2, 30, n),
        "Previous Exam Score": rng.uniform(40, 100, n),
        "Assignments Completed (%)": rng.uniform(40, 100, n),
        "Sleep Hours per Night": rng.uniform(5, 9, n),
        "Extracurricular Activities": rng.choice(["Yes", "No"], n),
        "Internet Access at Home": rng.choice(["Yes", "No"], n),
        TARGET_REGRESSOR: scores,
    })
    csv_path = tmp_path / "candidate.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_train_candidate_returns_bundle_without_any_persistence(tmp_path):
    """P6-T04-T03: train_candidate() returns structured result and never persists or writes."""
    before_hash = hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest()
    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    csv_path = _write_dummy_csv(tmp_path)
    _PicklableDummyRegressor.feature_importances_ = np.array([0.1] * 9)

    with patch.object(train_model, "RandomizedSearchCV", _make_fake_search_cls()), \
         patch.object(train_model, "persist_v2_model") as mock_persist_v2, \
         patch.object(train_model, "persist_artifact_generation") as mock_persist_gen, \
         patch.object(train_model.joblib, "dump") as mock_dump:
        result = train_model.train_candidate(data_path=str(csv_path), data_source="synthetic")

    mock_persist_v2.assert_not_called()
    mock_persist_gen.assert_not_called()
    mock_dump.assert_not_called()

    assert set(result.keys()) == {
        "bundle",
        "metrics",
        "synthetic_prototype_evaluation",
        "provenance",
        "persisted",
    }
    assert result["persisted"] is False
    assert result["provenance"]["source"] == "synthetic"
    assert result["synthetic_prototype_evaluation"]["r2_threshold"] == SYNTHETIC_PROTOTYPE_R2_THRESHOLD
    assert result["synthetic_prototype_evaluation"]["real_world_valid"] is False
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2
    assert hashlib.sha256(LEGACY_V1_MODEL_PATH.read_bytes()).hexdigest() == before_hash


def test_cli_defaults_to_candidate_and_requires_explicit_persist(tmp_path):
    """P6-T04-T03: CLI defaults to candidate-only mode; --mode persist writes to artifact_root."""
    before_v2 = _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT)
    csv_path = _write_dummy_csv(tmp_path)
    _PicklableDummyRegressor.feature_importances_ = np.array([0.1] * 9)

    with patch.object(train_model, "RandomizedSearchCV", _make_fake_search_cls()), \
         patch.object(train_model, "persist_v2_model") as mock_persist:
        rc = train_model.main(["--data-path", str(csv_path)])
    assert rc == 0
    mock_persist.assert_not_called()
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2

    out_root = tmp_path / "cli_v2"
    with patch.object(train_model, "RandomizedSearchCV", _make_fake_search_cls()):
        rc_persist = train_model.main([
            "--mode", "persist",
            "--data-path", str(csv_path),
            "--artifact-root", str(out_root),
        ])
    assert rc_persist == 0
    loaded = load_artifact_generation(out_root)
    assert loaded["bundle"]["source"] == "synthetic"
    assert _snapshot_tree(DEFAULT_V2_ARTIFACT_ROOT) == before_v2
