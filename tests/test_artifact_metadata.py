"""Unit tests for Phase 5 Task P5-T02 metadata and manifest generation.

All tests use deterministic in-memory fixtures or temporary CSVs with mocked
training/persistence; never touches model/model.joblib or writes model_manifest.json.
"""

from datetime import datetime, timezone
import hashlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from backend import train_model
from backend.model_artifact import (
    ArtifactValidationError,
    DEFAULT_RISK_THRESHOLDS,
    ENVIRONMENT_KEYS,
    SCHEMA_VERSION,
    build_dataset_provenance,
    build_manifest,
    build_v2_bundle,
    collect_environment_metadata,
    compute_sha256_bytes,
    generate_model_version,
    generate_utc_timestamp,
    validate_manifest,
    validate_v2_bundle,
    validate_model_version,
    verify_bundle_manifest_consistency,
)


class _DummyRegressor:
    def predict(self, X):
        return [70.0] * len(X)


def _sample_metrics():
    return {
        "r2": 0.85,
        "rmse": 3.8,
        "mae": 2.9,
        "cv_rmse_mean": 4.0,
        "cv_rmse_std": 0.25,
        "cv_r2_mean": 0.83,
        "cv_r2_std": 0.03,
        "cv_mae_mean": 3.1,
        "cv_mae_std": 0.2,
        "at_risk_precision": 0.88,
        "at_risk_recall": 0.86,
        "at_risk_f1": 0.87,
        "confusion_matrix": [[40, 4, 0], [3, 150, 5], [0, 6, 142]],
    }


def _sample_provenance():
    dataset_bytes = b"Attendance Percentage,Final Score\n90,85\n55,48\n"
    return build_dataset_provenance(
        dataset_bytes=dataset_bytes,
        dataset_rows=2,
        dataset_identifier="synthetic_fixture.csv",
        source="synthetic",
    )


def _sample_bundle(**overrides):
    kwargs = dict(
        regressor=_DummyRegressor(),
        numeric_features=[
            "Attendance Percentage",
            "Study Hours per Week",
            "Previous Exam Score",
            "Assignments Completed (%)",
            "Sleep Hours per Night",
        ],
        categorical_features=[
            "Extracurricular Activities",
            "Internet Access at Home",
        ],
        all_feature_names=[
            "Attendance Percentage",
            "Study Hours per Week",
            "Previous Exam Score",
            "Assignments Completed (%)",
            "Sleep Hours per Night",
            "Extracurricular Activities_No",
            "Extracurricular Activities_Yes",
            "Internet Access at Home_No",
            "Internet Access at Home_Yes",
        ],
        target_name="Final Score",
        random_state=42,
        best_params={"regressor__n_estimators": 300},
        provenance=_sample_provenance(),
        metrics=_sample_metrics(),
        created_at_utc="2026-12-08T12:30:00Z",
    )
    kwargs.update(overrides)
    return build_v2_bundle(**kwargs)


# ---------------------------------------------------------------------------
# Bundle metadata generation
# ---------------------------------------------------------------------------
def test_build_v2_bundle_valid_and_complete():
    """Generated V2 bundle passes validate_v2_bundle and records expected metadata."""
    prov = _sample_provenance()
    bundle = _sample_bundle(provenance=prov)
    validate_v2_bundle(bundle)

    assert bundle["schema_version"] == SCHEMA_VERSION
    validate_model_version(bundle["model_version"])
    assert bundle["model_version"].startswith(f"20261208T123000Z-{prov['dataset_sha256'][:8]}-")
    assert bundle["created_at_utc"] == "2026-12-08T12:30:00Z"
    assert bundle["risk_thresholds"] == DEFAULT_RISK_THRESHOLDS
    assert bundle["source"] == "synthetic"
    assert bundle["dataset_rows"] == 2
    assert bundle["dataset_sha256"] == prov["dataset_sha256"]
    for key in ENVIRONMENT_KEYS:
        assert isinstance(bundle[key], str) and bundle[key]
    assert "classifier" not in bundle


def test_generate_utc_timestamp_is_iso8601_utc():
    """Generated UTC timestamp is timezone-aware UTC ISO-8601."""
    ts = generate_utc_timestamp()
    assert ts.endswith("Z")
    dt = datetime.fromisoformat(ts[:-1] + "+00:00")
    assert dt.tzinfo == timezone.utc


def test_collect_environment_metadata_contains_all_versions():
    """Environment collector returns non-empty version strings for all required packages."""
    env = collect_environment_metadata()
    assert set(env.keys()) == set(ENVIRONMENT_KEYS)
    assert all(isinstance(v, str) and len(v) > 0 for v in env.values())


def test_build_dataset_provenance_computes_exact_sha256():
    """Provenance builder hashes actual dataset bytes and preserves row count/source."""
    raw = b"col1,col2\n1,2\n3,4\n5,6\n"
    prov = build_dataset_provenance(
        dataset_bytes=raw,
        dataset_rows=3,
        dataset_identifier="in_memory.csv",
        source="synthetic",
    )
    assert prov["dataset_sha256"] == hashlib.sha256(raw).hexdigest()
    assert prov["dataset_rows"] == 3
    assert prov["source"] == "synthetic"


# ---------------------------------------------------------------------------
# Invalid bundle metadata
# ---------------------------------------------------------------------------
def test_build_v2_bundle_rejects_invalid_provenance_source():
    with pytest.raises(ArtifactValidationError, match="Invalid provenance source"):
        build_dataset_provenance(b"abc", 1, "x.csv", source="combined")


def test_build_v2_bundle_rejects_invalid_dataset_hash():
    prov = _sample_provenance()
    prov["dataset_sha256"] = "badhash"
    with pytest.raises(ArtifactValidationError, match="dataset_sha256"):
        _sample_bundle(provenance=prov)


def test_build_v2_bundle_rejects_invalid_timestamp():
    with pytest.raises(ArtifactValidationError, match="UTC"):
        _sample_bundle(created_at_utc="2026-12-08 12:30:00")


def test_build_v2_bundle_rejects_invalid_feature_metadata():
    with pytest.raises(ArtifactValidationError, match="all_feature_names"):
        _sample_bundle(all_feature_names=["Attendance Percentage"])


def test_build_v2_bundle_rejects_invalid_metrics():
    metrics = _sample_metrics()
    del metrics["mae"]
    with pytest.raises(ArtifactValidationError, match="Missing metric key"):
        _sample_bundle(metrics=metrics)

    metrics = _sample_metrics()
    metrics["rmse"] = -0.5
    with pytest.raises(ArtifactValidationError, match="non-negative"):
        _sample_bundle(metrics=metrics)


def test_build_v2_bundle_rejects_missing_training_config():
    with pytest.raises(ArtifactValidationError, match="random_state"):
        _sample_bundle(random_state=None)
    with pytest.raises(ArtifactValidationError, match="best_params"):
        _sample_bundle(best_params=None)


# ---------------------------------------------------------------------------
# Manifest generation
# ---------------------------------------------------------------------------
def test_build_manifest_valid_and_hashes_serialized_bytes():
    """Manifest hashes actual serialized artifact bytes and passes validate_manifest."""
    bundle = _sample_bundle()
    artifact_bytes = b"serialized-joblib-payload-fixture-bytes"
    manifest = build_manifest(bundle, artifact_bytes, artifact_filename="model.joblib")
    validate_manifest(manifest, strict=True)

    assert manifest["artifact_sha256"] == compute_sha256_bytes(artifact_bytes)
    assert manifest["artifact_size_bytes"] == len(artifact_bytes)
    assert manifest["artifact_filename"] == "model.joblib"
    assert manifest["dataset_sha256"] == bundle["dataset_sha256"]
    assert manifest["data_provenance"]["source"] == "synthetic"
    assert manifest["feature_schema"]["numeric_features"] == bundle["numeric_features"]
    assert manifest["environment"]["python_version"] == bundle["python_version"]
    assert manifest["metrics"]["rmse"] == bundle["rmse"]


def test_build_manifest_rejects_empty_or_non_bytes():
    bundle = _sample_bundle()
    with pytest.raises(ArtifactValidationError, match="artifact_bytes"):
        build_manifest(bundle, b"")
    with pytest.raises(ArtifactValidationError, match="artifact_bytes"):
        build_manifest(bundle, {"not": "bytes"})


# ---------------------------------------------------------------------------
# Bundle / manifest consistency failures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "field,mutate_fn,expected_msg",
    [
        ("schema_version", lambda m: m.__setitem__("schema_version", "2.0.1"), "Unsupported schema_version"),
        ("model_version", lambda m: m.__setitem__("model_version", "other-model-v2"), "model_version"),
        ("created_at_utc", lambda m: m.__setitem__("created_at_utc", "2026-12-08T13:00:00Z"), "created_at_utc"),
        (
            "dataset_sha256",
            lambda m: (
                m.__setitem__("dataset_sha256", "f" * 64),
                m["data_provenance"].__setitem__("dataset_sha256", "f" * 64),
            ),
            "dataset_sha256",
        ),
        (
            "feature_schema",
            lambda m: m["feature_schema"]["all_feature_names"].append("Extra_Feature"),
            "feature_schema",
        ),
        ("target_name", lambda m: m.__setitem__("target_name", "Other Score"), "target_name"),
        (
            "data_provenance",
            lambda m: m["data_provenance"].__setitem__("source", "real"),
            "data_provenance",
        ),
        (
            "metrics",
            lambda m: m["metrics"].__setitem__("rmse", 99.9),
            "metrics",
        ),
    ],
)
def test_verify_bundle_manifest_consistency_failures(field, mutate_fn, expected_msg):
    """Any mismatch between bundle and manifest raises ArtifactValidationError."""
    bundle = _sample_bundle()
    manifest = build_manifest(bundle, b"artifact-bytes")
    mutate_fn(manifest)
    with pytest.raises(ArtifactValidationError, match=expected_msg):
        verify_bundle_manifest_consistency(bundle, manifest)


# ---------------------------------------------------------------------------
# train_model.py V2 bundle integration (mocked search & dump)
# ---------------------------------------------------------------------------
def test_train_model_returns_valid_v2_bundle(tmp_path):
    """train_model() constructs and returns a validated V2 bundle without writing active artifacts."""
    rng = np.random.default_rng(42)
    scores = [50.0] * 15 + [70.0] * 15 + [90.0] * 15
    n = len(scores)
    df = pd.DataFrame({
        "Attendance Percentage": rng.uniform(50, 100, n),
        "Study Hours per Week": rng.uniform(2, 30, n),
        "Previous Exam Score": rng.uniform(40, 100, n),
        "Assignments Completed (%)": rng.uniform(40, 100, n),
        "Sleep Hours per Night": rng.uniform(5, 9, n),
        "Extracurricular Activities": rng.choice(["Yes", "No"], n),
        "Internet Access at Home": rng.choice(["Yes", "No"], n),
        "Final Score": scores,
    })
    csv_path = tmp_path / "student_data.csv"
    df.to_csv(csv_path, index=False)
    model_path = tmp_path / "model.joblib"
    dumped = {}

    class FakeSearch:
        def __init__(self, **kwargs):
            self.estimator = kwargs["estimator"]

        def fit(self, X, y):
            pipe = Pipeline([
                ("preprocessor", self.estimator.named_steps["preprocessor"]),
                ("regressor", RandomForestRegressor(n_estimators=2, random_state=42)),
            ])
            pipe.fit(X, y)
            self.best_estimator_ = pipe
            self.best_params_ = {"regressor__n_estimators": 100}
            self.best_score_ = -5.0
            self.best_index_ = 0
            self.cv_results_ = {
                "mean_test_rmse": np.array([-5.0]),
                "std_test_rmse": np.array([0.3]),
                "mean_test_r2": np.array([0.85]),
                "std_test_r2": np.array([0.02]),
                "mean_test_mae": np.array([-4.0]),
                "std_test_mae": np.array([0.2]),
            }
            return self

    with patch.object(train_model, "RandomizedSearchCV", FakeSearch), \
         patch.object(train_model.joblib, "dump", side_effect=lambda b, p: dumped.update({"bundle": b, "path": p})):
        returned = train_model.train_model(data_path=str(csv_path), model_path=str(model_path))

    assert dumped["bundle"] is returned
    validate_v2_bundle(returned)
    assert returned["dataset_rows"] == n
    assert returned["dataset_sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert returned["source"] == "synthetic"
