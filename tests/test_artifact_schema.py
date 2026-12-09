"""Unit tests for Phase 5 Task P5-T01 artifact schema and manifest contract.

Uses temporary in-memory objects only; never reads or modifies model/model.joblib.
"""

import pytest

from backend.model_artifact import (
    ArtifactValidationError,
    DEFAULT_RISK_THRESHOLDS,
    LEGACY_SCHEMA_VERSION,
    SCHEMA_VERSION,
    identify_bundle_version,
    validate_manifest,
    validate_v2_bundle,
)


class _DummyRegressor:
    def predict(self, X):
        return [75.0] * len(X)


def _valid_v2_bundle():
    return {
        "regressor": _DummyRegressor(),
        "schema_version": SCHEMA_VERSION,
        "model_version": "20261208T120000Z-a1b2c3d4",
        "created_at_utc": "2026-12-08T12:00:00Z",
        "numeric_features": [
            "Attendance Percentage",
            "Study Hours per Week",
            "Previous Exam Score",
            "Assignments Completed (%)",
            "Sleep Hours per Night",
        ],
        "categorical_features": [
            "Extracurricular Activities",
            "Internet Access at Home",
        ],
        "all_feature_names": [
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
        "target_name": "Final Score",
        "random_state": 42,
        "best_params": {"regressor__n_estimators": 300},
        "risk_thresholds": dict(DEFAULT_RISK_THRESHOLDS),
        "source": "synthetic",
        "dataset_sha256": "a" * 64,
        "dataset_rows": 3000,
        "dataset_identifier": "data/student_data.csv",
        "python_version": "3.14.10",
        "scikit_learn_version": "1.9.1",
        "joblib_version": "1.6.0",
        "pandas_version": "2.3.3",
        "numpy_version": "2.4.0",
        "r2": 0.87,
        "rmse": 3.5,
        "mae": 2.8,
        "cv_rmse_mean": 3.6,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.86,
        "cv_r2_std": 0.02,
        "cv_mae_mean": 2.9,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.90,
        "at_risk_recall": 0.88,
        "at_risk_f1": 0.89,
        "confusion_matrix": [[45, 5, 0], [3, 180, 7], [0, 4, 156]],
    }


def _valid_manifest():
    bundle = _valid_v2_bundle()
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": bundle["model_version"],
        "created_at_utc": bundle["created_at_utc"],
        "artifact_filename": "model.joblib",
        "artifact_size_bytes": 1024,
        "artifact_sha256": "b" * 64,
        "dataset_sha256": bundle["dataset_sha256"],
        "data_provenance": {
            "source": bundle["source"],
            "dataset_sha256": bundle["dataset_sha256"],
            "dataset_rows": bundle["dataset_rows"],
            "dataset_identifier": bundle["dataset_identifier"],
        },
        "environment": {
            "python_version": bundle["python_version"],
            "scikit_learn_version": bundle["scikit_learn_version"],
            "joblib_version": bundle["joblib_version"],
            "pandas_version": bundle["pandas_version"],
            "numpy_version": bundle["numpy_version"],
        },
        "feature_schema": {
            "numeric_features": list(bundle["numeric_features"]),
            "categorical_features": list(bundle["categorical_features"]),
            "all_feature_names": list(bundle["all_feature_names"]),
        },
        "target_name": bundle["target_name"],
        "metrics": {
            "r2": bundle["r2"],
            "rmse": bundle["rmse"],
            "mae": bundle["mae"],
            "cv_rmse_mean": bundle["cv_rmse_mean"],
            "cv_rmse_std": bundle["cv_rmse_std"],
            "cv_r2_mean": bundle["cv_r2_mean"],
            "cv_r2_std": bundle["cv_r2_std"],
            "cv_mae_mean": bundle["cv_mae_mean"],
            "cv_mae_std": bundle["cv_mae_std"],
            "at_risk_precision": bundle["at_risk_precision"],
            "at_risk_recall": bundle["at_risk_recall"],
            "at_risk_f1": bundle["at_risk_f1"],
            "confusion_matrix": bundle["confusion_matrix"],
        },
    }


def test_valid_v2_bundle_structure():
    """1. Valid v2 bundle passes validation (including future-compatible extra keys)."""
    bundle = _valid_v2_bundle()
    validate_v2_bundle(bundle, strict=True)
    bundle["future_notes"] = "forward-compatible"
    validate_v2_bundle(bundle, strict=False)
    with pytest.raises(ArtifactValidationError, match="Unexpected bundle keys"):
        validate_v2_bundle(bundle, strict=True)


def test_missing_required_fields():
    """2. Missing required fields are rejected."""
    bundle = _valid_v2_bundle()
    del bundle["mae"]
    with pytest.raises(ArtifactValidationError, match="Missing required bundle keys"):
        validate_v2_bundle(bundle)


def test_invalid_schema_version():
    """3. Unsupported schema_version is rejected."""
    bundle = _valid_v2_bundle()
    bundle["schema_version"] = "1.0.0"
    with pytest.raises(ArtifactValidationError, match="Unsupported schema_version"):
        validate_v2_bundle(bundle)


def test_invalid_model_version():
    """4. Invalid model_version format is rejected."""
    bundle = _valid_v2_bundle()
    bundle["model_version"] = "bad version!"
    with pytest.raises(ArtifactValidationError, match="Invalid model_version"):
        validate_v2_bundle(bundle)


def test_invalid_timestamp():
    """5. Non-UTC or malformed created_at_utc timestamp is rejected."""
    bundle = _valid_v2_bundle()
    bundle["created_at_utc"] = "2026-12-08 12:00:00"  # missing UTC offset
    with pytest.raises(ArtifactValidationError, match="UTC"):
        validate_v2_bundle(bundle)


def test_invalid_feature_schema():
    """6. Inconsistent or duplicate feature schema is rejected."""
    bundle = _valid_v2_bundle()
    bundle["all_feature_names"] = ["Attendance Percentage"]  # missing numeric features
    with pytest.raises(ArtifactValidationError, match="all_feature_names"):
        validate_v2_bundle(bundle)


def test_invalid_numeric_metrics():
    """7. Non-finite, boolean, or negative error metrics are rejected (negative R² allowed)."""
    bundle = _valid_v2_bundle()
    bundle["r2"] = -0.25  # negative R² is valid
    validate_v2_bundle(bundle)

    bundle["rmse"] = -1.0
    with pytest.raises(ArtifactValidationError, match="non-negative"):
        validate_v2_bundle(bundle)

    bundle["rmse"] = float("nan")
    with pytest.raises(ArtifactValidationError, match="finite numeric"):
        validate_v2_bundle(bundle)


def test_invalid_provenance_metadata():
    """8. Invalid dataset provenance (source, sha256, or rows) is rejected."""
    bundle = _valid_v2_bundle()
    bundle["source"] = "combined_unvalidated"
    with pytest.raises(ArtifactValidationError, match="Invalid provenance source"):
        validate_v2_bundle(bundle)

    bundle = _valid_v2_bundle()
    bundle["dataset_sha256"] = "not-a-sha"
    with pytest.raises(ArtifactValidationError, match="dataset_sha256"):
        validate_v2_bundle(bundle)


def test_invalid_environment_metadata():
    """9. Empty or missing environment version fields are rejected."""
    bundle = _valid_v2_bundle()
    bundle["scikit_learn_version"] = ""
    with pytest.raises(ArtifactValidationError, match="scikit_learn_version"):
        validate_v2_bundle(bundle)


def test_invalid_risk_thresholds():
    """10. Invalid or inverted risk thresholds are rejected."""
    bundle = _valid_v2_bundle()
    bundle["risk_thresholds"] = {"average_min": 85.0, "high_performer_min": 80.0}
    with pytest.raises(ArtifactValidationError, match="risk_thresholds"):
        validate_v2_bundle(bundle)


def test_legacy_v1_versus_v2_distinction():
    """11. Legacy v1 dual-model bundle is identified as 1.0.0 and rejected by v2 validator."""
    legacy_v1 = {
        "regressor": _DummyRegressor(),
        "classifier": _DummyRegressor(),
        "r2": 0.87,
        "rmse": 3.45,
        "accuracy": 0.855,
    }
    assert identify_bundle_version(legacy_v1) == LEGACY_SCHEMA_VERSION
    assert identify_bundle_version(_valid_v2_bundle()) == SCHEMA_VERSION
    with pytest.raises(ArtifactValidationError, match="Legacy v1"):
        validate_v2_bundle(legacy_v1)


def test_valid_manifest_structure():
    """12. Valid manifest passes validation; mismatched dataset_sha256 fails."""
    manifest = _valid_manifest()
    validate_manifest(manifest, strict=True)

    manifest["dataset_sha256"] = "c" * 64
    with pytest.raises(ArtifactValidationError, match="dataset_sha256"):
        validate_manifest(manifest)
