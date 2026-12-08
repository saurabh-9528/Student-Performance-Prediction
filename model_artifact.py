"""Formal schema and metadata contract for regression-only model artifacts.

This module defines the P5-T01 artifact contract (schema version ``2.0.0``)
for the Student Performance Prediction System without performing any file I/O,
serialization, hashing, or Flask integration.

Version Distinction
-------------------
- ``schema_version``: Identifies the structural contract of the serialized
  bundle and manifest (e.g., ``"2.0.0"`` for the regression-only contract).
- ``model_version``: Identifies a specific trained model instance produced by
  a training run (e.g., ``"20261208T120000Z-a1b2c3d4"``).
"""

from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import io
import json
import math
import numbers
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

import joblib

SCHEMA_VERSION = "2.0.0"
LEGACY_SCHEMA_VERSION = "1.0.0"
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION,)

ALLOWED_DATA_SOURCES = ("synthetic", "real")

DEFAULT_RISK_THRESHOLDS = {
    "average_min": 60.0,
    "high_performer_min": 80.0,
}

MODEL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")

NUMERIC_METRIC_KEYS = (
    "r2",
    "rmse",
    "mae",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_r2_mean",
    "cv_r2_std",
    "cv_mae_mean",
    "cv_mae_std",
    "at_risk_precision",
    "at_risk_recall",
    "at_risk_f1",
)

NON_NEGATIVE_METRIC_KEYS = (
    "rmse",
    "mae",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_r2_std",
    "cv_mae_mean",
    "cv_mae_std",
)

UNIT_INTERVAL_METRIC_KEYS = (
    "at_risk_precision",
    "at_risk_recall",
    "at_risk_f1",
)

ENVIRONMENT_KEYS = (
    "python_version",
    "scikit_learn_version",
    "joblib_version",
    "pandas_version",
    "numpy_version",
)

PROVENANCE_KEYS = (
    "source",
    "dataset_sha256",
    "dataset_rows",
    "dataset_identifier",
)

FEATURE_SCHEMA_KEYS = (
    "numeric_features",
    "categorical_features",
    "all_feature_names",
)

REQUIRED_BUNDLE_KEYS = frozenset({
    # Model information
    "regressor",
    "schema_version",
    "model_version",
    "created_at_utc",
    # Feature information
    "numeric_features",
    "categorical_features",
    "all_feature_names",
    "target_name",
    # Training configuration
    "random_state",
    "best_params",
    "risk_thresholds",
    # Dataset provenance
    "source",
    "dataset_sha256",
    "dataset_rows",
    "dataset_identifier",
    # Environment
    *ENVIRONMENT_KEYS,
    # Regression & CV metrics
    *NUMERIC_METRIC_KEYS,
    # Derived risk confusion matrix
    "confusion_matrix",
})

OPTIONAL_BUNDLE_KEYS = frozenset({
    "feature_importances",
    "synthetic_prototype_evaluation",
})

SYNTHETIC_EVALUATION_KEYS = frozenset({
    "r2_threshold",
    "r2_actual",
    "passed",
    "real_world_valid",
    "data_source",
})

REQUIRED_MANIFEST_KEYS = frozenset({
    "schema_version",
    "model_version",
    "created_at_utc",
    "artifact_filename",
    "artifact_size_bytes",
    "artifact_sha256",
    "dataset_sha256",
    "data_provenance",
    "environment",
    "feature_schema",
    "target_name",
    "metrics",
})


class ArtifactValidationError(ValueError):
    """Raised when a model bundle or manifest violates the v2 contract."""


def _is_real_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_non_empty_str(value):
    return isinstance(value, str) and bool(value.strip())


def validate_artifact_filename(artifact_filename):
    """Validate that artifact_filename is strictly the plain expected filename."""
    if not _is_non_empty_str(artifact_filename):
        raise ArtifactValidationError("artifact_filename must be a non-empty string.")
    if (
        "/" in artifact_filename
        or "\\" in artifact_filename
        or ":" in artifact_filename
        or ".." in artifact_filename
        or Path(artifact_filename).is_absolute()
        or Path(artifact_filename).name != artifact_filename
    ):
        raise ArtifactValidationError(
            f"Unsafe artifact_filename (path traversal or separator rejected): {artifact_filename!r}."
        )
    if artifact_filename != EXPECTED_ARTIFACT_FILENAME:
        raise ArtifactValidationError(
            f"Unexpected artifact_filename: {artifact_filename!r}. "
            f"Expected {EXPECTED_ARTIFACT_FILENAME!r}."
        )


def validate_schema_version(schema_version):
    """Validate that schema_version is a supported v2 schema version."""
    if not isinstance(schema_version, str) or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ArtifactValidationError(
            f"Unsupported schema_version: {schema_version!r}. "
            f"Supported versions: {SUPPORTED_SCHEMA_VERSIONS}."
        )


def validate_model_version(model_version):
    """Validate that model_version is a non-empty identifier matching the contract."""
    if not isinstance(model_version, str) or not MODEL_VERSION_PATTERN.match(model_version):
        raise ArtifactValidationError(
            f"Invalid model_version: {model_version!r}. "
            "Must be 3-64 alphanumeric characters (plus '.', '_', '-')."
        )


def validate_utc_timestamp(timestamp_str):
    """Validate an ISO-8601 UTC timestamp string."""
    if not isinstance(timestamp_str, str) or not timestamp_str.strip():
        raise ArtifactValidationError("created_at_utc must be a non-empty ISO-8601 UTC string.")
    normalized = timestamp_str[:-1] + "+00:00" if timestamp_str.endswith("Z") else timestamp_str
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ArtifactValidationError(f"Invalid created_at_utc timestamp: {timestamp_str!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
        raise ArtifactValidationError(
            f"created_at_utc must have UTC timezone offset: {timestamp_str!r}"
        )


def validate_feature_schema(numeric_features, categorical_features, all_feature_names, target_name):
    """Validate feature lists and target_name consistency."""
    for name, seq in (
        ("numeric_features", numeric_features),
        ("categorical_features", categorical_features),
        ("all_feature_names", all_feature_names),
    ):
        if not isinstance(seq, list) or not all(_is_non_empty_str(item) for item in seq):
            raise ArtifactValidationError(f"{name} must be a list of non-empty strings.")
        if len(set(seq)) != len(seq):
            raise ArtifactValidationError(f"{name} must not contain duplicate feature names.")

    if not numeric_features:
        raise ArtifactValidationError("numeric_features must not be empty.")
    if not all_feature_names:
        raise ArtifactValidationError("all_feature_names must not be empty.")
    if not set(numeric_features).issubset(set(all_feature_names)):
        raise ArtifactValidationError("all_feature_names must include all numeric_features.")
    if len(all_feature_names) < len(numeric_features) + len(categorical_features):
        raise ArtifactValidationError(
            "all_feature_names length is smaller than numeric_features + categorical_features."
        )
    if not _is_non_empty_str(target_name):
        raise ArtifactValidationError("target_name must be a non-empty string.")


def validate_risk_thresholds(risk_thresholds):
    """Validate FD-01 risk threshold boundaries."""
    if not isinstance(risk_thresholds, dict):
        raise ArtifactValidationError("risk_thresholds must be a dict.")
    required = {"average_min", "high_performer_min"}
    if set(risk_thresholds.keys()) != required:
        raise ArtifactValidationError(
            f"risk_thresholds keys must be {sorted(required)}, got {sorted(risk_thresholds.keys())}."
        )
    avg_min = risk_thresholds["average_min"]
    high_min = risk_thresholds["high_performer_min"]
    if not (_is_real_number(avg_min) and _is_real_number(high_min)):
        raise ArtifactValidationError("risk_thresholds values must be finite numbers.")
    if not (0 < avg_min < high_min < 100):
        raise ArtifactValidationError(
            f"risk_thresholds must satisfy 0 < average_min < high_performer_min < 100, "
            f"got average_min={avg_min}, high_performer_min={high_min}."
        )


def validate_provenance(provenance):
    """Validate dataset provenance metadata per FD-05."""
    if not isinstance(provenance, dict):
        raise ArtifactValidationError("Dataset provenance must be a dict.")
    missing = [k for k in PROVENANCE_KEYS if k not in provenance]
    if missing:
        raise ArtifactValidationError(f"Missing provenance keys: {missing}")
    if provenance["source"] not in ALLOWED_DATA_SOURCES:
        raise ArtifactValidationError(
            f"Invalid provenance source: {provenance['source']!r}. "
            f"Allowed: {ALLOWED_DATA_SOURCES}."
        )
    sha = provenance["dataset_sha256"]
    if not isinstance(sha, str) or not SHA256_HEX_PATTERN.match(sha):
        raise ArtifactValidationError("dataset_sha256 must be a 64-character lowercase hex string.")
    rows = provenance["dataset_rows"]
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        raise ArtifactValidationError("dataset_rows must be a positive integer.")
    if not _is_non_empty_str(provenance["dataset_identifier"]):
        raise ArtifactValidationError("dataset_identifier must be a non-empty string.")


def validate_environment(environment):
    """Validate Python and ML library version strings."""
    if not isinstance(environment, dict):
        raise ArtifactValidationError("Environment metadata must be a dict.")
    missing = [k for k in ENVIRONMENT_KEYS if k not in environment]
    if missing:
        raise ArtifactValidationError(f"Missing environment keys: {missing}")
    for key in ENVIRONMENT_KEYS:
        if not _is_non_empty_str(environment[key]):
            raise ArtifactValidationError(f"Environment field {key!r} must be a non-empty string.")


def validate_metrics(metrics):
    """Validate regression, cross-validation, and derived risk metrics."""
    if not isinstance(metrics, dict):
        raise ArtifactValidationError("Metrics must be a dict.")
    for key in NUMERIC_METRIC_KEYS:
        if key not in metrics:
            raise ArtifactValidationError(f"Missing metric key: {key!r}")
        if not _is_real_number(metrics[key]):
            raise ArtifactValidationError(f"Metric {key!r} must be a finite numeric value.")
    for key in NON_NEGATIVE_METRIC_KEYS:
        if metrics[key] < 0:
            raise ArtifactValidationError(f"Metric {key!r} must be non-negative, got {metrics[key]}.")
    for key in UNIT_INTERVAL_METRIC_KEYS:
        if not (0.0 <= metrics[key] <= 1.0):
            raise ArtifactValidationError(
                f"Metric {key!r} must be in [0.0, 1.0], got {metrics[key]}."
            )

    cm = metrics.get("confusion_matrix")
    if not isinstance(cm, list) or len(cm) != 3:
        raise ArtifactValidationError("confusion_matrix must be a 3x3 list of non-negative ints.")
    for row in cm:
        if not isinstance(row, list) or len(row) != 3:
            raise ArtifactValidationError("confusion_matrix must be a 3x3 list of non-negative ints.")
        if not all(isinstance(cell, int) and not isinstance(cell, bool) and cell >= 0 for cell in row):
            raise ArtifactValidationError("confusion_matrix entries must be non-negative integers.")


def identify_bundle_version(bundle):
    """Identify whether a bundle dict is legacy v1 or a versioned v2+ bundle."""
    if not isinstance(bundle, dict):
        raise ArtifactValidationError("Model bundle must be a dict.")
    if "schema_version" in bundle:
        return bundle["schema_version"]
    if "classifier" in bundle:
        return LEGACY_SCHEMA_VERSION
    raise ArtifactValidationError("Unable to identify bundle schema version.")


def validate_feature_importances(importances, expected_length):
    """Validate optional feature_importances sequence/1D array against feature count and invariants."""
    if importances is None:
        return

    if isinstance(importances, (list, tuple)):
        values = list(importances)
    elif hasattr(importances, "ndim") and hasattr(importances, "tolist"):
        if importances.ndim != 1:
            raise ArtifactValidationError("feature_importances must be a 1D sequence.")
        values = importances.tolist()
    else:
        raise ArtifactValidationError(
            "feature_importances must be a list, tuple, or 1D numpy array."
        )

    if len(values) != expected_length:
        raise ArtifactValidationError(
            f"feature_importances length ({len(values)}) does not match all_feature_names ({expected_length})."
        )

    total = 0.0
    for item in values:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            raise ArtifactValidationError(f"feature_importances values must be real numbers, got {item!r}.")
        val = float(item)
        if not math.isfinite(val) or val < 0.0:
            raise ArtifactValidationError(
                f"feature_importances values must be finite and non-negative, got {item!r}."
            )
        total += val

    if total <= 0.0:
        raise ArtifactValidationError("feature_importances must have a positive total.")


def validate_synthetic_prototype_evaluation(evaluation, bundle_source):
    """Validate optional synthetic_prototype_evaluation metadata and provenance consistency."""
    if evaluation is None:
        return

    if not isinstance(evaluation, dict):
        raise ArtifactValidationError("synthetic_prototype_evaluation must be a dict.")

    missing = sorted(SYNTHETIC_EVALUATION_KEYS - set(evaluation.keys()))
    if missing:
        raise ArtifactValidationError(
            f"Missing synthetic_prototype_evaluation keys: {missing}"
        )

    unexpected = sorted(set(evaluation.keys()) - SYNTHETIC_EVALUATION_KEYS)
    if unexpected:
        raise ArtifactValidationError(
            f"Unexpected synthetic_prototype_evaluation keys: {unexpected}"
        )

    threshold = evaluation["r2_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ArtifactValidationError("r2_threshold must be a real number.")
    threshold_f = float(threshold)
    if not math.isfinite(threshold_f) or threshold_f <= 0.0 or threshold_f > 1.0:
        raise ArtifactValidationError(
            f"r2_threshold must be finite and in (0.0, 1.0], got {threshold!r}."
        )

    r2_actual = evaluation["r2_actual"]
    if isinstance(r2_actual, bool) or not isinstance(r2_actual, numbers.Real):
        raise ArtifactValidationError("r2_actual must be a real number.")
    if not math.isfinite(float(r2_actual)):
        raise ArtifactValidationError(f"r2_actual must be finite, got {r2_actual!r}.")

    if not isinstance(evaluation["passed"], bool):
        raise ArtifactValidationError("synthetic_prototype_evaluation['passed'] must be a boolean.")
    if not isinstance(evaluation["real_world_valid"], bool):
        raise ArtifactValidationError(
            "synthetic_prototype_evaluation['real_world_valid'] must be a boolean."
        )

    data_source = evaluation["data_source"]
    if not isinstance(data_source, str) or data_source not in ALLOWED_DATA_SOURCES:
        raise ArtifactValidationError(
            f"synthetic_prototype_evaluation['data_source'] must be one of {ALLOWED_DATA_SOURCES}, got {data_source!r}."
        )
    if data_source != bundle_source:
        raise ArtifactValidationError(
            f"synthetic_prototype_evaluation['data_source'] ({data_source!r}) does not match bundle source ({bundle_source!r})."
        )
    if data_source == "synthetic" and evaluation["real_world_valid"] is not False:
        raise ArtifactValidationError(
            "synthetic_prototype_evaluation['real_world_valid'] must be False for synthetic data."
        )


def validate_v2_bundle(bundle, strict=False):
    """Validate a regression-only v2 model bundle against the P5-T01 contract.

    Parameters
    ----------
    bundle : dict
        In-memory model bundle dictionary.
    strict : bool, default False
        If True, reject any unexpected keys outside ``REQUIRED_BUNDLE_KEYS``
        and ``OPTIONAL_BUNDLE_KEYS``. By default, future-compatible extra keys
        are allowed except legacy ``"classifier"``, which is always rejected.
    """
    if not isinstance(bundle, dict):
        raise ArtifactValidationError("Model bundle must be a dict.")

    if "classifier" in bundle:
        raise ArtifactValidationError(
            "Legacy v1 bundle containing 'classifier' is not valid under v2 regression-only contract."
        )

    missing = sorted(REQUIRED_BUNDLE_KEYS - set(bundle.keys()))
    if missing:
        raise ArtifactValidationError(f"Missing required bundle keys: {missing}")

    if strict:
        allowed_keys = REQUIRED_BUNDLE_KEYS | OPTIONAL_BUNDLE_KEYS
        unexpected = sorted(set(bundle.keys()) - allowed_keys)
        if unexpected:
            raise ArtifactValidationError(f"Unexpected bundle keys in strict mode: {unexpected}")

    regressor = bundle["regressor"]
    if regressor is None or not callable(getattr(regressor, "predict", None)):
        raise ArtifactValidationError("Bundle 'regressor' must expose a callable .predict() method.")

    validate_schema_version(bundle["schema_version"])
    validate_model_version(bundle["model_version"])
    validate_utc_timestamp(bundle["created_at_utc"])
    validate_feature_schema(
        bundle["numeric_features"],
        bundle["categorical_features"],
        bundle["all_feature_names"],
        bundle["target_name"],
    )

    if not isinstance(bundle["random_state"], int) or isinstance(bundle["random_state"], bool):
        raise ArtifactValidationError("random_state must be an integer.")
    if not isinstance(bundle["best_params"], dict):
        raise ArtifactValidationError("best_params must be a dict.")
    validate_risk_thresholds(bundle["risk_thresholds"])

    validate_provenance({k: bundle[k] for k in PROVENANCE_KEYS})
    validate_environment({k: bundle[k] for k in ENVIRONMENT_KEYS})
    validate_metrics({k: bundle[k] for k in (*NUMERIC_METRIC_KEYS, "confusion_matrix")})

    if strict:
        if "feature_importances" in bundle:
            validate_feature_importances(
                bundle["feature_importances"],
                expected_length=len(bundle["all_feature_names"]),
            )
        if "synthetic_prototype_evaluation" in bundle:
            validate_synthetic_prototype_evaluation(
                bundle["synthetic_prototype_evaluation"],
                bundle_source=bundle["source"],
            )


def validate_manifest(manifest, strict=False):
    """Validate a manifest dictionary against the P5-T01 manifest contract."""
    if not isinstance(manifest, dict):
        raise ArtifactValidationError("Manifest must be a dict.")

    missing = sorted(REQUIRED_MANIFEST_KEYS - set(manifest.keys()))
    if missing:
        raise ArtifactValidationError(f"Missing required manifest keys: {missing}")

    if strict:
        unexpected = sorted(set(manifest.keys()) - REQUIRED_MANIFEST_KEYS)
        if unexpected:
            raise ArtifactValidationError(f"Unexpected manifest keys in strict mode: {unexpected}")

    validate_schema_version(manifest["schema_version"])
    validate_model_version(manifest["model_version"])
    validate_utc_timestamp(manifest["created_at_utc"])

    validate_artifact_filename(manifest["artifact_filename"])
    size = manifest["artifact_size_bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ArtifactValidationError("artifact_size_bytes must be a positive integer.")

    for sha_key in ("artifact_sha256", "dataset_sha256"):
        if not isinstance(manifest[sha_key], str) or not SHA256_HEX_PATTERN.match(manifest[sha_key]):
            raise ArtifactValidationError(f"{sha_key} must be a 64-character lowercase hex string.")

    validate_provenance(manifest["data_provenance"])
    if manifest["data_provenance"]["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ArtifactValidationError(
            "manifest['dataset_sha256'] must match manifest['data_provenance']['dataset_sha256']."
        )

    validate_environment(manifest["environment"])

    feature_schema = manifest["feature_schema"]
    if not isinstance(feature_schema, dict):
        raise ArtifactValidationError("feature_schema must be a dict.")
    missing_fs = [k for k in FEATURE_SCHEMA_KEYS if k not in feature_schema]
    if missing_fs:
        raise ArtifactValidationError(f"Missing feature_schema keys: {missing_fs}")
    validate_feature_schema(
        feature_schema["numeric_features"],
        feature_schema["categorical_features"],
        feature_schema["all_feature_names"],
        manifest["target_name"],
    )

    validate_metrics(manifest["metrics"])


def generate_utc_timestamp():
    """Generate a timezone-aware ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_model_version(created_at_utc, dataset_sha256, unique_suffix=None):
    """Generate a unique model_version from UTC timestamp, dataset hash, and random suffix."""
    validate_utc_timestamp(created_at_utc)
    if not isinstance(dataset_sha256, str) or not SHA256_HEX_PATTERN.match(dataset_sha256):
        raise ArtifactValidationError("dataset_sha256 must be a 64-character lowercase hex string.")
    normalized = created_at_utc[:-1] + "+00:00" if created_at_utc.endswith("Z") else created_at_utc
    dt = datetime.fromisoformat(normalized).astimezone(timezone.utc)
    suffix = uuid.uuid4().hex[:8] if unique_suffix is None else unique_suffix
    version = f"{dt.strftime('%Y%m%dT%H%M%SZ')}-{dataset_sha256[:8]}-{suffix}"
    validate_model_version(version)
    return version


def collect_environment_metadata():
    """Collect Python and ML library versions from the active runtime."""
    return {
        "python_version": sys.version.split()[0],
        "scikit_learn_version": importlib_metadata.version("scikit-learn"),
        "joblib_version": importlib_metadata.version("joblib"),
        "pandas_version": importlib_metadata.version("pandas"),
        "numpy_version": importlib_metadata.version("numpy"),
    }


def compute_sha256_bytes(data):
    """Compute lowercase hexadecimal SHA-256 digest from raw bytes."""
    if not isinstance(data, (bytes, bytearray)):
        raise ArtifactValidationError("SHA-256 input must be bytes or bytearray.")
    return hashlib.sha256(data).hexdigest()


def build_dataset_provenance(dataset_bytes, dataset_rows, dataset_identifier, source="synthetic"):
    """Construct and validate FD-05 dataset provenance metadata from dataset bytes."""
    dataset_sha256 = compute_sha256_bytes(dataset_bytes)
    provenance = {
        "source": source,
        "dataset_sha256": dataset_sha256,
        "dataset_rows": dataset_rows,
        "dataset_identifier": dataset_identifier,
    }
    validate_provenance(provenance)
    return provenance


def build_v2_bundle(
    *,
    regressor,
    numeric_features,
    categorical_features,
    all_feature_names,
    target_name,
    random_state,
    best_params,
    provenance,
    metrics,
    risk_thresholds=None,
    environment=None,
    created_at_utc=None,
    model_version=None,
    feature_importances=None,
):
    """Construct and validate a V2 regression-only model bundle."""
    validate_provenance(provenance)
    env = collect_environment_metadata() if environment is None else environment
    validate_environment(env)
    validate_metrics(metrics)

    ts = generate_utc_timestamp() if created_at_utc is None else created_at_utc
    ver = generate_model_version(ts, provenance["dataset_sha256"]) if model_version is None else model_version
    thresholds = dict(DEFAULT_RISK_THRESHOLDS) if risk_thresholds is None else dict(risk_thresholds)

    bundle = {
        "regressor": regressor,
        "schema_version": SCHEMA_VERSION,
        "model_version": ver,
        "created_at_utc": ts,
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "all_feature_names": list(all_feature_names),
        "target_name": target_name,
        "random_state": random_state,
        "best_params": dict(best_params) if isinstance(best_params, dict) else best_params,
        "risk_thresholds": thresholds,
        **provenance,
        **env,
        **{k: metrics[k] for k in NUMERIC_METRIC_KEYS},
        "confusion_matrix": metrics["confusion_matrix"],
    }
    if feature_importances is not None:
        bundle["feature_importances"] = feature_importances

    validate_v2_bundle(bundle)
    return bundle


def verify_bundle_manifest_consistency(bundle, manifest, strict=False):
    """Verify that all shared metadata between a V2 bundle and manifest match."""
    validate_v2_bundle(bundle, strict=strict)
    validate_manifest(manifest, strict=strict)

    for key in ("schema_version", "model_version", "created_at_utc", "dataset_sha256", "target_name"):
        if bundle[key] != manifest[key]:
            raise ArtifactValidationError(
                f"Bundle/manifest mismatch for {key!r}: {bundle[key]!r} != {manifest[key]!r}."
            )

    bundle_prov = {k: bundle[k] for k in PROVENANCE_KEYS}
    if bundle_prov != manifest["data_provenance"]:
        raise ArtifactValidationError(
            f"Bundle/manifest mismatch for 'data_provenance': {bundle_prov!r} != {manifest['data_provenance']!r}."
        )

    bundle_fs = {k: bundle[k] for k in FEATURE_SCHEMA_KEYS}
    if bundle_fs != manifest["feature_schema"]:
        raise ArtifactValidationError("Bundle/manifest mismatch for 'feature_schema'.")

    bundle_env = {k: bundle[k] for k in ENVIRONMENT_KEYS}
    if bundle_env != manifest["environment"]:
        raise ArtifactValidationError("Bundle/manifest mismatch for 'environment'.")

    bundle_metrics = {k: bundle[k] for k in (*NUMERIC_METRIC_KEYS, "confusion_matrix")}
    if bundle_metrics != manifest["metrics"]:
        raise ArtifactValidationError("Bundle/manifest mismatch for 'metrics'.")


def build_manifest(bundle, artifact_bytes, artifact_filename="model.joblib"):
    """Build and validate a manifest dict from a V2 bundle and serialized artifact bytes."""
    validate_v2_bundle(bundle)
    if not isinstance(artifact_bytes, (bytes, bytearray)) or len(artifact_bytes) == 0:
        raise ArtifactValidationError("artifact_bytes must be non-empty bytes or bytearray.")

    artifact_sha256 = compute_sha256_bytes(artifact_bytes)
    manifest = {
        "schema_version": bundle["schema_version"],
        "model_version": bundle["model_version"],
        "created_at_utc": bundle["created_at_utc"],
        "artifact_filename": artifact_filename,
        "artifact_size_bytes": len(artifact_bytes),
        "artifact_sha256": artifact_sha256,
        "dataset_sha256": bundle["dataset_sha256"],
        "data_provenance": {k: bundle[k] for k in PROVENANCE_KEYS},
        "environment": {k: bundle[k] for k in ENVIRONMENT_KEYS},
        "feature_schema": {k: list(bundle[k]) for k in FEATURE_SCHEMA_KEYS},
        "target_name": bundle["target_name"],
        "metrics": {
            **{k: bundle[k] for k in NUMERIC_METRIC_KEYS},
            "confusion_matrix": [list(row) for row in bundle["confusion_matrix"]],
        },
    }
    verify_bundle_manifest_consistency(bundle, manifest)
    return manifest


CURRENT_POINTER_FILENAME = "CURRENT"
GENERATIONS_DIRNAME = "generations"
MANIFEST_FILENAME = "model_manifest.json"
EXPECTED_ARTIFACT_FILENAME = "model.joblib"
DEFAULT_MAX_GENERATIONS = 3


def serialize_bundle(bundle):
    """Validate and serialize a V2 bundle exactly once to bytes."""
    validate_v2_bundle(bundle)
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    data = buf.getvalue()
    if not data:
        raise ArtifactValidationError("Serialized bundle payload is empty.")
    return data


def _write_bytes_atomic(target_path, data):
    """Write bytes to target_path via a same-directory temp file and os.replace()."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _read_current_generation_id(artifact_root):
    """Read and validate the generation ID from the CURRENT pointer file."""
    pointer_path = Path(artifact_root) / CURRENT_POINTER_FILENAME
    if not pointer_path.is_file():
        raise ArtifactValidationError(f"Missing current generation pointer: {pointer_path}")
    gen_id = pointer_path.read_text(encoding="utf-8").strip()
    if not gen_id or not MODEL_VERSION_PATTERN.match(gen_id):
        raise ArtifactValidationError(f"Invalid current generation pointer value: {gen_id!r}")
    return gen_id


def _verify_generation_dir_and_read(gen_dir, strict=False):
    """Verify manifest schema, path containment, artifact size, and SHA-256 without deserializing joblib.

    Returns ``(manifest, artifact_bytes)`` for the verified generation.
    """
    gen_path = Path(gen_dir)
    if gen_path.is_symlink():
        raise ArtifactValidationError(f"Symlink generation directory rejected: {gen_path}")
    if not gen_path.is_dir():
        raise ArtifactValidationError(f"Generation directory not found: {gen_path}")

    resolved_gen_dir = gen_path.resolve()
    manifest_path = gen_path / MANIFEST_FILENAME
    if manifest_path.is_symlink():
        raise ArtifactValidationError(f"Symlink manifest file rejected: {manifest_path}")
    if not manifest_path.is_file():
        raise ArtifactValidationError(f"Missing manifest file: {manifest_path}")
    if not manifest_path.resolve().is_relative_to(resolved_gen_dir):
        raise ArtifactValidationError(f"Manifest path escapes generation directory: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"Invalid manifest JSON at {manifest_path}: {exc}") from exc

    validate_manifest(manifest, strict=strict)

    artifact_path = gen_path / manifest["artifact_filename"]
    if artifact_path.is_symlink():
        raise ArtifactValidationError(f"Symlink artifact file rejected: {artifact_path}")
    if not artifact_path.is_file():
        raise ArtifactValidationError(f"Missing artifact file: {artifact_path}")
    resolved_artifact = artifact_path.resolve()
    if not resolved_artifact.is_relative_to(resolved_gen_dir) or resolved_artifact.parent != resolved_gen_dir:
        raise ArtifactValidationError(
            f"Artifact path escapes generation directory: {artifact_path}"
        )

    artifact_bytes = artifact_path.read_bytes()
    if len(artifact_bytes) != manifest["artifact_size_bytes"]:
        raise ArtifactValidationError(
            f"Artifact size mismatch: expected {manifest['artifact_size_bytes']} bytes, "
            f"got {len(artifact_bytes)} bytes."
        )

    actual_sha256 = compute_sha256_bytes(artifact_bytes)
    if actual_sha256 != manifest["artifact_sha256"]:
        raise ArtifactValidationError(
            f"Artifact SHA-256 mismatch: expected {manifest['artifact_sha256']}, "
            f"got {actual_sha256}."
        )

    return manifest, artifact_bytes


def _verify_generation_dir(gen_dir, strict=False):
    """Verify manifest schema, path containment, artifact size, and SHA-256 without deserializing joblib."""
    manifest, _ = _verify_generation_dir_and_read(gen_dir, strict=strict)
    return manifest


def verify_artifact_generation(artifact_root, generation_id=None, strict=False):
    """Verify an artifact generation's manifest, file size, and SHA-256."""
    root = Path(artifact_root)
    gen_id = _read_current_generation_id(root) if generation_id is None else generation_id
    if not isinstance(gen_id, str) or not MODEL_VERSION_PATTERN.match(gen_id):
        raise ArtifactValidationError(f"Invalid generation_id: {gen_id!r}")
    gens_dir = root / GENERATIONS_DIRNAME
    gen_dir = gens_dir / gen_id
    if gens_dir.exists() and not gen_dir.is_symlink():
        resolved_gens = gens_dir.resolve()
        resolved_gen = gen_dir.resolve()
        if not resolved_gen.is_relative_to(resolved_gens) or resolved_gen.parent != resolved_gens:
            raise ArtifactValidationError(f"Generation path escapes generations directory: {gen_dir}")
    manifest = _verify_generation_dir(gen_dir, strict=strict)
    return {
        "generation_id": gen_id,
        "generation_dir": str(gen_dir),
        "manifest": manifest,
    }


def load_artifact_generation(artifact_root, generation_id=None, strict=False):
    """Verify integrity against manifest, then deserialize and validate a V2 bundle.

    Only artifacts produced by a trusted training/persistence pipeline should
    be loaded, because ``joblib.load()`` executes pickle deserialization.
    SHA-256 detects accidental corruption against a trusted manifest, not
    malicious dual-modification without a cryptographic trust anchor.
    """
    root = Path(artifact_root)
    gen_id = _read_current_generation_id(root) if generation_id is None else generation_id
    if not isinstance(gen_id, str) or not MODEL_VERSION_PATTERN.match(gen_id):
        raise ArtifactValidationError(f"Invalid generation_id: {gen_id!r}")

    gens_dir = root / GENERATIONS_DIRNAME
    if gens_dir.is_symlink():
        raise ArtifactValidationError(f"Symlink generations directory rejected: {gens_dir}")
    gen_dir = gens_dir / gen_id
    if gens_dir.exists() and not gen_dir.is_symlink():
        resolved_gens = gens_dir.resolve()
        resolved_gen = gen_dir.resolve()
        if not resolved_gen.is_relative_to(resolved_gens) or resolved_gen.parent != resolved_gens:
            raise ArtifactValidationError(f"Generation path escapes generations directory: {gen_dir}")

    manifest, artifact_bytes = _verify_generation_dir_and_read(gen_dir, strict=strict)

    try:
        bundle = joblib.load(io.BytesIO(artifact_bytes))
    except Exception as exc:
        raise ArtifactValidationError(f"Failed to deserialize artifact payload: {exc}") from exc

    validate_v2_bundle(bundle, strict=strict)
    verify_bundle_manifest_consistency(bundle, manifest, strict=strict)

    return {
        "generation_id": gen_id,
        "generation_dir": str(gen_dir),
        "bundle": bundle,
        "manifest": manifest,
    }


def enforce_retention_policy(artifact_root, max_generations=DEFAULT_MAX_GENERATIONS):
    """Prune older generations beyond max_generations while preserving CURRENT and unrelated files."""
    if not isinstance(max_generations, int) or isinstance(max_generations, bool) or max_generations < 1:
        raise ArtifactValidationError("max_generations must be a positive integer.")

    root = Path(artifact_root)
    gens_dir = root / GENERATIONS_DIRNAME
    if not gens_dir.is_dir():
        return []

    active_id = None
    try:
        active_id = _read_current_generation_id(root)
    except ArtifactValidationError:
        active_id = None

    candidates = []
    for entry in gens_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        sort_key = ("", entry.name)
        manifest_path = entry / MANIFEST_FILENAME
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                sort_key = (str(manifest.get("created_at_utc", "")), entry.name)
            except Exception:
                pass
        candidates.append((sort_key, entry))

    candidates.sort(key=lambda item: item[0], reverse=True)

    kept = set()
    if active_id is not None and (gens_dir / active_id).is_dir():
        kept.add(active_id)

    for _, entry in candidates:
        if len(kept) >= max_generations:
            break
        kept.add(entry.name)

    removed = []
    for _, entry in candidates:
        if entry.name not in kept:
            shutil.rmtree(entry)
            removed.append(entry.name)
    return removed


def persist_artifact_generation(
    bundle,
    artifact_root,
    generation_id=None,
    max_generations=DEFAULT_MAX_GENERATIONS,
    activate=True,
):
    """Serialize once, generate manifest, stage, verify, and atomically publish a generation.

    Parameters
    ----------
    activate : bool, default True
        When True (legacy default), atomically updates ``CURRENT`` to the new
        generation and enforces retention cleanup. When False (generation-only
        mode), publishes the immutable generation directory without creating or
        modifying ``CURRENT`` and without invoking retention cleanup.
    """
    if not isinstance(activate, bool):
        raise ArtifactValidationError("activate must be a boolean.")

    validate_v2_bundle(bundle)
    root = Path(artifact_root)
    gens_dir = root / GENERATIONS_DIRNAME
    gens_dir.mkdir(parents=True, exist_ok=True)

    gen_id = bundle["model_version"] if generation_id is None else generation_id
    validate_model_version(gen_id)

    final_dir = gens_dir / gen_id
    if final_dir.exists():
        raise ArtifactValidationError(f"Generation already exists: {final_dir}")

    artifact_bytes = serialize_bundle(bundle)
    manifest = build_manifest(bundle, artifact_bytes, artifact_filename="model.joblib")
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    staging_dir = Path(tempfile.mkdtemp(prefix=f".staging-{gen_id}-", dir=str(gens_dir)))
    try:
        _write_bytes_atomic(staging_dir / manifest["artifact_filename"], artifact_bytes)
        _write_bytes_atomic(staging_dir / MANIFEST_FILENAME, manifest_bytes)
        _verify_generation_dir(staging_dir)
        os.replace(staging_dir, final_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    if activate:
        _write_bytes_atomic(root / CURRENT_POINTER_FILENAME, (gen_id + "\n").encode("utf-8"))
        enforce_retention_policy(root, max_generations=max_generations)

    return {
        "generation_id": gen_id,
        "generation_dir": str(final_dir),
        "manifest": manifest,
        "activated": activate,
    }


def activate_artifact_generation(artifact_root, generation_id):
    """Explicitly validate and activate an existing V2 generation by updating CURRENT.

    Validates ``generation_id`` strictly, loads and verifies the generation
    with ``strict=True`` (manifest schema, file size, SHA-256, bundle schema,
    and bundle/manifest consistency) without reading or modifying ``CURRENT``
    and without silent fallback/recovery. Only after all checks succeed is
    ``CURRENT`` written atomically.

    Retention cleanup is intentionally not invoked during activation so
    explicit pointer switches never delete staged or unactivated generations.
    """
    if not isinstance(generation_id, str) or not MODEL_VERSION_PATTERN.match(generation_id):
        raise ArtifactValidationError(f"Invalid generation_id: {generation_id!r}")

    root = Path(artifact_root)
    loaded = load_artifact_generation(root, generation_id=generation_id, strict=True)
    pointer_path = root / CURRENT_POINTER_FILENAME
    _write_bytes_atomic(pointer_path, (generation_id + "\n").encode("utf-8"))

    return {
        "generation_id": loaded["generation_id"],
        "generation_dir": loaded["generation_dir"],
        "pointer_path": str(pointer_path),
        "manifest": loaded["manifest"],
        "activated": True,
    }


def recover_previous_generation(artifact_root):
    """Verify CURRENT or fall back to the newest valid generation, updating CURRENT atomically."""
    root = Path(artifact_root)
    try:
        return verify_artifact_generation(root)
    except ArtifactValidationError:
        pass

    gens_dir = root / GENERATIONS_DIRNAME
    if not gens_dir.is_dir():
        raise ArtifactValidationError("No generations directory available for recovery.")

    candidates = []
    for entry in gens_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / MANIFEST_FILENAME
        created = ""
        if manifest_path.is_file():
            try:
                created = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("created_at_utc", ""))
            except Exception:
                created = ""
        candidates.append(((created, entry.name), entry.name))

    candidates.sort(key=lambda item: item[0], reverse=True)

    for _, gen_id in candidates:
        try:
            result = verify_artifact_generation(root, generation_id=gen_id)
        except ArtifactValidationError:
            continue
        _write_bytes_atomic(root / CURRENT_POINTER_FILENAME, (gen_id + "\n").encode("utf-8"))
        return result

    raise ArtifactValidationError("No valid artifact generation available for recovery.")


