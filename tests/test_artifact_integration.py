"""End-to-end Phase 5 artifact lifecycle integration and QA edge-case tests.

Exercises the complete V2 artifact pipeline (build -> serialize -> persist ->
verify -> load -> predict -> corrupt -> recover -> retain) using temporary
directories and a tiny deterministic scikit-learn Pipeline, without touching
model/model.joblib or data/student_data.csv.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.model_artifact import (
    ArtifactValidationError,
    CURRENT_POINTER_FILENAME,
    GENERATIONS_DIRNAME,
    SCHEMA_VERSION,
    build_dataset_provenance,
    build_v2_bundle,
    load_artifact_generation,
    persist_artifact_generation,
    recover_previous_generation,
    serialize_bundle,
    verify_artifact_generation,
)
from backend.train_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_REGRESSOR


def _build_real_tiny_bundle(model_version, created_at_utc):
    """Build a valid V2 bundle with a tiny deterministic sklearn Pipeline."""
    rng = np.random.default_rng(42)
    n = 12
    X = pd.DataFrame({
        "Attendance Percentage": rng.uniform(50, 100, n),
        "Study Hours per Week": rng.uniform(2, 30, n),
        "Previous Exam Score": rng.uniform(40, 100, n),
        "Assignments Completed (%)": rng.uniform(40, 100, n),
        "Sleep Hours per Night": rng.uniform(5, 9, n),
        "Extracurricular Activities": rng.choice(["Yes", "No"], n),
        "Internet Access at Home": rng.choice(["Yes", "No"], n),
    })
    y = pd.Series([50.0, 55.0, 65.0, 70.0, 82.0, 90.0] * 2, name=TARGET_REGRESSOR)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
        ]
    )
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=2, random_state=42)),
    ])
    pipe.fit(X, y)

    ohe = pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    all_features = NUMERIC_FEATURES + list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))

    prov = build_dataset_provenance(
        dataset_bytes=X.to_csv(index=False).encode("utf-8"),
        dataset_rows=len(X),
        dataset_identifier="deterministic_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": 0.84,
        "rmse": 3.9,
        "mae": 3.1,
        "cv_rmse_mean": 4.1,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.81,
        "cv_r2_std": 0.03,
        "cv_mae_mean": 3.2,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.85,
        "at_risk_recall": 0.80,
        "at_risk_f1": 0.82,
        "confusion_matrix": [[3, 1, 0], [0, 4, 0], [0, 0, 4]],
    }
    bundle = build_v2_bundle(
        regressor=pipe,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        all_feature_names=all_features,
        feature_importances=pipe.named_steps["regressor"].feature_importances_,
        target_name=TARGET_REGRESSOR,
        random_state=42,
        best_params={"regressor__n_estimators": 2},
        provenance=prov,
        metrics=metrics,
        created_at_utc=created_at_utc,
        model_version=model_version,
    )
    return bundle, X


def test_end_to_end_artifact_lifecycle(tmp_path):
    """Full lifecycle: build -> serialize -> persist -> verify -> load -> corrupt -> recover -> retain."""
    legacy_hash = hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest()

    b1, X = _build_real_tiny_bundle("gen-life-1", "2026-12-08T12:00:00Z")
    b2, _ = _build_real_tiny_bundle("gen-life-2", "2026-12-08T12:05:00Z")
    b3, _ = _build_real_tiny_bundle("gen-life-3", "2026-12-08T12:10:00Z")

    # Serialize and persist gen-1, gen-2, gen-3 with max_generations=2
    raw1 = serialize_bundle(b1)
    assert len(raw1) > 0
    persist_artifact_generation(b1, tmp_path, max_generations=2)
    persist_artifact_generation(b2, tmp_path, max_generations=2)
    r3 = persist_artifact_generation(b3, tmp_path, max_generations=2)

    # Retention kept only gen-2 and gen-3
    remaining = sorted(p.name for p in (tmp_path / GENERATIONS_DIRNAME).iterdir() if p.is_dir())
    assert remaining == ["gen-life-2", "gen-life-3"]

    # Verify and load gen-3
    verified = verify_artifact_generation(tmp_path)
    assert verified["generation_id"] == "gen-life-3"
    assert verified["manifest"] == r3["manifest"]

    loaded = load_artifact_generation(tmp_path)
    assert loaded["generation_id"] == "gen-life-3"
    assert loaded["bundle"]["schema_version"] == SCHEMA_VERSION
    assert loaded["bundle"]["model_version"] == "gen-life-3"
    np.testing.assert_allclose(
        loaded["bundle"]["regressor"].predict(X),
        b3["regressor"].predict(X),
    )

    # Corrupt gen-3 -> loading must fail
    (tmp_path / GENERATIONS_DIRNAME / "gen-life-3" / "model.joblib").write_bytes(b"corrupted-bytes")
    with pytest.raises(ArtifactValidationError):
        load_artifact_generation(tmp_path)

    # Explicit recovery falls back to gen-2, and loading gen-2 succeeds
    recovered = recover_previous_generation(tmp_path)
    assert recovered["generation_id"] == "gen-life-2"
    loaded_recovered = load_artifact_generation(tmp_path)
    assert loaded_recovered["generation_id"] == "gen-life-2"
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "gen-life-2"

    # Protected legacy artifact untouched
    assert hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest() == legacy_hash


@pytest.mark.parametrize(
    "bad_cm",
    [
        [[1, 2], [3, 4]],  # non-3x3
        [[1, -1, 0], [0, 1, 0], [0, 0, 1]],  # negative cell
        [[True, 0, 0], [0, 1, 0], [0, 0, 1]],  # boolean cell
    ],
)
def test_qa_rejects_invalid_confusion_matrix_shapes_and_types(bad_cm):
    """Confusion matrix validator rejects non-3x3, negative, and boolean entries."""
    b, _ = _build_real_tiny_bundle("gen-cm-1", "2026-12-08T12:00:00Z")
    prov = {k: b[k] for k in ("source", "dataset_sha256", "dataset_rows", "dataset_identifier")}
    metrics = {k: b[k] for k in ("r2", "rmse", "mae", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std", "cv_mae_mean", "cv_mae_std", "at_risk_precision", "at_risk_recall", "at_risk_f1")}
    metrics["confusion_matrix"] = bad_cm
    with pytest.raises(ArtifactValidationError, match="confusion_matrix"):
        build_v2_bundle(
            regressor=b["regressor"],
            numeric_features=b["numeric_features"],
            categorical_features=b["categorical_features"],
            all_feature_names=b["all_feature_names"],
            target_name=b["target_name"],
            random_state=42,
            best_params=b["best_params"],
            provenance=prov,
            metrics=metrics,
        )


def test_qa_rejects_booleans_and_out_of_range_risk_metrics():
    """Booleans in numeric/int fields and out-of-range [0,1] risk metrics are rejected."""
    b, _ = _build_real_tiny_bundle("gen-bool-1", "2026-12-08T12:00:00Z")
    prov = {k: b[k] for k in ("source", "dataset_sha256", "dataset_rows", "dataset_identifier")}
    base_metrics = {k: b[k] for k in ("r2", "rmse", "mae", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "cv_r2_std", "cv_mae_mean", "cv_mae_std", "at_risk_precision", "at_risk_recall", "at_risk_f1", "confusion_matrix")}

    with pytest.raises(ArtifactValidationError, match="random_state"):
        build_v2_bundle(
            regressor=b["regressor"],
            numeric_features=b["numeric_features"],
            categorical_features=b["categorical_features"],
            all_feature_names=b["all_feature_names"],
            target_name=b["target_name"],
            random_state=True,
            best_params=b["best_params"],
            provenance=prov,
            metrics=base_metrics,
        )

    bad_metrics = dict(base_metrics)
    bad_metrics["at_risk_recall"] = 1.2
    with pytest.raises(ArtifactValidationError, match=r"\[0\.0, 1\.0\]"):
        build_v2_bundle(
            regressor=b["regressor"],
            numeric_features=b["numeric_features"],
            categorical_features=b["categorical_features"],
            all_feature_names=b["all_feature_names"],
            target_name=b["target_name"],
            random_state=42,
            best_params=b["best_params"],
            provenance=prov,
            metrics=bad_metrics,
        )


def test_qa_no_training_or_artifact_changes_on_module_import():
    """Importing train_model and model_artifact does not run training or modify model/."""
    before_hash = hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "-c", "from backend import train_model, model_artifact"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""
    assert not Path("model/model_manifest.json").exists()
    assert hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest() == before_hash
