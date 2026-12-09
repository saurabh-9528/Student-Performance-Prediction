"""Unit tests for Phase 6 Task P6-T02 Flask V2 loading and application factory.

Uses temporary directories and tiny picklable V2 fixtures; never activates
model/v2/ or modifies model/model.joblib.
"""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import joblib
import pytest

from backend import app as app_module
from backend.app import DEFAULT_V2_ARTIFACT_ROOT, create_app
from backend import model_artifact
from backend.model_artifact import (
    ArtifactValidationError,
    CURRENT_POINTER_FILENAME,
    GENERATIONS_DIRNAME,
    MANIFEST_FILENAME,
    build_dataset_provenance,
    build_v2_bundle,
    persist_artifact_generation,
)


class _PicklableFixedRegressor:
    """Deterministic picklable regressor returning a score based on Attendance Percentage."""

    def predict(self, X):
        return [float(X.iloc[i]["Attendance Percentage"]) for i in range(len(X))]


def _make_v2_bundle(model_version="gen-flask-1", include_importances=True):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n85,85\n",
        dataset_rows=1,
        dataset_identifier="flask_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": 0.85,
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
    extra_imp = [0.4, 0.2, 0.2, 0.1, 0.05, 0.01, 0.01, 0.01, 0.02] if include_importances else None
    return build_v2_bundle(
        regressor=_PicklableFixedRegressor(),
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
        feature_importances=extra_imp,
        target_name="Final Score",
        random_state=42,
        best_params={"regressor__n_estimators": 100},
        provenance=prov,
        metrics=metrics,
        created_at_utc="2026-12-08T12:00:00Z",
        model_version=model_version,
    )


def _persist_fixture(tmp_path, model_version="gen-flask-1", include_importances=True):
    bundle = _make_v2_bundle(model_version=model_version, include_importances=include_importances)
    return persist_artifact_generation(bundle, tmp_path)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def test_importing_app_does_not_load_model_or_require_secret_key():
    """Importing app.py succeeds without FLASK_SECRET_KEY or model/v2/."""
    env = {k: v for k, v in os.environ.items() if k != "FLASK_SECRET_KEY"}
    proc = subprocess.run(
        [sys.executable, "-c", "from backend import app; assert hasattr(app, 'create_app')"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_create_app_returns_valid_app_and_isolates_instances(tmp_path):
    """create_app() returns a Flask app with isolated per-instance prediction history."""
    _persist_fixture(tmp_path, "gen-1")
    app1 = create_app({"SECRET_KEY": "test-secret-1", "ARTIFACT_ROOT": tmp_path, "TESTING": True})
    app2 = create_app({"SECRET_KEY": "test-secret-2", "ARTIFACT_ROOT": tmp_path, "TESTING": True})

    payload = {
        "Attendance Percentage": 85,
        "Study Hours per Week": 15,
        "Previous Exam Score": 80,
        "Assignments Completed (%)": 90,
        "Sleep Hours per Night": 7.5,
        "Extracurricular Activities": "Yes",
        "Internet Access at Home": "Yes",
    }
    resp = app1.test_client().post("/predict", json=payload)
    assert resp.status_code == 200
    assert len(app1.extensions["model_state"]["predictions_store"]) == 1
    assert len(app2.extensions["model_state"]["predictions_store"]) == 0


def test_missing_secret_key_fails_safely(tmp_path, monkeypatch):
    """Missing SECRET_KEY and FLASK_SECRET_KEY raises RuntimeError."""
    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
    _persist_fixture(tmp_path, "gen-1")
    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        create_app({"ARTIFACT_ROOT": tmp_path})


# ---------------------------------------------------------------------------
# V2 loading and fail-closed behavior
# ---------------------------------------------------------------------------
def test_create_app_calls_load_artifact_generation_and_default_root(tmp_path):
    """create_app() calls load_artifact_generation() with configured root; default is model/v2."""
    assert DEFAULT_V2_ARTIFACT_ROOT == Path(app_module.__file__).resolve().parent.parent / "model" / "v2"
    _persist_fixture(tmp_path, "gen-1")

    with patch.object(
        app_module, "load_artifact_generation", wraps=model_artifact.load_artifact_generation
    ) as spy_load:
        create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path})
        spy_load.assert_called_once_with(tmp_path, generation_id=None, strict=False)


def test_startup_fails_on_missing_corrupt_or_legacy_v1_without_fallback(tmp_path):
    """Missing V2, invalid manifest, hash mismatch, and legacy V1 fail without fallback or recovery."""
    legacy_hash = hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest()

    # Missing V2 generation
    with pytest.raises(ArtifactValidationError, match="Missing current generation pointer"):
        create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path})

    # Persist valid gen-1 and gen-2
    _persist_fixture(tmp_path, "gen-1")
    r2 = _persist_fixture(tmp_path, "gen-2")
    gen2_dir = Path(r2["generation_dir"])
    artifact_path = gen2_dir / "model.joblib"
    manifest_path = gen2_dir / MANIFEST_FILENAME
    orig_bytes = artifact_path.read_bytes()
    orig_manifest = manifest_path.read_text(encoding="utf-8")

    # Hash mismatch: must fail, must NOT call joblib.load, must NOT modify CURRENT
    artifact_path.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
    with patch.object(model_artifact.joblib, "load") as mock_load:
        with pytest.raises(ArtifactValidationError, match="SHA-256 mismatch"):
            create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path})
        mock_load.assert_not_called()
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "gen-2"
    artifact_path.write_bytes(orig_bytes)

    # Invalid manifest JSON
    manifest_path.write_text("{invalid-json", encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Invalid manifest JSON"):
        create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path})
    manifest_path.write_text(orig_manifest, encoding="utf-8")

    # Legacy V1 bundle placed inside V2 generation rejected
    buf = io.BytesIO()
    joblib.dump({"regressor": _PicklableFixedRegressor(), "classifier": _PicklableFixedRegressor()}, buf)
    v1_bytes = buf.getvalue()
    artifact_path.write_bytes(v1_bytes)
    bad_manifest = json.loads(orig_manifest)
    bad_manifest["artifact_size_bytes"] = len(v1_bytes)
    bad_manifest["artifact_sha256"] = hashlib.sha256(v1_bytes).hexdigest()
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Legacy v1"):
        create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path})

    # Protected legacy model/model.joblib untouched
    assert hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest() == legacy_hash


# ---------------------------------------------------------------------------
# Prediction, batch, export, and dashboard compatibility
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "attendance,expected_risk",
    [
        (59.5, "At-Risk"),
        (65.0, "Average"),
        (85.0, "High Performer"),
    ],
)
def test_single_prediction_uses_v2_regressor_and_score_to_risk(tmp_path, attendance, expected_risk):
    """POST /predict uses V2 regressor, derives risk via score_to_risk(), and preserves keys."""
    _persist_fixture(tmp_path, "gen-1", include_importances=False)
    flask_app = create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path, "TESTING": True})
    assert "classifier" not in flask_app.extensions["model_state"]

    resp = flask_app.test_client().post(
        "/predict",
        json={
            "Attendance Percentage": attendance,
            "Study Hours per Week": 12,
            "Previous Exam Score": 70,
            "Assignments Completed (%)": 80,
            "Sleep Hours per Night": 7.0,
            "Extracurricular Activities": "Yes",
            "Internet Access at Home": "Yes",
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body.keys()) == {"timestamp", "inputs", "predicted_score", "risk_level", "explanation"}
    assert body["predicted_score"] == round(attendance, 1)
    assert body["risk_level"] == expected_risk
    assert body["explanation"] == ["Feature-level explanations are currently unavailable for this model."]


def test_batch_prediction_csv_export_and_dashboard(tmp_path):
    """Batch prediction, CSV download, and dashboard work with V2 regressor state."""
    _persist_fixture(tmp_path, "gen-1")
    flask_app = create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path, "TESTING": True})
    client = flask_app.test_client()

    csv_content = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home\n"
        "50,10,55,60,6.5,No,Yes\n"
        "88,20,85,92,8.0,Yes,Yes\n"
    )
    resp = client.post(
        "/batch_predict",
        data={"file": (io.BytesIO(csv_content.encode("utf-8")), "students.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert b"At-Risk" in resp.data
    assert b"High Performer" in resp.data

    dl = client.get("/download_results")
    assert dl.status_code == 200
    csv_text = dl.data.decode("utf-8")
    assert "Predicted Score,Risk Level" in csv_text
    assert "50.0,At-Risk" in csv_text
    assert "88.0,High Performer" in csv_text

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 2
