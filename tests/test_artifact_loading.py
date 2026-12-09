"""Execution-based tests for Phase 5 Task P5-T04 artifact validation & loading safeguards.

Uses isolated temporary directories and picklable fixtures; never reads or
modifies model/model.joblib or model/model_manifest.json.
"""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import joblib
import pytest

from backend import model_artifact
from backend.model_artifact import (
    ArtifactValidationError,
    CURRENT_POINTER_FILENAME,
    GENERATIONS_DIRNAME,
    MANIFEST_FILENAME,
    REQUIRED_BUNDLE_KEYS,
    build_dataset_provenance,
    build_manifest,
    build_v2_bundle,
    load_artifact_generation,
    persist_artifact_generation,
    recover_previous_generation,
)


class _PicklableRegressor:
    def predict(self, X):
        return [72.0] * len(X)


def _make_bundle(model_version="gen-v2-1", created_at_utc="2026-12-08T12:00:00Z"):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n80,75\n",
        dataset_rows=1,
        dataset_identifier="synthetic_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": 0.85,
        "rmse": 3.6,
        "mae": 2.8,
        "cv_rmse_mean": 3.7,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.83,
        "cv_r2_std": 0.03,
        "cv_mae_mean": 2.9,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.9,
        "at_risk_recall": 0.86,
        "at_risk_f1": 0.88,
        "confusion_matrix": [[10, 1, 0], [1, 20, 1], [0, 1, 16]],
    }
    return build_v2_bundle(
        regressor=_PicklableRegressor(),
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
        best_params={"regressor__n_estimators": 100},
        provenance=prov,
        metrics=metrics,
        created_at_utc=created_at_utc,
        model_version=model_version,
    )


def _tamper_manifest_and_rehash(gen_dir, base_manifest, mutate_manifest_fn, new_bundle=None):
    """Helper to write a modified bundle/manifest pair for consistency testing."""
    manifest_path = gen_dir / MANIFEST_FILENAME
    artifact_path = gen_dir / "model.joblib"
    if new_bundle is not None:
        buf = model_artifact.io.BytesIO()
        joblib.dump(new_bundle, buf)
        raw = buf.getvalue()
        artifact_path.write_bytes(raw)
    else:
        raw = artifact_path.read_bytes()
    manifest = json.loads(json.dumps(base_manifest))
    manifest["artifact_size_bytes"] = len(raw)
    manifest["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    mutate_manifest_fn(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


# ---------------------------------------------------------------------------
# Successful loading
# ---------------------------------------------------------------------------
def test_load_artifact_generation_success_and_explicit_id(tmp_path):
    """Valid V2 generation loads via CURRENT and via explicit generation_id."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    r1 = persist_artifact_generation(b1, tmp_path)
    r2 = persist_artifact_generation(b2, tmp_path)

    loaded_current = load_artifact_generation(tmp_path)
    assert loaded_current["generation_id"] == "gen-2"
    assert loaded_current["manifest"] == r2["manifest"]
    assert REQUIRED_BUNDLE_KEYS.issubset(set(loaded_current["bundle"].keys()))
    assert loaded_current["bundle"]["regressor"].predict([[1]]) == [72.0]

    loaded_explicit = load_artifact_generation(tmp_path, generation_id="gen-1")
    assert loaded_explicit["generation_id"] == "gen-1"
    assert loaded_explicit["manifest"] == r1["manifest"]


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------
def test_load_rejects_missing_invalid_and_strict_manifest(tmp_path):
    """Missing manifest, bad JSON, unsupported schema, missing field, and strict extra key fail."""
    b1 = _make_bundle("gen-1")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])
    manifest_path = gen_dir / MANIFEST_FILENAME
    orig_manifest_text = manifest_path.read_text(encoding="utf-8")

    # Strict mode rejects unexpected field
    extra = json.loads(orig_manifest_text)
    extra["unexpected_field"] = "nope"
    manifest_path.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Unexpected manifest keys"):
        load_artifact_generation(tmp_path, strict=True)

    # Unsupported schema version
    bad_schema = json.loads(orig_manifest_text)
    bad_schema["schema_version"] = "1.0.0"
    manifest_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Unsupported schema_version"):
        load_artifact_generation(tmp_path)

    # Missing required field
    missing_field = json.loads(orig_manifest_text)
    del missing_field["target_name"]
    manifest_path.write_text(json.dumps(missing_field), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Missing required manifest keys"):
        load_artifact_generation(tmp_path)

    # Invalid artifact filename
    bad_file = json.loads(orig_manifest_text)
    bad_file["artifact_filename"] = "../escape.joblib"
    manifest_path.write_text(json.dumps(bad_file), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Unsafe artifact_filename"):
        load_artifact_generation(tmp_path)

    # Invalid JSON
    manifest_path.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Invalid manifest JSON"):
        load_artifact_generation(tmp_path)

    # Missing manifest
    manifest_path.unlink()
    with pytest.raises(ArtifactValidationError, match="Missing manifest"):
        load_artifact_generation(tmp_path)


def test_load_rejects_bundle_manifest_mismatches(tmp_path):
    """Bundle/manifest mismatches on model_version, dataset_sha256, and feature_schema fail."""
    b1 = _make_bundle("gen-1")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])
    base_manifest = res["manifest"]

    # model_version mismatch
    b_other = _make_bundle("gen-other")
    _tamper_manifest_and_rehash(
        gen_dir, base_manifest, lambda m: m.__setitem__("model_version", "gen-1"), new_bundle=b_other
    )
    with pytest.raises(ArtifactValidationError, match="model_version"):
        load_artifact_generation(tmp_path)

    # dataset_sha256 mismatch (manifest agrees internally, differs from bundle)
    _tamper_manifest_and_rehash(
        gen_dir,
        base_manifest,
        lambda m: (
            m.__setitem__("dataset_sha256", "f" * 64),
            m["data_provenance"].__setitem__("dataset_sha256", "f" * 64),
        ),
        new_bundle=b1,
    )
    with pytest.raises(ArtifactValidationError, match="dataset_sha256"):
        load_artifact_generation(tmp_path)

    # feature_schema mismatch
    _tamper_manifest_and_rehash(
        gen_dir,
        base_manifest,
        lambda m: m["feature_schema"]["all_feature_names"].append("Extra_Col"),
        new_bundle=b1,
    )
    with pytest.raises(ArtifactValidationError, match="feature_schema"):
        load_artifact_generation(tmp_path)


# ---------------------------------------------------------------------------
# Integrity & Deserialization safety
# ---------------------------------------------------------------------------
def test_load_verifies_hash_and_size_before_joblib_load(tmp_path):
    """joblib.load() is NOT called when hash or size verification fails or artifact is missing."""
    b1 = _make_bundle("gen-1")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])
    artifact_path = gen_dir / "model.joblib"
    orig_bytes = artifact_path.read_bytes()

    with patch.object(model_artifact.joblib, "load") as mock_load:
        # Hash mismatch
        artifact_path.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
        with pytest.raises(ArtifactValidationError, match="SHA-256 mismatch"):
            load_artifact_generation(tmp_path)
        mock_load.assert_not_called()

        # Size mismatch
        artifact_path.write_bytes(orig_bytes + b"\x00")
        with pytest.raises(ArtifactValidationError, match="size mismatch"):
            load_artifact_generation(tmp_path)
        mock_load.assert_not_called()

        # Missing artifact
        artifact_path.unlink()
        with pytest.raises(ArtifactValidationError, match="Missing artifact"):
            load_artifact_generation(tmp_path)
        mock_load.assert_not_called()


def test_load_wraps_deserialization_errors_and_rejects_invalid_bundle(tmp_path):
    """Deserialization failures and invalid/legacy deserialized objects raise ArtifactValidationError."""
    b1 = _make_bundle("gen-1")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])

    # Deserialization exception wrapped cleanly
    with patch.object(model_artifact.joblib, "load", side_effect=RuntimeError("corrupt pickle stream")):
        with pytest.raises(ArtifactValidationError, match="Failed to deserialize artifact payload"):
            load_artifact_generation(tmp_path)

    # Deserialized legacy v1 bundle (with classifier) rejected even if hash matches
    legacy_payload = {"regressor": _PicklableRegressor(), "classifier": _PicklableRegressor()}
    buf = model_artifact.io.BytesIO()
    joblib.dump(legacy_payload, buf)
    raw = buf.getvalue()
    (gen_dir / "model.joblib").write_bytes(raw)
    manifest = json.loads((gen_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    manifest["artifact_size_bytes"] = len(raw)
    manifest["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    (gen_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactValidationError, match="Legacy v1"):
        load_artifact_generation(tmp_path)


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_gen_id",
    [
        "",
        "..",
        "../gen-1",
        "../../etc",
        "/abs/path",
        "C:\\evil\\gen",
        "gen/nested",
        "gen\\nested",
    ],
)
def test_load_rejects_invalid_and_traversal_generation_ids(tmp_path, bad_gen_id):
    """Path traversal, absolute paths, drive paths, and invalid generation IDs are rejected."""
    with pytest.raises(ArtifactValidationError, match="Invalid generation_id"):
        load_artifact_generation(tmp_path, generation_id=bad_gen_id)


def test_load_rejects_symlink_escape(tmp_path):
    """Symlinked generation or artifact escapes are rejected before deserialization."""
    b1 = _make_bundle("gen-1")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])
    artifact_path = gen_dir / "model.joblib"
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(artifact_path.read_bytes())
    artifact_path.unlink()

    try:
        os.symlink(outside, artifact_path)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlink creation")

    with patch.object(model_artifact.joblib, "load") as mock_load:
        with pytest.raises(ArtifactValidationError, match="Symlink artifact file rejected"):
            load_artifact_generation(tmp_path)
        mock_load.assert_not_called()


# ---------------------------------------------------------------------------
# Recovery integration
# ---------------------------------------------------------------------------
def test_recovery_and_loading_interaction(tmp_path):
    """Corrupt CURRENT is not silently loaded; explicit recovery selects valid previous generation."""
    legacy_hash = hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest()

    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    persist_artifact_generation(b1, tmp_path)
    persist_artifact_generation(b2, tmp_path)

    # Corrupt gen-2 (CURRENT): load_artifact_generation must fail, not silently fall back
    (tmp_path / GENERATIONS_DIRNAME / "gen-2" / "model.joblib").write_bytes(b"corrupted")
    with pytest.raises(ArtifactValidationError, match="size mismatch|SHA-256 mismatch"):
        load_artifact_generation(tmp_path)

    # Explicit recovery selects gen-1, and then loading succeeds
    recovered = recover_previous_generation(tmp_path)
    assert recovered["generation_id"] == "gen-1"
    loaded = load_artifact_generation(tmp_path)
    assert loaded["generation_id"] == "gen-1"

    # Missing or malformed CURRENT: load fails until explicit recovery runs
    (tmp_path / CURRENT_POINTER_FILENAME).unlink()
    with pytest.raises(ArtifactValidationError, match="Missing current"):
        load_artifact_generation(tmp_path)
    recover_previous_generation(tmp_path)
    assert load_artifact_generation(tmp_path)["generation_id"] == "gen-1"

    (tmp_path / CURRENT_POINTER_FILENAME).write_text("../bad", encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Invalid current"):
        load_artifact_generation(tmp_path)
    recover_previous_generation(tmp_path)
    assert load_artifact_generation(tmp_path)["generation_id"] == "gen-1"

    # No valid generation -> controlled error
    (tmp_path / GENERATIONS_DIRNAME / "gen-1" / MANIFEST_FILENAME).unlink()
    with pytest.raises(ArtifactValidationError, match="No valid artifact generation"):
        recover_previous_generation(tmp_path)

    # Protected legacy model untouched
    assert hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest() == legacy_hash
