"""Unit tests for Phase 5 Task P5-T03 integrity, atomic persistence, recovery, and retention.

All tests use isolated temporary directories and tiny picklable fixtures;
never touches model/model.joblib or model/model_manifest.json.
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
    build_dataset_provenance,
    build_v2_bundle,
    enforce_retention_policy,
    persist_artifact_generation,
    recover_previous_generation,
    serialize_bundle,
    validate_manifest,
    verify_artifact_generation,
)


class _PicklableDummyRegressor:
    def predict(self, X):
        return [75.0] * len(X)


def _make_bundle(model_version="20261208T120000Z-aaaaaaaa", created_at_utc="2026-12-08T12:00:00Z"):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n85,80\n",
        dataset_rows=1,
        dataset_identifier="synthetic_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": 0.86,
        "rmse": 3.5,
        "mae": 2.7,
        "cv_rmse_mean": 3.6,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.84,
        "cv_r2_std": 0.03,
        "cv_mae_mean": 2.8,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.9,
        "at_risk_recall": 0.85,
        "at_risk_f1": 0.87,
        "confusion_matrix": [[10, 1, 0], [1, 20, 1], [0, 1, 16]],
    }
    return build_v2_bundle(
        regressor=_PicklableDummyRegressor(),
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


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
def test_serialize_bundle_exact_bytes_and_single_dump(tmp_path):
    """Bundle is serialized once; manifest hashes those exact bytes."""
    bundle = _make_bundle()
    with patch.object(model_artifact.joblib, "dump", wraps=joblib.dump) as spy_dump:
        res = persist_artifact_generation(bundle, tmp_path)

    assert spy_dump.call_count == 1
    artifact_path = Path(res["generation_dir"]) / "model.joblib"
    disk_bytes = artifact_path.read_bytes()
    assert res["manifest"]["artifact_sha256"] == hashlib.sha256(disk_bytes).hexdigest()
    assert res["manifest"]["artifact_size_bytes"] == len(disk_bytes)


def test_serialize_bundle_rejects_invalid_and_empty_payloads():
    """Invalid bundles and empty serialized payloads are rejected."""
    with pytest.raises(ArtifactValidationError):
        serialize_bundle({"regressor": _PicklableDummyRegressor()})

    bundle = _make_bundle()
    with patch.object(model_artifact.joblib, "dump", lambda b, buf: None):
        with pytest.raises(ArtifactValidationError, match="empty"):
            serialize_bundle(bundle)


# ---------------------------------------------------------------------------
# Successful persistence
# ---------------------------------------------------------------------------
def test_persist_artifact_generation_success(tmp_path):
    """New generation is persisted, verified, and referenced by CURRENT."""
    bundle = _make_bundle()
    res = persist_artifact_generation(bundle, tmp_path)
    verified = verify_artifact_generation(tmp_path)

    assert verified["generation_id"] == bundle["model_version"]
    assert verified["manifest"] == res["manifest"]
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == bundle["model_version"]


# ---------------------------------------------------------------------------
# Atomicity and crash safety
# ---------------------------------------------------------------------------
def test_crash_while_writing_artifact_preserves_previous(tmp_path):
    """Failure during artifact write leaves previous generation active and valid."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    with patch.object(model_artifact, "_write_bytes_atomic", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            persist_artifact_generation(b2, tmp_path)

    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-1"
    assert not (tmp_path / GENERATIONS_DIRNAME / "gen-2").exists()


def test_crash_while_writing_manifest_preserves_previous(tmp_path):
    """Failure during manifest write leaves previous generation active and cleans staging."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    orig_write = model_artifact._write_bytes_atomic
    calls = {"n": 0}

    def fail_on_manifest(target, data):
        calls["n"] += 1
        if Path(target).name == MANIFEST_FILENAME:
            raise OSError("manifest write failed")
        return orig_write(target, data)

    with patch.object(model_artifact, "_write_bytes_atomic", side_effect=fail_on_manifest):
        with pytest.raises(OSError, match="manifest write failed"):
            persist_artifact_generation(b2, tmp_path)

    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-1"
    assert not (tmp_path / GENERATIONS_DIRNAME / "gen-2").exists()


def test_crash_before_validation_and_before_pointer_publication(tmp_path):
    """Failure during staging verification or pointer publication leaves gen-1 recoverable."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    with patch.object(model_artifact, "_verify_generation_dir", side_effect=ArtifactValidationError("staged check failed")):
        with pytest.raises(ArtifactValidationError, match="staged check failed"):
            persist_artifact_generation(b2, tmp_path)
    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-1"

    orig_replace = model_artifact.os.replace

    def fail_on_pointer_replace(src, dst):
        if Path(dst).name == CURRENT_POINTER_FILENAME:
            raise OSError("pointer replace failed")
        return orig_replace(src, dst)

    with patch.object(model_artifact.os, "replace", side_effect=fail_on_pointer_replace):
        with pytest.raises(OSError, match="pointer replace failed"):
            persist_artifact_generation(b2, tmp_path)

    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-1"


# ---------------------------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------------------------
def test_integrity_verification_rejects_corruption_and_missing_files(tmp_path):
    """Hash mismatch, size mismatch, missing files, invalid JSON, and wrong schema are rejected."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    res = persist_artifact_generation(b1, tmp_path)
    gen_dir = Path(res["generation_dir"])
    artifact_path = gen_dir / "model.joblib"
    manifest_path = gen_dir / MANIFEST_FILENAME

    # Hash mismatch (same length, altered byte)
    orig_bytes = artifact_path.read_bytes()
    tampered = bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:]
    artifact_path.write_bytes(tampered)
    with pytest.raises(ArtifactValidationError, match="SHA-256 mismatch"):
        verify_artifact_generation(tmp_path)

    # Size mismatch
    artifact_path.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(ArtifactValidationError, match="size mismatch"):
        verify_artifact_generation(tmp_path)

    # Missing artifact
    artifact_path.unlink()
    with pytest.raises(ArtifactValidationError, match="Missing artifact"):
        verify_artifact_generation(tmp_path)
    artifact_path.write_bytes(orig_bytes)

    # Wrong schema version in manifest
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["schema_version"] = "1.0.0"
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Unsupported schema_version"):
        verify_artifact_generation(tmp_path)

    # Invalid JSON manifest
    manifest_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="Invalid manifest JSON"):
        verify_artifact_generation(tmp_path)

    # Missing manifest
    manifest_path.unlink()
    with pytest.raises(ArtifactValidationError, match="Missing manifest"):
        verify_artifact_generation(tmp_path)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------
def test_recover_previous_generation_skips_corrupted_and_incomplete(tmp_path):
    """Recovery falls back to newest valid generation and ignores corrupted/incomplete ones."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    b3 = _make_bundle("gen-3", "2026-12-08T12:10:00Z")
    persist_artifact_generation(b1, tmp_path)
    persist_artifact_generation(b2, tmp_path)
    persist_artifact_generation(b3, tmp_path)

    # Corrupt gen-3 (current) and gen-2 (backup), plus add incomplete staging dir
    (tmp_path / GENERATIONS_DIRNAME / "gen-3" / "model.joblib").write_bytes(b"corrupt")
    (tmp_path / GENERATIONS_DIRNAME / "gen-2" / MANIFEST_FILENAME).unlink()
    (tmp_path / GENERATIONS_DIRNAME / ".staging-incomplete").mkdir()

    recovered = recover_previous_generation(tmp_path)
    assert recovered["generation_id"] == "gen-1"
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "gen-1"


def test_recover_when_current_pointer_missing_or_invalid(tmp_path):
    """Recovery restores CURRENT when missing or pointing to nonexistent generation."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    (tmp_path / CURRENT_POINTER_FILENAME).write_text("nonexistent-gen", encoding="utf-8")
    assert recover_previous_generation(tmp_path)["generation_id"] == "gen-1"

    (tmp_path / CURRENT_POINTER_FILENAME).unlink()
    assert recover_previous_generation(tmp_path)["generation_id"] == "gen-1"


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------
def test_retention_policy_bounded_and_preserves_active_and_unrelated_files(tmp_path):
    """Retention keeps max_generations, never deletes CURRENT or unrelated files."""
    unrelated = tmp_path / "user_notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    legacy_hash = hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest()

    for idx in range(1, 5):
        b = _make_bundle(f"gen-{idx}", f"2026-12-08T12:0{idx}:00Z")
        persist_artifact_generation(b, tmp_path, max_generations=2)

    remaining = sorted(p.name for p in (tmp_path / GENERATIONS_DIRNAME).iterdir() if p.is_dir())
    assert remaining == ["gen-3", "gen-4"]
    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-4"
    assert unrelated.read_text(encoding="utf-8") == "keep me"

    # Active generation must never be deleted even if older than others
    (tmp_path / CURRENT_POINTER_FILENAME).write_text("gen-3\n", encoding="utf-8")
    enforce_retention_policy(tmp_path, max_generations=1)
    remaining_after = sorted(p.name for p in (tmp_path / GENERATIONS_DIRNAME).iterdir() if p.is_dir())
    assert remaining_after == ["gen-3"]

    # Protected legacy artifact untouched
    assert hashlib.sha256(Path("model/model.joblib").read_bytes()).hexdigest() == legacy_hash


# ---------------------------------------------------------------------------
# P5-T03-C1: Path traversal, symlink escape, collision, post-rename crash, retention
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_filename",
    [
        "../other.bin",
        "../../other.bin",
        "/abs/model.joblib",
        "C:\\evil\\model.joblib",
        "sub/model.joblib",
        "sub\\model.joblib",
        "other.joblib",
    ],
)
def test_artifact_filename_traversal_and_unexpected_names_rejected(tmp_path, bad_filename):
    """Manifests with traversal, absolute, drive, separator, or unexpected filenames are rejected."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    res = persist_artifact_generation(b1, tmp_path)
    manifest_path = Path(res["generation_dir"]) / MANIFEST_FILENAME

    bad_manifest = dict(res["manifest"])
    bad_manifest["artifact_filename"] = bad_filename
    with pytest.raises(ArtifactValidationError):
        validate_manifest(bad_manifest)

    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        verify_artifact_generation(tmp_path)


def test_symlink_escape_rejected(tmp_path):
    """Symlinked artifact or generation directory is rejected."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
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

    with pytest.raises(ArtifactValidationError, match="Symlink artifact file rejected"):
        verify_artifact_generation(tmp_path)


def test_same_second_same_dataset_generates_unique_versions(tmp_path):
    """Repeated same-dataset, same-second builds produce unique non-colliding generations."""
    b1 = _make_bundle(model_version=None, created_at_utc="2026-12-08T12:00:00Z")
    b2 = _make_bundle(model_version=None, created_at_utc="2026-12-08T12:00:00Z")

    assert b1["model_version"] != b2["model_version"]
    r1 = persist_artifact_generation(b1, tmp_path)
    r2 = persist_artifact_generation(b2, tmp_path)
    assert r1["generation_id"] != r2["generation_id"]
    assert verify_artifact_generation(tmp_path)["generation_id"] == r2["generation_id"]


def test_existing_generation_directory_collision_preserves_active(tmp_path):
    """Explicit generation_id collision raises ArtifactValidationError without damaging active."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    b2 = _make_bundle("gen-1", "2026-12-08T12:05:00Z")
    with pytest.raises(ArtifactValidationError, match="Generation already exists"):
        persist_artifact_generation(b2, tmp_path, generation_id="gen-1")

    assert verify_artifact_generation(tmp_path)["generation_id"] == "gen-1"


def test_crash_after_rename_before_current_pointer_preserves_recovery(tmp_path):
    """Crash after final dir rename but before CURRENT replacement keeps old CURRENT and recovers to gen-1."""
    b1 = _make_bundle("gen-1", "2026-12-08T12:00:00Z")
    persist_artifact_generation(b1, tmp_path)

    b2 = _make_bundle("gen-2", "2026-12-08T12:05:00Z")
    orig_replace = model_artifact.os.replace

    def fail_after_dir_rename(src, dst):
        if Path(dst).name == CURRENT_POINTER_FILENAME:
            raise OSError("simulated crash before CURRENT update")
        return orig_replace(src, dst)

    with patch.object(model_artifact.os, "replace", side_effect=fail_after_dir_rename):
        with pytest.raises(OSError, match="simulated crash before CURRENT update"):
            persist_artifact_generation(b2, tmp_path)

    # gen-2 directory was renamed, but CURRENT still points to gen-1
    assert (tmp_path / GENERATIONS_DIRNAME / "gen-2").is_dir()
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "gen-1"

    # Recovery must preserve and select gen-1, NOT the unreferenced gen-2
    recovered = recover_previous_generation(tmp_path)
    assert recovered["generation_id"] == "gen-1"
    assert (tmp_path / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "gen-1"


def test_retention_with_missing_or_malformed_current(tmp_path):
    """Retention prunes deterministically when CURRENT is missing or malformed."""
    for idx in range(1, 4):
        b = _make_bundle(f"gen-{idx}", f"2026-12-08T12:0{idx}:00Z")
        persist_artifact_generation(b, tmp_path, max_generations=5)

    (tmp_path / CURRENT_POINTER_FILENAME).unlink()
    removed_missing = enforce_retention_policy(tmp_path, max_generations=2)
    assert removed_missing == ["gen-1"]

    (tmp_path / CURRENT_POINTER_FILENAME).write_text("../bad-pointer", encoding="utf-8")
    removed_malformed = enforce_retention_policy(tmp_path, max_generations=1)
    assert removed_malformed == ["gen-2"]
    assert sorted(p.name for p in (tmp_path / GENERATIONS_DIRNAME).iterdir() if p.is_dir()) == ["gen-3"]
