"""Unit tests for P6-T04-T05A V2 generation and activation separation.

All tests use isolated temporary directories and synthetic test bundles;
never touches model/model.joblib, data/student_data.csv, or real model/v2/.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend import model_artifact
from backend import train_model
from backend.model_artifact import (
    ArtifactValidationError,
    CURRENT_POINTER_FILENAME,
    GENERATIONS_DIRNAME,
    MANIFEST_FILENAME,
    activate_artifact_generation,
    build_dataset_provenance,
    build_v2_bundle,
    load_artifact_generation,
    persist_artifact_generation,
    validate_manifest,
)


class _PicklableDummyRegressor:
    def predict(self, X):
        return [75.0] * len(X)


def _make_bundle(
    model_version="20261209T000001Z-aaaaaaaa",
    created_at_utc="2026-12-09T00:00:01Z",
):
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
# Generation-only persistence tests
# ---------------------------------------------------------------------------


def test_generation_only_persistence_creates_valid_generation_without_current(tmp_path):
    root = tmp_path / "v2"
    bundle = _make_bundle()

    result = persist_artifact_generation(bundle, root, activate=False)

    gen_dir = Path(result["generation_dir"])
    assert result["generation_id"] == bundle["model_version"]
    assert result["activated"] is False
    assert gen_dir.is_dir()
    assert (gen_dir / "model.joblib").is_file()
    assert (gen_dir / MANIFEST_FILENAME).is_file()
    assert not (root / CURRENT_POINTER_FILENAME).exists()

    # Manifest schema and exact size/hash verification
    validate_manifest(result["manifest"], strict=True)
    artifact_bytes = (gen_dir / "model.joblib").read_bytes()
    assert result["manifest"]["artifact_size_bytes"] == len(artifact_bytes)
    assert result["manifest"]["artifact_sha256"] == hashlib.sha256(artifact_bytes).hexdigest()

    # Explicit generation loading succeeds without CURRENT
    loaded = load_artifact_generation(root, generation_id=result["generation_id"], strict=True)
    assert loaded["generation_id"] == result["generation_id"]
    assert loaded["bundle"]["regressor"].predict([[1]]) == [75.0]
    assert not (root / CURRENT_POINTER_FILENAME).exists()


def test_persist_v2_model_generation_only_preserves_absent_current(tmp_path):
    root = tmp_path / "v2"
    bundle = _make_bundle(model_version="20261209T000002Z-bbbbbbbb")

    result = train_model.persist_v2_model(bundle, artifact_root=root, activate=False)

    assert result["activated"] is False
    assert (root / GENERATIONS_DIRNAME / result["generation_id"] / "model.joblib").is_file()
    assert not (root / CURRENT_POINTER_FILENAME).exists()


def test_generation_only_persistence_preserves_existing_current_and_generations(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa", created_at_utc="2026-12-09T00:00:01Z")
    res1 = persist_artifact_generation(g1, root, activate=True)

    current_path = root / CURRENT_POINTER_FILENAME
    current_bytes_before = current_path.read_bytes()
    g1_artifact_before = (Path(res1["generation_dir"]) / "model.joblib").read_bytes()
    g1_manifest_before = (Path(res1["generation_dir"]) / MANIFEST_FILENAME).read_bytes()

    g2 = _make_bundle(model_version="20261209T000002Z-bbbbbbbb", created_at_utc="2026-12-09T00:00:02Z")
    res2 = persist_artifact_generation(g2, root, activate=False)

    assert res2["activated"] is False
    assert current_path.read_bytes() == current_bytes_before
    assert current_path.read_text(encoding="utf-8").strip() == g1["model_version"]
    assert (Path(res1["generation_dir"]) / "model.joblib").read_bytes() == g1_artifact_before
    assert (Path(res1["generation_dir"]) / MANIFEST_FILENAME).read_bytes() == g1_manifest_before
    assert Path(res2["generation_dir"]).is_dir()


def test_generation_only_persistence_does_not_invoke_retention_cleanup(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa", created_at_utc="2026-12-09T00:00:01Z")
    persist_artifact_generation(g1, root, activate=True, max_generations=1)

    g2 = _make_bundle(model_version="20261209T000002Z-bbbbbbbb", created_at_utc="2026-12-09T00:00:02Z")
    with patch.object(model_artifact, "enforce_retention_policy", wraps=model_artifact.enforce_retention_policy) as spy:
        persist_artifact_generation(g2, root, max_generations=1, activate=False)
        spy.assert_not_called()

    # Both generations remain on disk despite max_generations=1
    assert (root / GENERATIONS_DIRNAME / g1["model_version"]).is_dir()
    assert (root / GENERATIONS_DIRNAME / g2["model_version"]).is_dir()


def test_generation_only_rejects_invalid_bundle_and_non_bool_activate(tmp_path):
    root = tmp_path / "v2"
    bad_bundle = _make_bundle()
    bad_bundle["classifier"] = object()

    with pytest.raises(ArtifactValidationError, match="classifier"):
        persist_artifact_generation(bad_bundle, root, activate=False)
    assert not (root / CURRENT_POINTER_FILENAME).exists()

    good_bundle = _make_bundle(model_version="20261209T000003Z-cccccccc")
    with pytest.raises(ArtifactValidationError, match="boolean"):
        persist_artifact_generation(good_bundle, root, activate="no")
    assert not (root / GENERATIONS_DIRNAME / good_bundle["model_version"]).exists()


def test_generation_only_failed_staging_preserves_existing_state(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa", created_at_utc="2026-12-09T00:00:01Z")
    persist_artifact_generation(g1, root, activate=True)
    current_before = (root / CURRENT_POINTER_FILENAME).read_bytes()

    g2 = _make_bundle(model_version="20261209T000002Z-bbbbbbbb", created_at_utc="2026-12-09T00:00:02Z")
    with patch.object(model_artifact, "_verify_generation_dir", side_effect=ArtifactValidationError("simulated staging failure")):
        with pytest.raises(ArtifactValidationError, match="simulated staging failure"):
            persist_artifact_generation(g2, root, activate=False)

    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before
    assert not (root / GENERATIONS_DIRNAME / g2["model_version"]).exists()
    staging_leftovers = [p for p in (root / GENERATIONS_DIRNAME).iterdir() if p.name.startswith(".staging-")]
    assert staging_leftovers == []


# ---------------------------------------------------------------------------
# Explicit activation tests
# ---------------------------------------------------------------------------


def test_explicit_activation_updates_current_and_is_idempotent(tmp_path):
    root = tmp_path / "v2"
    bundle = _make_bundle(model_version="20261209T000010Z-11111111")
    persist_artifact_generation(bundle, root, activate=False)
    assert not (root / CURRENT_POINTER_FILENAME).exists()

    with patch.object(model_artifact, "enforce_retention_policy") as retention_spy:
        res1 = activate_artifact_generation(root, bundle["model_version"])
        res2 = activate_artifact_generation(root, bundle["model_version"])
        retention_spy.assert_not_called()

    assert res1["generation_id"] == bundle["model_version"]
    assert res1["activated"] is True
    assert res2["generation_id"] == bundle["model_version"]
    assert (root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8") == f"{bundle['model_version']}\n"

    loaded = load_artifact_generation(root, strict=True)
    assert loaded["generation_id"] == bundle["model_version"]


@pytest.mark.parametrize(
    "bad_id",
    [
        None,
        "",
        "   ",
        "..",
        "../evil",
        "../../etc",
        "/abs/path",
        "C:\\evil\\gen",
        "gen/nested",
        "gen\\nested",
        12345,
    ],
)
def test_activation_rejects_invalid_and_traversal_generation_ids(tmp_path, bad_id):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa")
    persist_artifact_generation(g1, root, activate=True)
    current_before = (root / CURRENT_POINTER_FILENAME).read_bytes()

    with pytest.raises(ArtifactValidationError):
        activate_artifact_generation(root, bad_id)

    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before


def test_activation_rejects_missing_generation_and_does_not_recover(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa")
    persist_artifact_generation(g1, root, activate=True)
    current_before = (root / CURRENT_POINTER_FILENAME).read_bytes()

    with patch.object(model_artifact, "recover_previous_generation") as rec_spy:
        with pytest.raises(ArtifactValidationError):
            activate_artifact_generation(root, "20261209T999999Z-deadbeef")
        rec_spy.assert_not_called()

    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before


def test_activation_rejects_corrupted_hash_wrong_size_and_malformed_manifest(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa", created_at_utc="2026-12-09T00:00:01Z")
    persist_artifact_generation(g1, root, activate=True)
    current_before = (root / CURRENT_POINTER_FILENAME).read_bytes()

    # Case 1: Corrupted artifact bytes (hash mismatch)
    g2 = _make_bundle(model_version="20261209T000002Z-bbbbbbbb", created_at_utc="2026-12-09T00:00:02Z")
    res2 = persist_artifact_generation(g2, root, activate=False)
    art2 = Path(res2["generation_dir"]) / "model.joblib"
    orig_bytes = art2.read_bytes()
    art2.write_bytes(b"X" + orig_bytes[1:])  # same length, different SHA-256
    with pytest.raises(ArtifactValidationError, match="SHA-256"):
        activate_artifact_generation(root, g2["model_version"])
    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before

    # Case 2: Incorrect manifest file size
    g3 = _make_bundle(model_version="20261209T000003Z-cccccccc", created_at_utc="2026-12-09T00:00:03Z")
    res3 = persist_artifact_generation(g3, root, activate=False)
    man3 = Path(res3["generation_dir"]) / MANIFEST_FILENAME
    manifest_data = json.loads(man3.read_text(encoding="utf-8"))
    manifest_data["artifact_size_bytes"] += 1
    man3.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="size"):
        activate_artifact_generation(root, g3["model_version"])
    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before

    # Case 3: Malformed manifest JSON
    g4 = _make_bundle(model_version="20261209T000004Z-dddddddd", created_at_utc="2026-12-09T00:00:04Z")
    res4 = persist_artifact_generation(g4, root, activate=False)
    (Path(res4["generation_dir"]) / MANIFEST_FILENAME).write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        activate_artifact_generation(root, g4["model_version"])
    assert (root / CURRENT_POINTER_FILENAME).read_bytes() == current_before


def test_activation_validates_strictly_before_writing_current(tmp_path):
    root = tmp_path / "v2"
    g1 = _make_bundle(model_version="20261209T000001Z-aaaaaaaa")
    persist_artifact_generation(g1, root, activate=False)

    with patch.object(
        model_artifact,
        "load_artifact_generation",
        side_effect=ArtifactValidationError("strict validation failed"),
    ) as load_spy:
        with pytest.raises(ArtifactValidationError, match="strict validation failed"):
            activate_artifact_generation(root, g1["model_version"])
        load_spy.assert_called_once_with(root, generation_id=g1["model_version"], strict=True)

    assert not (root / CURRENT_POINTER_FILENAME).exists()


def test_backward_compatibility_default_activate_true(tmp_path):
    root = tmp_path / "v2"
    bundle = _make_bundle(model_version="20261209T000020Z-22222222")

    result = train_model.persist_v2_model(bundle, artifact_root=root)

    assert result["activated"] is True
    assert (root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == bundle["model_version"]
