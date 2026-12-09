"""Unit tests for P6-T04-T05C strict V2 bundle schema compatibility.

Covers REQUIRED_BUNDLE_KEYS, OPTIONAL_BUNDLE_KEYS (feature_importances and
synthetic_prototype_evaluation), rejection of unexpected keys in strict mode,
and validation of optional metadata values using isolated synthetic fixtures.
"""

import numpy as np
import pytest

from backend.model_artifact import (
    ArtifactValidationError,
    OPTIONAL_BUNDLE_KEYS,
    REQUIRED_BUNDLE_KEYS,
    build_dataset_provenance,
    build_v2_bundle,
    validate_v2_bundle,
)


class _PicklableDummyRegressor:
    def predict(self, X):
        return [75.0] * len(X)


def _make_base_bundle():
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n85,80\n",
        dataset_rows=1,
        dataset_identifier="synthetic_fixture.csv",
        source="synthetic",
    )
    metrics = {
        "r2": 0.87,
        "rmse": 3.5,
        "mae": 2.8,
        "cv_rmse_mean": 3.6,
        "cv_rmse_std": 0.2,
        "cv_r2_mean": 0.85,
        "cv_r2_std": 0.02,
        "cv_mae_mean": 2.85,
        "cv_mae_std": 0.15,
        "at_risk_precision": 0.86,
        "at_risk_recall": 0.77,
        "at_risk_f1": 0.81,
        "confusion_matrix": [[12, 3, 0], [2, 36, 1], [0, 2, 4]],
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
        best_params={"regressor__n_estimators": 500},
        provenance=prov,
        metrics=metrics,
        created_at_utc="2026-12-08T18:39:06Z",
        model_version="20261208T183906Z-04c93455-870c5601",
    )


def _valid_importances():
    return np.array([0.4, 0.2, 0.2, 0.08, 0.05, 0.02, 0.02, 0.015, 0.015], dtype=float)


def _valid_synthetic_eval():
    return {
        "r2_threshold": 0.70,
        "r2_actual": 0.87,
        "passed": True,
        "real_world_valid": False,
        "data_source": "synthetic",
    }


# ---------------------------------------------------------------------------
# Strict schema key tests
# ---------------------------------------------------------------------------


def test_strict_validation_accepts_required_only_and_optional_fields():
    assert OPTIONAL_BUNDLE_KEYS == frozenset(
        {"feature_importances", "synthetic_prototype_evaluation"}
    )

    bundle = _make_base_bundle()
    assert set(bundle.keys()) == REQUIRED_BUNDLE_KEYS
    validate_v2_bundle(bundle, strict=True)

    bundle_fi = dict(bundle, feature_importances=_valid_importances())
    validate_v2_bundle(bundle_fi, strict=True)

    bundle_eval = dict(bundle, synthetic_prototype_evaluation=_valid_synthetic_eval())
    validate_v2_bundle(bundle_eval, strict=True)

    bundle_both = dict(
        bundle,
        feature_importances=_valid_importances(),
        synthetic_prototype_evaluation=_valid_synthetic_eval(),
    )
    validate_v2_bundle(bundle_both, strict=True)


def test_strict_validation_rejects_missing_required_and_unexpected_keys():
    bundle = _make_base_bundle()

    missing_bundle = dict(bundle)
    del missing_bundle["r2"]
    with pytest.raises(ArtifactValidationError, match="Missing required bundle keys"):
        validate_v2_bundle(missing_bundle, strict=True)

    extra_bundle = dict(bundle, unexpected_extra_key="should_fail")
    with pytest.raises(ArtifactValidationError, match="Unexpected bundle keys in strict mode"):
        validate_v2_bundle(extra_bundle, strict=True)


# ---------------------------------------------------------------------------
# feature_importances validation tests
# ---------------------------------------------------------------------------


def test_feature_importances_accepts_none_and_rejects_invalid_types_or_shapes():
    bundle = _make_base_bundle()
    validate_v2_bundle(dict(bundle, feature_importances=None), strict=True)

    for bad in (
        {"a": 1.0},
        "0.1,0.9",
        0.5,
        np.ones((3, 3)),
        [0.5, 0.5],  # wrong length (2 != 9)
    ):
        with pytest.raises(ArtifactValidationError):
            validate_v2_bundle(dict(bundle, feature_importances=bad), strict=True)


@pytest.mark.parametrize(
    "bad_element",
    [float("nan"), float("inf"), float("-inf"), -0.01, True, False, "0.5", None],
)
def test_feature_importances_rejects_non_finite_negative_bool_and_non_numeric(bad_element):
    bundle = _make_base_bundle()
    vals = [0.2, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, bad_element]
    with pytest.raises(ArtifactValidationError):
        validate_v2_bundle(dict(bundle, feature_importances=vals), strict=True)


def test_feature_importances_rejects_zero_total():
    bundle = _make_base_bundle()
    with pytest.raises(ArtifactValidationError, match="positive total"):
        validate_v2_bundle(dict(bundle, feature_importances=[0.0] * 9), strict=True)


# ---------------------------------------------------------------------------
# synthetic_prototype_evaluation validation tests
# ---------------------------------------------------------------------------


def test_synthetic_eval_accepts_none_and_valid_dict():
    bundle = _make_base_bundle()
    validate_v2_bundle(dict(bundle, synthetic_prototype_evaluation=None), strict=True)
    validate_v2_bundle(
        dict(bundle, synthetic_prototype_evaluation=_valid_synthetic_eval()),
        strict=True,
    )


def test_synthetic_eval_rejects_non_dict_and_missing_or_extra_keys():
    bundle = _make_base_bundle()

    with pytest.raises(ArtifactValidationError, match="must be a dict"):
        validate_v2_bundle(dict(bundle, synthetic_prototype_evaluation=["bad"]), strict=True)

    missing = _valid_synthetic_eval()
    del missing["passed"]
    with pytest.raises(ArtifactValidationError, match="Missing synthetic_prototype_evaluation"):
        validate_v2_bundle(dict(bundle, synthetic_prototype_evaluation=missing), strict=True)

    extra = dict(_valid_synthetic_eval(), extra="nope")
    with pytest.raises(ArtifactValidationError, match="Unexpected synthetic_prototype_evaluation"):
        validate_v2_bundle(dict(bundle, synthetic_prototype_evaluation=extra), strict=True)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("r2_threshold", "0.7"),
        ("r2_threshold", True),
        ("r2_threshold", float("nan")),
        ("r2_threshold", float("inf")),
        ("r2_threshold", 0.0),
        ("r2_threshold", -0.5),
        ("r2_threshold", 1.5),
        ("r2_actual", "0.87"),
        ("r2_actual", False),
        ("r2_actual", float("nan")),
        ("r2_actual", float("-inf")),
        ("passed", "true"),
        ("passed", 1),
        ("real_world_valid", "false"),
        ("real_world_valid", 0),
        ("real_world_valid", True),  # cannot be True for synthetic provenance
        ("data_source", "real"),     # inconsistent with bundle["source"] == "synthetic"
        ("data_source", "unknown"),
    ],
)
def test_synthetic_eval_rejects_invalid_field_values(field, bad_value):
    bundle = _make_base_bundle()
    ev = _valid_synthetic_eval()
    ev[field] = bad_value
    with pytest.raises(ArtifactValidationError):
        validate_v2_bundle(dict(bundle, synthetic_prototype_evaluation=ev), strict=True)
