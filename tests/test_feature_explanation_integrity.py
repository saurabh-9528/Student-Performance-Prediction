"""Tests for Phase 6 Task P6-T03-C2 feature explanation integrity.

Verifies genuine bundle/regressor importance handling, rejection of missing/
malformed/invalid importance arrays without uniform artificial weights, and
honest API/HTML unavailability messaging.
"""

import io
import logging

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from backend.app import EXPLANATION_UNAVAILABLE_MESSAGE, create_app
from backend.model_artifact import (
    build_dataset_provenance,
    build_v2_bundle,
    persist_artifact_generation,
)


class _PicklableRegressorNoImp:
    def predict(self, X):
        return [float(X.iloc[i]["Attendance Percentage"]) for i in range(len(X))]


class _PicklableInnerRegressorWithImp(BaseEstimator):
    def __init__(self, feature_importances_):
        self.feature_importances_ = feature_importances_

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return [82.0] * len(X)


def _create_app_with_bundle(tmp_path, regressor, feature_importances):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n80,80\n",
        dataset_rows=1,
        dataset_identifier="p6_t03_c2_fixture.csv",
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
    bundle = build_v2_bundle(
        regressor=regressor,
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
        feature_importances=feature_importances,
        target_name="Final Score",
        random_state=42,
        best_params={"regressor__n_estimators": 100},
        provenance=prov,
        metrics=metrics,
        created_at_utc="2026-12-08T12:00:00Z",
        model_version="gen-p6-t03-c2",
    )
    persist_artifact_generation(bundle, tmp_path)
    return create_app({"SECRET_KEY": "test-secret", "ARTIFACT_ROOT": tmp_path, "TESTING": True})


def _valid_payload():
    return {
        "Attendance Percentage": 85.0,
        "Study Hours per Week": 15.0,
        "Previous Exam Score": 78.0,
        "Assignments Completed (%)": 90.0,
        "Sleep Hours per Night": 7.5,
        "Extracurricular Activities": "Yes",
        "Internet Access at Home": "Yes",
    }


def test_genuine_bundle_feature_importances_rank_top_three(tmp_path):
    """1. Genuine bundle importances produce ranked top-3 contributing factors."""
    # Highest weights: Sleep Hours (index 4), Assignments (index 3), Study Hours (index 1)
    imp = [0.01, 0.20, 0.02, 0.30, 0.40, 0.01, 0.02, 0.02, 0.02]
    flask_app = _create_app_with_bundle(tmp_path, _PicklableRegressorNoImp(), imp)
    state = flask_app.extensions["model_state"]
    assert state["feature_importances_available"] is True

    resp = flask_app.test_client().post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body.keys()) == {"timestamp", "inputs", "predicted_score", "risk_level", "explanation"}
    assert len(body["explanation"]) == 3
    assert "sleep" in body["explanation"][0].lower()
    assert "assignment" in body["explanation"][1].lower()
    assert "study" in body["explanation"][2].lower()


def test_genuine_regressor_feature_importances_fallback(tmp_path):
    """2. When omitted from bundle, genuine regressor.feature_importances_ is used."""
    imp = np.array([0.50, 0.05, 0.30, 0.10, 0.01, 0.01, 0.01, 0.01, 0.01])
    pipe = Pipeline([("regressor", _PicklableInnerRegressorWithImp(imp))])
    flask_app = _create_app_with_bundle(tmp_path, pipe, feature_importances=None)

    state = flask_app.extensions["model_state"]
    assert state["feature_importances_available"] is True

    resp = flask_app.test_client().post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.get_json()
    assert len(body["explanation"]) == 3
    assert "attendance" in body["explanation"][0].lower()
    assert "previous exam" in body["explanation"][1].lower()


def test_missing_feature_importances_never_uses_uniform_weights(tmp_path):
    """3, 8, 9, 10, 11. Missing importances return explicit unavailable state in JSON and HTML."""
    flask_app = _create_app_with_bundle(tmp_path, _PicklableRegressorNoImp(), feature_importances=None)
    state = flask_app.extensions["model_state"]
    assert state["feature_importances_available"] is False
    assert state["feature_importances"] is None

    # JSON response contract preserved with honest unavailability message
    r_json = flask_app.test_client().post("/predict", json=_valid_payload())
    assert r_json.status_code == 200
    body = r_json.get_json()
    assert set(body.keys()) == {"timestamp", "inputs", "predicted_score", "risk_level", "explanation"}
    assert body["explanation"] == [EXPLANATION_UNAVAILABLE_MESSAGE]

    # HTML result page displays honest message and does NOT claim Top Contributing Factors
    r_html = flask_app.test_client().post("/predict", data=_valid_payload())
    assert r_html.status_code == 200
    assert EXPLANATION_UNAVAILABLE_MESSAGE.encode("utf-8") in r_html.data
    assert b"Top Contributing Factors" not in r_html.data


@pytest.mark.parametrize(
    "bad_importances",
    [
        "not-an-array",  # malformed string
        {"Attendance Percentage": 0.5},  # dict
        [0.5, 0.5],  # wrong length
        [0.1] * 10,  # too long
        [float("nan"), 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # NaN
        [float("inf"), 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # inf
        [-0.1, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # negative
        [True, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # boolean
        [0.0] * 9,  # zero total importance
    ],
)
def test_invalid_feature_importances_rejected_without_uniform_fallback(tmp_path, caplog, bad_importances):
    """4-8. Malformed, wrong-length, NaN/inf, negative, bool, or zero importances fail safely."""
    with caplog.at_level(logging.WARNING):
        flask_app = _create_app_with_bundle(tmp_path, _PicklableRegressorNoImp(), bad_importances)

    state = flask_app.extensions["model_state"]
    assert state["feature_importances_available"] is False
    assert state["feature_importances"] is None
    assert "Invalid feature_importances" in caplog.text

    resp = flask_app.test_client().post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    assert resp.get_json()["explanation"] == [EXPLANATION_UNAVAILABLE_MESSAGE]


def test_batch_prediction_remains_functional_when_importances_unavailable(tmp_path):
    """12. Batch prediction works normally when feature importances are unavailable."""
    flask_app = _create_app_with_bundle(tmp_path, _PicklableRegressorNoImp(), feature_importances=None)
    csv_content = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home\n"
        "88,15,82,90,7.5,Yes,Yes\n"
    )
    resp = flask_app.test_client().post(
        "/batch_predict",
        data={"file": (io.BytesIO(csv_content.encode("utf-8")), "batch.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert b"88.0" in resp.data
    assert b"High Performer" in resp.data
