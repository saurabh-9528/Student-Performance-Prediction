"""Unit and integration tests for Phase 6 Task P6-T03 strict validation & template fixes.

Uses isolated temporary directories and deterministic picklable V2 fixtures;
never creates model/v2/ or modifies model/model.joblib.
"""

import io
from unittest.mock import patch

import pytest

from backend.app import create_app
from backend.model_artifact import (
    build_dataset_provenance,
    build_v2_bundle,
    persist_artifact_generation,
)


class _PicklableScoreRegressor:
    def predict(self, X):
        return [float(X.iloc[i]["Attendance Percentage"]) for i in range(len(X))]


def _create_test_app(tmp_path):
    prov = build_dataset_provenance(
        dataset_bytes=b"Attendance Percentage,Final Score\n80,80\n",
        dataset_rows=1,
        dataset_identifier="p6_t03_fixture.csv",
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
        regressor=_PicklableScoreRegressor(),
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
        feature_importances=[0.4, 0.2, 0.2, 0.1, 0.05, 0.01, 0.01, 0.01, 0.02],
        target_name="Final Score",
        random_state=42,
        best_params={"regressor__n_estimators": 100},
        provenance=prov,
        metrics=metrics,
        created_at_utc="2026-12-08T12:00:00Z",
        model_version="gen-p6-t03",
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
        "Internet Access at Home": "No",
    }


# ---------------------------------------------------------------------------
# Single prediction validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.pop("Attendance Percentage"),  # missing field
        lambda d: d.__setitem__("Attendance Percentage", ""),  # empty string
        lambda d: d.__setitem__("Study Hours per Week", "   "),  # whitespace-only
        lambda d: d.__setitem__("Previous Exam Score", "not-a-number"),  # invalid numeric
        lambda d: d.__setitem__("Attendance Percentage", "NaN"),  # NaN string
        lambda d: d.__setitem__("Attendance Percentage", float("nan")),  # NaN float
        lambda d: d.__setitem__("Attendance Percentage", "inf"),  # +inf
        lambda d: d.__setitem__("Attendance Percentage", "-inf"),  # -inf
        lambda d: d.__setitem__("Sleep Hours per Night", 3.9),  # below min (4.0)
        lambda d: d.__setitem__("Sleep Hours per Night", 12.1),  # above max (12.0)
        lambda d: d.__setitem__("Attendance Percentage", -0.1),  # below min (0.0)
        lambda d: d.__setitem__("Attendance Percentage", 100.1),  # above max (100.0)
        lambda d: d.__setitem__("Study Hours per Week", 40.5),  # above max (40.0)
        lambda d: d.__setitem__("Extracurricular Activities", "Maybe"),  # invalid category
        lambda d: d.__setitem__("Internet Access at Home", "yes"),  # wrong case category
        lambda d: d.__setitem__("Attendance Percentage", True),  # boolean for numeric
    ],
)
def test_single_prediction_rejects_invalid_inputs_without_invoking_model(tmp_path, mutator):
    """Invalid single predictions return 400, never call regressor.predict, and do not enter history."""
    flask_app = _create_test_app(tmp_path)
    payload = _valid_payload()
    mutator(payload)

    regressor = flask_app.extensions["model_state"]["regressor"]
    with patch.object(regressor, "predict", wraps=regressor.predict) as spy_predict:
        resp = flask_app.test_client().post("/predict", json=payload)

    assert resp.status_code == 400
    assert "error" in resp.get_json()
    spy_predict.assert_not_called()
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 0


def test_single_prediction_valid_preserves_contract(tmp_path):
    """Valid single prediction returns expected JSON keys and records history."""
    flask_app = _create_test_app(tmp_path)
    resp = flask_app.test_client().post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body.keys()) == {"timestamp", "inputs", "predicted_score", "risk_level", "explanation"}
    assert body["predicted_score"] == 85.0
    assert body["risk_level"] == "High Performer"
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 1


# ---------------------------------------------------------------------------
# Batch prediction validation
# ---------------------------------------------------------------------------
def test_batch_prediction_rejects_empty_and_missing_columns(tmp_path):
    """Empty CSV (header-only) and missing required columns are rejected cleanly."""
    flask_app = _create_test_app(tmp_path)
    client = flask_app.test_client()

    # Missing required column
    missing_col_csv = "Attendance Percentage,Study Hours per Week\n80,10\n"
    r1 = client.post(
        "/batch_predict",
        data={"file": (io.BytesIO(missing_col_csv.encode("utf-8")), "bad.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r1.status_code == 200
    assert b"Missing required columns" in r1.data

    # Empty CSV (header only)
    empty_csv = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home\n"
    )
    r2 = client.post(
        "/batch_predict",
        data={"file": (io.BytesIO(empty_csv.encode("utf-8")), "empty.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r2.status_code == 200
    assert b"no data rows" in r2.data
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 0


def test_batch_prediction_mixed_valid_and_invalid_rows_and_extra_columns(tmp_path):
    """Mixed batch validates per-row, skips model for invalid rows, and exports CSV safely."""
    flask_app = _create_test_app(tmp_path)
    client = flask_app.test_client()
    regressor = flask_app.extensions["model_state"]["regressor"]

    csv_content = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home,ExtraIgnored\n"
        "85,15,80,90,7.5,Yes,No,ignored1\n"
        "not_num,15,80,90,7.5,Yes,No,ignored2\n"
        "NaN,15,80,90,7.5,Yes,No,ignored3\n"
        "inf,15,80,90,7.5,Yes,No,ignored4\n"
        "55,15,80,90,7.5,Maybe,No,ignored5\n"
        "52,10,55,60,6.0,No,Yes,ignored6\n"
    )
    with patch.object(regressor, "predict", wraps=regressor.predict) as spy_predict:
        resp = client.post(
            "/batch_predict",
            data={"file": (io.BytesIO(csv_content.encode("utf-8")), "mixed.csv")},
            content_type="multipart/form-data",
        )

    assert resp.status_code == 200
    # Only the 2 valid rows should have reached regressor.predict
    assert spy_predict.call_count == 2
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 2
    assert b"High Performer" in resp.data
    assert b"At-Risk" in resp.data
    assert b"Error" in resp.data

    dl = client.get("/download_results")
    assert dl.status_code == 200
    csv_lines = dl.data.decode("utf-8").strip().splitlines()
    assert len(csv_lines) == 7  # header + 6 rows (2 valid + 4 error)


def test_batch_prediction_all_invalid_and_500_row_cap(tmp_path):
    """All-invalid batch never calls model; >500-row batch caps at 500."""
    flask_app = _create_test_app(tmp_path)
    client = flask_app.test_client()
    regressor = flask_app.extensions["model_state"]["regressor"]

    bad_csv = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home\n"
        "150,15,80,90,7.5,Yes,No\n"
        "80,15,80,90,2.0,Yes,No\n"
    )
    with patch.object(regressor, "predict", wraps=regressor.predict) as spy_predict:
        resp = client.post(
            "/batch_predict",
            data={"file": (io.BytesIO(bad_csv.encode("utf-8")), "all_bad.csv")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    spy_predict.assert_not_called()
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 0

    header = (
        "Attendance Percentage,Study Hours per Week,Previous Exam Score,"
        "Assignments Completed (%),Sleep Hours per Night,Extracurricular Activities,"
        "Internet Access at Home\n"
    )
    rows = "75,15,70,80,7.0,Yes,Yes\n" * 505
    resp_cap = client.post(
        "/batch_predict",
        data={"file": (io.BytesIO((header + rows).encode("utf-8")), "big.csv")},
        content_type="multipart/form-data",
    )
    assert resp_cap.status_code == 200
    assert b"first 500 will be processed" in resp_cap.data
    assert len(flask_app.extensions["model_state"]["predictions_store"]) == 500


# ---------------------------------------------------------------------------
# Template compilation & HTML rendering
# ---------------------------------------------------------------------------
def test_templates_compile_and_render_html_prediction_and_validation_errors(tmp_path):
    """result.html and batch.html compile and render both valid predictions and errors."""
    flask_app = _create_test_app(tmp_path)
    flask_app.jinja_env.get_template("result.html")
    flask_app.jinja_env.get_template("batch.html")

    client = flask_app.test_client()

    # Valid HTML form POST renders result.html cleanly
    r_ok = client.post("/predict", data=_valid_payload())
    assert r_ok.status_code == 200
    assert b"85.0" in r_ok.data
    assert b"High Performer" in r_ok.data

    # Invalid HTML form POST redirects and displays flash validation error
    bad_form = _valid_payload()
    bad_form["Attendance Percentage"] = "999"
    r_err = client.post("/predict", data=bad_form, follow_redirects=True)
    assert r_err.status_code == 200
    assert b"Attendance Percentage" in r_err.data
