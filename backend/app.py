"""Student Performance Prediction System - Flask web application."""

import csv
from datetime import datetime
import io
import logging
import math
import os
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
import pandas as pd

from backend.model_artifact import load_artifact_generation

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_V2_ARTIFACT_ROOT = PROJECT_ROOT / "model" / "v2"

# Expected form/CSV column names (display names) -> model feature names
EXPECTED_COLUMNS = {
    "Attendance Percentage": "Attendance Percentage",
    "Study Hours per Week": "Study Hours per Week",
    "Previous Exam Score": "Previous Exam Score",
    "Assignments Completed (%)": "Assignments Completed (%)",
    "Sleep Hours per Night": "Sleep Hours per Night",
    "Extracurricular Activities": "Extracurricular Activities",
    "Internet Access at Home": "Internet Access at Home",
}
REQUIRED_COLUMNS = list(EXPECTED_COLUMNS.keys())

# Authoritative feature bounds from docs/SCHEMA.md (Section 4) and generate_data.py
NUMERIC_FEATURE_BOUNDS = {
    "Attendance Percentage": (0.0, 100.0),
    "Study Hours per Week": (0.0, 40.0),
    "Previous Exam Score": (0.0, 100.0),
    "Assignments Completed (%)": (0.0, 100.0),
    "Sleep Hours per Night": (4.0, 12.0),
}

# Authoritative categorical domains from docs/SCHEMA.md (Section 8) and docs/PRD.md (Section 7)
CATEGORICAL_ALLOWED_VALUES = {
    "Extracurricular Activities": ("Yes", "No"),
    "Internet Access at Home": ("Yes", "No"),
}


class InputValidationError(ValueError):
    """Raised when prediction input fails server-side schema or domain validation."""


def _validate_numeric_feature(name, raw_value, min_val, max_val):
    """Validate and convert a single numeric feature value within [min_val, max_val]."""
    if raw_value is None or isinstance(raw_value, bool):
        raise InputValidationError(f"Invalid or missing value for '{name}'.")
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            raise InputValidationError(f"Missing value for '{name}'.")
        try:
            value = float(stripped)
        except ValueError as exc:
            raise InputValidationError(f"'{name}' must be a valid number.") from exc
    elif isinstance(raw_value, (int, float)):
        value = float(raw_value)
    else:
        raise InputValidationError(f"'{name}' must be a valid number.")

    if not math.isfinite(value):
        raise InputValidationError(f"'{name}' must be a finite number.")
    if value < min_val or value > max_val:
        raise InputValidationError(
            f"'{name}' must be between {min_val:g} and {max_val:g}."
        )
    return value


def _validate_categorical_feature(name, raw_value, allowed_values):
    """Validate a categorical feature against its exact allowed vocabulary."""
    if not isinstance(raw_value, str):
        raise InputValidationError(
            f"'{name}' must be one of {list(allowed_values)}."
        )
    cleaned = raw_value.strip()
    if not cleaned or cleaned not in allowed_values:
        raise InputValidationError(
            f"'{name}' must be one of {list(allowed_values)}."
        )
    return cleaned


def validate_prediction_input(data):
    """Validate all 7 required prediction features for single and batch inference."""
    if not isinstance(data, dict):
        raise InputValidationError("Prediction input must be a mapping of feature names.")

    validated = {}
    for col, (min_val, max_val) in NUMERIC_FEATURE_BOUNDS.items():
        if col not in data:
            raise InputValidationError(f"Missing required field '{col}'.")
        validated[col] = _validate_numeric_feature(col, data[col], min_val, max_val)

    for col, allowed in CATEGORICAL_ALLOWED_VALUES.items():
        if col not in data:
            raise InputValidationError(f"Missing required field '{col}'.")
        validated[col] = _validate_categorical_feature(col, data[col], allowed)

    return validated


def score_to_risk(score):
    """Map predicted Final Score to a provisional risk category (FD-01)."""
    if score >= 80:
        return "High Performer"
    if score >= 60:
        return "Average"
    return "At-Risk"


EXPLANATION_UNAVAILABLE_MESSAGE = (
    "Feature-level explanations are currently unavailable for this model."
)


def _validate_feature_importances(importances, all_feature_names):
    """Validate that feature importances are finite, non-negative, non-zero, and match feature count."""
    if importances is None or isinstance(importances, (str, bytes, dict)):
        return None
    try:
        values = list(importances)
    except TypeError:
        return None
    if not all_feature_names or len(values) != len(all_feature_names):
        return None

    parsed = []
    for val in values:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            try:
                if isinstance(val, bool):
                    return None
                num = float(val)
            except (TypeError, ValueError):
                return None
        else:
            num = float(val)
        if not math.isfinite(num) or num < 0.0:
            return None
        parsed.append(num)

    if sum(parsed) <= 0.0:
        return None
    return parsed


def _resolve_feature_importances(bundle, regressor, all_feature_names):
    """Resolve genuine global feature importances or return (None, False) when unavailable/invalid."""
    raw_importances = bundle.get("feature_importances")
    source = "bundle"
    if raw_importances is None:
        named_steps = getattr(regressor, "named_steps", None)
        if isinstance(named_steps, dict) and "regressor" in named_steps:
            inner = named_steps["regressor"]
            if hasattr(inner, "feature_importances_"):
                raw_importances = inner.feature_importances_
                source = "regressor"

    if raw_importances is None:
        return None, False

    validated = _validate_feature_importances(raw_importances, all_feature_names)
    if validated is None:
        logger.warning(
            "Invalid feature_importances from %s; disabling feature-level explanations.",
            source,
        )
        return None, False

    return validated, True


def explain_prediction(
    input_dict,
    predicted_score,
    all_feature_names,
    feature_importances,
    importances_available=True,
):
    """Return up to 3 contributing factors, or an honest unavailability message."""
    if not importances_available or feature_importances is None:
        return [EXPLANATION_UNAVAILABLE_MESSAGE]

    validated = _validate_feature_importances(feature_importances, all_feature_names)
    if validated is None:
        return [EXPLANATION_UNAVAILABLE_MESSAGE]

    imp_ranking = sorted(
        zip(all_feature_names, validated), key=lambda x: x[1], reverse=True
    )

    def is_low_numeric(value, low_threshold):
        try:
            return float(value) < low_threshold
        except (TypeError, ValueError):
            return False

    factor_descriptions = {
        "Attendance Percentage": (
            f"Low attendance ({input_dict['Attendance Percentage']:.0f}%)"
            if is_low_numeric(input_dict.get("Attendance Percentage"), 70)
            else f"Strong attendance ({input_dict['Attendance Percentage']:.0f}%)"
        ),
        "Previous Exam Score": (
            f"Low previous exam score ({input_dict['Previous Exam Score']:.0f})"
            if is_low_numeric(input_dict.get("Previous Exam Score"), 60)
            else f"Solid previous exam score ({input_dict['Previous Exam Score']:.0f})"
        ),
        "Study Hours per Week": (
            f"Low weekly study time ({input_dict['Study Hours per Week']:.0f} hrs)"
            if is_low_numeric(input_dict.get("Study Hours per Week"), 10)
            else f"Good weekly study time ({input_dict['Study Hours per Week']:.0f} hrs)"
        ),
        "Assignments Completed (%)": (
            f"Low assignment completion ({input_dict['Assignments Completed (%)']:.0f}%)"
            if is_low_numeric(input_dict.get("Assignments Completed (%)"), 70)
            else f"Good assignment completion ({input_dict['Assignments Completed (%)']:.0f}%)"
        ),
        "Sleep Hours per Night": (
            f"Insufficient sleep ({input_dict['Sleep Hours per Night']:.1f} hrs/night)"
            if is_low_numeric(input_dict.get("Sleep Hours per Night"), 6)
            else f"Adequate sleep ({input_dict['Sleep Hours per Night']:.1f} hrs/night)"
        ),
        "Extracurricular Activities_Yes": (
            "No extracurricular activities"
            if input_dict.get("Extracurricular Activities") == "No"
            else "Participates in extracurricular activities"
        ),
        "Internet Access at Home_Yes": (
            "No internet access at home"
            if input_dict.get("Internet Access at Home") == "No"
            else "Has internet access at home"
        ),
    }

    factors = []
    for feat_name, _imp in imp_ranking:
        if feat_name in factor_descriptions:
            factors.append(factor_descriptions[feat_name])
        if len(factors) >= 3:
            break
    return factors[:3]


def _register_routes(flask_app):
    """Register all web and JSON routes on the Flask application instance."""

    def _state():
        return flask_app.extensions["model_state"]

    @flask_app.route("/")
    def index():
        return render_template("index.html")

    @flask_app.route("/predict", methods=["POST"])
    def predict():
        """Single-student prediction. Accepts form data or JSON."""
        is_json = request.is_json or request.headers.get("Content-Type", "").startswith("application/json")
        if is_json:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify({"error": "Invalid JSON payload."}), 400
        else:
            data = request.form.to_dict()

        try:
            input_dict = validate_prediction_input(data)
        except InputValidationError as exc:
            if is_json:
                return jsonify({"error": str(exc)}), 400
            flash(str(exc), "error")
            return redirect(url_for("index"))

        state = _state()
        feature_columns = state["numeric_features"] + state["categorical_features"]
        X = pd.DataFrame(
            [[input_dict[col] for col in feature_columns]],
            columns=feature_columns,
        )

        predicted_score = float(state["regressor"].predict(X)[0])
        predicted_score = max(0, min(100, predicted_score))
        risk_level = score_to_risk(predicted_score)
        explanation = explain_prediction(
            input_dict,
            predicted_score,
            state["all_feature_names"],
            state["feature_importances"],
            importances_available=state["feature_importances_available"],
        )

        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "inputs": input_dict,
            "predicted_score": round(predicted_score, 1),
            "risk_level": risk_level,
            "explanation": explanation,
        }
        state["predictions_store"].append(record)

        if is_json:
            return jsonify(record)

        return render_template(
            "result.html",
            record=record,
            explanation_available=state["feature_importances_available"],
        )

    @flask_app.route("/batch")
    def batch():
        return render_template("batch.html")

    @flask_app.route("/batch_predict", methods=["POST"])
    def batch_predict():
        """CSV batch prediction."""
        if "file" not in request.files:
            flash("No file uploaded.", "error")
            return redirect(url_for("batch"))

        file = request.files["file"]
        if file.filename == "":
            flash("No file selected.", "error")
            return redirect(url_for("batch"))

        if not file.filename.lower().endswith(".csv"):
            flash("Please upload a .csv file.", "error")
            return redirect(url_for("batch"))

        try:
            df = pd.read_csv(file)
        except Exception as exc:
            flash(f"Could not read CSV file: {exc}", "error")
            return redirect(url_for("batch"))

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            flash(f"Missing required columns: {', '.join(missing)}", "error")
            return redirect(url_for("batch"))

        if len(df) == 0:
            flash("CSV file contains no data rows.", "error")
            return redirect(url_for("batch"))

        if len(df) > 500:
            flash("CSV contains more than 500 rows. Only the first 500 will be processed.", "warning")
            df = df.head(500)

        state = _state()
        feature_columns = state["numeric_features"] + state["categorical_features"]
        results = []

        for _, row in df.iterrows():
            raw_row = {
                col: (None if pd.isna(row[col]) else row[col])
                for col in REQUIRED_COLUMNS
            }
            try:
                input_dict = validate_prediction_input(raw_row)
                X = pd.DataFrame(
                    [[input_dict[col] for col in feature_columns]],
                    columns=feature_columns,
                )
                score = float(state["regressor"].predict(X)[0])
                score = max(0, min(100, score))
                risk = score_to_risk(score)
                results.append({
                    **input_dict,
                    "Predicted Score": round(score, 1),
                    "Risk Level": risk,
                })
                state["predictions_store"].append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "inputs": input_dict,
                    "predicted_score": round(score, 1),
                    "risk_level": risk,
                    "explanation": [],
                })
            except Exception:
                safe_display = {
                    col: ("" if raw_row[col] is None else raw_row[col])
                    for col in REQUIRED_COLUMNS
                }
                results.append({
                    **safe_display,
                    "Predicted Score": "Error",
                    "Risk Level": "Error",
                })

        flask_app.config["LAST_BATCH_RESULTS"] = results
        return render_template("batch.html", results=results, row_count=len(results))

    @flask_app.route("/download_results")
    def download_results():
        results = flask_app.config.get("LAST_BATCH_RESULTS")
        if not results:
            flash("No batch results available to download.", "error")
            return redirect(url_for("batch"))

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

        mem = io.BytesIO()
        mem.write(output.getvalue().encode("utf-8"))
        mem.seek(0)

        return send_file(
            mem,
            mimetype="text/csv",
            as_attachment=True,
            download_name="prediction_results.csv",
        )

    @flask_app.route("/dashboard")
    def dashboard():
        """Analytics dashboard with KPI cards and chart data."""
        records = _state()["predictions_store"]
        total = len(records)
        if total:
            scores = [r["predicted_score"] for r in records if r["predicted_score"] is not None]
            avg_score = round(sum(scores) / len(scores), 1) if scores else 0
            at_risk = sum(1 for r in records if r["risk_level"] == "At-Risk")
            high = sum(1 for r in records if r["risk_level"] == "High Performer")
            average = sum(1 for r in records if r["risk_level"] == "Average")
        else:
            avg_score = 0
            at_risk = high = average = 0

        score_bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        hist = [0] * (len(score_bins) - 1)
        for r in records:
            s = r["predicted_score"]
            if s is None:
                continue
            for i in range(len(score_bins) - 1):
                if score_bins[i] <= s < score_bins[i + 1] or (i == len(score_bins) - 2 and s == 100):
                    hist[i] += 1
                    break

        scatter = []
        for r in records[:300]:
            att = r["inputs"].get("Attendance Percentage")
            s = r["predicted_score"]
            if att is not None and s is not None:
                scatter.append({"x": float(att), "y": float(s)})

        risk_counts = {"High Performer": high, "Average": average, "At-Risk": at_risk}

        return render_template(
            "dashboard.html",
            total=total,
            avg_score=avg_score,
            at_risk=at_risk,
            high=high,
            average=average,
            hist=hist,
            scatter=scatter,
            risk_counts=risk_counts,
        )


def create_app(config=None):
    """Create and configure the Flask application with verified V2 model loading."""
    flask_app = Flask(
        __name__,
        template_folder=str(FRONTEND_DIR / "templates"),
        static_folder=str(FRONTEND_DIR / "static"),
    )
    if config is not None:
        flask_app.config.update(config)

    secret_key = flask_app.config.get("SECRET_KEY") or os.environ.get("FLASK_SECRET_KEY")
    if not secret_key:
        raise RuntimeError(
            "FLASK_SECRET_KEY environment variable is not set. "
            "Please set FLASK_SECRET_KEY before running the application. "
            "See docs/PRD.md and README.md for configuration instructions."
        )
    flask_app.secret_key = secret_key

    artifact_root = flask_app.config.get("ARTIFACT_ROOT", DEFAULT_V2_ARTIFACT_ROOT)
    generation_id = flask_app.config.get("GENERATION_ID")
    strict = bool(flask_app.config.get("STRICT_ARTIFACT_VALIDATION", False))

    loaded = load_artifact_generation(artifact_root, generation_id=generation_id, strict=strict)
    bundle = loaded["bundle"]
    regressor = bundle["regressor"]
    all_feature_names = list(bundle["all_feature_names"])
    feature_importances, importances_available = _resolve_feature_importances(
        bundle, regressor, all_feature_names
    )

    flask_app.extensions["model_state"] = {
        "generation_id": loaded["generation_id"],
        "manifest": loaded["manifest"],
        "regressor": regressor,
        "numeric_features": list(bundle["numeric_features"]),
        "categorical_features": list(bundle["categorical_features"]),
        "all_feature_names": all_feature_names,
        "feature_importances": feature_importances,
        "feature_importances_available": importances_available,
        "predictions_store": [],
    }
    flask_app.config["LAST_BATCH_RESULTS"] = None

    _register_routes(flask_app)
    return flask_app


if __name__ == "__main__":
    application = create_app()
    application.run(debug=False, host="127.0.0.1", port=5000)
