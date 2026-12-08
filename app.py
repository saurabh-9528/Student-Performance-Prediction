"""Student Performance Prediction System - Flask web application."""

import os
import io
import csv
import joblib
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash

app = Flask(__name__)

_secret_key = os.environ.get("FLASK_SECRET_KEY")
if not _secret_key:
    raise RuntimeError(
        "FLASK_SECRET_KEY environment variable is not set. "
        "Please set FLASK_SECRET_KEY before running the application. "
        "See docs/PRD.md and README.md for configuration instructions."
    )
app.secret_key = _secret_key

# ---------------------------------------------------------------------------
# Load the trained model bundle
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join("model", "model.joblib")
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        f"Model file not found at {MODEL_PATH}. Run train_model.py first."
    )

model_bundle = joblib.load(MODEL_PATH)
REGRESSOR = model_bundle["regressor"]
CLASSIFIER = model_bundle["classifier"]
NUMERIC_FEATURES = model_bundle["numeric_features"]
CATEGORICAL_FEATURES = model_bundle["categorical_features"]
ALL_FEATURE_NAMES = model_bundle["all_feature_names"]
FEATURE_IMPORTANCES = model_bundle["feature_importances"]

# In-memory store of all predictions (for the analytics dashboard).
# Each entry: dict with inputs, predicted_score, risk_level, timestamp.
PREDICTIONS_STORE = []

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

# Thresholds for risk categories (must match training label logic)
def score_to_risk(score):
    if score >= 80:
        return "High Performer"
    if score >= 60:
        return "Average"
    return "At-Risk"


# ---------------------------------------------------------------------------
# Explainability: top 3 contributing factors
# ---------------------------------------------------------------------------
def explain_prediction(input_dict, predicted_score):
    """Return up to 3 human-readable contributing factors for the prediction."""
    # Feature importance ranking
    imp_ranking = sorted(
        zip(ALL_FEATURE_NAMES, FEATURE_IMPORTANCES), key=lambda x: x[1], reverse=True
    )

    # Qualitative thresholds per feature to judge "low / favourable"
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


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Single-student prediction. Accepts form data or JSON."""
    is_json = request.is_json or request.headers.get("Content-Type", "").startswith("application/json")
    if is_json:
        data = request.get_json(silent=True) or {}
    else:
        data = request.form.to_dict()

    try:
        input_dict = {
            "Attendance Percentage": float(data.get("Attendance Percentage", 0)),
            "Study Hours per Week": float(data.get("Study Hours per Week", 0)),
            "Previous Exam Score": float(data.get("Previous Exam Score", 0)),
            "Assignments Completed (%)": float(data.get("Assignments Completed (%)", 0)),
            "Sleep Hours per Night": float(data.get("Sleep Hours per Night", 0)),
            "Extracurricular Activities": data.get("Extracurricular Activities", "No"),
            "Internet Access at Home": data.get("Internet Access at Home", "No"),
        }
    except (TypeError, ValueError) as exc:
        if is_json:
            return jsonify({"error": f"Invalid input: {exc}"}), 400
        flash("Please enter valid numeric values for all fields.", "error")
        return redirect(url_for("index"))

    # Build DataFrame in the exact column order the pipeline expects
    X = pd.DataFrame(
        [[
            input_dict["Attendance Percentage"],
            input_dict["Study Hours per Week"],
            input_dict["Previous Exam Score"],
            input_dict["Assignments Completed (%)"],
            input_dict["Sleep Hours per Night"],
            input_dict["Extracurricular Activities"],
            input_dict["Internet Access at Home"],
        ]],
        columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    )

    predicted_score = float(REGRESSOR.predict(X)[0])
    predicted_score = max(0, min(100, predicted_score))
    risk_level = CLASSIFIER.predict(X)[0]
    # Fallback: derive risk from score if classifier disagrees with thresholds
    risk_level = score_to_risk(predicted_score)

    explanation = explain_prediction(input_dict, predicted_score)

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": input_dict,
        "predicted_score": round(predicted_score, 1),
        "risk_level": risk_level,
        "explanation": explanation,
    }
    PREDICTIONS_STORE.append(record)

    if is_json:
        return jsonify(record)

    return render_template("result.html", record=record)


@app.route("/batch")
def batch():
    return render_template("batch.html")


@app.route("/batch_predict", methods=["POST"])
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

    # Validate required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        flash(f"Missing required columns: {', '.join(missing)}", "error")
        return redirect(url_for("batch"))

    # Limit to 500 rows per PRD
    if len(df) > 500:
        flash("CSV contains more than 500 rows. Only the first 500 will be processed.", "warning")
        df = df.head(500)

    results = []
    for _, row in df.iterrows():
        input_dict = {
            "Attendance Percentage": row["Attendance Percentage"],
            "Study Hours per Week": row["Study Hours per Week"],
            "Previous Exam Score": row["Previous Exam Score"],
            "Assignments Completed (%)": row["Assignments Completed (%)"],
            "Sleep Hours per Night": row["Sleep Hours per Night"],
            "Extracurricular Activities": row["Extracurricular Activities"],
            "Internet Access at Home": row["Internet Access at Home"],
        }
        try:
            X = pd.DataFrame(
                [[
                    float(input_dict["Attendance Percentage"]),
                    float(input_dict["Study Hours per Week"]),
                    float(input_dict["Previous Exam Score"]),
                    float(input_dict["Assignments Completed (%)"]),
                    float(input_dict["Sleep Hours per Night"]),
                    input_dict["Extracurricular Activities"],
                    input_dict["Internet Access at Home"],
                ]],
                columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            )
            score = float(REGRESSOR.predict(X)[0])
            score = max(0, min(100, score))
            risk = score_to_risk(score)
        except Exception:
            score = None
            risk = "Error"

        results.append({
            **input_dict,
            "Predicted Score": round(score, 1) if score is not None else "Error",
            "Risk Level": risk,
        })
        PREDICTIONS_STORE.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "inputs": input_dict,
            "predicted_score": round(score, 1) if score is not None else None,
            "risk_level": risk,
            "explanation": [],
        })

    # Store batch results for download
    app.config["LAST_BATCH_RESULTS"] = results

    return render_template("batch.html", results=results, row_count=len(results))


@app.route("/download_results")
def download_results():
    results = app.config.get("LAST_BATCH_RESULTS")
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


@app.route("/dashboard")
def dashboard():
    """Analytics dashboard with KPI cards and chart data."""
    records = PREDICTIONS_STORE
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

    # Score distribution (bins of 10)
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

    # Attendance vs score scatter points (limit for performance)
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


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
