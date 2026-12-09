"""Generate a synthetic student performance dataset for training."""

import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "student_data.csv"

np.random.seed(42)

N = 3000

# --- Feature generation ---
attendance = np.random.normal(75, 20, N).clip(0, 100)            # Attendance %
study_hours = np.random.normal(15, 8, N).clip(0, 40)            # Study hrs/week
previous_score = np.random.normal(70, 18, N).clip(0, 100)       # Previous exam score
assignments = np.random.normal(75, 25, N).clip(0, 100)          # Assignments completed %
sleep = np.random.normal(7, 2, N).clip(4, 12)                   # Sleep hrs/night
extracurricular = np.random.choice([0, 1], N, p=[0.55, 0.45])   # Yes/No
internet = np.random.choice([0, 1], N, p=[0.2, 0.8])            # Yes/No

# --- Target: Final score (strong weighted combination + moderate noise) ---
final_score = (
    0.35 * attendance
    + 0.35 * previous_score
    + 0.12 * (study_hours / 40) * 100
    + 0.10 * assignments
    + 0.04 * ((sleep - 4) / 8) * 100
    + 0.02 * internet * 100
    + 0.02 * extracurricular * 100
    + np.random.normal(0, 3, N)                                 # noise
).clip(0, 100)

df = pd.DataFrame({
    "Attendance Percentage": attendance,
    "Study Hours per Week": study_hours,
    "Previous Exam Score": previous_score,
    "Assignments Completed (%)": assignments,
    "Sleep Hours per Night": sleep,
    "Extracurricular Activities": np.where(extracurricular == 1, "Yes", "No"),
    "Internet Access at Home": np.where(internet == 1, "Yes", "No"),
    "Final Score": final_score,
})

# Derive risk category from final score
def risk_category(score):
    if score >= 80:
        return "High Performer"
    if score >= 60:
        return "Average"
    return "At-Risk"

df["Risk Level"] = df["Final Score"].apply(risk_category)

DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(DATASET_PATH, index=False)

print(f"Generated {len(df)} records -> {DATASET_PATH}")
print(df["Risk Level"].value_counts())
print(df.head())
