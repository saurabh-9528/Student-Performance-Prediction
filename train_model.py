"""Train and save the scikit-learn pipeline (model.joblib)."""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

# Load data
df = pd.read_csv("data/student_data.csv")

NUMERIC_FEATURES = [
    "Attendance Percentage",
    "Study Hours per Week",
    "Previous Exam Score",
    "Assignments Completed (%)",
    "Sleep Hours per Night",
]
CATEGORICAL_FEATURES = [
    "Extracurricular Activities",
    "Internet Access at Home",
]
TARGET_REGRESSOR = "Final Score"
TARGET_CLASSIFIER = "Risk Level"

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_reg = df[TARGET_REGRESSOR]
y_clf = df[TARGET_CLASSIFIER]

X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ]
)

# Regression pipeline: predict Final Score
reg_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=500, max_depth=None,
                                        min_samples_split=5, random_state=42, n_jobs=-1)),
])

# Classification pipeline: predict Risk Level
clf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=500, max_depth=None,
                                          min_samples_split=5, random_state=42, n_jobs=-1)),
])

# Train
reg_pipeline.fit(X_train, y_reg_train)
clf_pipeline.fit(X_train, y_clf_train)

# Evaluate regression
y_reg_pred = reg_pipeline.predict(X_test)
r2 = r2_score(y_reg_test, y_reg_pred)
rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
print(f"Regression -> R^2: {r2:.4f}, RMSE: {rmse:.4f}")

# Evaluate classification
y_clf_pred = clf_pipeline.predict(X_test)
acc = accuracy_score(y_clf_test, y_clf_pred)
print(f"Classification -> Accuracy: {acc:.4f}")

# Feature names after preprocessing (for explainability)
ohe = clf_pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
all_feature_names = NUMERIC_FEATURES + cat_feature_names

regressor = reg_pipeline.named_steps["regressor"]
importances = regressor.feature_importances_
feat_imp = sorted(zip(all_feature_names, importances), key=lambda x: x[1], reverse=True)
print("\nTop feature importances:")
for name, imp in feat_imp[:6]:
    print(f"  {name}: {imp:.4f}")

# Save model bundle
model_bundle = {
    "regressor": reg_pipeline,
    "classifier": clf_pipeline,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "all_feature_names": all_feature_names,
    "feature_importances": importances,
    "r2": r2,
    "rmse": rmse,
    "accuracy": acc,
}

import os
os.makedirs("model", exist_ok=True)
joblib.dump(model_bundle, "model/model.joblib")
print("\nSaved model bundle -> model/model.joblib")
