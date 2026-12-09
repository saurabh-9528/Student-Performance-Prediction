"""Train and save the scikit-learn pipeline (model.joblib)."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from backend.model_artifact import (
    ArtifactValidationError,
    DEFAULT_MAX_GENERATIONS,
    build_dataset_provenance,
    build_v2_bundle,
    persist_artifact_generation,
    validate_v2_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "student_data.csv"
DEFAULT_V2_ARTIFACT_ROOT = PROJECT_ROOT / "model" / "v2"
LEGACY_V1_MODEL_PATH = PROJECT_ROOT / "model" / "model.joblib"
SYNTHETIC_PROTOTYPE_R2_THRESHOLD = 0.70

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


def score_to_risk(score):
    """Map a final score to a risk category."""
    if score >= 80:
        return "High Performer"
    if score >= 60:
        return "Average"
    return "At-Risk"


def derive_risk_labels(series):
    """Derive temporary risk-band labels from a continuous score series.

    Used only for stratification, never as predictive features or
    regression target.
    """
    return series.apply(score_to_risk)


def evaluate_synthetic_prototype_policy(bundle):
    """Evaluate Decision B synthetic prototype acceptance policy (not real-world validity)."""
    r2_actual = float(bundle["r2"])
    return {
        "r2_threshold": SYNTHETIC_PROTOTYPE_R2_THRESHOLD,
        "r2_actual": r2_actual,
        "passed": r2_actual >= SYNTHETIC_PROTOTYPE_R2_THRESHOLD,
        "real_world_valid": False,
        "data_source": bundle["source"],
    }


def _guard_against_legacy_v1_overwrite(target_path):
    """Reject any persistence target that resolves to the protected legacy V1 artifact."""
    if Path(target_path).resolve() == LEGACY_V1_MODEL_PATH.resolve():
        raise ValueError(
            "Refusing to overwrite protected legacy V1 artifact at model/model.joblib."
        )


def persist_v2_model(
    bundle,
    artifact_root=None,
    max_generations=DEFAULT_MAX_GENERATIONS,
    activate=True,
):
    """Validate and persist a V2 bundle into a versioned generation directory.

    Pass ``activate=False`` for generation-only persistence (does not create or
    update ``CURRENT`` and does not invoke retention cleanup).
    """
    target_root = DEFAULT_V2_ARTIFACT_ROOT if artifact_root is None else Path(artifact_root)
    _guard_against_legacy_v1_overwrite(target_root)
    validate_v2_bundle(bundle)
    kwargs = {"max_generations": max_generations}
    if not isinstance(activate, bool):
        raise ArtifactValidationError("activate must be a boolean.")
    if not activate:
        kwargs["activate"] = False
    return persist_artifact_generation(
        bundle,
        target_root,
        **kwargs,
    )


def train_candidate(data_path=DEFAULT_DATA_PATH, data_source="synthetic"):
    """Train and evaluate a regression-only V2 candidate bundle without persisting any artifact."""
    # Load data and compute dataset provenance from raw bytes (FD-05)
    dataset_bytes = Path(data_path).read_bytes()
    df = pd.read_csv(data_path)
    provenance = build_dataset_provenance(
        dataset_bytes=dataset_bytes,
        dataset_rows=len(df),
        dataset_identifier=str(data_path),
        source=data_source,
    )

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_reg = df[TARGET_REGRESSOR]

    # Derive temporary risk-band labels from the complete continuous target
    # for stratification purposes only. These labels are never used as
    # predictive features or as the regression target.
    risk_labels = derive_risk_labels(y_reg)

    # Check sample counts per band for stratification eligibility
    band_counts = risk_labels.value_counts()
    min_band_count = int(band_counts.min()) if len(band_counts) > 0 else 0

    # Stratified 80/20 split if every band has at least 2 samples
    if min_band_count >= 2:
        try:
            X_train, X_test, y_reg_train, y_reg_test = train_test_split(
                X, y_reg, test_size=0.2, random_state=42, stratify=risk_labels
            )
        except ValueError:
            # Stratification failed (e.g., band too small for split ratio);
            # fall back to unstratified split.
            X_train, X_test, y_reg_train, y_reg_test = train_test_split(
                X, y_reg, test_size=0.2, random_state=42
            )
        # Verify every risk band is represented in both partitions
        train_risk_labels = y_reg_train.apply(score_to_risk)
        test_risk_labels = y_reg_test.apply(score_to_risk)
        train_bands = set(train_risk_labels)
        test_bands = set(test_risk_labels)
        expected_bands = set(risk_labels.unique())
        if train_bands != expected_bands or test_bands != expected_bands:
            raise ValueError(
                f"Stratified split failed to represent all risk bands in both "
                f"partitions. Train bands: {train_bands}, "
                f"Test bands: {test_bands}, Expected: {expected_bands}"
            )
    else:
        X_train, X_test, y_reg_train, y_reg_test = train_test_split(
            X, y_reg, test_size=0.2, random_state=42
        )

    # Verify train/test indices are disjoint and all records preserved exactly once
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    all_indices = set(X.index)
    if not train_indices.isdisjoint(test_indices):
        raise ValueError(
            "Train and test indices overlap after split."
        )
    if train_indices | test_indices != all_indices:
        raise ValueError(
            "Train and test indices do not cover all original records."
        )

    # Derive temporary risk-band labels from y_train only for CV stratification
    cv_risk_labels = y_reg_train.apply(score_to_risk)
    cv_band_counts = cv_risk_labels.value_counts()
    min_cv_band_count = int(cv_band_counts.min()) if len(cv_band_counts) > 0 else 0

    # Use stratified K-Fold if every band has at least 5 samples in training
    if min_cv_band_count >= 5:
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_splits = list(cv_splitter.split(X_train, cv_risk_labels))
    else:
        cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_splits = list(cv_splitter.split(X_train))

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

    # Hyperparameter grid for RandomizedSearchCV
    param_distributions = {
        "regressor__n_estimators": [100, 300, 500],
        "regressor__max_depth": [None, 10, 20, 30],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4],
        "regressor__max_features": ["sqrt", "log2", None],
    }

    # RandomizedSearchCV with precomputed CV splits
    reg_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])

    random_search = RandomizedSearchCV(
        estimator=reg_pipeline,
        param_distributions=param_distributions,
        n_iter=10,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
        },
        refit="rmse",
        cv=cv_splits,
        n_jobs=-1,
        random_state=42,
    )

    # Fit on training data only — test set is never involved
    random_search.fit(X_train, y_reg_train)

    # Best estimator from cross-validation
    reg_pipeline = random_search.best_estimator_
    best_params = random_search.best_params_
    best_rmse = -random_search.best_score_

    # CV results: mean and std across folds
    cv_results = random_search.cv_results_
    cv_rmse_mean = -cv_results["mean_test_rmse"][random_search.best_index_]
    cv_rmse_std = cv_results["std_test_rmse"][random_search.best_index_]
    cv_r2_mean = cv_results["mean_test_r2"][random_search.best_index_]
    cv_r2_std = cv_results["std_test_r2"][random_search.best_index_]
    cv_mae_mean = -cv_results["mean_test_mae"][random_search.best_index_]
    cv_mae_std = cv_results["std_test_mae"][random_search.best_index_]

    # Evaluate best estimator on held-out test set
    y_reg_pred = reg_pipeline.predict(X_test)
    y_reg_pred = np.clip(y_reg_pred, 0, 100)
    r2 = r2_score(y_reg_test, y_reg_pred)
    rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
    mae = mean_absolute_error(y_reg_test, y_reg_pred)
    print(f"Regression -> R^2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    print(f"CV -> R^2: {cv_r2_mean:.4f} (+/- {cv_r2_std:.4f}), "
          f"RMSE: {cv_rmse_mean:.4f} (+/- {cv_rmse_std:.4f}), "
          f"MAE: {cv_mae_mean:.4f} (+/- {cv_mae_std:.4f})")
    print(f"Best parameters: {best_params}")

    # Derived risk-category evaluation using score_to_risk()
    y_reg_test_risk = y_reg_test.apply(score_to_risk)
    y_reg_pred_risk = pd.Series(y_reg_pred).apply(score_to_risk)
    cm = confusion_matrix(y_reg_test_risk, y_reg_pred_risk,
                          labels=["At-Risk", "Average", "High Performer"])
    y_true_at_risk = (y_reg_test_risk == "At-Risk").astype(int)
    y_pred_at_risk = (y_reg_pred_risk == "At-Risk").astype(int)
    at_risk_precision = precision_score(y_true_at_risk, y_pred_at_risk,
                                        pos_label=1, zero_division=0)
    at_risk_recall = recall_score(y_true_at_risk, y_pred_at_risk,
                                  pos_label=1, zero_division=0)
    at_risk_f1 = f1_score(y_true_at_risk, y_pred_at_risk,
                          pos_label=1, zero_division=0)
    print(f"Classification -> At-Risk Precision: {at_risk_precision:.4f}, "
          f"Recall: {at_risk_recall:.4f}, F1: {at_risk_f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    # Feature names after preprocessing (for explainability)
    ohe = reg_pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERIC_FEATURES + cat_feature_names

    regressor = reg_pipeline.named_steps["regressor"]
    importances = regressor.feature_importances_

    # Build validated V2 regression-only model bundle
    metrics = {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae),
        "cv_rmse_mean": float(cv_rmse_mean),
        "cv_rmse_std": float(cv_rmse_std),
        "cv_r2_mean": float(cv_r2_mean),
        "cv_r2_std": float(cv_r2_std),
        "cv_mae_mean": float(cv_mae_mean),
        "cv_mae_std": float(cv_mae_std),
        "at_risk_precision": float(at_risk_precision),
        "at_risk_recall": float(at_risk_recall),
        "at_risk_f1": float(at_risk_f1),
        "confusion_matrix": [[int(cell) for cell in row] for row in cm.tolist()],
    }
    model_bundle = build_v2_bundle(
        regressor=reg_pipeline,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        all_feature_names=all_feature_names,
        feature_importances=importances,
        target_name=TARGET_REGRESSOR,
        random_state=42,
        best_params=best_params,
        provenance=provenance,
        metrics=metrics,
    )
    model_bundle["synthetic_prototype_evaluation"] = evaluate_synthetic_prototype_policy(model_bundle)

    return {
        "bundle": model_bundle,
        "metrics": metrics,
        "synthetic_prototype_evaluation": model_bundle["synthetic_prototype_evaluation"],
        "provenance": provenance,
        "persisted": False,
    }


def train_model(data_path=DEFAULT_DATA_PATH,
                artifact_root=None,
                data_source="synthetic",
                model_path=None,
                max_generations=DEFAULT_MAX_GENERATIONS,
                activate=True):
    """Train a candidate V2 bundle and persist it (explicit wrapper for persistence callers)."""
    candidate = train_candidate(data_path=data_path, data_source=data_source)
    model_bundle = candidate["bundle"]

    if model_path is not None:
        _guard_against_legacy_v1_overwrite(model_path)
        import os
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        joblib.dump(model_bundle, model_path)
        print(f"\nSaved model bundle -> {model_path}")
        return model_bundle

    persist_kwargs = {
        "artifact_root": artifact_root,
        "max_generations": max_generations,
    }
    if not activate:
        persist_kwargs["activate"] = False
    persisted = persist_v2_model(
        model_bundle,
        **persist_kwargs,
    )
    print(f"\nPersisted V2 generation {persisted['generation_id']} -> {persisted['generation_dir']}")
    return model_bundle


def main(argv=None):
    """CLI entrypoint defaulting to non-persisting candidate mode."""
    parser = argparse.ArgumentParser(
        description="Student Performance Prediction V2 training pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=["candidate", "persist"],
        default="candidate",
        help="Execution mode: 'candidate' trains without persisting; 'persist' saves a V2 generation.",
    )
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--data-source", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--max-generations", type=int, default=DEFAULT_MAX_GENERATIONS)
    args = parser.parse_args(argv)

    candidate = train_candidate(data_path=args.data_path, data_source=args.data_source)
    if args.mode == "candidate":
        print("Candidate training complete (persisted=False).")
        return 0

    persisted = persist_v2_model(
        candidate["bundle"],
        artifact_root=args.artifact_root,
        max_generations=args.max_generations,
    )
    print(f"Persisted V2 generation {persisted['generation_id']} -> {persisted['generation_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
