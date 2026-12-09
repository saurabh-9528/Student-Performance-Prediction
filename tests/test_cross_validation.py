"""Unit tests for Phase 4 cross-validation and RandomizedSearchCV.

These tests exercise the actual implementation in ``train_model.py`` using
temporary synthetic CSVs and lightweight mocks for ``RandomizedSearchCV`` and
``joblib.dump`` so that ``model/model.joblib`` is never modified.
"""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from backend import train_model
from backend.train_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_REGRESSOR,
    score_to_risk,
)


def _make_full_df(n_at_risk=20, n_average=20, n_high=20):
    """Create a synthetic DataFrame with all 7 features and Final Score."""
    rng = np.random.default_rng(42)
    scores = (
        [50.0] * n_at_risk
        + [70.0] * n_average
        + [90.0] * n_high
    )
    n = len(scores)
    return pd.DataFrame({
        "Attendance Percentage": rng.uniform(50, 100, n),
        "Study Hours per Week": rng.uniform(2, 30, n),
        "Previous Exam Score": rng.uniform(40, 100, n),
        "Assignments Completed (%)": rng.uniform(40, 100, n),
        "Sleep Hours per Night": rng.uniform(5, 9, n),
        "Extracurricular Activities": rng.choice(["Yes", "No"], n),
        "Internet Access at Home": rng.choice(["Yes", "No"], n),
        TARGET_REGRESSOR: scores,
    })


def _write_csv(tmp_path, df):
    csv_path = tmp_path / "student_data.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def _run_train_with_mocks(
    tmp_path,
    df,
    cv_results_override=None,
    best_score=-6.5,
):
    """Run train_model.train_model() with RandomizedSearchCV and joblib.dump mocked.

    Returns a dict capturing RandomizedSearchCV init kwargs, fit args,
    cv_splits, best_estimator_, predict call order, and dumped model_bundle.
    """
    csv_path = _write_csv(tmp_path, df)
    model_path = str(tmp_path / "model.joblib")
    captured = {"call_order": []}

    default_cv_results = {
        "mean_test_rmse": np.array([-6.5, -7.2]),
        "std_test_rmse": np.array([0.4, 0.5]),
        "mean_test_r2": np.array([0.82, 0.78]),
        "std_test_r2": np.array([0.03, 0.04]),
        "mean_test_mae": np.array([-5.1, -5.8]),
        "std_test_mae": np.array([0.3, 0.4]),
    }
    if cv_results_override is not None:
        default_cv_results.update(cv_results_override)

    class FakeRandomizedSearchCV:
        def __init__(self, **kwargs):
            captured["search_kwargs"] = kwargs
            self.estimator = kwargs["estimator"]
            self.cv = kwargs["cv"]

        def fit(self, X, y):
            captured["call_order"].append("random_search.fit")
            captured["fit_X"] = X
            captured["fit_y"] = y
            # Fit a lightweight clone of the pipeline for downstream evaluation
            preprocessor = self.estimator.named_steps["preprocessor"]
            tiny_reg = RandomForestRegressor(n_estimators=2, random_state=42)
            fitted_pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("regressor", tiny_reg),
            ])
            fitted_pipe.fit(X, y)

            orig_predict = fitted_pipe.predict

            def tracked_predict(X_pred):
                captured["call_order"].append("best_estimator.predict")
                captured["predict_X"] = X_pred
                return orig_predict(X_pred)

            fitted_pipe.predict = tracked_predict

            self.best_estimator_ = fitted_pipe
            self.best_params_ = {"regressor__n_estimators": 100}
            self.best_score_ = best_score
            self.best_index_ = 0
            self.cv_results_ = default_cv_results
            captured["best_estimator"] = fitted_pipe
            return self

    def fake_dump(bundle, path):
        captured["dumped_bundle"] = bundle
        captured["dumped_path"] = path

    with patch.object(train_model, "RandomizedSearchCV", FakeRandomizedSearchCV), \
         patch.object(train_model.joblib, "dump", side_effect=fake_dump):
        train_model.train_model(data_path=csv_path, model_path=model_path)

    return captured


def test_stratified_kfold_when_each_band_has_at_least_five_samples(tmp_path):
    """1. Five-fold StratifiedKFold is used when every training band has >= 5 samples."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    with patch.object(train_model, "StratifiedKFold", wraps=StratifiedKFold) as mock_skf, \
         patch.object(train_model, "KFold", wraps=KFold) as mock_kf:
        captured = _run_train_with_mocks(tmp_path, df)

    mock_skf.assert_called_once_with(n_splits=5, shuffle=True, random_state=42)
    mock_kf.assert_not_called()
    assert len(captured["search_kwargs"]["cv"]) == 5


def test_kfold_fallback_when_band_has_fewer_than_five_samples(tmp_path):
    """2. KFold fallback is used when any training risk band has < 5 samples."""
    # 4 At-Risk in full dataset -> <= 3 in 80% train (< 5)
    df = _make_full_df(n_at_risk=4, n_average=20, n_high=20)
    with patch.object(train_model, "StratifiedKFold", wraps=StratifiedKFold) as mock_skf, \
         patch.object(train_model, "KFold", wraps=KFold) as mock_kf:
        captured = _run_train_with_mocks(tmp_path, df)

    mock_kf.assert_called_once_with(n_splits=5, shuffle=True, random_state=42)
    mock_skf.assert_not_called()
    assert len(captured["search_kwargs"]["cv"]) == 5


def test_cv_split_indices_are_reproducible(tmp_path):
    """3. Reproducibility of CV splits using random_state=42."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    dir1.mkdir()
    dir2.mkdir()

    cap1 = _run_train_with_mocks(dir1, df)
    cap2 = _run_train_with_mocks(dir2, df)

    splits1 = cap1["search_kwargs"]["cv"]
    splits2 = cap2["search_kwargs"]["cv"]
    assert len(splits1) == len(splits2) == 5
    for (tr1, va1), (tr2, va2) in zip(splits1, splits2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)


def test_cv_split_indices_only_contain_training_indices(tmp_path):
    """4. CV indices contain only training partition indices."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    n_train = len(captured["fit_X"])
    valid_pos = set(range(n_train))
    for train_idx, val_idx in captured["search_kwargs"]["cv"]:
        assert set(train_idx).issubset(valid_pos)
        assert set(val_idx).issubset(valid_pos)
        assert set(train_idx).isdisjoint(set(val_idx))


def test_test_partition_never_included_in_cv(tmp_path):
    """5. Test partition is never included in CV."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    train_df_indices = set(captured["fit_X"].index)
    test_df_indices = set(captured["predict_X"].index)
    assert train_df_indices.isdisjoint(test_df_indices)
    assert len(train_df_indices) + len(test_df_indices) == len(df)

    # Every CV positional index maps to a row in X_train, never X_test
    X_train = captured["fit_X"]
    for train_idx, val_idx in captured["search_kwargs"]["cv"]:
        cv_df_indices = set(X_train.iloc[train_idx].index) | set(X_train.iloc[val_idx].index)
        assert cv_df_indices.issubset(train_df_indices)
        assert cv_df_indices.isdisjoint(test_df_indices)


def test_temporary_risk_labels_derived_from_y_train_only(tmp_path):
    """6. Temporary risk labels are derived from y_train only."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    split_args = {}
    orig_split = StratifiedKFold.split

    def spy_split(self, X, y=None, groups=None):
        split_args["X"] = X
        split_args["y"] = y
        return orig_split(self, X, y, groups)

    with patch.object(StratifiedKFold, "split", spy_split):
        captured = _run_train_with_mocks(tmp_path, df)

    expected_labels = captured["fit_y"].apply(score_to_risk)
    pd.testing.assert_series_equal(split_args["y"], expected_labels)
    assert "Risk Level" not in captured["fit_X"].columns


def test_continuous_y_train_is_regression_target(tmp_path):
    """7. Continuous y_train is passed as the regression target."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    y_train = captured["fit_y"]
    assert pd.api.types.is_numeric_dtype(y_train)
    assert y_train.name == TARGET_REGRESSOR
    assert set(y_train.unique()) == {50.0, 70.0, 90.0}


def test_randomized_search_cv_uses_precomputed_cv_splits(tmp_path):
    """8. RandomizedSearchCV receives precomputed cv_splits."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    cv_arg = captured["search_kwargs"]["cv"]
    assert isinstance(cv_arg, list)
    assert len(cv_arg) == 5
    for fold in cv_arg:
        assert isinstance(fold, tuple) and len(fold) == 2


def test_random_search_cv_uses_multi_metric_scoring(tmp_path):
    """9. Multi-metric scoring contains rmse, r2, and mae."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    scoring = captured["search_kwargs"]["scoring"]
    assert scoring == {
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
    }


def test_random_search_cv_uses_refit_rmse(tmp_path):
    """10. RandomizedSearchCV uses refit='rmse'."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    assert captured["search_kwargs"]["refit"] == "rmse"


def test_random_search_cv_uses_n_jobs_and_random_state(tmp_path):
    """11. RandomizedSearchCV uses n_jobs=-1 and random_state=42."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    assert captured["search_kwargs"]["n_jobs"] == -1
    assert captured["search_kwargs"]["random_state"] == 42


def test_best_estimator_is_retrieved_from_best_estimator_(tmp_path):
    """12. Best estimator is retrieved from random_search.best_estimator_."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    assert captured["dumped_bundle"]["regressor"] is captured["best_estimator"]


def test_negative_rmse_and_mae_converted_to_positive_for_reporting(tmp_path):
    """13. Negative RMSE and MAE are converted to positive reporting values."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(
        tmp_path,
        df,
        cv_results_override={
            "mean_test_rmse": np.array([-8.25, -9.0]),
            "mean_test_mae": np.array([-6.10, -7.0]),
        },
        best_score=-8.25,
    )

    bundle = captured["dumped_bundle"]
    assert bundle["cv_rmse_mean"] == 8.25
    assert bundle["cv_mae_mean"] == 6.10


def test_negative_r2_is_preserved(tmp_path):
    """14. Negative R² is preserved, not converted to positive."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(
        tmp_path,
        df,
        cv_results_override={
            "mean_test_r2": np.array([-0.35, -0.50]),
        },
    )

    assert captured["dumped_bundle"]["cv_r2_mean"] == -0.35


def test_cv_means_and_standard_deviations_are_reported(tmp_path):
    """15. CV means and standard deviations are reported correctly."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(
        tmp_path,
        df,
        cv_results_override={
            "mean_test_rmse": np.array([-6.5, -7.2]),
            "std_test_rmse": np.array([0.42, 0.55]),
            "mean_test_r2": np.array([0.81, 0.75]),
            "std_test_r2": np.array([0.03, 0.04]),
            "mean_test_mae": np.array([-5.1, -5.8]),
            "std_test_mae": np.array([0.31, 0.44]),
        },
    )

    bundle = captured["dumped_bundle"]
    assert bundle["cv_rmse_mean"] == 6.5
    assert bundle["cv_rmse_std"] == 0.42
    assert bundle["cv_r2_mean"] == 0.81
    assert bundle["cv_r2_std"] == 0.03
    assert bundle["cv_mae_mean"] == 5.1
    assert bundle["cv_mae_std"] == 0.31


def test_final_test_evaluation_occurs_after_model_selection(tmp_path):
    """16. Final test evaluation occurs after model selection and is separate from CV."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    assert captured["call_order"] == ["random_search.fit", "best_estimator.predict"]
    assert len(captured["predict_X"]) == int(0.2 * len(df))


def test_derived_risk_metrics_do_not_require_classifier(tmp_path):
    """17. Derived risk metrics do not require a classifier."""
    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    bundle = captured["dumped_bundle"]
    assert "classifier" not in bundle
    assert set(bundle.keys()) >= {
        "regressor",
        "numeric_features",
        "categorical_features",
        "r2",
        "rmse",
        "mae",
    }
    assert bundle["numeric_features"] == NUMERIC_FEATURES
    assert bundle["categorical_features"] == CATEGORICAL_FEATURES


def test_no_existing_model_artifact_is_replaced(tmp_path):
    """18. No existing model artifact is replaced by the Phase 4 workflow."""
    artifact = Path("model/model.joblib")
    before_bytes = artifact.read_bytes() if artifact.exists() else None
    before_hash = hashlib.sha256(before_bytes).hexdigest() if before_bytes else None

    df = _make_full_df(n_at_risk=20, n_average=20, n_high=20)
    captured = _run_train_with_mocks(tmp_path, df)

    assert captured["dumped_path"] != str(artifact)
    if before_hash is not None:
        after_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
        assert after_hash == before_hash
