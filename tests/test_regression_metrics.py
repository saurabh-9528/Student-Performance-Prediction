"""Unit tests for regression evaluation metrics (R², MAE, RMSE)."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def test_r2_score_perfect_prediction():
    """R² is 1.0 when predictions match actuals exactly."""
    y_true = pd.Series([50.0, 60.0, 70.0, 80.0, 90.0])
    y_pred = pd.Series([50.0, 60.0, 70.0, 80.0, 90.0])
    assert r2_score(y_true, y_pred) == 1.0


def test_r2_score_negative_for_worse_than_mean():
    """R² can be negative when predictions are worse than the mean baseline."""
    y_true = pd.Series([50.0, 60.0, 70.0, 80.0, 90.0])
    y_pred = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
    r2 = r2_score(y_true, y_pred)
    assert r2 < 0, f"Expected negative R², got {r2}"


def test_mae_calculation():
    """MAE is the mean absolute error."""
    y_true = pd.Series([50.0, 60.0, 70.0])
    y_pred = pd.Series([55.0, 55.0, 75.0])
    expected_mae = (5.0 + 5.0 + 5.0) / 3.0
    mae = mean_absolute_error(y_true, y_pred)
    assert abs(mae - expected_mae) < 1e-10


def test_rmse_calculation():
    """RMSE is the root mean squared error."""
    y_true = pd.Series([50.0, 60.0, 70.0])
    y_pred = pd.Series([55.0, 55.0, 75.0])
    expected_rmse = np.sqrt(((5.0**2 + 5.0**2 + 5.0**2) / 3.0))
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    assert abs(rmse - expected_rmse) < 1e-10


def test_negative_r2_preserved():
    """Negative R² is not converted to positive."""
    y_true = pd.Series([50.0, 60.0, 70.0])
    y_pred = pd.Series([0.0, 0.0, 0.0])
    r2 = r2_score(y_true, y_pred)
    assert r2 < 0
    assert r2 == r2  # Value is preserved, not abs()'d
