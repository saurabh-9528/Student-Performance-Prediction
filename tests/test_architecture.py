"""Unit tests for architectural constraints.

These tests inspect source code and behavior to verify architectural
constraints are met, without executing the training pipeline.
"""

import inspect
from backend import train_model
from backend.train_model import score_to_risk


def test_no_classifier_import():
    """train_model.py does not import RandomForestClassifier."""
    source = inspect.getsource(train_model)
    assert "RandomForestClassifier" not in source


def test_no_classifier_training():
    """train_model.py does not train a classifier pipeline."""
    source = inspect.getsource(train_model)
    assert "clf_pipeline" not in source
    assert "classifier" not in source.lower().replace("numeric_features", "").replace("categorical_features", "")


def test_random_forest_regressor_is_used():
    """train_model.py uses RandomForestRegressor as the sole model."""
    source = inspect.getsource(train_model)
    assert "RandomForestRegressor" in source


def test_risk_level_not_in_features():
    """Risk Level is not used as a predictive feature."""
    source = inspect.getsource(train_model)
    assert "Risk Level" not in source


def test_score_to_risk_is_accessible():
    """score_to_risk is importable and callable."""
    assert callable(score_to_risk)
    assert score_to_risk(50.0) == "At-Risk"
    assert score_to_risk(70.0) == "Average"
    assert score_to_risk(90.0) == "High Performer"
