"""Unit tests for derived risk-category evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from backend.train_model import score_to_risk


def _to_binary_at_risk(series):
    """Convert risk labels to binary: At-Risk=1, others=0."""
    return series.apply(lambda x: 1 if x == "At-Risk" else 0)


def test_confusion_matrix_shape():
    """Confusion matrix is 3x3 for the three risk bands."""
    y_true = pd.Series(["At-Risk", "Average", "High Performer", "At-Risk", "Average"])
    y_pred = pd.Series(["At-Risk", "Average", "High Performer", "Average", "At-Risk"])
    cm = confusion_matrix(y_true, y_pred, labels=["At-Risk", "Average", "High Performer"])
    assert cm.shape == (3, 3)


def test_at_risk_precision():
    """At-Risk precision is TP / (TP + FP)."""
    y_true = pd.Series(["At-Risk", "At-Risk", "Average", "High Performer", "At-Risk"])
    y_pred = pd.Series(["At-Risk", "Average", "At-Risk", "High Performer", "At-Risk"])
    y_true_bin = _to_binary_at_risk(y_true)
    y_pred_bin = _to_binary_at_risk(y_pred)
    # TP=2 (first and last), FP=1 (third), so precision = 2/3
    precision = precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
    assert abs(precision - 2.0 / 3.0) < 1e-10


def test_at_risk_recall():
    """At-Risk recall is TP / (TP + FN)."""
    y_true = pd.Series(["At-Risk", "At-Risk", "At-Risk", "Average", "High Performer"])
    y_pred = pd.Series(["At-Risk", "Average", "High Performer", "Average", "High Performer"])
    y_true_bin = _to_binary_at_risk(y_true)
    y_pred_bin = _to_binary_at_risk(y_pred)
    # TP=1 (first), FN=2 (second, third), so recall = 1/3
    recall = recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
    assert abs(recall - 1.0 / 3.0) < 1e-10


def test_at_risk_f1():
    """At-Risk F1 is the harmonic mean of precision and recall."""
    y_true = pd.Series(["At-Risk", "At-Risk", "Average", "Average"])
    y_pred = pd.Series(["At-Risk", "Average", "At-Risk", "Average"])
    y_true_bin = _to_binary_at_risk(y_true)
    y_pred_bin = _to_binary_at_risk(y_pred)
    # TP=1, FP=1, FN=1
    # precision = 1/2 = 0.5, recall = 1/2 = 0.5
    # F1 = 2 * 0.5 * 0.5 / (0.5 + 0.5) = 0.5
    f1 = f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
    assert abs(f1 - 0.5) < 1e-10


def test_zero_division_precision():
    """Zero-division handling: precision = 0 when no positive predictions."""
    y_true = pd.Series(["At-Risk", "Average", "High Performer"])
    y_pred = pd.Series(["Average", "Average", "High Performer"])
    y_true_bin = _to_binary_at_risk(y_true)
    y_pred_bin = _to_binary_at_risk(y_pred)
    # TP=0, FP=0, precision should be 0 (not NaN)
    precision = precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
    assert precision == 0.0


def test_zero_division_recall():
    """Zero-division handling: recall = 0 when no actual positives."""
    y_true = pd.Series(["Average", "High Performer", "High Performer"])
    y_pred = pd.Series(["Average", "High Performer", "High Performer"])
    y_true_bin = _to_binary_at_risk(y_true)
    y_pred_bin = _to_binary_at_risk(y_pred)
    # TP=0, FN=0, recall should be 0 (not NaN)
    recall = recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0)
    assert recall == 0.0


def test_score_to_risk_mapping_in_metrics():
    """Risk categories derived from scores using score_to_risk() boundaries."""
    y_true_scores = pd.Series([50.0, 70.0, 90.0])
    y_pred_scores = pd.Series([55.0, 75.0, 85.0])
    y_true_risk = y_true_scores.apply(score_to_risk)
    y_pred_risk = y_pred_scores.apply(score_to_risk)
    cm = confusion_matrix(y_true_risk, y_pred_risk,
                          labels=["At-Risk", "Average", "High Performer"])
    assert cm.shape == (3, 3)
    # 50→At-Risk, 70→Average, 90→High Performer
    # 55→At-Risk, 75→Average, 85→High Performer
    # All three should match on diagonal
    assert cm[0, 0] == 1  # At-Risk → At-Risk
    assert cm[1, 1] == 1  # Average → Average
    assert cm[2, 2] == 1  # High Performer → High Performer
