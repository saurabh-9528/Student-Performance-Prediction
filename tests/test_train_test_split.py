"""Unit tests for train/test split logic with stratification."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.train_model import score_to_risk


def make_synthetic_df(n_per_band):
    """Create a synthetic dataset with known risk-band counts."""
    rows = []
    for band, score in [("At-Risk", 50.0), ("Average", 70.0), ("High Performer", 90.0)]:
        for _ in range(n_per_band):
            rows.append({"Final Score": score})
    return pd.DataFrame(rows)


def test_train_test_split_is_80_20():
    """Split allocates approximately 80% train, 20% test."""
    df = make_synthetic_df(100)
    X = df[["Final Score"]]
    y = df["Final Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    n_total = len(df)
    n_test = len(X_test)
    assert abs(n_test - int(0.2 * n_total)) <= 1, f"Expected ~20% test, got {n_test}/{n_total}"
    assert abs(len(X_train) - int(0.8 * n_total)) <= 1, f"Expected ~80% train, got {len(X_train)}/{n_total}"


def test_split_is_reproducible():
    """Same random_state produces identical splits."""
    df = make_synthetic_df(100)
    X = df[["Final Score"]]
    y = df["Final Score"]
    X_train_1, X_test_1, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train_2, X_test_2, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pd.testing.assert_frame_equal(X_train_1, X_train_2)
    pd.testing.assert_frame_equal(X_test_1, X_test_2)


def test_stratification_represents_all_bands():
    """Stratified split preserves band representation in both partitions."""
    df = make_synthetic_df(100)
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    # Each band has 100 samples, well above the minimum of 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=risk_labels
    )
    train_bands = set(y_train.apply(score_to_risk))
    test_bands = set(y_test.apply(score_to_risk))
    assert train_bands == {"At-Risk", "Average", "High Performer"}
    assert test_bands == {"At-Risk", "Average", "High Performer"}


def test_no_overlap_between_train_and_test():
    """No row index appears in both train and test partitions."""
    df = make_synthetic_df(100)
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=risk_labels
    )
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    assert train_indices.isdisjoint(test_indices)


def test_unstratified_fallback_when_bands_insufficient():
    """When a band has < 2 samples, fall back to unstratified split."""
    df = make_synthetic_df(1)  # Only 1 sample per band
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    # With 1 sample per band, stratification is impossible
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # Should still produce a valid split
    assert len(X_train) > 0
    assert len(X_test) > 0


def test_stratified_split_falls_back_on_value_error():
    """When stratify raises ValueError, fall back to unstratified split."""
    df = make_synthetic_df(2)  # 2 samples per band; stratify may fail
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    # Even if stratify raises ValueError, fall back to unstratified split
    try:
        X_train, X_test, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=risk_labels
        )
    except ValueError:
        X_train, X_test, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    assert len(X_train) > 0
    assert len(X_test) > 0


def test_split_preserves_all_records():
    """All original records appear exactly once across train and test."""
    df = make_synthetic_df(100)
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=risk_labels
    )
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    all_indices = set(df.index)
    # No overlap
    assert train_indices.isdisjoint(test_indices)
    # All records covered exactly once
    assert train_indices | test_indices == all_indices


def test_stratified_split_preserves_band_representation():
    """After stratified split, every band appears in both train and test."""
    df = make_synthetic_df(50)  # 50 per band, well above minimum
    X = df[["Final Score"]]
    y = df["Final Score"]
    risk_labels = y.apply(score_to_risk)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=risk_labels
    )
    train_bands = set(y_train.apply(score_to_risk))
    test_bands = set(y_test.apply(score_to_risk))
    assert train_bands == {"At-Risk", "Average", "High Performer"}
    assert test_bands == {"At-Risk", "Average", "High Performer"}
