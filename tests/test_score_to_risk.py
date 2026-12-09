"""Unit tests for score_to_risk() boundary values."""

import pytest
from backend.train_model import score_to_risk


def test_below_60_is_at_risk():
    """Scores below 60 are At-Risk."""
    assert score_to_risk(59.99) == "At-Risk"
    assert score_to_risk(0.0) == "At-Risk"
    assert score_to_risk(50.0) == "At-Risk"


def test_60_is_average():
    """Score exactly 60 is Average."""
    assert score_to_risk(60.0) == "Average"


def test_79_99_is_average():
    """Score 79.99 is Average."""
    assert score_to_risk(79.99) == "Average"


def test_80_is_high_performer():
    """Score exactly 80 is High Performer."""
    assert score_to_risk(80.0) == "High Performer"


def test_above_80_is_high_performer():
    """Scores above 80 are High Performer."""
    assert score_to_risk(80.1) == "High Performer"
    assert score_to_risk(100.0) == "High Performer"
