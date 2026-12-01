"""
Unit tests for Day 10: AlertEngine (FR10)
Validates:
- Config-driven defaults and HospitalSurgeAlertEngine backward-compatible alias
- All 4 alert severity tiers: GREEN, YELLOW, ORANGE, RED
- Support for both ResourcePlanner ('estimated_*') and legacy metric keys
- Runtime threshold overrides
- Multi-day DataFrame evaluation via evaluate_schedule()
- Validation errors for invalid thresholds and empty DataFrames
"""

import pandas as pd
import pytest

from src.alert_engine import AlertEngine, HospitalSurgeAlertEngine


def test_alert_engine_alias_and_defaults():
    """Verifies AlertEngine and HospitalSurgeAlertEngine alias share config defaults."""
    assert HospitalSurgeAlertEngine is AlertEngine
    engine = AlertEngine()
    assert 0 <= engine.yellow_occ <= engine.orange_occ <= engine.red_occ <= 100
    assert engine.opd_surge > 0
    assert engine.emg_surge > 0


def test_alert_tiers_green_yellow_orange_red():
    """Tests classification across all 4 severity levels."""
    engine = AlertEngine(
        yellow_occupancy_threshold=80.0,
        orange_occupancy_threshold=88.0,
        red_occupancy_threshold=94.0,
        opd_surge_volume=6800.0,
        emergency_surge_volume=510.0,
    )

    # GREEN
    green = engine.evaluate_alert({
        "estimated_occupancy_rate_pct": 65.0,
        "predicted_opd": 5800.0,
        "predicted_emergency": 430.0,
        "estimated_doctor_deficit": 0,
    })
    assert green["alert_level"] == "GREEN"
    assert green["message"]

    # YELLOW (occupancy >= 80 or doctor deficit > 0)
    yellow = engine.evaluate_alert({
        "estimated_occupancy_rate_pct": 82.5,
        "predicted_opd": 6100.0,
        "predicted_emergency": 450.0,
        "estimated_doctor_deficit": 2,
    })
    assert yellow["alert_level"] == "YELLOW"
    assert "82.5%" in yellow["message"]
    assert "shortage of 2" in yellow["message"]

    # ORANGE (occupancy >= 88 or single surge exceeded)
    orange = engine.evaluate_alert({
        "estimated_occupancy_rate_pct": 90.0,
        "predicted_opd": 6900.0,
        "predicted_emergency": 470.0,
    })
    assert orange["alert_level"] == "ORANGE"
    assert len(orange["action_recommendations"]) > 0

    # RED (occupancy >= 94 or dual OPD + Emergency surge)
    red = engine.evaluate_alert({
        "estimated_occupancy_rate_pct": 96.0,
        "predicted_opd": 7100.0,
        "predicted_emergency": 540.0,
    })
    assert red["alert_level"] == "RED"
    assert "CRITICAL" in red["status_title"]


def test_runtime_threshold_overrides():
    """Tests overriding thresholds dynamically at evaluation time."""
    engine = AlertEngine()
    metrics = {
        "estimated_occupancy_rate_pct": 75.0,
        "predicted_opd": 6000.0,
        "predicted_emergency": 450.0,
    }
    assert engine.evaluate_alert(metrics)["alert_level"] == "GREEN"

    overridden = engine.evaluate_alert(metrics, thresholds={"red_occupancy": 70.0})
    assert overridden["alert_level"] == "RED"


def test_evaluate_schedule_dataframe():
    """Tests multi-day alert DataFrame generation."""
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=3, freq="D"),
        "estimated_occupancy_rate_pct": [60.0, 84.0, 95.0],
        "predicted_opd": [5500.0, 6200.0, 7000.0],
        "predicted_emergency": [420.0, 460.0, 530.0],
        "estimated_doctor_deficit": [0, 1, 5],
    })
    engine = AlertEngine()
    alerts_df = engine.evaluate_schedule(df)

    assert len(alerts_df) == 3
    assert list(alerts_df["alert_level"]) == ["GREEN", "YELLOW", "RED"]
    assert "date" in alerts_df.columns
    assert "message" in alerts_df.columns
    assert "recommended_actions" in alerts_df.columns


def test_alert_engine_validation_errors():
    """Tests invalid threshold ordering and empty DataFrame handling."""
    with pytest.raises(ValueError, match="Occupancy thresholds"):
        AlertEngine(yellow_occupancy_threshold=90.0, orange_occupancy_threshold=85.0)

    engine = AlertEngine()
    with pytest.raises(ValueError, match="empty"):
        engine.evaluate_schedule(pd.DataFrame())

