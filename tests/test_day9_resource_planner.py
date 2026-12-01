"""
Unit tests for Day 9: ResourcePlanner (FR9)
Validates:
- Default config-driven ratios and backward-compatible HospitalResourcePlanner alias
- Daily resource estimates (doctors, nurses, beds, medicine units)
- Explicit estimate labelling (is_estimate, estimate_note, estimated_* columns)
- Multi-day schedule generation for both ('predicted_opd', 'predicted_emergency')
  and ('pred_opd', 'pred_emergency') schemas
- Error handling for invalid ratios, empty DataFrames, or missing columns
"""

import pandas as pd
import pytest

from src.resource_planner import (
    ESTIMATE_DISCLAIMER,
    HospitalResourcePlanner,
    ResourcePlanner,
)


def test_resource_planner_alias_and_defaults():
    """Verifies ResourcePlanner and HospitalResourcePlanner alias share config defaults."""
    assert HospitalResourcePlanner is ResourcePlanner
    planner = ResourcePlanner()
    assert planner.opd_ratio > 0
    assert planner.emg_ratio > 0
    assert planner.alos > 0


def test_estimate_daily_resources_and_labels():
    """Tests single-day calculation and explicit estimate labelling."""
    planner = ResourcePlanner(
        opd_patients_per_doctor=45.0,
        emergency_patients_per_doctor=18.0,
    )
    res = planner.estimate_daily_resources(
        predicted_opd=900.0,
        predicted_emergency=90.0,
        total_sanctioned_beds=500,
        available_doctors=20,
    )

    assert res["estimated_opd_doctors"] == 20
    assert res["estimated_emergency_doctors"] == 5
    assert res["estimated_total_doctors"] == 25
    assert res["estimated_doctor_deficit"] == 5
    assert res["estimated_occupied_beds"] >= 0
    assert res["estimated_total_nurses"] > 0
    assert res["estimated_medicine_units"] > 0
    assert res["is_estimate"] is True
    assert res["estimate_note"] == ESTIMATE_DISCLAIMER


def test_estimate_from_forecast_standard_schema():
    """Tests multi-day forecast schedule with standard API column names."""
    forecast_df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=7, freq="D"),
        "predicted_opd": [6000, 6200, 5800, 6100, 6400, 5200, 4900],
        "predicted_emergency": [450, 470, 440, 460, 480, 500, 510],
    })

    planner = ResourcePlanner()
    out = planner.estimate_from_forecast(forecast_df, total_sanctioned_beds=1500)

    assert len(out) == 7
    assert "date" in out.columns
    assert "estimated_total_doctors" in out.columns
    assert "estimated_occupied_beds" in out.columns
    assert "estimated_total_nurses" in out.columns
    assert "estimated_medicine_units" in out.columns
    assert out["is_estimate"].all()


def test_estimate_from_forecast_legacy_schema():
    """Tests backward compatibility with ('pred_opd', 'pred_emergency') columns."""
    forecast_df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=3, freq="D"),
        "pred_opd": [1000.0, 1100.0, 950.0],
        "pred_emergency": [80.0, 90.0, 85.0],
    })

    planner = ResourcePlanner()
    out = planner.generate_forecast_schedule(forecast_df, total_sanctioned_beds=500)
    assert len(out) == 3
    assert (out["estimated_total_doctors"] > 0).all()


def test_resource_planner_validation_errors():
    """Tests error handling for invalid parameters and malformed forecast DataFrames."""
    with pytest.raises(ValueError, match="strictly positive"):
        ResourcePlanner(opd_patients_per_doctor=0)

    planner = ResourcePlanner()
    with pytest.raises(ValueError, match="empty"):
        planner.estimate_from_forecast(pd.DataFrame())

    bad_df = pd.DataFrame({"date": ["2026-01-01"], "opd": [100]})
    with pytest.raises(ValueError, match="must contain"):
        planner.estimate_from_forecast(bad_df)
