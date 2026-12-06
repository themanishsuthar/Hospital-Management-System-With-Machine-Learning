"""
Unit & Integration Tests for Day 11: Public Python API & FastAPI REST Layer (FR11, FR12).
Validates:
- All 6 Python service functions in src/api.py
- FastAPI endpoints (/health, /api/data/validate, /api/historical, /api/forecast,
  /api/models/metrics, /api/resources/estimate, /api/alerts, /api/alerts/evaluate)
- Clear error handling (HTTP 400/422 & ValueError) for invalid inputs
"""

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.api import (
    app,
    get_alerts,
    get_historical_trends,
    get_model_metrics,
    get_resource_estimates,
    load_and_validate,
    run_forecast,
)

client = TestClient(app)


def test_python_load_and_historical_trends():
    """Tests load_and_validate and date-filtered get_historical_trends."""
    df, report = load_and_validate()
    assert report["is_valid"] is True
    assert len(df) > 0

    trends = get_historical_trends(df, start="2025-01-01", end="2025-01-31")
    assert len(trends) == 31
    assert "opd_7d_ma" in trends.columns
    assert "emergency_7d_ma" in trends.columns


def test_python_forecast_resources_and_alerts():
    """Tests end-to-end Python pipeline: forecast -> resources -> alerts."""
    fc = run_forecast(horizon_days=7, model_name="best")
    assert len(fc) == 7
    assert {"date", "predicted_opd", "predicted_emergency"}.issubset(fc.columns)

    res = get_resource_estimates(fc, total_sanctioned_beds=500)
    assert len(res) == 7
    assert res["is_estimate"].all()

    alerts = get_alerts(fc, total_sanctioned_beds=500)
    assert len(alerts) == 7
    assert set(alerts["alert_level"]).issubset({"GREEN", "YELLOW", "ORANGE", "RED"})


def test_python_model_metrics_and_errors():
    """Tests get_model_metrics and error handling on invalid inputs."""
    metrics = get_model_metrics()
    assert not metrics.empty
    assert {"model", "target", "RMSE", "MAE", "MAPE(%)", "R2"}.issubset(metrics.columns)

    with pytest.raises(ValueError, match="Unsupported model_name"):
        run_forecast(horizon_days=7, model_name="invalid_model")

    with pytest.raises(ValueError, match="horizon_days"):
        run_forecast(horizon_days=0, model_name="best")


def test_fastapi_health_and_metrics():
    """Tests FastAPI /health, /api/data/validate, and /api/models/metrics."""
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_val = client.get("/api/data/validate")
    assert r_val.status_code == 200
    assert r_val.json()["report"]["is_valid"] is True

    r_metrics = client.get("/api/models/metrics")
    assert r_metrics.status_code == 200
    assert len(r_metrics.json()["metrics"]) > 0


def test_fastapi_forecast_resources_and_alerts():
    """Tests FastAPI GET and POST endpoints for forecast, resources, and alerts."""
    r_fc = client.get("/api/forecast?horizon_days=7&model_name=best")
    assert r_fc.status_code == 200
    fc_data = r_fc.json()
    assert len(fc_data["forecast"]) == 7

    r_res_post = client.post(
        "/api/resources/estimate",
        json={"forecast": fc_data["forecast"], "total_sanctioned_beds": 500},
    )
    assert r_res_post.status_code == 200
    assert r_res_post.json()["is_estimate"] is True
    assert len(r_res_post.json()["estimates"]) == 7

    r_alerts_post = client.post(
        "/api/alerts/evaluate",
        json={"forecast": fc_data["forecast"], "total_sanctioned_beds": 500},
    )
    assert r_alerts_post.status_code == 200
    assert len(r_alerts_post.json()["alerts"]) == 7


def test_fastapi_error_responses():
    """Tests readable HTTP 400/422 errors for bad API requests."""
    r_bad_model = client.get("/api/forecast?horizon_days=7&model_name=nonexistent")
    assert r_bad_model.status_code == 400
    assert "Unsupported model_name" in r_bad_model.json()["detail"]

    r_bad_hist = client.get("/api/historical?start=2099-01-01&end=2099-01-10")
    assert r_bad_hist.status_code == 400
