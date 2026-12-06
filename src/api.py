"""
Public API & FastAPI REST Service Layer (FR11, FR12)
Aligned with AGENTS.md Section 6 & Decision 12 (FastAPI backend for React frontend).

Provides:
1. Typed, documented Python service functions:
   - load_and_validate(path) -> (df, issues_report)
   - get_historical_trends(df, start, end) -> DataFrame
   - run_forecast(horizon_days, model_name="best") -> DataFrame
   - get_model_metrics() -> DataFrame
   - get_resource_estimates(forecast_df, ...) -> DataFrame
   - get_alerts(forecast_df, thresholds=None, ...) -> DataFrame
2. FastAPI REST application (`app`) with CORS enabled for React integration.
   Start locally: `uvicorn src.api:app --reload --port 8000`
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.alert_engine import AlertEngine
from src.analyzer import HistoricalAnalyzer
from src.config import (
    AGGREGATE_FLOW_FILE,
    BEST_MODEL_NAME,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_TOTAL_SANCTIONED_BEDS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SUPPORTED_HORIZONS,
)
from src.data_loader import DataLoadError, DataLoader
from src.evaluator import PROPHET_REGRESSOR_CANDIDATES, _get_safe_feature_cols, run_heldout_benchmark
from src.models import LSTMModel, NaiveLagBaselineModel, ProphetModel, XGBoostModel
from src.preprocessor import Preprocessor
from src.resource_planner import ESTIMATE_DISCLAIMER, ResourcePlanner
from src.validator import DataValidationError, DataValidator


# In-memory cache of fitted models keyed by normalized model_name
_FORECAST_MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _load_processed_features() -> pd.DataFrame:
    """Loads processed daily feature matrix, or builds it from raw aggregate data if missing."""
    processed_path = PROCESSED_DATA_DIR / "features_aggregate_daily.csv"
    if processed_path.exists():
        df = pd.read_csv(processed_path)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)

    loader = DataLoader()
    raw_df = loader.load_aggregate_data()
    prep = Preprocessor()
    return prep.process_and_save(raw_df)


def _normalize_model_key(model_name: str) -> str:
    """Maps user/API model aliases to canonical model keys."""
    key = (model_name or "best").strip().lower()
    if key in {"best", "prophet", "prophet time-series regressor"}:
        return "prophet"
    if key in {"xgboost", "xgb", "xgboost regressor"}:
        return "xgboost"
    if key in {"lstm", "lstm neural network"}:
        return "lstm"
    if key in {"baseline", "naive", "naive lag-7 baseline"}:
        return "baseline"
    raise ValueError(
        f"Unsupported model_name '{model_name}'. "
        "Choose from: 'best', 'prophet', 'xgboost', 'lstm', or 'baseline'."
    )


def _get_or_fit_models(model_key: str, df: pd.DataFrame) -> Tuple[Any, Any]:
    """Returns (opd_model, emergency_model) fitted on historical data, using cache."""
    if model_key in _FORECAST_MODEL_CACHE:
        return _FORECAST_MODEL_CACHE[model_key]

    feature_cols = _get_safe_feature_cols(df)
    prophet_regressors = [c for c in PROPHET_REGRESSOR_CANDIDATES if c in df.columns]

    if model_key == "prophet":
        opd_m = ProphetModel("opd_patients", regressor_cols=prophet_regressors).fit(df, df["opd_patients"])
        emg_m = ProphetModel("emergency_patients", regressor_cols=prophet_regressors).fit(df, df["emergency_patients"])
    elif model_key == "xgboost":
        opd_m = XGBoostModel("opd_patients", feature_cols=feature_cols, random_state=RANDOM_SEED).fit(df, df["opd_patients"])
        emg_m = XGBoostModel("emergency_patients", feature_cols=feature_cols, random_state=RANDOM_SEED).fit(df, df["emergency_patients"])
    elif model_key == "lstm":
        train_df, val_df, test_df = Preprocessor.get_train_val_test_splits(df)
        train_full = pd.concat([train_df, val_df], ignore_index=True)
        opd_m = LSTMModel("LSTM_OPD", "opd_patients", feature_cols=feature_cols, epochs=25, patience=5, seed=RANDOM_SEED).fit(train_full, val_df=test_df, verbose=0)
        emg_m = LSTMModel("LSTM_EMG", "emergency_patients", feature_cols=feature_cols, epochs=25, patience=5, seed=RANDOM_SEED).fit(train_full, val_df=test_df, verbose=0)
    else:  # baseline
        opd_m = NaiveLagBaselineModel("opd_patients", lag=7).fit(df, df["opd_patients"])
        emg_m = NaiveLagBaselineModel("emergency_patients", lag=7).fit(df, df["emergency_patients"])

    _FORECAST_MODEL_CACHE[model_key] = (opd_m, emg_m)
    return opd_m, emg_m


# ---------------------------------------------------------------------------
# Public Python Service Functions (AGENTS.md Section 6)
# ---------------------------------------------------------------------------

def load_and_validate(
    path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads a hospital CSV dataset and runs DataValidator checks.
    Returns (DataFrame, issues_report). Raises DataLoadError or ValueError on failure.
    """
    target_path = Path(path) if path else AGGREGATE_FLOW_FILE
    loader = DataLoader()
    df = loader.load_csv(
        target_path,
        required_columns=["date", "opd_patients", "emergency_patients"],
        date_column="date",
    )
    issues_report = DataValidator.validate(
        df,
        key_cols=["date"],
        required_cols=["date", "opd_patients", "emergency_patients"],
        date_col="date",
        check_targets=("total_patient_load" in df.columns),
        raise_on_error=False,
    )
    return df, issues_report


def get_historical_trends(
    df: pd.DataFrame,
    start: Optional[Union[str, pd.Timestamp]] = None,
    end: Optional[Union[str, pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Filters historical patient load data by optional [start, end] date range
    and returns chronological daily records with 7-day rolling averages.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty; cannot compute historical trends.")
    if "date" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'date' column.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], dayfirst=True)
    out = out.sort_values("date").reset_index(drop=True)

    if start is not None:
        start_dt = pd.to_datetime(start)
        out = out[out["date"] >= start_dt]
    if end is not None:
        end_dt = pd.to_datetime(end)
        out = out[out["date"] <= end_dt]

    if out.empty:
        raise ValueError(f"No historical records found in range [{start}, {end}].")

    if "opd_patients" in out.columns:
        out["opd_7d_ma"] = out["opd_patients"].rolling(7, min_periods=1).mean().round(1)
    if "emergency_patients" in out.columns:
        out["emergency_7d_ma"] = out["emergency_patients"].rolling(7, min_periods=1).mean().round(1)

    return out.reset_index(drop=True)


def run_forecast(
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    model_name: str = "best",
) -> pd.DataFrame:
    """
    Generates a multi-day forecast DataFrame with columns:
    ['date', 'predicted_opd', 'predicted_emergency'] (plus bounds when Prophet is used).
    """
    if not isinstance(horizon_days, int) or horizon_days < 1 or horizon_days > 90:
        raise ValueError("horizon_days must be an integer between 1 and 90.")

    model_key = _normalize_model_key(model_name)
    df = _load_processed_features()
    opd_m, emg_m = _get_or_fit_models(model_key, df)

    if model_key == "prophet":
        opd_fc = opd_m.forecast_horizon(horizon_days=horizon_days)
        emg_fc = emg_m.forecast_horizon(horizon_days=horizon_days)

        return pd.DataFrame({
            "date": pd.to_datetime(opd_fc["ds"]),
            "predicted_opd": opd_fc["yhat"].values,
            "predicted_emergency": emg_fc["yhat"].values,
            "opd_lower": opd_fc["yhat_lower"].values,
            "opd_upper": opd_fc["yhat_upper"].values,
        })

    if model_key == "lstm":
        opd_fc = opd_m.forecast_horizon(horizon_days=horizon_days)
        emg_fc = emg_m.forecast_horizon(horizon_days=horizon_days)

        return pd.DataFrame({
            "date": pd.to_datetime(opd_fc["date"]),
            "predicted_opd": opd_fc["predicted_opd"].values,
            "predicted_emergency": emg_fc["predicted_emergency"].values,
        })

    # Tabular / Baseline recursive horizon projection
    last_date = pd.to_datetime(df["date"].iloc[-1])
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

    if model_key == "baseline":
        opd_hist = list(df["opd_patients"].tail(7).values)
        emg_hist = list(df["emergency_patients"].tail(7).values)
        opd_preds, emg_preds = [], []
        for i in range(horizon_days):
            p_opd = float(opd_hist[-7])
            p_emg = float(emg_hist[-7])
            opd_preds.append(round(max(0.0, p_opd), 1))
            emg_preds.append(round(max(0.0, p_emg), 1))
            opd_hist.append(p_opd)
            emg_hist.append(p_emg)
        return pd.DataFrame({
            "date": future_dates,
            "predicted_opd": opd_preds,
            "predicted_emergency": emg_preds,
        })

    # XGBoost: project using recent feature template updated with calendar attributes
    recent_template = df.tail(7).copy().reset_index(drop=True)
    future_rows = []
    for step, dt in enumerate(future_dates):
        row = recent_template.iloc[step % len(recent_template)].copy()
        row["date"] = dt
        if "day_of_week" in row.index:
            row["day_of_week"] = dt.day_of_week
        if "month" in row.index:
            row["month"] = dt.month
        if "is_weekend" in row.index:
            row["is_weekend"] = int(dt.day_of_week >= 5)
        future_rows.append(row)

    future_df = pd.DataFrame(future_rows)
    return pd.DataFrame({
        "date": future_dates,
        "predicted_opd": opd_m.predict(future_df),
        "predicted_emergency": emg_m.predict(future_df),
    })


def get_model_metrics() -> pd.DataFrame:
    """
    Returns held-out 2025 benchmark metrics DataFrame:
    ['model', 'target', 'RMSE', 'MAE', 'MAPE(%)', 'R2'].
    """
    metrics_path = REPORTS_DIR / "model_comparison.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    return run_heldout_benchmark()


def get_resource_estimates(
    forecast_df: pd.DataFrame,
    total_sanctioned_beds: int = DEFAULT_TOTAL_SANCTIONED_BEDS,
    available_doctors: Optional[int] = None,
) -> pd.DataFrame:
    """
    Computes doctor, nurse, bed occupancy, and medicine estimates from a forecast DataFrame.
    All outputs are explicitly labelled as estimates.
    """
    planner = ResourcePlanner()
    return planner.estimate_from_forecast(
        forecast_df=forecast_df,
        total_sanctioned_beds=total_sanctioned_beds,
        available_doctors=available_doctors,
    )


def get_alerts(
    forecast_df: pd.DataFrame,
    thresholds: Optional[Dict[str, float]] = None,
    total_sanctioned_beds: int = DEFAULT_TOTAL_SANCTIONED_BEDS,
) -> pd.DataFrame:
    """
    Evaluates threshold alerts (GREEN, YELLOW, ORANGE, RED) for a forecast DataFrame.
    If occupancy columns are absent, estimates them first via ResourcePlanner.
    """
    if forecast_df is None or forecast_df.empty:
        raise ValueError("Forecast DataFrame is empty; cannot evaluate alerts.")

    df = forecast_df.copy()
    if (
        "estimated_occupancy_rate_pct" not in df.columns
        and "occupancy_rate_pct" not in df.columns
    ):
        df = get_resource_estimates(df, total_sanctioned_beds=total_sanctioned_beds)

    engine = AlertEngine()
    return engine.evaluate_schedule(df, thresholds=thresholds)


# ---------------------------------------------------------------------------
# FastAPI Application & Pydantic Schemas (React Frontend Integration)
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AI-Based Patient Load Prediction API",
    description=(
        "REST API for Government Hospital OPD & Emergency Patient Load Forecasting, "
        "Resource Planning Estimates, and Surge Alerts (Jaipur Case Study)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastItem(BaseModel):
    date: str
    predicted_opd: float = Field(..., ge=0)
    predicted_emergency: float = Field(..., ge=0)


class ResourceEstimateRequest(BaseModel):
    forecast: List[ForecastItem]
    total_sanctioned_beds: int = Field(default=DEFAULT_TOTAL_SANCTIONED_BEDS, ge=1)
    available_doctors: Optional[int] = Field(default=None, ge=0)


class AlertEvaluateRequest(BaseModel):
    forecast: List[ForecastItem]
    thresholds: Optional[Dict[str, float]] = None
    total_sanctioned_beds: int = Field(default=DEFAULT_TOTAL_SANCTIONED_BEDS, ge=1)


def _df_to_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Serializes DataFrame rows into JSON-safe dictionaries with ISO date strings."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out.where(pd.notna(out), None).to_dict(orient="records")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Service health and configuration summary."""
    return {
        "status": "ok",
        "best_model": BEST_MODEL_NAME,
        "supported_horizons": SUPPORTED_HORIZONS,
    }


@app.get("/api/data/validate")
def api_validate_data(path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    """Loads and validates a hospital dataset CSV."""
    try:
        df, report = load_and_validate(path)
        preview = _df_to_json_records(df.head(5))
        return {"report": report, "preview": preview}
    except (DataLoadError, DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected validation error: {exc}") from exc


@app.get("/api/historical")
def api_historical_trends(
    start: Optional[str] = Query(default=None, description="Start date (YYYY-MM-DD)"),
    end: Optional[str] = Query(default=None, description="End date (YYYY-MM-DD)"),
) -> Dict[str, Any]:
    """Returns historical daily patient trends and summary statistics."""
    try:
        df, _ = load_and_validate()
        trends_df = get_historical_trends(df, start=start, end=end)
        summary_df = HistoricalAnalyzer().compute_daily_trends(trends_df)
        return {
            "count": len(trends_df),
            "summary": _df_to_json_records(summary_df),
            "records": _df_to_json_records(trends_df),
        }
    except (DataLoadError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected historical query error: {exc}") from exc


@app.get("/api/forecast")
def api_run_forecast(
    horizon_days: int = Query(default=DEFAULT_HORIZON_DAYS, ge=1, le=90),
    model_name: str = Query(default="best"),
) -> Dict[str, Any]:
    """Runs multi-day OPD & Emergency patient load forecast."""
    try:
        fc_df = run_forecast(horizon_days=horizon_days, model_name=model_name)
        return {
            "model_requested": model_name,
            "best_model": BEST_MODEL_NAME,
            "horizon_days": horizon_days,
            "forecast": _df_to_json_records(fc_df),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecasting error: {exc}") from exc


@app.get("/api/models/metrics")
def api_get_model_metrics() -> Dict[str, Any]:
    """Returns held-out 2025 benchmark metrics across all models."""
    try:
        metrics_df = get_model_metrics()
        return {
            "best_model": BEST_MODEL_NAME,
            "metrics": _df_to_json_records(metrics_df),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error fetching metrics: {exc}") from exc


@app.post("/api/resources/estimate")
def api_estimate_resources(payload: ResourceEstimateRequest) -> Dict[str, Any]:
    """Computes resource estimates from a supplied forecast payload."""
    try:
        fc_df = pd.DataFrame([item.model_dump() for item in payload.forecast])
        est_df = get_resource_estimates(
            fc_df,
            total_sanctioned_beds=payload.total_sanctioned_beds,
            available_doctors=payload.available_doctors,
        )
        return {
            "is_estimate": True,
            "estimate_note": ESTIMATE_DISCLAIMER,
            "estimates": _df_to_json_records(est_df),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Resource estimation error: {exc}") from exc


@app.get("/api/resources/estimate")
def api_estimate_resources_get(
    horizon_days: int = Query(default=DEFAULT_HORIZON_DAYS, ge=1, le=90),
    model_name: str = Query(default="best"),
    total_sanctioned_beds: int = Query(default=DEFAULT_TOTAL_SANCTIONED_BEDS, ge=1),
    available_doctors: Optional[int] = Query(default=None, ge=0),
) -> Dict[str, Any]:
    """Convenience GET endpoint combining forecast + resource estimates."""
    try:
        fc_df = run_forecast(horizon_days=horizon_days, model_name=model_name)
        est_df = get_resource_estimates(
            fc_df,
            total_sanctioned_beds=total_sanctioned_beds,
            available_doctors=available_doctors,
        )
        return {
            "is_estimate": True,
            "estimate_note": ESTIMATE_DISCLAIMER,
            "estimates": _df_to_json_records(est_df),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Resource estimation error: {exc}") from exc


@app.post("/api/alerts/evaluate")
def api_evaluate_alerts(payload: AlertEvaluateRequest) -> Dict[str, Any]:
    """Evaluates surge alerts for a supplied forecast payload."""
    try:
        fc_df = pd.DataFrame([item.model_dump() for item in payload.forecast])
        alerts_df = get_alerts(
            fc_df,
            thresholds=payload.thresholds,
            total_sanctioned_beds=payload.total_sanctioned_beds,
        )
        return {"alerts": _df_to_json_records(alerts_df)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Alert evaluation error: {exc}") from exc


@app.get("/api/alerts")
def api_get_alerts(
    horizon_days: int = Query(default=DEFAULT_HORIZON_DAYS, ge=1, le=90),
    model_name: str = Query(default="best"),
    total_sanctioned_beds: int = Query(default=DEFAULT_TOTAL_SANCTIONED_BEDS, ge=1),
) -> Dict[str, Any]:
    """Convenience GET endpoint combining forecast + alert evaluation."""
    try:
        fc_df = run_forecast(horizon_days=horizon_days, model_name=model_name)
        alerts_df = get_alerts(fc_df, total_sanctioned_beds=total_sanctioned_beds)
        return {"alerts": _df_to_json_records(alerts_df)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Alert evaluation error: {exc}") from exc
