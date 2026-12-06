"""
Day 12: Testing & Hardening Suite (FR12, SRS Rule 7, Reproducibility).
Validates:
- Edge cases: empty CSV, non-CSV file, missing columns, nonexistent file, short history
- API edge-case error responses (HTTP 400 with readable detail)
- Privacy / PII guard: no patient-identifiable fields in API outputs or src/ logs
- Reproducibility: fixed random seeds yield deterministic predictions for XGBoost and LSTM
"""

from pathlib import Path
import tempfile
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from src.api import (
    app,
    get_alerts,
    get_historical_trends,
    get_resource_estimates,
    load_and_validate,
)
from src.config import PROJECT_ROOT, RANDOM_SEED
from src.data_loader import DataLoadError
from src.models import LSTMModel, NaiveLagBaselineModel, XGBoostModel
from src.preprocessor import Preprocessor


client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Edge-case Hardening (FR12)
# ---------------------------------------------------------------------------

def test_edge_case_empty_csv():
    """Empty CSV file raises DataLoadError and returns HTTP 400 on API."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        empty_csv = Path(tmp_dir) / "empty.csv"
        empty_csv.write_text("date,opd_patients,emergency_patients\n", encoding="utf-8")

        with pytest.raises(DataLoadError, match="empty"):
            load_and_validate(empty_csv)

        resp = client.get(f"/api/data/validate?path={empty_csv}")
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()


def test_edge_case_missing_columns_and_bad_format():
    """Missing required columns and non-CSV extensions raise clear DataLoadError."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        bad_cols_csv = Path(tmp_dir) / "bad_cols.csv"
        bad_cols_csv.write_text("date,only_one_col\n01-01-2025,10\n", encoding="utf-8")

        with pytest.raises(DataLoadError, match="missing required columns"):
            load_and_validate(bad_cols_csv)

        txt_file = Path(tmp_dir) / "notes.txt"
        txt_file.write_text("not a csv", encoding="utf-8")
        with pytest.raises(DataLoadError, match="Only CSV files"):
            load_and_validate(txt_file)

        missing_file = Path(tmp_dir) / "does_not_exist.csv"
        with pytest.raises(DataLoadError, match="does not exist"):
            load_and_validate(missing_file)


def test_edge_case_short_history():
    """Short history (< window/lag) is handled gracefully or raises explicit ValueError."""
    short_df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=5, freq="D"),
        "opd_patients": [100.0, 110.0, 105.0, 115.0, 120.0],
        "emergency_patients": [10.0, 12.0, 11.0, 13.0, 14.0],
        "weekend_flag": [0, 0, 0, 1, 1],
    })

    # Preprocessor with drop_warmup=True on 5 rows (max lag 28) yields 0 rows without crashing
    prep = Preprocessor()
    feats = prep.generate_features(short_df, drop_warmup=True)
    assert len(feats) == 0

    # NaiveLagBaselineModel falls back to training mean cleanly when lag_7 is absent
    baseline = NaiveLagBaselineModel(target_col="opd_patients", lag=7)
    baseline.fit(short_df, short_df["opd_patients"])
    preds = baseline.predict(short_df)
    assert len(preds) == 5
    assert np.allclose(preds, 110.0)

    # LSTMModel raises clear ValueError when rows <= window_size
    lstm = LSTMModel(target_col="opd_patients", window_size=14)
    with pytest.raises(ValueError, match="greater than window_size"):
        lstm.fit(short_df)


def test_edge_case_invalid_historical_and_empty_downstream():
    """Empty DataFrames and invalid date ranges raise clear ValueError."""
    with pytest.raises(ValueError, match="empty"):
        get_historical_trends(pd.DataFrame())

    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=3, freq="D"),
        "opd_patients": [100, 110, 120],
        "emergency_patients": [10, 11, 12],
    })
    with pytest.raises(ValueError, match="No historical records"):
        get_historical_trends(df, start="2025-02-01", end="2025-01-01")

    with pytest.raises(ValueError, match="empty"):
        get_resource_estimates(pd.DataFrame())

    with pytest.raises(ValueError, match="empty"):
        get_alerts(pd.DataFrame())


# ---------------------------------------------------------------------------
# 2. Privacy / No Patient-Identifiable Data (PII) in Logs or Outputs
# ---------------------------------------------------------------------------

def test_no_pii_in_src_or_api_outputs():
    """Verifies no patient-identifiable fields exist in src/ or API JSON outputs."""
    pii_tokens = ["patient_name", "aadhaar", "ssn", "phone_number", "email", "home_address"]
    src_dir = PROJECT_ROOT / "src"

    for py_file in src_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        for token in pii_tokens:
            assert token not in content, f"PII token '{token}' found in {py_file}"

    # Verify API validation preview and historical records contain zero PII keys
    val_resp = client.get("/api/data/validate")
    assert val_resp.status_code == 200
    preview_keys = set(val_resp.json()["preview"][0].keys())
    for token in pii_tokens:
        assert token not in preview_keys


# ---------------------------------------------------------------------------
# 3. Reproducibility Check (Fixed Seeds)
# ---------------------------------------------------------------------------

def test_reproducibility_fixed_seeds():
    """Verifies identical predictions across repeated runs with RANDOM_SEED."""
    assert RANDOM_SEED == 42

    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "opd_patients": 500 + rng.normal(0, 20, 40),
        "weekend_flag": (dates.day_of_week >= 5).astype(int),
        "temp_proxy": rng.uniform(20, 35, 40),
    })
    train_df = df.iloc[:30].copy()
    test_df = df.iloc[30:].copy()

    # XGBoost reproducibility
    xgb1 = XGBoostModel("opd_patients", feature_cols=["weekend_flag", "temp_proxy"], random_state=RANDOM_SEED)
    xgb2 = XGBoostModel("opd_patients", feature_cols=["weekend_flag", "temp_proxy"], random_state=RANDOM_SEED)
    xgb1.fit(train_df, train_df["opd_patients"])
    xgb2.fit(train_df, train_df["opd_patients"])
    np.testing.assert_array_equal(xgb1.predict(test_df), xgb2.predict(test_df))

    # LSTM reproducibility
    lstm1 = LSTMModel("L1", "opd_patients", feature_cols=["weekend_flag", "temp_proxy"], window_size=5, lstm_units=(8,), epochs=3, seed=RANDOM_SEED)
    lstm2 = LSTMModel("L2", "opd_patients", feature_cols=["weekend_flag", "temp_proxy"], window_size=5, lstm_units=(8,), epochs=3, seed=RANDOM_SEED)
    lstm1.fit(train_df, verbose=0)
    lstm2.fit(train_df, verbose=0)
    np.testing.assert_allclose(lstm1.predict(test_df), lstm2.predict(test_df), rtol=1e-5, atol=1e-5)
