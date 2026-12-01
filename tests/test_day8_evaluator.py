"""
Unit tests for Day 8: ModelEvaluator (FR8)
Validates:
- Metric computation (RMSE, MAE, MAPE, R2)
- Model comparison table sorting and best-model selection
- Artifact generation (model_comparison.csv, model_comparison.png, actual_vs_predicted_*.png)
- Error handling for missing target columns or empty model lists
"""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.evaluator import ModelEvaluator
from src.models.baseline_model import NaiveLagBaselineModel, MovingAverageBaselineModel


@pytest.fixture
def sample_eval_df() -> pd.DataFrame:
    """Generates synthetic test data with lag and rolling features."""
    np.random.seed(42)
    n = 30
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    opd = 100.0 + np.random.normal(0, 8, n)
    return pd.DataFrame({
        "date": dates,
        "opd_patients": np.round(opd, 1),
        "opd_patients_lag_7": np.round(opd + np.random.normal(0, 4, n), 1),
        "opd_patients_roll_mean_7": np.round(opd + np.random.normal(0, 12, n), 1),
    })


def test_evaluate_predictions():
    """Tests direct metric computation for predicted vs true values."""
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    res = ModelEvaluator.evaluate_predictions(y_true, y_pred, "DummyModel", "opd_patients")

    assert res["model"] == "DummyModel"
    assert res["target"] == "opd_patients"
    assert res["MAE"] > 0
    assert res["RMSE"] >= res["MAE"]
    assert res["MAPE(%)"] > 0
    assert res["R2"] > 0.9


def test_compare_models_and_select_best(sample_eval_df):
    """Tests comparing multiple fitted models and selecting the best by RMSE and R2."""
    m1 = NaiveLagBaselineModel(target_col="opd_patients", lag=7).fit(
        sample_eval_df, sample_eval_df["opd_patients"]
    )
    m2 = MovingAverageBaselineModel(target_col="opd_patients", window=7).fit(
        sample_eval_df, sample_eval_df["opd_patients"]
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        evaluator = ModelEvaluator(reports_dir=tmp_dir)
        comp_df, preds = evaluator.compare_models([m1, m2], sample_eval_df, target_col="opd_patients")

        assert len(comp_df) == 2
        assert list(comp_df.columns) == ["model", "target", "RMSE", "MAE", "MAPE(%)", "R2"]
        # Sorted ascending by RMSE
        assert comp_df["RMSE"].iloc[0] <= comp_df["RMSE"].iloc[1]
        assert m1.name in preds and m2.name in preds

        best_rmse = ModelEvaluator.select_best_model(comp_df, metric="RMSE")
        assert best_rmse == comp_df["model"].iloc[0]

        best_r2 = ModelEvaluator.select_best_model(comp_df, metric="R2")
        assert best_r2 in [m1.name, m2.name]


def test_save_table_and_plots(sample_eval_df):
    """Tests saving comparison CSV and generating comparison & trajectory plots."""
    m1 = NaiveLagBaselineModel(target_col="opd_patients", lag=7).fit(
        sample_eval_df, sample_eval_df["opd_patients"]
    )
    m2 = MovingAverageBaselineModel(target_col="opd_patients", window=7).fit(
        sample_eval_df, sample_eval_df["opd_patients"]
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        evaluator = ModelEvaluator(reports_dir=tmp_dir)
        comp_df, preds = evaluator.compare_models([m1, m2], sample_eval_df, target_col="opd_patients")

        csv_path = evaluator.save_comparison_table(comp_df)
        bar_path = evaluator.plot_model_comparison(comp_df)
        line_path = evaluator.plot_actual_vs_predicted(
            dates=sample_eval_df["date"],
            y_true=sample_eval_df["opd_patients"].values,
            predictions_dict=preds,
            target_col="opd_patients",
        )

        assert csv_path.exists() and csv_path.stat().st_size > 0
        assert bar_path.exists() and bar_path.stat().st_size > 0
        assert line_path.exists() and line_path.stat().st_size > 0


def test_evaluator_validation_errors(sample_eval_df):
    """Tests error handling for empty model list and missing target column."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        evaluator = ModelEvaluator(reports_dir=tmp_dir)
        with pytest.raises(ValueError, match="No models provided"):
            evaluator.compare_models([], sample_eval_df, target_col="opd_patients")

        m1 = NaiveLagBaselineModel(target_col="opd_patients", lag=7).fit(
            sample_eval_df, sample_eval_df["opd_patients"]
        )
        with pytest.raises(ValueError, match="not found"):
            evaluator.evaluate_model(m1, sample_eval_df, target_col="nonexistent_col")
