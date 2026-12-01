"""
Model Evaluator Module (ModelEvaluator)
Aligned with SRS Chapter 5.4 Class Diagram (FR8)

Evaluates and compares forecasting models (Baseline, XGBoost, Prophet, LSTM)
strictly on held-out chronological test data using RMSE, MAE, MAPE, and R2.
Generates comparison tables and visual plots in reports/.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, RANDOM_SEED
from src.models.base import ForecastModel, calculate_metrics
from src.models import (
    NaiveLagBaselineModel,
    MovingAverageBaselineModel,
    XGBoostModel,
    ProphetModel,
    LSTMModel,
)
from src.preprocessor import Preprocessor


LEAKAGE_COLS = {
    "date",
    "opd_patients",
    "emergency_patients",
    "total_patient_load",
    "admissions",
    "hospital_id",
    "ownership_type",
}

PROPHET_REGRESSOR_CANDIDATES = [
    "weekend_flag",
    "is_weekend",
    "mean_temp_proxy_c_simulated",
    "mean_precipitation_proxy_mm_simulated",
    "heat_flag",
    "festival_event_proxy_flag",
    "monsoon_season_flag",
    "winter_season_flag",
    "summer_season_flag",
]


class ModelEvaluator:
    """
    Standardized evaluation and comparison engine for patient load forecasting models (FR8).
    """

    def __init__(self, reports_dir: Optional[Union[str, Path]] = None):
        self.reports_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def evaluate_predictions(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
        model_name: str,
        target_col: str,
    ) -> Dict[str, Any]:
        """Computes RMSE, MAE, MAPE(%), and R2 for a prediction array."""
        metrics = calculate_metrics(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))
        return {
            "model": model_name,
            "target": target_col,
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "MAPE(%)": metrics["MAPE(%)"],
            "R2": metrics["R2"],
        }

    def evaluate_model(
        self,
        model: ForecastModel,
        test_df: pd.DataFrame,
        target_col: str,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """Runs inference on held-out test_df and returns (metrics_dict, predictions)."""
        if target_col not in test_df.columns:
            raise ValueError(f"Target column '{target_col}' not found in test DataFrame.")

        y_true = test_df[target_col].values.astype(float)
        y_pred = model.predict(test_df)
        result = self.evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            model_name=model.name,
            target_col=target_col,
        )
        return result, y_pred

    def compare_models(
        self,
        models: List[ForecastModel],
        test_df: pd.DataFrame,
        target_col: str,
        sort_by: str = "RMSE",
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """
        Evaluates a list of fitted ForecastModel instances on test_df.
        Returns (comparison_df sorted by sort_by, predictions_dict).
        """
        if not models:
            raise ValueError("No models provided for comparison.")

        rows: List[Dict[str, Any]] = []
        predictions: Dict[str, np.ndarray] = {}

        for model in models:
            metrics_row, y_pred = self.evaluate_model(model, test_df, target_col)
            rows.append(metrics_row)
            predictions[model.name] = y_pred

        comparison_df = pd.DataFrame(rows)
        ascending = sort_by != "R2"
        comparison_df = comparison_df.sort_values(by=sort_by, ascending=ascending).reset_index(drop=True)
        return comparison_df, predictions

    @staticmethod
    def select_best_model(comparison_df: pd.DataFrame, metric: str = "RMSE") -> str:
        """Selects the best model name from a comparison DataFrame."""
        if comparison_df.empty:
            raise ValueError("Comparison DataFrame is empty.")
        if metric not in comparison_df.columns:
            raise ValueError(f"Metric '{metric}' not found in comparison DataFrame.")

        ascending = metric != "R2"
        best_row = comparison_df.sort_values(by=metric, ascending=ascending).iloc[0]
        return str(best_row["model"])

    def save_comparison_table(
        self,
        comparison_df: pd.DataFrame,
        filename: str = "model_comparison.csv",
    ) -> Path:
        """Saves model comparison metrics table to reports/."""
        out_path = self.reports_dir / filename
        comparison_df.to_csv(out_path, index=False)
        return out_path

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        filename: str = "model_comparison.png",
    ) -> Path:
        """
        Generates a grouped bar chart comparing RMSE and MAE across models and targets.
        """
        out_path = self.reports_dir / filename
        targets = comparison_df["target"].unique().tolist()
        n_targets = len(targets)

        fig, axes = plt.subplots(1, n_targets, figsize=(7 * n_targets, 5), squeeze=False)
        fig.suptitle("Held-Out Test Set (2025) Model Comparison", fontsize=14, fontweight="bold")

        for idx, target in enumerate(targets):
            ax = axes[0, idx]
            sub = comparison_df[comparison_df["target"] == target].sort_values("RMSE")
            x = np.arange(len(sub))
            width = 0.35

            bars_rmse = ax.bar(x - width / 2, sub["RMSE"], width, label="RMSE", color="#2563eb")
            bars_mae = ax.bar(x + width / 2, sub["MAE"], width, label="MAE", color="#10b981")

            ax.set_title(f"Target: {target}", fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(sub["model"], rotation=20, ha="right", fontsize=9)
            ax.set_ylabel("Error (Patients / Day)")
            ax.legend()
            ax.grid(axis="y", linestyle="--", alpha=0.4)

            for bar in list(bars_rmse) + list(bars_mae):
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_actual_vs_predicted(
        self,
        dates: pd.Series,
        y_true: np.ndarray,
        predictions_dict: Dict[str, np.ndarray],
        target_col: str,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Plots actual vs predicted patient load trajectories on the held-out test set.
        """
        fname = filename or f"actual_vs_predicted_{target_col}.png"
        out_path = self.reports_dir / fname

        fig, ax = plt.subplots(figsize=(13, 5))
        parsed_dates = pd.to_datetime(dates)

        ax.plot(parsed_dates, y_true, label="Actual", color="#111827", linewidth=2.0, alpha=0.9)

        palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed"]
        for i, (model_name, y_pred) in enumerate(predictions_dict.items()):
            ax.plot(
                parsed_dates,
                y_pred,
                label=model_name,
                color=palette[i % len(palette)],
                linewidth=1.3,
                alpha=0.8,
                linestyle="--" if "Baseline" in model_name else "-",
            )

        ax.set_title(f"Held-Out Test Set (2025): Actual vs Predicted ({target_col})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Daily Patient Count")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path


def _get_safe_feature_cols(df: pd.DataFrame) -> List[str]:
    """Returns numeric feature columns excluding date and all target/leakage columns."""
    return [
        c for c in df.columns
        if c not in LEAKAGE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def run_heldout_benchmark(
    data_path: Optional[Union[str, Path]] = None,
    reports_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Runs the full chronological 4-way model benchmark (Baseline, XGBoost, Prophet, LSTM)
    on Train (2021-2023), Val (2024), and Held-Out Test (2025).
    Saves model_comparison.csv and evaluation plots to reports/.
    """
    csv_path = Path(data_path) if data_path else PROCESSED_DATA_DIR / "features_aggregate_daily.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed feature dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])

    train_df, val_df, test_df = Preprocessor.get_train_val_test_splits(
        df, date_col="date", val_year=2024, test_year=2025
    )
    train_val_df = pd.concat([train_df, val_df], ignore_index=True).sort_values("date").reset_index(drop=True)

    feature_cols = _get_safe_feature_cols(df)
    prophet_regressors = [c for c in PROPHET_REGRESSOR_CANDIDATES if c in df.columns]

    evaluator = ModelEvaluator(reports_dir=reports_dir)
    all_comparisons: List[pd.DataFrame] = []

    for target_col in ["opd_patients", "emergency_patients"]:
        # 1. Naive Lag-7 Baseline
        baseline = NaiveLagBaselineModel(target_col=target_col, lag=7)
        baseline.fit(train_val_df, train_val_df[target_col])

        # 2. XGBoost Regressor
        xgb_model = XGBoostModel(
            target_col=target_col,
            feature_cols=feature_cols,
            random_state=RANDOM_SEED,
        )
        xgb_model.fit(train_val_df, train_val_df[target_col])

        # 3. Prophet Time-Series Regressor
        prophet_model = ProphetModel(
            target_col=target_col,
            regressor_cols=prophet_regressors,
            date_col="date",
        )
        prophet_model.fit(train_val_df, train_val_df[target_col])

        # 4. LSTM Neural Network (uses val_df for EarlyStopping without touching test_df)
        lstm_model = LSTMModel(
            name="LSTM Neural Network",
            target_col=target_col,
            feature_cols=feature_cols,
            window_size=14,
            lstm_units=(64, 32),
            dropout_rate=0.2,
            epochs=40,
            batch_size=32,
            patience=6,
            seed=RANDOM_SEED,
        )
        lstm_model.fit(train_df=train_df, val_df=val_df, verbose=0)

        models: List[ForecastModel] = [baseline, xgb_model, prophet_model, lstm_model]
        comp_df, preds_dict = evaluator.compare_models(models, test_df, target_col=target_col)
        all_comparisons.append(comp_df)

        evaluator.plot_actual_vs_predicted(
            dates=test_df["date"],
            y_true=test_df[target_col].values,
            predictions_dict=preds_dict,
            target_col=target_col,
        )

    final_comparison = pd.concat(all_comparisons, ignore_index=True)
    evaluator.save_comparison_table(final_comparison, filename="model_comparison.csv")
    evaluator.plot_model_comparison(final_comparison, filename="model_comparison.png")
    return final_comparison


if __name__ == "__main__":
    results = run_heldout_benchmark()
    print("\n=== Held-Out Test Set (2025) Model Comparison ===")
    print(results.to_string(index=False))
