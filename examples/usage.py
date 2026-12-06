"""
Example Usage Script for Backend Python API & FastAPI Endpoints (Day 11).
Run from project root:
    ./.venv/Scripts/python.exe examples/usage.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api import (
    get_alerts,
    get_historical_trends,
    get_model_metrics,
    get_resource_estimates,
    load_and_validate,
    run_forecast,
)


def main() -> None:
    print("1. Loading and validating dataset...")
    df, report = load_and_validate()
    print(f"   Valid: {report['is_valid']} | Rows: {report['row_count']}")

    print("\n2. Querying historical trends (2025)...")
    hist = get_historical_trends(df, start="2025-01-01", end="2025-12-31")
    print(f"   2025 records: {len(hist)} | Mean OPD: {hist['opd_patients'].mean():.1f}")

    print("\n3. Fetching held-out 2025 model comparison metrics...")
    metrics = get_model_metrics()
    print(metrics.to_string(index=False))

    print("\n4. Running 7-day forecast using 'best' model (Prophet)...")
    forecast_df = run_forecast(horizon_days=7, model_name="best")
    print(forecast_df.to_string(index=False))

    print("\n5. Computing clinical resource estimates (500 sanctioned beds)...")
    resources_df = get_resource_estimates(forecast_df, total_sanctioned_beds=500)
    print(
        resources_df[
            [
                "date",
                "predicted_opd",
                "predicted_emergency",
                "estimated_total_doctors",
                "estimated_occupied_beds",
                "estimated_occupancy_rate_pct",
                "is_estimate",
            ]
        ].to_string(index=False)
    )

    print("\n6. Evaluating surge alerts...")
    alerts_df = get_alerts(forecast_df, total_sanctioned_beds=500)
    print(alerts_df[["date", "alert_level", "occupancy_rate_pct", "message"]].to_string(index=False))


if __name__ == "__main__":
    main()
