# Final Technical Report: AI-Based Patient Load Prediction for Government Hospitals (Jaipur Case Study)

**Aligned with SRS Section 3.7 & FR1–FR12**

---

## 1. Data Used & Validation
* **Primary Aggregate Series:** `ML_model_training_based.csv` — **1,826 consecutive daily records** spanning `2021-01-01` to `2025-12-31` across 10 Jaipur hospitals (3 major government tertiary hospitals and 7 private hospitals).
* **Facility-Level Flow:** `patient_flow_from_2021_to_2025.csv` — **18,260 rows** (10 facilities × 1,826 days).
* **Contextual Features:** Temperature and precipitation simulated proxies (`mean_temp_proxy_c_simulated`, `mean_precipitation_proxy_mm_simulated`), `heat_flag`, `weekend_flag`, `festival_event_proxy_flag`, and seasonal indicators (`monsoon_season_flag`, `winter_season_flag`, `summer_season_flag`).
* **Data Quality & Missing-Data Policy:** `DataValidator` confirmed 0 missing values, 0 duplicate dates, and 0 date gaps in the raw aggregate series. For robustness on future/unseen uploads, continuous weather fields use linear time interpolation, discrete event flags default to `0`, and extended target gaps (>7 days) trigger validation alerts.
* **Privacy:** Zero patient-identifiable information (PII) is ingested, stored, or logged. All counts are daily facility/city aggregates.

---

## 2. Methodology
1. **Zero-Leakage Preprocessing (`src/preprocessor.py`):**
   * Chronological split: **Train (`2021–2023`, 3 years)**, **Validation (`2024`, 1 leap year)**, **Held-Out Test (`2025`, 1 year)**.
   * Autoregressive lags ($k \in \{1, 2, 3, 7, 14, 21, 28\}$) and rolling statistics ($w \in \{7, 14, 30\}$) are strictly pre-shifted (`shift(1)`) so no target-day information leaks into features.
2. **Forecasting Models (`src/models/`):**
   * **Naive Lag-7 Baseline:** Same-weekday persistence heuristic.
   * **XGBoost Regressor:** Gradient boosted decision trees over calendar, cyclical, lag, rolling, momentum, and climate features.
   * **Prophet Time-Series Regressor:** Additive decomposable model with weekly/yearly seasonality, Indian national holidays (`IN`), exogenous climate/calendar regressors, and 95% uncertainty intervals.
   * **LSTM Neural Network:** 2-layer stacked LSTM `(64, 32)` with Dropout (`0.2`), `MinMaxScaler` fitted on training data only, 14-day sliding windows, and `EarlyStopping` on 2024 validation loss (`seed=42`).
3. **Decision Support Modules:**
   * **Resource Planning (`src/resource_planner.py`):** Translates predicted OPD & Emergency loads into daily **estimates** for doctors (`45:1` OPD, `18:1` Emergency), ward/emergency nurses, bed occupancy (Little's Law, ALOS `3.5` days), and medicine demand units.
   * **Surge Alerting (`src/alert_engine.py`):** 4-tier classification (**GREEN**, **YELLOW ≥ 80%**, **ORANGE ≥ 88%**, **RED ≥ 94%**) with surge volume ceilings (`6,800` OPD, `510` Emergency) and operational SOP directives.
   * **API Layer (`src/api.py`):** Typed Python service functions exposed via CORS-enabled **FastAPI** REST endpoints for React frontend integration.

---

## 3. Empirical Metrics (Held-Out 2025 Test Set)

| Target | Model | RMSE | MAE | MAPE (%) | R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `opd_patients` | **Prophet Time-Series Regressor** | **230.54** | **183.16** | **2.91** | **0.8840** |
| `opd_patients` | XGBoost Regressor | 260.35 | 202.95 | 3.19 | 0.8520 |
| `opd_patients` | LSTM Neural Network | 301.41 | 237.01 | 3.71 | 0.8017 |
| `opd_patients` | Naive Lag-7 Baseline | 323.62 | 259.56 | 4.14 | 0.7714 |
| `emergency_patients` | **Prophet Time-Series Regressor** | **21.71** | **17.44** | **3.78** | **0.5931** |
| `emergency_patients` | XGBoost Regressor | 22.59 | 17.81 | 3.86 | 0.5595 |
| `emergency_patients` | LSTM Neural Network | 23.57 | 18.64 | 4.01 | 0.5204 |
| `emergency_patients` | Naive Lag-7 Baseline | 32.47 | 25.65 | 5.56 | 0.0900 |

**Key Findings:**
* **Prophet** achieved the strongest generalization on both targets and was selected as the production `"best"` model (Decision 9).
* **OPD volume** exhibits strong weekly periodicity (Monday surge `+6.56%`, Sunday drop `-16.34%`), yielding $R^2 = 0.8840$ and MAPE `2.91%`.
* **Emergency volume** is flatter across weekdays (`~461/day`) and driven by acute weather events (monsoon `+12.8%`, heatwave `+8.0%`), resulting in lower explainability ($R^2 = 0.5931$) compared to OPD.

---

## 4. Limitations & Scope Boundaries
1. **Dataset Size for Deep Learning:** 1,826 daily rows (~1,812 sliding windows) is modest for multi-layer LSTMs; consequently, Prophet and XGBoost outperform LSTM on this tabular daily scale.
2. **Simulated Contextual Proxies:** Weather and festival flags in the training archive are simulated proxies; live hospital deployment should integrate real meteorological feeds and local holiday calendars.
3. **Future Regressor Availability:** Multi-day `run_forecast(horizon_days)` calls without future weather forecasts default future exogenous regressor deltas to `0.0` in Prophet.
4. **Estimates Only (No Clinical Triage):** Doctor, nurse, bed, and medicine outputs are aggregate capacity **estimates** derived from IPHS planning ratios and must not be used for individual patient diagnosis or triage.
5. **Test & Hardening Coverage:** 66 automated `pytest` tests verify data validation, leakage prevention, model accuracy/persistence, FastAPI endpoints, PII absence, and fixed-seed reproducibility (`RANDOM_SEED = 42`).
