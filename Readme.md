# AI-Based Patient Load Prediction for Government Hospitals (Jaipur Case Study)

[![Python 3.13](https://img.shields.io/badge/Python-3.13%2B-blue.svg)](https://www.python.org/)
[![Testing](https://img.shields.io/badge/pytest-66%20passed-brightgreen.svg)](https://docs.pytest.org/)
[![Backend API](https://img.shields.io/badge/API-FastAPI%20%2B%20React%20Ready-009688.svg)](https://fastapi.tiangolo.com/)
[![Machine Learning](https://img.shields.io/badge/ML-Prophet%20%7C%20XGBoost%20%7C%20LSTM-orange.svg)](https://facebook.github.io/prophet/)
[![Status](https://img.shields.io/badge/Status-Complete%20(Day%2014)-brightgreen.svg)]()

A predictive decision-support backend and REST API designed for government and private hospitals in Jaipur, Rajasthan. The system forecasts daily Outpatient Department (OPD) and Emergency patient inflows, estimates doctor/nurse/bed/medicine requirements under Indian Public Health Standards (IPHS), and raises 4-tier surge alerts to help administrators mitigate overcrowding.

> **Disclaimer:** Resource and staffing outputs are **planning estimates** only. This system does **not** perform clinical diagnosis or patient-level triage.

---

## Key Highlights

* **5-Year Longitudinal Dataset (2021–2025):** 1,826 continuous daily records across 10 healthcare facilities (3 major government tertiary centers and 7 private institutions).
* **4-Model Benchmark (Zero Data Leakage):**
  * Chronological split: **Train (2021–2023)**, **Validation (2024)**, **Hold-Out Test (2025)**.
  * Evaluated **Prophet**, **XGBoost**, **LSTM (TensorFlow/Keras)**, and **Naive Lag-7 Baseline**.
  * **Selected Production Model:** **Prophet Time-Series Regressor** (lowest RMSE/MAE/MAPE and highest $R^2$ on both OPD and Emergency on the 2025 hold-out set).
* **Clinical Resource Estimates (`ResourcePlanner`):**
  * IPHS-aligned daily estimates for OPD doctors (45:1), Emergency doctors (18:1), ward/emergency nurses, bed occupancy (Little's Law with ALOS 3.5 days), and medicine demand units.
* **4-Tier Surge Alerts (`AlertEngine`):**
  * Automated **GREEN / YELLOW / ORANGE / RED** classification using bed occupancy thresholds (`80% / 88% / 94%`) and OPD/Emergency volume ceilings (`6,800` / `510`), with actionable SOP recommendations.
* **FastAPI REST Backend for React:**
  * Typed Python service functions + CORS-enabled FastAPI endpoints documented in [`API_GUIDE.md`](API_GUIDE.md).

---

## Held-Out Test Set (2025) Benchmark Results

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

---

## Project Architecture

```text
Final Year Project/
│
├── data/
│   ├── raw/                                # Original read-only CSV datasets
│   ├── processed/                          # Cleaned & engineered feature matrices
│   └── README.md                           # Data dictionary & validation notes
│
├── src/
│   ├── config.py                           # Paths, horizons, best model, IPHS rules & alert thresholds
│   ├── data_loader.py                      # CSV ingestion & DataLoadError (FR1, FR2, FR12)
│   ├── validator.py                        # DataValidator (nulls, duplicates, ranges, date gaps)
│   ├── preprocessor.py                     # Zero-leakage lag/rolling features & chronological splits
│   ├── analyzer.py                         # HistoricalAnalyzer (daily/weekly/seasonal trends)
│   ├── models/
│   │   ├── base.py                         # ForecastModel abstract base class & metrics
│   │   ├── baseline_model.py               # NaiveLagBaselineModel & MovingAverageBaselineModel
│   │   ├── xgboost_model.py                # XGBoostModel
│   │   ├── prophet_model.py                # ProphetModel (Indian holidays + weather regressors)
│   │   └── lstm_model.py                   # LSTMModel (MinMaxScaler, 3D windows, EarlyStopping)
│   ├── evaluator.py                        # ModelEvaluator & held-out 2025 benchmark runner
│   ├── resource_planner.py                 # ResourcePlanner (explicitly labelled estimates)
│   ├── alert_engine.py                     # AlertEngine (GREEN/YELLOW/ORANGE/RED tiers)
│   └── api.py                              # FastAPI REST app + Python service functions
│
├── examples/
│   └── usage.py                            # End-to-end Python API demo script
├── tests/                                  # 66 pytest unit, integration & hardening tests
├── reports/                                # Benchmark CSVs, plots, day4_findings.md & final_report.md
├── API_GUIDE.md                            # REST endpoint guide for the React frontend
└── requirements.txt                        # Pinned Python dependencies
```

---

## Setup & How to Run

### 1. Create Virtual Environment & Install Dependencies
```powershell
git clone https://github.com/themanishsuthar/Hospital-Management-System-With-Machine-Learning.git
cd "Hospital-Management-System-With-Machine-Learning"

python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend (for React Frontend)
```powershell
.\.venv\Scripts\uvicorn.exe src.api:app --reload --port 8000
```
* **API Base URL:** `http://localhost:8000`
* **Interactive Swagger Docs:** `http://localhost:8000/docs`
* See [`API_GUIDE.md`](API_GUIDE.md) for all endpoint schemas and React `fetch` examples.

### 3. Run the End-to-End Python Pipeline Demo
```powershell
.\.venv\Scripts\python.exe examples/usage.py
```

### 4. Re-Run the Held-Out 2025 Model Benchmark & Plots
```powershell
.\.venv\Scripts\python.exe -m src.evaluator
```

### 5. Run the Full Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
*(66 tests across data loading, preprocessing, all 4 model families, evaluation, resource planning, alerts, FastAPI endpoints, and edge-case/privacy/reproducibility hardening).*
