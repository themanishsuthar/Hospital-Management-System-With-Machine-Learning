# API Guide for React Frontend Integration

This guide documents the **FastAPI REST API** and underlying **Python service functions** in [`src/api.py`](src/api.py) for the React frontend teammate.

---

## 1. Starting the FastAPI Server

Activate `.venv` and run Uvicorn from the project root:

```powershell
.\.venv\Scripts\uvicorn.exe src.api:app --reload --port 8000
```

- **Base URL:** `http://localhost:8000`
- **Interactive Swagger Docs:** `http://localhost:8000/docs`
- **CORS:** Enabled (`allow_origins=["*"]`) for local React (`localhost:3000` / `localhost:5173`) development.

---

## 2. REST Endpoints

### `GET /health`
Returns service status, the approved best model (`Prophet Time-Series Regressor`), and supported horizons (`[7, 14, 30]`).

### `GET /api/data/validate`
- **Query Params:** `path` (optional CSV file path; defaults to `data/raw/ML_model_training_based.csv`)
- **Response:** `{ "report": { "is_valid": true, "row_count": 1826, "errors": [], "warnings": [] }, "preview": [...] }`

### `GET /api/historical`
- **Query Params:** `start` (`YYYY-MM-DD`, optional), `end` (`YYYY-MM-DD`, optional)
- **Response:** `{ "count": ..., "summary": [...], "records": [...] }`

### `GET /api/forecast`
- **Query Params:**
  - `horizon_days` (int, default `7`, range `1–90`)
  - `model_name` (string, default `"best"`; options: `"best"`, `"prophet"`, `"xgboost"`, `"lstm"`, `"baseline"`)
- **Response:**
```json
{
  "model_requested": "best",
  "best_model": "Prophet Time-Series Regressor",
  "horizon_days": 7,
  "forecast": [
    {
      "date": "2026-01-01",
      "predicted_opd": 6250.0,
      "predicted_emergency": 465.0,
      "opd_lower": 5800.0,
      "opd_upper": 6700.0
    }
  ]
}
```

### `GET /api/models/metrics`
Returns the held-out 2025 benchmark metrics (`RMSE`, `MAE`, `MAPE(%)`, `R2`) for all 4 models across OPD and Emergency targets.

### `GET /api/resources/estimate` & `POST /api/resources/estimate`
- **GET Query Params:** `horizon_days=7`, `model_name=best`, `total_sanctioned_beds=500`, `available_doctors` (optional)
- **POST Body:**
```json
{
  "forecast": [
    { "date": "2026-01-01", "predicted_opd": 6250, "predicted_emergency": 465 }
  ],
  "total_sanctioned_beds": 500,
  "available_doctors": 150
}
```
- **Response:** Includes `is_estimate: true`, `estimate_note`, and daily `estimated_*` fields (doctors, nurses, beds, medicine units). Always display these as **planning estimates** in the React UI.

### `GET /api/alerts` & `POST /api/alerts/evaluate`
- **GET Query Params:** `horizon_days=7`, `model_name=best`, `total_sanctioned_beds=500`
- **POST Body:**
```json
{
  "forecast": [
    { "date": "2026-01-01", "predicted_opd": 6900, "predicted_emergency": 520 }
  ],
  "total_sanctioned_beds": 500,
  "thresholds": {
    "yellow_occupancy": 80.0,
    "orange_occupancy": 88.0,
    "red_occupancy": 94.0
  }
}
```
- **Response:** `{ "alerts": [{ "date": "...", "alert_level": "RED", "status_title": "...", "badge_color": "#c0392b", "occupancy_rate_pct": 95.2, "message": "...", "recommended_actions": "..." }] }`

---

## 3. React `fetch` Example

```javascript
const API_BASE = "http://localhost:8000";

export async function fetchForecast(horizonDays = 7, modelName = "best") {
  const res = await fetch(
    `${API_BASE}/api/forecast?horizon_days=${horizonDays}&model_name=${modelName}`
  );
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Failed to fetch forecast");
  }
  return res.json();
}
```
