# Ojas — Machine Failure & Anomaly Prediction System

Ojas is a local predictive-maintenance and machine-anomaly detection application. It combines trained machine-learning models with a desktop-style dashboard for live telemetry, what-if simulation, batch audits and explainable maintenance decisions.

## Start the app (Windows)

1. Double-click **`Start_Ojas.bat`** (or `run_desktop.bat`).
2. The local engine starts at `http://127.0.0.1:8520` and opens in a desktop app window.
3. The Ojas start window appears first; click **Launch Ojas** to enter the workspace.

To install dependencies the first time:
- Double-click **`Install_Dependencies.bat`**, or run:
  ```powershell
  cd "D:\D DRIVE DATA\MINI PROJECT"
  .\.venv\Scripts\Activate.ps1
  python -m pip install -r requirements.txt
  ```

## Project layout

| Path | Purpose |
| --- | --- |
| `desktop_app.py` | Native desktop launcher (Starlette + Uvicorn backend, Edge app window) |
| `api/server.py` | Local HTTP API powering the frontend |
| `frontend/` | Dashboard UI, styles, JavaScript and brand assets |
| `frontend/assets/` | Ojas serpent emblem, wordmark lockup and start-window hero |
| `src/models/engine.py` | Model bundle, prediction and anomaly engine |
| `src/preprocessing/` | Dataset loading, validation, feature engineering |
| `database/store.py` | Local SQLite audit/history store |
| `models/trained_bundle.joblib` | Trained model bundle |
| `Machine_Predictive_Maintenance.csv` | AI4I 2020 reference dataset |
| `assets/` | Streamlit-era assets kept for compatibility |
| `app.py` | Legacy Streamlit app (kept intact) |

## Using your own real-world files

Upload a CSV/Excel file from the **Batch Audit & Logs** view. Required columns (same units as training data):

- `Type` (`L`, `M`, `H`)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

Extra columns (Machine ID, timestamp, location, etc.) are allowed and ignored by the model.

## Add a real sensor feed

The dashboard currently streams an AI4I benchmark sample as a simulated telemetry feed. To connect real data:

1. Map your sensor/SCADA tags to the six required columns above.
2. Push values into `POST /api/predict` (single reading) or use the batch CSV workflow.
3. For MQTT/OPC-UA/PLC integration, add a small ingestion worker that forwards messages to the local API and stores them in `database/maintenance_history.db`.

## Important note

Ojas provides model-based decision support on the included benchmark data. It is **not** a certified safety system. Confirm high-risk and anomaly cases with maintenance engineers and physical inspection.
