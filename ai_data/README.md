# AI-Based Energy Consumption Forecasting and Optimization

Multi-sector AI/ML energy intelligence platform supporting **Household**, **Campus**, and **Industrial** operations — featuring hourly/daily/monthly forecasting, **Used / Saved / Wasted** energy breakdowns, **Predictive Appliance & Transformer Fault Detection**, **2:00 AM after-hours auto-alerts**, a **What-If Simulator**, **AI Action Recommendations**, **Smart Electricity Bill OCR**, and **Light & Dark Modes**.

---

## Organized Project Folders

```text
├── .streamlit/
│   └── config.toml            # Theme & layout configuration
├── .vscode/
│   ├── launch.json            # One-click F5 debug configs for VS Code
│   └── settings.json          # Points VS Code to .venv Python interpreter
├── src/
│   ├── __init__.py
│   ├── config.py              # Household, Campus & Industrial profiles, ToD tariffs, CO2 factor
│   ├── data_pipeline.py       # Multi-sector meter generator, CSV cleaner & lag/weather features
│   ├── models.py              # Baseline, Native XGBoost, Keras/NumPy LSTM, Anomaly Detector
│   ├── optimizer.py           # What-If simulator, Used/Saved/Wasted split & AI Next Actions
│   ├── fault_predictor.py     # Pre-failure appliance & transformer fault prediction engine
│   ├── alerts.py              # 2:00 AM night-time & early fault Webhook/Email alert dispatcher
│   ├── bill_analyzer.py       # RapidOCR + pypdf bill extraction & next-month bill predictor
│   └── packager.py            # ZIP bundle builder for project exports
├── data/                      # Hourly datasets for Household, Campus & Industrial modes
├── artifacts/                 # Trained models, scalers, metrics & alert logs per sector
├── exports/                   # Ready-to-use .zip archives of the complete project
├── train.py                   # Trains & evaluates all 3 sectors cleanly
├── app.py                     # Interactive Streamlit + Plotly Command Center (5 tabs)
└── requirements.txt
```

---

## Quick Start in VS Code

1. Open this folder in **VS Code**:
   `c:\Users\yaksh\Downloads\AI-Based Energy Consumption Forecasting and Optimization`
2. Press **F5** → **Run Streamlit Dashboard**, or run in terminal:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
3. To retrain all sector models (`Household`, `Campus`, `Industrial`):
   ```powershell
   .\.venv\Scripts\python.exe train.py
   ```
