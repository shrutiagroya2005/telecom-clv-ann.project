# Telecom Customer Value Prediction (ANN)

Estimates **customer lifetime value (CLV)** and **churn probability** from tenure, billing, contract and service history using two ANN models (scikit-learn `MLPRegressor` and `MLPClassifier`), with a Flask API and a web frontend.

![App screenshot](docs/screenshot.png)

## Dataset
IBM Telco Customer Churn sample dataset (7,043 customers, `data/Telco_customer_churn.xlsx`). Target for CLV is the dataset's `CLTV` column; churn target is `Churn Value`. Churn Score, Churn Label and Churn Reason are not used as inputs to avoid leakage. Note: this is a public sample dataset published by IBM, not a private operator's data.

Currency: the dataset is in US dollars and is converted to rupees at ₹93 per dollar (change with the `USD_TO_INR` environment variable). The rupee figures are illustrative, not real Indian tariffs.

## Results (20% hold-out test set)
| Model | Metric | Value |
|---|---|---|
| CLV ANN | MAE | ₹84,620 (mean-prediction baseline ₹92,256) |
| CLV ANN | RMSE / R² / MAPE | ₹99,919 / 0.18 / 24.5% |
| Churn ANN | ROC-AUC / accuracy | 0.85 / 80% |

The CLTV column is only weakly predictable from these customer features (a gradient-boosting check also gave R² of about 0.15), so the CLV model improves modestly on the baseline. The churn model performs well. Use the CLV figure for ranking and planning, not as an exact amount.

## Features
- Single-customer estimate: CLV, segment, churn probability, value at risk, retention budget (15% of CLV)
- What-if levers: re-scores the customer after realistic actions (longer contract, auto-pay, more add-ons)
- Batch CSV scoring with segment totals and a downloadable scored file
- Permutation feature importance and error metrics shown in the UI

## Structure
```
backend/prepare_data.py  Excel to clean CSV
backend/train.py         training and evaluation
backend/app.py           Flask API, also serves the frontend
frontend/                index.html, style.css, app.js, sample_customers.csv
data/                    dataset
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python backend/app.py        # first run trains the models (about 30 seconds), then open http://localhost:8000
```
Or double-click `start.bat` (Windows) / run `./start.sh` (Mac, Linux).
```bash
```

## API
- `GET /api/schema`, `GET /api/metrics`
- `POST /api/predict` (JSON with the 12 fields)
- `POST /api/batch` (multipart CSV upload)

## Deploy (Render)
Connect the GitHub repo on render.com as a Blueprint. `render.yaml` installs dependencies, trains the models and starts gunicorn.
Live demo: https://telecom-clv-ann-project.onrender.com
