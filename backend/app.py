"""Flask API + static frontend server."""
import io, json, os
import joblib, numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from train import FEATURES, SCHEMA, main as train_model

BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, "model")
FRONT = os.path.join(BASE, "..", "frontend")
app = Flask(__name__, static_folder=FRONT, static_url_path="")
CORS(app)

if not os.path.exists(os.path.join(MODEL_DIR, "ann_clv.joblib")):
    print("First run: training the ANN models, this takes about 30 seconds...", flush=True)
    train_model()
clv_model = joblib.load(os.path.join(MODEL_DIR, "ann_clv.joblib"))
churn_model = joblib.load(os.path.join(MODEL_DIR, "ann_churn.joblib"))
metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
AUTO = ("Bank transfer (automatic)", "Credit card (automatic)")

def segment(v):
    a = metrics["avg_clv"]
    if v >= 1.2 * a: return "Platinum", "Protect with loyalty offers and priority care."
    if v >= a: return "Gold", "Upsell add-on services and longer contracts."
    if v >= 0.7 * a: return "Silver", "Nudge toward add-ons and a longer contract."
    return "Bronze", "Low-cost engagement and early churn watch."

def risk_label(p): return "Low" if p < 0.3 else "Medium" if p < 0.6 else "High"
def score(df): return np.maximum(clv_model.predict(df[FEATURES]), 0), churn_model.predict_proba(df[FEATURES])[:, 1]

LEVERS = {
    "Move to a one-year contract": lambda r: {**r, "contract": "One year"} if r["contract"] == "Month-to-month" else None,
    "Move to a two-year contract": lambda r: {**r, "contract": "Two year"} if r["contract"] != "Two year" else None,
    "Add one more add-on service": lambda r: {**r, "addon_services": r["addon_services"] + 1} if r["addon_services"] < 6 else None,
    "Switch to automatic payment": lambda r: {**r, "payment_method": "Bank transfer (automatic)"} if r["payment_method"] not in AUTO else None,
    "Enable paperless billing": lambda r: {**r, "paperless_billing": "Yes"} if r["paperless_billing"] == "No" else None,
}

@app.get("/")
def home(): return send_from_directory(FRONT, "index.html")

@app.get("/api/metrics")
def get_metrics(): return jsonify(metrics)

@app.get("/api/schema")
def get_schema(): return jsonify(SCHEMA)

@app.post("/api/predict")
def predict():
    d = request.get_json(silent=True) or {}
    try:
        r = {s["name"]: (float(d[s["name"]]) if s["type"] == "number" else str(d[s["name"]])) for s in SCHEMA}
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Fill every field with valid values."), 400
    v, p = score(pd.DataFrame([r])); v, p = float(v[0]), float(p[0])
    seg, action = segment(v)
    opts = [(n, f(r)) for n, f in LEVERS.items()]
    opts = [(n, x) for n, x in opts if x]
    levers = []
    if opts:
        lv, lp = score(pd.DataFrame([x for _, x in opts]))
        levers = sorted(({"name": n, "clv_gain": round(float(a - v), 2), "churn_drop": round(float(p - b) * 100, 1)}
                         for (n, _), a, b in zip(opts, lv, lp)), key=lambda t: -(t["clv_gain"] + t["churn_drop"] * 10))[:4]
    return jsonify(clv=round(v, 2), segment=seg, action=action, likely_error=metrics["MAE"], average_clv=metrics["avg_clv"],
                   churn_probability=round(p * 100, 1), risk_label=risk_label(p), value_at_risk=round(v * p, 2),
                   max_retention_spend=round(v * 0.15, 2), levers=levers)

@app.post("/api/batch")
def batch():
    f = request.files.get("file")
    if not f: return jsonify(error="Upload a CSV file."), 400
    try:
        df = pd.read_csv(io.BytesIO(f.read()))
        missing = [c for c in FEATURES if c not in df.columns]
        if missing: return jsonify(error="Missing columns: " + ", ".join(missing)), 400
        for s in SCHEMA:
            if s["type"] == "number": df[s["name"]] = df[s["name"]].astype(float)
    except Exception:
        return jsonify(error="Could not read the CSV. Check the values."), 400
    v, p = score(df)
    df["predicted_clv"] = v.round(2); df["churn_probability"] = (p * 100).round(1)
    df["segment"] = [segment(x)[0] for x in v]; df["risk_label"] = [risk_label(x) for x in p]
    df["value_at_risk"] = (v * p).round(2)
    return jsonify(customers=len(df), total_clv=round(float(v.sum()), 2), value_at_risk=round(float((v * p).sum()), 2),
                   high_risk=int((df.risk_label == "High").sum()), segments=df.segment.value_counts().to_dict(), csv=df.to_csv(index=False))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
