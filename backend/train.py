"""Train (1) an ANN that predicts Customer Lifetime Value and (2) an ANN churn classifier
on the IBM Telco Customer Churn dataset (7,043 customers)."""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "..", "data", "telco_customers.csv")
OUT = os.path.join(BASE, "model")
USD_TO_INR = float(os.environ.get("USD_TO_INR", 93))  # dataset is in USD; converted to rupees
YN = ["No", "Yes"]
SCHEMA = [
    {"name": "tenure_months", "label": "Tenure (months)", "type": "number", "default": 24},
    {"name": "monthly_charges", "label": "Monthly bill (₹)", "type": "number", "default": 6500},
    {"name": "addon_services", "label": "Add-on services (0-6)", "type": "number", "default": 2},
    {"name": "contract", "label": "Contract", "type": "select", "default": "Month-to-month", "options": ["Month-to-month", "One year", "Two year"]},
    {"name": "internet_service", "label": "Internet service", "type": "select", "default": "Fiber optic", "options": ["DSL", "Fiber optic", "No"]},
    {"name": "phone_service", "label": "Phone service", "type": "select", "default": "Yes", "options": ["Yes", "No"]},
    {"name": "multiple_lines", "label": "Multiple lines", "type": "select", "default": "No", "options": ["No", "Yes", "No phone service"]},
    {"name": "payment_method", "label": "Payment method", "type": "select", "default": "Electronic check", "options": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]},
    {"name": "paperless_billing", "label": "Paperless billing", "type": "select", "default": "Yes", "options": ["Yes", "No"]},
    {"name": "senior_citizen", "label": "Senior citizen", "type": "select", "default": "No", "options": YN},
    {"name": "partner", "label": "Has partner", "type": "select", "default": "No", "options": YN},
    {"name": "dependents", "label": "Has dependents", "type": "select", "default": "No", "options": YN},
]
FEATURES = [s["name"] for s in SCHEMA]
NUM = [s["name"] for s in SCHEMA if s["type"] == "number"]
CAT = [s["name"] for s in SCHEMA if s["type"] == "select"]

def prep():
    return ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])

def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(DATA)
    df["monthly_charges"] = (df["monthly_charges"] * USD_TO_INR).round(0)
    df["cltv"] = df["cltv"] * USD_TO_INR
    X, y, c = df[FEATURES], df["cltv"], df["churned"]
    X_tr, X_te, y_tr, y_te, c_tr, c_te = train_test_split(X, y, c, test_size=0.2, random_state=42, stratify=c)

    ann = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", alpha=1e-3,
                       early_stopping=True, n_iter_no_change=20, max_iter=600, random_state=42)
    model = Pipeline([("prep", prep()), ("ann", TransformedTargetRegressor(regressor=ann, transformer=StandardScaler()))]).fit(X_tr, y_tr)
    p = model.predict(X_te)
    base = Pipeline([("prep", prep()), ("m", DummyRegressor())]).fit(X_tr, y_tr).predict(X_te)
    lin = Pipeline([("prep", prep()), ("m", LinearRegression())]).fit(X_tr, y_tr).predict(X_te)

    clf = Pipeline([("prep", prep()), ("ann", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                                                            max_iter=600, random_state=42))]).fit(X_tr, c_tr)
    pc = clf.predict_proba(X_te)[:, 1]

    imp = permutation_importance(model, X_te, y_te, n_repeats=5, random_state=42).importances_mean.clip(0)
    metrics = {
        "MAE": round(mean_absolute_error(y_te, p), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_te, p))), 2),
        "R2": round(r2_score(y_te, p), 4),
        "MAPE_percent": round(float(np.mean(np.abs((y_te - p) / y_te)) * 100), 2),
        "baseline_MAE": round(mean_absolute_error(y_te, base), 2),
        "linear_MAE": round(mean_absolute_error(y_te, lin), 2),
        "churn_AUC": round(roc_auc_score(c_te, pc), 4),
        "churn_accuracy": round(accuracy_score(c_te, pc > 0.5), 4),
        "train_rows": len(X_tr), "test_rows": len(X_te), "avg_clv": round(float(y.mean()), 2),
        "importance": {f: round(float(v / imp.sum() * 100), 1) for f, v in sorted(zip(FEATURES, imp), key=lambda t: -t[1])},
    }
    joblib.dump(model, os.path.join(OUT, "ann_clv.joblib"))
    joblib.dump(clf, os.path.join(OUT, "ann_churn.joblib"))
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print(json.dumps(metrics, indent=1))

if __name__ == "__main__":
    main()
