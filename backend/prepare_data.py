"""Convert the IBM Telco Customer Churn Excel file into the clean CSV used for training."""
import os, pandas as pd
D = os.path.join(os.path.dirname(__file__), "..", "data")
x = pd.read_excel(os.path.join(D, "Telco_customer_churn.xlsx"))
addons = ["Online Security", "Online Backup", "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies"]
df = pd.DataFrame({
    "tenure_months": x["Tenure Months"], "monthly_charges": x["Monthly Charges"],
    "addon_services": (x[addons] == "Yes").sum(axis=1),
    "contract": x["Contract"], "internet_service": x["Internet Service"], "phone_service": x["Phone Service"],
    "multiple_lines": x["Multiple Lines"], "payment_method": x["Payment Method"],
    "paperless_billing": x["Paperless Billing"], "senior_citizen": x["Senior Citizen"],
    "partner": x["Partner"], "dependents": x["Dependents"],
    "cltv": x["CLTV"], "churned": x["Churn Value"]})
df.to_csv(os.path.join(D, "telco_customers.csv"), index=False)
print(df.shape)
