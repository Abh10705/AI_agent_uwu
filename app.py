from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# ---------- Load model + feature schema at startup ----------

model = joblib.load("fraud_model.pkl")
feature_columns: List[str] = joblib.load("feature_columns.pkl")

app = FastAPI(title="Fraud Scoring Service")

# ---------- Request / response schemas ----------

class FraudRequest(BaseModel):
    step: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    isFlaggedFraud: int
    type_CASH_OUT: bool = False
    type_DEBIT: bool = False
    type_PAYMENT: bool = False
    type_TRANSFER: bool = False

class FraudResponse(BaseModel):
    prob_fraud: float

# ---------- Helper ----------

def build_feature_row(req: FraudRequest) -> pd.DataFrame:
    data = req.dict()
    df = pd.DataFrame([data])

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_columns]

    bool_cols = [c for c in df.columns if df[c].dtype == bool]
    df[bool_cols] = df[bool_cols].astype(int)

    return df

# ---------- Routes ----------

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score", response_model=FraudResponse)
def score(req: FraudRequest):
    row = build_feature_row(req)
    prob = float(model.predict_proba(row)[:, 1][0])
    return FraudResponse(prob_fraud=prob)
