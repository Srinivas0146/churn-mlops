"""FastAPI service exposing the trained churn model.
Run:  uvicorn app.main:app --reload      Docs: http://127.0.0.1:8000/docs"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import churn.features  # noqa: F401  (needed so joblib can unpickle FeatureBuilder)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "churn_model.joblib"))
METRICS_PATH = MODEL_PATH.with_name("metrics.json")
APP_VERSION = os.getenv("APP_VERSION", "1.1.0")
state = {"model": None, "name": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        if METRICS_PATH.exists():
            state["name"] = json.loads(METRICS_PATH.read_text()).get("best_model")
    yield


app = FastAPI(title="Customer Churn Prediction API", version=APP_VERSION, lifespan=lifespan)


class Customer(BaseModel):
    """Raw customer record. Bad / missing values are handled by the model's cleaning step."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "customer_id": "CUST09002", "tenure_months": 2, "monthly_charges_inr": 1816.02,
        "total_charges_inr": 3418.06, "contract_type": "Month-to-month",
        "internet_service": "Fiber", "phone_service": "Yes", "tech_support": "Yes",
        "streaming_service": "Yes", "payment_method": "Bank transfer",
        "support_calls_last_90_days": 1, "late_payments_last_6_months": 2}})
    customer_id: Optional[str] = None
    tenure_months: Optional[float] = None
    monthly_charges_inr: Optional[float] = None
    total_charges_inr: Optional[float] = None
    contract_type: Optional[str] = None
    internet_service: Optional[str] = None
    phone_service: Optional[str] = None
    tech_support: Optional[str] = None
    streaming_service: Optional[str] = None
    payment_method: Optional[str] = None
    support_calls_last_90_days: Optional[int] = Field(default=None, ge=0)
    late_payments_last_6_months: Optional[int] = Field(default=None, ge=0)


class Prediction(BaseModel):
    customer_id: Optional[str]
    prediction: str
    churn_probability: float


def _predict(customers: List[Customer]) -> List[Prediction]:
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m churn.train`.")
    df = pd.DataFrame([c.model_dump() for c in customers])
    proba = state["model"].predict_proba(df)[:, 1]
    return [Prediction(customer_id=c.customer_id,
                       prediction="Churn" if p >= 0.5 else "Not Churn",
                       churn_probability=round(float(p), 4))
            for c, p in zip(customers, proba)]


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API", "docs": "/docs", "version": APP_VERSION}


@app.get("/health")
def health():
    return {"status": "ok" if state["model"] is not None else "degraded",
            "model_loaded": state["model"] is not None,
            "model": state["name"], "version": APP_VERSION}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _predict([customer])[0]


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(customers: List[Customer]):
    return _predict(customers)
