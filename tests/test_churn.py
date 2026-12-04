import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.features import NUM_FEATURES, CAT_FEATURES, FeatureBuilder
from churn.train import MODEL_PATH, ROOT

SAMPLE = {"customer_id": "T1", "tenure_months": 2, "monthly_charges_inr": 1816.02,
          "total_charges_inr": 3418.06, "contract_type": "Month-to-month",
          "internet_service": "Fiber", "phone_service": "Yes", "tech_support": "Yes",
          "streaming_service": "Yes", "payment_method": "Bank transfer",
          "support_calls_last_90_days": 1, "late_payments_last_6_months": 2}


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    if not MODEL_PATH.exists():                      # train on demand (a few seconds)
        subprocess.run([sys.executable, "-m", "churn.train"], check=True, cwd=ROOT)


@pytest.fixture(scope="session")
def client(trained_model):
    from app.main import app
    with TestClient(app) as c:                       # context manager runs lifespan (loads model)
        yield c


def test_feature_builder_handles_bad_data():
    raw = pd.read_csv(ROOT / "data" / "customer_churn.csv")
    out = FeatureBuilder().fit(raw).transform(raw)
    assert out.shape[0] == len(raw)
    assert list(out.columns) == NUM_FEATURES + CAT_FEATURES
    assert not out.isna().any().any()
    assert (out["tenure_months"] >= 0).all() and (out["monthly_charges_inr"] >= 0).all()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_predict(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"Churn", "Not Churn"}
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_predict_tolerates_dirty_input(client):
    dirty = {**SAMPLE, "tenure_months": -5, "contract_type": "Unknown", "internet_service": None}
    assert client.post("/predict", json=dirty).status_code == 200


def test_predict_rejects_invalid_types(client):
    assert client.post("/predict", json={**SAMPLE, "tenure_months": "abc"}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json=[SAMPLE, SAMPLE])
    assert r.status_code == 200 and len(r.json()) == 2
