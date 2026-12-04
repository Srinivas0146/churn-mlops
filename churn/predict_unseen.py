"""Score data/unseen_customers.csv with the saved model -> data/unseen_predictions.csv"""
import joblib
import pandas as pd

from churn.train import MODEL_PATH, ROOT

if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "unseen_customers.csv")
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(df)[:, 1]
    out = df[["customer_id"]].copy()
    out["churn_probability"] = proba.round(4)
    out["prediction"] = ["Churn" if p >= 0.5 else "Not Churn" for p in proba]
    out.to_csv(ROOT / "data" / "unseen_predictions.csv", index=False)
    print(out.to_string(index=False))
