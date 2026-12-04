"""Train, compare and persist the best churn model.  Run:  python -m churn.train"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.features import CAT_FEATURES, NUM_FEATURES, RAW_FEATURES, TARGET, FeatureBuilder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "customer_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SEED = 42


def build_pipeline(clf):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return Pipeline([("features", FeatureBuilder()), ("pre", pre), ("clf", clf)])


def candidates():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                               class_weight="balanced", random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
    }


def main(data_path: Path = DATA):
    df = pd.read_csv(data_path)
    df = df[df[TARGET].isin(["Churn", "Not Churn"])]           # drop rows with invalid target
    df = df.drop_duplicates(subset="customer_id")
    y = (df[TARGET] == "Churn").astype(int)
    X = df[RAW_FEATURES]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Rows: {len(df)} | train {len(X_tr)} | test {len(X_te)} | churn rate {y.mean():.1%}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = {}
    for name, clf in candidates().items():
        pipe = build_pipeline(clf)
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "cv_roc_auc": round(float(cv_auc), 4),
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "precision": round(precision_score(y_te, pred, zero_division=0), 4),
            "recall": round(recall_score(y_te, pred), 4),
            "f1": round(f1_score(y_te, pred), 4),
            "roc_auc": round(roc_auc_score(y_te, proba), 4),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "_pipe": pipe,
        }
        r = results[name]
        print(f"{name:20s} CV-AUC={r['cv_roc_auc']:.3f} | test acc={r['accuracy']:.3f} "
              f"prec={r['precision']:.3f} rec={r['recall']:.3f} f1={r['f1']:.3f} auc={r['roc_auc']:.3f}")

    best = max(results, key=lambda k: results[k]["cv_roc_auc"])   # selected on CV, not on test
    print(f"\nBest model: {best}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(results[best]["_pipe"], MODEL_PATH)
    summary = {
        "best_model": best,
        "sklearn_version": sklearn.__version__,
        "models": {k: {m: v for m, v in r.items() if m != "_pipe"} for k, r in results.items()},
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Saved {MODEL_PATH.name} and {METRICS_PATH.name}")


if __name__ == "__main__":
    sys.exit(main())
