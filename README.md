# Customer Churn Prediction – ML + FastAPI + CI/CD (GitHub Actions → GHCR)

```
churn/features.py   cleaning + feature engineering (sklearn transformer)       [Tasks 1-2]
churn/train.py      trains LogReg / RandomForest / GradientBoosting, saves best [Task 3]
app/main.py         FastAPI: GET /health, POST /predict, POST /predict/batch    [Task 4]
tests/              pytest suite                                                [Task 6]
Dockerfile          image for the API                                           [Task 7]
.github/workflows/ci-cd.yml   install -> lint -> train -> test -> build -> push [Tasks 6-7]
data/               customer_churn.csv (train), unseen_customers.csv (new data)
models/             churn_model.joblib + metrics.json
```

## Run locally (VS Code terminal)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m churn.train            # ~5 s, prints metrics, saves models/
python -m churn.predict_unseen   # scores data/unseen_customers.csv
pytest -v
uvicorn app.main:app --reload    # open http://127.0.0.1:8000/docs
```

## Task 5 - GitHub repo
```bash
git init && git add . && git commit -m "Initial churn MLOps project"
git branch -M main
git remote add origin https://github.com/<your-username>/churn-mlops.git
git push -u origin main
```
The first push triggers the workflow (Actions tab). In the repo go to
Settings -> Actions -> General -> Workflow permissions -> **Read and write** so the GHCR push works.

## Task 8 - demonstrate automatic trigger
Change something small, e.g. the `APP_VERSION` default in `app/main.py` to `"1.1.0"`
(or `n_estimators` in `churn/train.py`), then:
```bash
git commit -am "Bump version to 1.1.0" && git push
```
A new workflow run starts immediately in the Actions tab.

## Task 9 - verify and run the new image
1. Actions -> latest run -> open each step to show logs (lint, train, pytest, build, push, smoke test).
2. Repo page -> Packages -> image `ghcr.io/<user>/churn-mlops` (tags `latest`, `sha-...`).
3. Run it (lowercase username; `docker login ghcr.io` if the package is private):
```bash
docker pull ghcr.io/<user>/churn-mlops:latest
docker run -p 8000:8000 ghcr.io/<user>/churn-mlops:latest
curl localhost:8000/health        # shows version 1.1.0 -> proves it is the new build
```
Local alternative: `docker build -t churn-api . && docker run -p 8000:8000 churn-api`
