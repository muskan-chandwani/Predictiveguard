# PredictiveGuard

**Predictive Maintenance and Equipment Failure Prediction**  
**Author: Muskan Girish Chandwani**

PredictiveGuard is a self-hosted, multi-tenant maintenance dashboard. Each factory creates a password-protected workspace, uploads a labeled CSV or XLSX sensor dataset, and receives its own model, test-set performance, prediction history, operator feedback, and retraining lifecycle. The frontend is served by FastAPI; no Node.js or Streamlit is required.

> **Decision support only:** AI4I 2020 is a synthetic dataset. This project is an educational example, not a certified safety system or a substitute for an engineer's inspection.

## What it does

- Compares six pipelines: Logistic Regression, Random Forest, and XGBoost, each with either class balancing or SMOTE.
- Fits preprocessing and SMOTE only inside training/cross-validation folds, uses a stratified holdout, and selects a decision threshold from model probabilities.
- Shows workspace-specific Recall, Precision, F1, ROC-AUC, confusion matrix, ROC/PR curves, and permutation importance.
- Accepts CSV and first-sheet XLSX datasets, returns and stores upload metadata with a five-row preview, and derives sensor controls and limits from that workspace's uploaded data.
- Supports individual and CSV/XLSX batch predictions, in-page result previews and full CSV downloads, local perturbation explanations, rule-based failure-type hints, cost-aware thresholds, actual-outcome feedback, live metrics, and candidate retraining.
- Stores normalized training data, upload metadata and model artifacts under separate workspace UUID paths; prediction and feedback database reads are workspace scoped.
- Limits uploads to 25 MB, 200,000 rows and 100 columns. Arbitrary `.pkl`/`.joblib` files are rejected because deserializing untrusted pickle files can execute code.

## Screenshots

Screenshots are not bundled in this repository. Open the dashboard after starting the application to view Predict, Performance, Train & insights, Batch upload, and History.

## Architecture

```text
Browser (single-page HTML/CSS/JavaScript + Chart.js)
        │ same-origin requests; bearer token identifies workspace
        ▼
FastAPI (auth, validation, training, prediction, feedback, charts)
        ├── SQLAlchemy / SQLite: workspaces, token hashes, prediction history
        ├── data/workspaces/<workspace-uuid>/training.csv + training-metadata.json
        ├── models/workspaces/<workspace-uuid>/{model.joblib,metrics.json}
        └── scikit-learn + imbalanced-learn
              ├── ColumnTransformer (imputation, scaling, one-hot encoding)
              ├── train-only SMOTE OR balanced class weights
              └── Logistic Regression / Random Forest / XGBoost
```

## Python 3.14 and install

The application targets Python 3.10+ and is tested here with Python 3.14. `requirements.txt` uses minimum-version constraints (no exact pins). XGBoost is included because a compatible prebuilt wheel is available for Python 3.14; the dependency install is validated with `--only-binary=:all:`. SHAP is omitted to avoid extra compiled dependencies; per-row perturbation and global permutation importance provide explanations.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python scripts\download_data.py
python -m ml.train
python run.py
```

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python scripts/download_data.py
python -m ml.train
python run.py
```

`python -m ml.train` downloads the UCI data automatically if the default CSV is missing. `python run.py` trains the reference model if needed, starts Uvicorn, and opens [http://localhost:8000](http://localhost:8000). Workspace models are trained from their own uploads; the reference model does not populate workspace charts. If the automatic dataset download cannot reach UCI, manually download the [AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), extract `ai4i2020.csv` to `data/ai4i2020.csv`, and rerun.

## Use the dashboard

1. Register a workspace and keep its password private; sign in to return to the same workspace.
2. Select **Train & insights**, upload a CSV or `.xlsx` workbook (first sheet) with sensor columns and a binary failure column, and optionally enter its target column name. The upload is validated and previewed, then the six models train on those rows.
3. Go to **Predict**. Numeric controls use uploaded min/max values and categorical controls use the observed values. Assess a machine and record its actual result when known.
4. Open **Performance** to compare six candidates and inspect test-set curves. Select a model row to switch the active estimator; its charts, confusion matrix, feature importance, cost threshold, live prediction, and live metrics update to that model.
5. Labeled predictions update that model's live metrics and trend chart. **Retrain on feedback** trains a candidate on the original normalized dataset plus known outcomes, then promotes it only when its held-out F1 is strictly higher. Batch upload accepts CSV or XLSX sensor rows; the first 100 predictions appear in a results table and the complete results download as CSV.

Uploads must be CSV or XLSX and are limited to 25 MB, 200,000 rows and 100 columns. Batch files must include the workspace's required sensor columns; a known target or AI4I ID/failure-mode columns may be present but are not used to predict. Uploaded model/software files (including `.pkl` and `.joblib`) are deliberately unsupported: loading untrusted pickle-based model files can execute arbitrary code. Use models trained and registered inside the workspace.

The failure target should contain exactly two classes and at least four records per class (12 complete target rows minimum). For AI4I the target is `Machine failure`; identifiers and failure-mode columns `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are excluded from model features. The modes are downstream failure labels that disclose information about the target; using them would create target leakage and unrealistically high performance.

The target field is an exact column header (surrounding spaces are trimmed); leave it blank to detect `Machine failure`, `failure`, `failed`, `target`, or `label`. Known sensor aliases such as `air_temperature`/`Air temperature [K]`, `rotational_speed`/`Rotational speed [rpm]`, and `machine_type`/`Type` are normalized to the same model feature names. Arbitrary target prompt text is not searched as a substring.

## API

Interactive OpenAPI and Swagger documentation are served at `/docs`; the API description identifies **Muskan Girish Chandwani** as the author. All workspace resources require `Authorization: Bearer <access_token>`, except workspace registration, login, and `/health`.

```bash
# Create an isolated company workspace
curl -X POST http://localhost:8000/api/workspaces/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Northwind Factory","password":"replace-with-a-private-password"}'

# Sign in to an existing workspace
curl -X POST http://localhost:8000/api/login \
  -H "Content-Type: application/json" \
  -d '{"name":"Northwind Factory","password":"replace-with-a-private-password"}'

# Train that workspace's six model variants
curl -X POST http://localhost:8000/api/train \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@factory.xlsx" -F "target_column=failure"

# Retrieve stored upload metadata and five-row preview
curl http://localhost:8000/api/dataset -H "Authorization: Bearer YOUR_TOKEN"

# Run a batch from CSV or XLSX; the response is a downloadable prediction CSV
curl -X POST http://localhost:8000/api/predict/batch \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@sensor-batch.xlsx" -F "model_name=RandomForest_ClassWeight" \
  -o predictiveguard-results.csv

# Predict using columns and ranges declared by this workspace's uploaded data
# model_name may be any entry in GET /api/metrics -> available_models.
# Set record_history=false for live simulations that must not create history rows.
curl -X POST http://localhost:8000/api/predict \
  -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" \
  -d '{"values":{"temperature":300.0,"torque":42.0,"speed":1500.0},"model_name":"RandomForest_ClassWeight","record_history":false}'

# Read this workspace's evaluated metrics, feedback, or history
curl http://localhost:8000/api/metrics -H "Authorization: Bearer YOUR_TOKEN"
curl http://localhost:8000/api/live-metrics -H "Authorization: Bearer YOUR_TOKEN"
curl http://localhost:8000/api/history -H "Authorization: Bearer YOUR_TOKEN"
```

Workspace routes: `POST /api/workspaces/register`, `POST /api/login`, `GET /api/me`, `POST /api/train`, `GET /api/dataset`, `GET /api/metrics`, `POST /api/predict`, `POST /api/predict/batch`, `GET /api/history`, `POST /api/history/{id}/feedback`, `GET /api/live-metrics`, `GET /api/cost-threshold`, `POST /api/retrain`. `POST /api/train` returns metrics and upload filename/format/size/row-count/column/preview metadata; `GET /api/dataset` returns the last successfully trained upload metadata. `GET /api/metrics` includes the actual saved `available_models`; prediction, batch, cost-threshold, live-metrics, and assistant requests accept `model_name`. Numeric inputs are checked against the workspace's training-data ranges; the response includes helpful validation errors.

The floating **Maintenance assistant** uses `POST /api/assistant` and the authenticated workspace's own model metrics, test-set confusion matrix, feature importance, and optional prediction history. It answers practical chart/metric questions without sending factory data to an external AI service.

## Results

All six fitted estimators and per-model held-out metrics, curves, confusion matrices, threshold analyses, CV scores, and feature importance are generated per workspace. The active model is selected in the dashboard and sent with each model-dependent API request. No performance numbers or predictions are hardcoded. Reference-dataset metrics can be generated with `python -m ml.train`; dataset versions and random holdout samples may change results. The dashboard reports Recall, Precision, F1, ROC-AUC, and CV Recall for every variant.

## Model card

**Intended use:** Educational decision support for reviewing maintenance risk in manufacturing sensor data.  
**Data:** AI4I 2020 Predictive Maintenance Dataset from UCI or a workspace's own labeled CSV. AI4I is synthetic and does not represent every plant, machine, operating environment, or failure mode.  
**Inputs:** All eligible uploaded sensor columns, including numeric and categorical values. For AI4I, the model uses Type, air/process temperature, rotational speed, torque, and tool wear, with deterministic temperature-difference, power-proxy, and wear-torque interaction features.  
**Target:** Binary failure column; class `1` is treated as failure for numeric data.  
**Validation:** Stratified train/test split; randomized hyperparameter search with stratified five-fold CV when sample counts support it (smaller folds for very small datasets). Performance may be optimistic if rows are correlated or a plant's train/test distributions are not representative.  
**Imbalance:** A comparison of `class_weight="balanced"` and SMOTE is made. SMOTE is applied only within the training pipeline, never to the holdout/test data.  
**Limitations:** Synthetic/limited labels, domain shift, imperfect sensor quality, small datasets, arbitrary operating ranges, threshold sensitivity, and possible class-specific error rates. Operators must validate model recommendations against site procedures. Explanations use per-row feature perturbations and global permutation importance, not causal inference. Failure-type hints are rule-based, not a separately validated failure-mode classifier.  
**Privacy and tenancy:** UUID-scoped storage and workspace-filtered API records are implemented for a single-host deployment. For public production, add HTTPS, a managed identity provider, rate limiting, backup/retention policies, secret management, and durable encrypted storage. The default SQLite setup is intended for a single process/small deployment.

## Tests

```bash
python -m pytest -q
```

The tests cover model artifact creation and leakage exclusions, workspace registration, training, prediction, feedback, and cross-workspace isolation.

## Docker and deployment

Run locally with Docker:

```bash
docker compose up --build
```

The image uses Python 3.14 and installs only prebuilt wheels. Data and model artifacts persist in named Docker volumes. For Render, deploy this repository as a **Docker Web Service**, set `HOST=0.0.0.0` and `PORT=8000`, and attach durable storage at `/app/data` and `/app/models` where supported. Configure `PREDICTIVEGUARD_DATABASE_URL` if using a managed database. A free ephemeral container filesystem can lose local workspace files on restart; use persistent storage or managed object/database services for production. This deploys the FastAPI app directly; no Streamlit runtime is involved.

## Interview questions

1. **Why are failure-mode columns dropped?**  
   `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` encode known failure modes and are derived alongside the failure label. Including them leaks the answer into features, inflating reported generalization performance.
2. **How do you prevent SMOTE leakage?**  
   SMOTE is a step in an imbalanced-learn pipeline, so it is fitted only on each training fold. The validation and final test rows remain at their real class distribution.
3. **Why compare class weights with SMOTE?**  
   Class weights change the loss penalty for errors without adding synthetic rows. SMOTE changes the training distribution. Evaluating both on the same held-out split shows which approach better trades off recall and precision for this dataset.
4. **How does tenant isolation work?**  
   Each workspace receives an unguessable UUID, token hashes authenticate requests, artifacts live under that UUID, and database queries include the authenticated workspace ID. IDs from another workspace are not returned.
5. **What does the retrain promotion rule mean?**  
   The candidate is trained on the original data plus labeled feedback and compared using held-out F1. It replaces the active artifact only when that score is strictly higher; in production this comparison should use a stable, time-aware validation cohort and broader operational gates.
