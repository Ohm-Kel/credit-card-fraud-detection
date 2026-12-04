# Credit Card Fraud Detection

End-to-end fraud detection system: a reproducible training pipeline that compares classical and boosted models, chooses decision thresholds from business costs, and turns scores into approve / review / block actions.

[![CI](https://github.com/Ohm-Kel/credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ohm-Kel/credit-card-fraud-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-lightgrey.svg)](pyproject.toml)

## Problem and solution

Card fraud is rare (about 0.17% of transactions in this dataset) but expensive. A model that predicts "not fraud" for everything is 99.8% accurate and useless, so this project is built around the questions a bank actually asks:

- **Does the model rank fraud above legitimate transactions?** Measured with PR-AUC, not accuracy.
- **Where should the alert threshold sit?** Chosen by minimising the cost of missed fraud plus analyst reviews, not by defaulting to 0.5.
- **What happens to each transaction?** Two thresholds map every score to approve, manual review or automatic block.
- **Can every result be reproduced and audited?** Fixed seeds, versioned data hash, saved config and git commit with every model.

## Features

- Schema and quality validation that reports every problem at once
- Time-ordered train / validation / test split to avoid leaking future information
- One scikit-learn pipeline per model, so preprocessing is identical in training and serving
- Logistic regression, RBF SVM, XGBoost and a Keras neural network, with class imbalance handled inside each model
- Cost-based review threshold and precision-targeted block threshold, chosen on validation only
- Versioned model artifacts with metadata (metrics, thresholds, config, data hash, commit)
- Optional MLflow tracking: one run per training, nested runs per model with metrics and thresholds
- SHAP explanations: global feature importance and the top reasons behind each alert
- FastAPI scoring service in Docker: score, decision, thresholds and top 3 reasons per transaction (p99 latency 15.5 ms)
- Monitoring: every prediction logged; PSI drift on features and scores, and performance once labels arrive

## Architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[Validate] --> C[Time-based split]
    C --> D[Preprocess + train]
    D --> E[Choose thresholds on validation]
    E --> F[Evaluate on test]
    F --> G[(Model registry)]
    G --> H[FastAPI scoring]
    H --> I[Prediction log]
    I --> J[Drift monitoring]
    J -. alert: retrain .-> C
```

Full design, requirements and phases: [docs/architecture.md](docs/architecture.md). Key decisions are recorded as ADRs in [docs/adr](docs/adr).

## Tech stack

Python 3.12+, pandas, NumPy, scikit-learn, XGBoost, TensorFlow / Keras, SHAP, FastAPI, Docker, MLflow, pytest, Ruff, GitHub Actions.

## Getting started

### Prerequisites

- Python 3.12 or later
- macOS: `brew install libomp` (needed by XGBoost)
- The dataset: download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`

### Installation

```bash
git clone https://github.com/Ohm-Kel/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dl,explain,serve,tracking]"   # dl = TensorFlow, explain = SHAP, serve = FastAPI, tracking = MLflow
pre-commit install
```

### Environment variables

See `.env.example`. The dataset path can also be set in `configs/train.yaml` or passed with `--data`.

### Running locally

```bash
fraud-train --config configs/train.yaml                     # all models
fraud-train --config configs/train.yaml --models xgboost    # one model
fraud-train --config configs/train.yaml --track             # also log to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db           # compare runs at localhost:5000
```

Explain a trained model (latest saved version) with SHAP:

```bash
fraud-explain --model xgboost
```

Outputs:

- `models/<model>/<version>/` with `model.joblib` and `metadata.json`
- `reports/metrics.json` (full results) and `reports/results.md` (summary table)
- `reports/explanations/<model>.json` (global importance and reasons for the top alerts) and `<model>_importance.png`

### Serving predictions

The API serves the latest saved model (XGBoost by default) and returns a decision with reasons.

```bash
# With Docker (models/ is mounted read-only into the container)
docker compose up --build

# Or directly
uvicorn fraud_detection.serving.app:app --reload
```

No Kaggle file yet? `python scripts/make_demo_model.py` trains a demo model on synthetic data.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/transaction.json
```

```json
{
  "fraud_probability": 0.9999,
  "decision": "block",
  "review_threshold": 0.78,
  "block_threshold": 0.9996,
  "reasons": [
    {"feature": "V2", "value": 3.52, "contribution": 4.64},
    {"feature": "V4", "value": 2.96, "contribution": 3.75},
    {"feature": "V3", "value": 2.27, "contribution": 2.11}
  ],
  "model_name": "xgboost",
  "model_version": "20261117T202806Z"
}
```

Interactive docs: http://localhost:8000/docs. Also available: `GET /health` and `POST /predict/batch` (up to 1,000 transactions). Example output above is from the synthetic demo model.

### Monitoring drift

The Compose setup logs every prediction to `logs/predictions.jsonl`. Compare live traffic with the training data:

```bash
fraud-monitor --model xgboost --log logs/predictions.jsonl
```

Without `--log`, the held-out test period stands in for production with delayed labels, so PR-AUC is checked as well:

```bash
fraud-monitor --model xgboost
```

The report goes to `reports/monitoring/<model>.json`. PSI below 0.1 is stable, 0.1 to 0.25 moderate, and above 0.25 significant. The command exits with code 1 when it raises an alert, so a scheduler can act on it.

### Running tests

```bash
pytest
ruff check . && ruff format --check .
```

Tests run on synthetic data with the same schema as the real dataset, so CI never needs the Kaggle file.

## Evaluation results

Held-out test set: the last 20% of transactions in time (56,962 transactions, 75 frauds). Thresholds were chosen on the validation set and then frozen. Costs assume 5 per analyst review and at least 10 per missed fraud.

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall | Precision | Alerts | Fraud amount caught | Cost | Saving vs no model |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.781 | **0.805** | 0.976 | 0.840 | 0.207 | 305 | **69.5%** | 3,924 | 51.5% |
| Keras MLP | 0.750 | 0.795 | 0.971 | 0.693 | 0.881 | 59 | 61.4% | **3,357** | **58.5%** |
| RBF SVM (tuned, C=10, gamma=0.0001) | 0.765 | 0.794 | 0.958 | **0.853** | 0.328 | 195 | 69.3% | 3,374 | 58.3% |
| Logistic regression | 0.753 | 0.747 | **0.981** | 0.640 | **0.960** | 50 | 60.3% | 3,411 | 57.8% |

Cost without a model: 8,088 (every fraud missed).

**Findings**

- **Ranking:** XGBoost has the best test PR-AUC (0.805), followed by the Keras network (0.795) and the SVM (0.794). With 75 test frauds these gaps are within noise.
- **Thresholds ([ADR 0011](docs/adr/0011-exact-thresholds.md)).** Thresholds were previously chosen from 1,000 score quantiles, which near the top of the ranking could only flag about 1, 58, 115, ... validation transactions. Small score differences between machines flipped XGBoost between 73 and 323 test alerts with no other change. The search is now exact over every distinct score, which changed the published costs.
- **A few frauds set the threshold.** On validation, two frauds of 723 and 481 rank 222nd and 260th for XGBoost; catching them outweighs the extra reviews, so its cost-optimal threshold drops to 260 validation alerts (305 on test). The SVM does the same for the 723 fraud. Neither pays off on the test period, so these two models now cost more than the Keras network and logistic regression, whose thresholds stay high. With 57 validation frauds, one or two transactions can move the threshold; bagging the threshold over bootstrap resamples did not change this (see the ADR).
- **Best operating point:** the Keras network has the lowest cost (3,357) at 59 alerts and 88% precision, almost all of which are blocked automatically. Logistic regression blocks 50 transactions at 96% precision.
- **SVM grid:** the wider grid chose gamma=0.0001, again at the edge of the grid, with a slightly better validation PR-AUC (0.765 against 0.759).
- **SVM fix ([ADR 0005](docs/adr/0005-svm-imbalance.md)).** The first SVM scored 0.975 ROC-AUC but only 0.206 PR-AUC, with 469 alerts at 11.9% precision, because class imbalance was corrected twice and `C` and `gamma` were untuned. Removing the class weights and tuning on validation PR-AUC raised its test PR-AUC to 0.791. This is why PR-AUC is the headline metric: ROC-AUC barely moved, diluted by tens of thousands of easy true negatives.
- **Keras network ([ADR 0006](docs/adr/0006-keras-mlp.md)).** Early stopping ended training after 14 epochs. Its holdout PR-AUC (0.886, the end of the training period) was well above its validation PR-AUC (0.750, a later period): fraud patterns shift over time and there are few frauds per period, which is why an untouched, later validation set is kept for thresholds.
- Two consecutive runs gave identical results for every model, so the pipeline is reproducible with a fixed seed.
- With 75 test frauds, one fraud is worth about 1.3 points of recall.
- Fraud is unevenly spread over time (360 / 57 / 75 frauds across train / validation / test), which a random split would hide.
- The data contains 1,081 duplicated rows, kept for now; whether they are genuine repeat transactions is an open question.

Reproduce with `fraud-train --config configs/train.yaml` (seed 42).

### Explainability (SHAP, XGBoost)

Global importance on all test frauds plus 500 legitimate test transactions, from `fraud-explain --model xgboost` (exact tree explainer, log-odds):

1. V14 and V4 dominate (mean |SHAP| about 1.7 and 1.6), followed by V12 (1.1) and V10 (0.85).
2. Amount ranks 9th (about 0.35): transaction size helps, but far less than the leading components.
3. Time of day is outside the top 15: over two days of data it adds little once other features are known.

Because V1 to V28 are anonymised PCA components, the explanations show which components drive a score but cannot be translated into business terms such as merchant or country. With raw features, the same `top_reasons` output would give analysts directly actionable reasons for each alert.

## Project structure

```
├── configs/train.yaml          # all training settings
├── docs/                       # architecture and ADRs
├── examples/                   # sample API request
├── scripts/                    # demo model on synthetic data
├── Dockerfile, docker-compose.yml
├── notebooks/                  # exploration only
├── src/fraud_detection/
│   ├── data/                   # load, validate, time-based split
│   ├── features/               # preprocessing pipeline
│   ├── models/                 # model factory and registry
│   ├── evaluation/             # metrics, cost-based thresholds, SHAP
│   ├── serving/                # FastAPI app and request/response schemas
│   ├── monitoring/             # PSI drift and the fraud-monitor command
│   └── pipeline.py             # end-to-end training entry point
└── tests/                      # pytest suite on synthetic data
```

## Limitations

- Features V1 to V28 are anonymised PCA components, so domain feature engineering (merchant, country, device) is not possible.
- There is no card or customer ID, so behavioural features such as transaction velocity cannot be built.
- The data covers two days in September 2013; fraud patterns drift over time, so production use would need monitoring and regular retraining.

## Roadmap

- [x] Phase 1: validated, reproducible training pipeline with cost-based thresholds
- [x] Investigate and fix the SVM (single imbalance correction, tuned C and gamma)
- [x] Widen the SVM search grid (results refreshed; the best gamma is again at the edge)
- [x] Exact threshold search (ADR 0011)
- [ ] Make thresholds less sensitive to a few validation frauds (longer validation period or an alert budget set with the business)
- [x] Keras neural network and model comparison
- [x] SHAP explanations (global and per transaction)
- [x] MLflow experiment tracking
- [x] Phase 2: FastAPI scoring service, Docker, health checks
- [x] Phase 3: prediction logging, drift monitoring, retraining alert

## Contributors

Semanu Kwaku Sebuava: design, implementation and evaluation.

## License

MIT, see [LICENSE](LICENSE). Dataset by the Machine Learning Group of ULB, distributed on Kaggle under the Open Database License.
