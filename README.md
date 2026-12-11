# 💳 Credit Scoring Web Application.

A Flask web app and REST API that predicts a credit-card client's **probability of default next month** and converts it to a 300–850 credit score with a risk tier and a recommended action.

The model is an **XGBoost classifier** trained on the UCI *Default of Credit Card Clients* dataset (30,000 clients, 6 months of repayment history).

---

## How it works

1. The form collects 23 raw inputs: credit limit, age, sex, education, marital status, and 6 months each of repayment status (`PAY_1…6`), bill amounts (`BILL_AMT1…6`) and amounts paid (`PAY_AMT1…6`).
2. `features.py` rebuilds the same engineered features used in training (delay counts, utilisation, payment ratios, bill trend, …) → 52 model inputs.
3. The model gives a raw probability, which is calibrated (Platt scaling) to a real default probability.
4. The calibrated probability becomes a score (600 pts = 50:1 good/bad odds, +20 pts per doubling of odds, clipped to 300–850) and a tier:

| Tier | Calibrated PD | Action |
| :--- | :--- | :--- |
| Low Risk | below ~15 % | Approve |
| Moderate Risk | between | Manual review |
| High Risk | at/above the model's tuned decision threshold | Decline |

---

## Repository structure

```text
├── app.py                         # Flask app: validation, scoring, API
├── features.py                    # Feature engineering (copied from the notebook)
├── model/
│   ├── credit_scoring_model.joblib   # bundle: model, calibrator, threshold, feature list
│   └── metrics.csv                   # benchmark table shown on the page (fill from Colab)
├── static/css, static/js          # UI
├── static/plots/                  # drop any PNGs here; they appear on the page
├── templates/index.html
├── test_app.py
├── requirements.txt
└── render.yaml
```

## Run locally

```bash
pip install -r requirements.txt
python app.py            # http://localhost:5000
python test_app.py       # run the tests
```

`requirements.txt` includes **xgboost**, which is needed to load the model. If it is missing, the app still starts, but `/health` shows `"model_loaded": false`.

> The model file was saved from Colab (scikit-learn 1.6.1). If you see version warnings or load errors, install the same versions that Colab used.

## Showing your results on the page

- **Metrics table:** paste the results table from the notebook into `model/metrics.csv` with the columns `Model,Accuracy,Precision,Recall,F1-Score,ROC-AUC,PR-AUC` (accuracy and recall as fractions, e.g. `0.7934`). The row whose name contains "XGBoost" is highlighted.
- **Plots:** save the notebook's ROC, precision–recall and feature-importance figures as PNG files into `static/plots/`.

## API

`GET /health`

`POST /predict` (JSON). Example:

```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{
  "LIMIT_BAL": 200000, "AGE": 42, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1,
  "PAY_1": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
  "BILL_AMT1": 15000, "BILL_AMT2": 12000, "BILL_AMT3": 14000, "BILL_AMT4": 13000, "BILL_AMT5": 16000, "BILL_AMT6": 15000,
  "PAY_AMT1": 12000, "PAY_AMT2": 14000, "PAY_AMT3": 13000, "PAY_AMT4": 16000, "PAY_AMT5": 15000, "PAY_AMT6": 15000
}'
```

Response fields: `probability_of_default`, `probability_of_default_pct`, `credit_score`, `risk_tier`, `decision`, `factors`, `model`.

| Field | Meaning |
| :--- | :--- |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = other |
| `MARRIAGE` | 1 = married, 2 = single, 3 = other |
| `PAY_1…6` | −2 no consumption, −1 paid in full, 0 revolving, 1…9 months overdue (`PAY_1` = most recent month) |
| `BILL_AMT1…6`, `PAY_AMT1…6` | amounts, most recent month first |

Invalid input returns HTTP 400 with `{"error": "Validation Error", "messages": [...]}`.

## Deploy on Render

Push to GitHub, then **New + → Blueprint**; `render.yaml` configures the service (`gunicorn app:app`, health check `/health`).

## ⚖️ Disclaimer
Educational machine-learning project built on public data from Taiwan (2005). Not for real-world credit decisions. Fairness checks (e.g. on sex and age) are required before any real use.
