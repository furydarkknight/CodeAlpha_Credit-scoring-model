"""
app.py
------
Flask application for credit scoring / default probability prediction.

Model: XGBoost classifier trained on the UCI "Default of Credit Card Clients" dataset
(see Credit_Scoring_Model.ipynb). The model file is a joblib bundle:
    {"model": fitted classifier, "platt": probability calibrator,
     "threshold": tuned decision threshold (on the raw model probability),
     "columns": ordered list of the 52 training features}

Routes
    GET  /         interactive web UI
    POST /predict  JSON API with strict validation
    GET  /health   health check
"""

import os
import sys
import math
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template

from features import build_model_frame, PAY_COLS, BILL_COLS, PAY_AMT_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(APP_DIR, "model", "credit_scoring_model.joblib"))
METRICS_PATH = os.path.join(APP_DIR, "model", "metrics.csv")
PLOTS_DIR = os.path.join(APP_DIR, "static", "plots")

# ----------------------------------------------------------------------------- model loading
model = None
calibration = {"coef": 1.0, "intercept": 0.0}
raw_threshold = 0.5
feature_columns: List[str] = []
model_name = "Unknown model"

_NAMES = {"XGBClassifier": "XGBoost", "RandomForestClassifier": "Random Forest",
          "DecisionTreeClassifier": "Decision Tree", "LogisticRegression": "Logistic Regression"}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def load_bundle(path: str) -> None:
    global model, calibration, raw_threshold, feature_columns, model_name
    logger.info(f"Loading credit scoring bundle from {path} ...")
    try:
        bundle = joblib.load(path)
        model = bundle["model"]
        feature_columns = list(bundle["columns"])
        raw_threshold = float(bundle["threshold"])
        # Platt calibrator -> keep only its two numbers (no scikit-learn dependency at inference time)
        platt = bundle["platt"]
        calibration = {"coef": float(platt.coef_[0][0]), "intercept": float(platt.intercept_[0])}

        # The notebook may have trained on a GPU runtime; always predict on CPU here.
        if hasattr(model, "get_booster"):
            try:
                model.set_params(device="cpu")
                model.get_booster().set_param({"device": "cpu"})
            except Exception as e:  # pragma: no cover
                logger.warning(f"Could not force XGBoost to CPU: {e}")

        model_name = _NAMES.get(type(model).__name__, type(model).__name__)
        logger.info(f"Loaded {model_name} with {len(feature_columns)} features.")
    except ModuleNotFoundError as e:
        logger.error(f"Missing dependency while loading the model: {e}. "
                     f"Run: pip install -r requirements.txt")
        model = None
    except Exception as e:
        logger.error(f"Failed to load model from {path}: {e}")
        model = None


load_bundle(MODEL_PATH)

# Cut-offs on the CALIBRATED probability of default.
#   High risk  : at/above the model's own tuned decision threshold (converted to calibrated PD)
#   Low risk   : below 15 % (or 60 % of the decline cut-off if that is lower)
#   Moderate   : in between
DECLINE_PD = float(_sigmoid(calibration["coef"] * _logit(raw_threshold) + calibration["intercept"]))
APPROVE_PD = min(0.15, 0.6 * DECLINE_PD)

# Benchmark metrics (optional)
metrics_data: List[Dict[str, Any]] = []
if os.path.exists(METRICS_PATH):
    try:
        metrics_data = pd.read_csv(METRICS_PATH).to_dict(orient="records")
    except Exception as e:
        logger.warning(f"Could not load metrics.csv: {e}")


def list_plots() -> List[Dict[str, str]]:
    """Any PNG you drop into static/plots/ is shown on the page."""
    if not os.path.isdir(PLOTS_DIR):
        return []
    out = []
    for f in sorted(os.listdir(PLOTS_DIR)):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".webp")):
            title = os.path.splitext(f)[0].replace("_", " ").replace("-", " ").title()
            out.append({"file": f, "title": title})
    return out


# ----------------------------------------------------------------------------- scoring helpers
def to_score(pd_: float, base_score=600, base_odds=50, pdo=20) -> int:
    """Scorecard scaling used in the notebook: 600 pts = 50:1 good/bad odds, +20 pts per doubling."""
    pd_ = float(np.clip(pd_, 1e-4, 1 - 1e-4))
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    score = offset + factor * math.log((1 - pd_) / pd_)
    return int(round(max(300, min(850, score))))


def predict_pd(frame: pd.DataFrame) -> Tuple[float, float]:
    """Returns (raw model probability, calibrated probability of default)."""
    raw = float(model.predict_proba(frame)[0, 1])
    cal = float(_sigmoid(calibration["coef"] * _logit(raw) + calibration["intercept"]))
    return raw, cal


# ----------------------------------------------------------------------------- validation
def _num(raw: Dict[str, Any], key: str, label: str, errors: List[str], *, integer=False,
         lo: Optional[float] = None, hi: Optional[float] = None, lo_exclusive=False) -> Optional[float]:
    val = raw.get(key)
    if val is None or str(val).strip() == "":
        errors.append(f"{label} is required.")
        return None
    try:
        num = float(val)
        if not math.isfinite(num):
            raise ValueError
        if integer and num != int(num):
            errors.append(f"{label} must be a whole number.")
            return None
    except (ValueError, TypeError):
        errors.append(f"{label} must be a valid number.")
        return None
    if lo is not None and (num <= lo if lo_exclusive else num < lo):
        errors.append(f"{label} must be {'greater than' if lo_exclusive else 'at least'} {lo:g}.")
        return None
    if hi is not None and num > hi:
        errors.append(f"{label} must be at most {hi:g}.")
        return None
    return int(num) if integer else num


def validate_applicant_data(raw: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    if not isinstance(raw, dict):
        return None, ["Request body must be a valid JSON object."]

    errors: List[str] = []
    c: Dict[str, Any] = {}

    c["LIMIT_BAL"] = _num(raw, "LIMIT_BAL", "Credit limit", errors, lo=0, lo_exclusive=True)
    c["AGE"] = _num(raw, "AGE", "Age", errors, integer=True, lo=18, hi=110)
    sex = _num(raw, "SEX", "Sex", errors, integer=True)
    if sex is not None and sex not in (1, 2):
        errors.append("Sex must be 1 (male) or 2 (female).")
    c["SEX"] = sex
    edu = _num(raw, "EDUCATION", "Education", errors, integer=True)
    if edu is not None and edu not in (1, 2, 3, 4):
        errors.append("Education must be 1 (graduate school), 2 (university), 3 (high school) or 4 (other).")
    c["EDUCATION"] = edu
    mar = _num(raw, "MARRIAGE", "Marital status", errors, integer=True)
    if mar is not None and mar not in (1, 2, 3):
        errors.append("Marital status must be 1 (married), 2 (single) or 3 (other).")
    c["MARRIAGE"] = mar

    for i, k in enumerate(PAY_COLS, 1):
        c[k] = _num(raw, k, f"Repayment status month {i}", errors, integer=True, lo=-2, hi=9)
    for i, k in enumerate(BILL_COLS, 1):
        c[k] = _num(raw, k, f"Bill amount month {i}", errors)
    for i, k in enumerate(PAY_AMT_COLS, 1):
        c[k] = _num(raw, k, f"Payment amount month {i}", errors, lo=0)

    if errors:
        return None, errors
    return c, []


def adverse_factors(c: Dict[str, Any]) -> List[str]:
    """Plain-language risk drivers taken from the applicant's own inputs."""
    pays = [c[k] for k in PAY_COLS]
    bills = [c[k] for k in BILL_COLS]
    amts = [c[k] for k in PAY_AMT_COLS]
    factors = []

    if c["PAY_1"] > 0:
        factors.append(f"Most recent repayment is {c['PAY_1']} month(s) overdue")
    n_late = sum(p > 0 for p in pays)
    if n_late >= 2:
        factors.append(f"Payment delays in {n_late} of the last 6 months")
    if max(pays) >= 2 and c["PAY_1"] <= 0:
        factors.append(f"Earlier serious delay of {max(pays)} months")
    avg_util = sum(bills) / len(bills) / c["LIMIT_BAL"]
    if avg_util > 0.8:
        factors.append(f"High average credit utilisation ({avg_util:.0%} of limit)")
    billed = sum(max(b, 0) for b in bills)
    if billed > 0 and sum(amts) / billed < 0.1:
        factors.append(f"Very low repayment relative to bills ({sum(amts) / billed:.0%} repaid)")
    n_zero = sum(a == 0 for a in amts)
    if n_zero >= 3:
        factors.append(f"No payment made in {n_zero} of the last 6 months")
    return factors or ["None (clean repayment history and moderate utilisation)"]


# ----------------------------------------------------------------------------- routes
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metrics=metrics_data, plots=list_plots(),
                           model_name=model_name, model_loaded=model is not None)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "model": model_name}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model is not loaded on the server.",
                        "message": "Check the server log; make sure xgboost is installed "
                                   "and model/credit_scoring_model.joblib exists."}), 500
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type",
                        "message": "Request must be JSON with Content-Type: application/json"}), 400

    cleaned, errors = validate_applicant_data(request.get_json(silent=True))
    if errors:
        return jsonify({"error": "Validation Error", "messages": errors}), 400

    try:
        frame = build_model_frame([cleaned], feature_columns)
        raw_p, prob_default = predict_pd(frame)
        score = to_score(prob_default)

        if prob_default < APPROVE_PD:
            tier, decision = "Low Risk", "APPROVE (Standard Terms)"
        elif prob_default < DECLINE_PD:
            tier, decision = "Moderate Risk", "MANUAL REVIEW / CONDITIONAL APPROVAL"
        else:
            tier, decision = "High Risk", "DECLINE (Adverse Action Notice Required)"

        return jsonify({
            "probability_of_default": round(prob_default, 4),
            "probability_of_default_pct": f"{prob_default * 100:.2f}%",
            "credit_score": score,
            "risk_tier": tier,
            "decision": decision,
            "factors": adverse_factors(cleaned),
            "model": model_name,
        }), 200
    except Exception as e:
        logger.exception(f"Unexpected prediction failure: {e}")
        return jsonify({"error": "Prediction Error", "message": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
