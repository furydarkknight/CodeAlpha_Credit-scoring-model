"""
test_app.py
-----------
Checks the web app end to end with the real model bundle:
  1. /health is OK and the model is loaded
  2. GET / renders the UI
  3. A clean repayment history scores better than a delinquent one
  4. Bad input is rejected with HTTP 400 and clear messages

Run:  python test_app.py
"""

import json
import unittest
from app import app

CLEAN = {
    "LIMIT_BAL": 200000, "AGE": 42, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1,
    "PAY_1": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
    "BILL_AMT1": 15000, "BILL_AMT2": 12000, "BILL_AMT3": 14000, "BILL_AMT4": 13000, "BILL_AMT5": 16000, "BILL_AMT6": 15000,
    "PAY_AMT1": 12000, "PAY_AMT2": 14000, "PAY_AMT3": 13000, "PAY_AMT4": 16000, "PAY_AMT5": 15000, "PAY_AMT6": 15000,
}
RISKY = {
    "LIMIT_BAL": 50000, "AGE": 27, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2,
    "PAY_1": 3, "PAY_2": 3, "PAY_3": 2, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
    "BILL_AMT1": 49000, "BILL_AMT2": 48500, "BILL_AMT3": 47800, "BILL_AMT4": 46500, "BILL_AMT5": 45900, "BILL_AMT6": 44000,
    "PAY_AMT1": 0, "PAY_AMT2": 1500, "PAY_AMT3": 0, "PAY_AMT4": 0, "PAY_AMT5": 1000, "PAY_AMT6": 0,
}
TIERS = {"Low Risk", "Moderate Risk", "High Risk"}


class CreditAppTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def post(self, payload):
        return self.client.post("/predict", data=json.dumps(payload), content_type="application/json")

    def test_01_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["model_loaded"], "Model failed to load - is xgboost installed?")

    def test_02_index(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("Credit Scoring System", html)
        self.assertIn("Applicant", html)

    def test_03_clean_vs_risky(self):
        rc, rr = self.post(CLEAN), self.post(RISKY)
        self.assertEqual(rc.status_code, 200)
        self.assertEqual(rr.status_code, 200)
        c, r = rc.get_json(), rr.get_json()
        print(f"\nClean : PD {c['probability_of_default_pct']} | score {c['credit_score']} | {c['risk_tier']} | {c['decision']}")
        print(f"Risky : PD {r['probability_of_default_pct']} | score {r['credit_score']} | {r['risk_tier']} | {r['decision']}")
        self.assertIn(c["risk_tier"], TIERS)
        self.assertIn(r["risk_tier"], TIERS)
        self.assertLess(c["probability_of_default"], r["probability_of_default"])
        self.assertGreater(c["credit_score"], r["credit_score"])
        self.assertTrue(300 <= r["credit_score"] <= c["credit_score"] <= 850)

    def test_04_validation(self):
        cases = [
            ({}, "is required"),
            (dict(CLEAN, AGE=14), "Age must be at least 18"),
            (dict(CLEAN, LIMIT_BAL=0), "Credit limit must be greater than 0"),
            (dict(CLEAN, SEX=3), "Sex must be"),
            (dict(CLEAN, EDUCATION=9), "Education must be"),
            (dict(CLEAN, PAY_1=12), "Repayment status month 1 must be at most 9"),
            (dict(CLEAN, PAY_AMT2=-5), "Payment amount month 2 must be at least 0"),
            (dict(CLEAN, BILL_AMT3="abc"), "Bill amount month 3 must be a valid number"),
        ]
        for payload, expected in cases:
            r = self.post(payload)
            self.assertEqual(r.status_code, 400, payload)
            msgs = r.get_json().get("messages", [])
            self.assertTrue(any(expected.lower() in m.lower() for m in msgs), f"{expected!r} not in {msgs}")

    def test_05_wrong_content_type(self):
        r = self.client.post("/predict", data="x", content_type="text/plain")
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
