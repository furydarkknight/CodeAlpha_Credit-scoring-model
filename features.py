"""
features.py
-----------
Feature engineering for the UCI "Default of Credit Card Clients" model.

`engineer()` is copied verbatim from the training notebook (Credit_Scoring_Model.ipynb,
section 5) so the web app computes exactly the features the model was trained on.
`build_model_frame()` turns one validated applicant dict into the single-row DataFrame
whose columns match the model's saved feature list.
"""

import pandas as pd

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

RAW_COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAY_AMT_COLS


def engineer(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    pay = [f"PAY_{i}" for i in range(1, 7)]
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    amt = [f"PAY_AMT{i}" for i in range(1, 7)]
    eps = 1.0

    # --- payment behaviour
    d["MAX_DELAY"] = d[pay].max(axis=1)
    d["MEAN_DELAY"] = d[pay].mean(axis=1)
    d["N_MONTHS_LATE"] = (d[pay] > 0).sum(axis=1)
    d["N_PAID_FULL"] = (d[pay] <= -1).sum(axis=1)
    d["DELAY_TREND"] = d[["PAY_1", "PAY_2", "PAY_3"]].mean(axis=1) - d[["PAY_4", "PAY_5", "PAY_6"]].mean(axis=1)

    # --- utilisation
    for i in range(1, 7):
        d[f"UTIL_{i}"] = d[f"BILL_AMT{i}"] / d["LIMIT_BAL"]
    util = [f"UTIL_{i}" for i in range(1, 7)]
    d["AVG_UTIL"] = d[util].mean(axis=1)
    d["MAX_UTIL"] = d[util].max(axis=1)

    # --- repayment capacity (payment in month i pays bill of month i+1 -> PAY_AMT_i vs BILL_AMT_{i+1})
    for i in range(1, 6):
        d[f"PAY_RATIO_{i}"] = (d[f"PAY_AMT{i}"] / (d[f"BILL_AMT{i+1}"].clip(lower=0) + eps)).clip(0, 5)
    d["AVG_PAY_RATIO"] = d[[f"PAY_RATIO_{i}" for i in range(1, 6)]].mean(axis=1)
    d["TOTAL_PAY_RATIO"] = (d[amt].sum(axis=1) / (d[bill].clip(lower=0).sum(axis=1) + eps)).clip(0, 5)

    # --- debt trend
    d["AVG_BILL"] = d[bill].mean(axis=1)
    d["BILL_GROWTH"] = (d["BILL_AMT1"] - d["BILL_AMT6"]) / (d["BILL_AMT6"].abs() + eps)
    d["BILL_GROWTH"] = d["BILL_GROWTH"].clip(-5, 5)
    d["BILL_STD"] = d[bill].std(axis=1)

    # --- payment size
    d["AVG_PAYMENT"] = d[amt].mean(axis=1)
    d["TOTAL_PAYMENT"] = d[amt].sum(axis=1)
    d["N_ZERO_PAYMENT"] = (d[amt] == 0).sum(axis=1)
    return d


def build_model_frame(rows, columns) -> pd.DataFrame:
    """
    rows    : list of validated applicant dicts (raw UCI fields, EDUCATION already in 1-4)
    columns : the ordered feature list saved with the model (bundle["columns"])

    Training used pd.get_dummies(drop_first=True) on SEX / EDUCATION / MARRIAGE, i.e. the
    baselines are SEX=1, EDUCATION=1, MARRIAGE=1. get_dummies cannot be used on a single
    row (it would drop the only category), so the dummies are built explicitly here.
    """
    df = pd.DataFrame(rows)[RAW_COLUMNS].astype(float)
    df = engineer(df)
    df["SEX_2"] = (df["SEX"] == 2).astype(int)
    for k in (2, 3, 4):
        df[f"EDUCATION_{k}"] = (df["EDUCATION"] == k).astype(int)
    for k in (2, 3):
        df[f"MARRIAGE_{k}"] = (df["MARRIAGE"] == k).astype(int)
    return df.reindex(columns=list(columns), fill_value=0).astype(float)
