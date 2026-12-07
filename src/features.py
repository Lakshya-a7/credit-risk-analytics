"""Behavioural features of the kind used in bank behaviour scorecards.

Raw columns are monthly snapshots; lenders score on how a customer *behaves*
over time: how much of the limit they use, how much of the bill they repay,
and how often / how badly / how recently they have been late.

SEX and MARRIAGE are deliberately excluded from the model (fair-lending practice:
marital status and gender should not drive a credit decision).
"""
import numpy as np
import pandas as pd

from data import MONTHS, TARGET

M = list(MONTHS)


def _slope(arr: np.ndarray) -> np.ndarray:
    """Least-squares slope per row, oldest -> latest month (positive = rising)."""
    x = np.arange(arr.shape[1])[::-1].astype(float)  # col 0 is the latest month
    x = x - x.mean()
    return (arr - arr.mean(axis=1, keepdims=True)) @ x / (x @ x)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    limit = df["LIMIT_BAL"].astype(float)
    bills = df[[f"BILL_AMT{m}" for m in M]].to_numpy(float)
    pays = df[[f"PAY_AMT{m}" for m in M]].to_numpy(float)
    status = df[[f"PAY_{m}" for m in M]].to_numpy(float)

    # Static attributes
    out["limit_bal"] = limit
    out["age"] = df["AGE"]
    out["education"] = df["EDUCATION"]

    # Utilisation: statement balance / credit limit
    util = bills / limit.to_numpy()[:, None]
    out["util_latest"] = util[:, 0]
    out["util_avg_6m"] = util.mean(axis=1)
    out["util_max_6m"] = util.max(axis=1)
    out["util_trend_6m"] = _slope(util)

    # Repayment ratio: PAY_AMT in month m settles the bill of month m+1.
    prev_bill = bills[:, 1:]
    paid = pays[:, :-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev_bill > 0, paid / prev_bill, 1.0)  # nothing owed -> fully paid
    ratio = np.clip(ratio, 0, 1.5)
    out["pay_ratio_latest"] = ratio[:, 0]
    out["pay_ratio_avg_5m"] = ratio.mean(axis=1)
    out["min_pay_months_5m"] = (ratio < 0.1).sum(axis=1)  # months paying <10% of the bill

    # Delinquency: PAY_m >= 1 means m months behind
    late = status >= 1
    out["status_latest"] = status[:, 0]
    out["months_late_6m"] = late.sum(axis=1)
    out["max_delinquency_6m"] = np.clip(status.max(axis=1), 0, None)
    first_late = np.where(late.any(axis=1), late.argmax(axis=1), 6)
    out["months_since_late"] = first_late  # 0 = late this month, 6 = never in window

    out["log_avg_payment"] = np.log1p(pays.mean(axis=1))
    out["log_avg_bill"] = np.sign(bills.mean(axis=1)) * np.log1p(np.abs(bills.mean(axis=1)))
    out["no_activity_6m"] = ((np.abs(bills).sum(axis=1) == 0) & (pays.sum(axis=1) == 0)).astype(int)

    out[TARGET] = df[TARGET]
    return out


CATEGORICAL = ["education"]
