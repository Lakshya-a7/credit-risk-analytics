"""Load and clean the UCI 'Default of Credit Card Clients' dataset.

30,000 credit-card customers of a Taiwanese bank (Apr-Sep 2005) with six months
of repayment status, statement balances and payments; the target is whether the
customer defaulted on the next month's payment.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

TARGET = "default"
MONTHS = range(1, 7)  # 1 = Sep 2005 (latest) ... 6 = Apr 2005 (oldest)


def load_credit() -> pd.DataFrame:
    df = pd.read_excel(RAW / "default of credit card clients.xls", header=1)
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    df = df.drop(columns="ID")

    # Undocumented codes: education 0/5/6 -> 4 ("other"), marriage 0 -> 3 ("other").
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_revolving_credit() -> pd.Series:
    """US revolving consumer credit outstanding, $ millions, monthly, not seasonally adjusted (FRED: REVOLNS)."""
    s = pd.read_csv(RAW / "fred_REVOLNS.csv", parse_dates=["observation_date"], index_col="observation_date")
    s = s["REVOLNS"].asfreq("MS")
    return s
