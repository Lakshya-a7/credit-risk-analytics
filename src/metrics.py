"""Credit-risk model metrics: discrimination, stability, calibration, significance."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def ks_stat(y, p) -> float:
    """Kolmogorov-Smirnov: max gap between cumulative bad and good score distributions."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p, is_prob: bool = True) -> dict:
    auc = roc_auc_score(y, p)
    brier = brier_score_loss(y, p) if is_prob else float("nan")
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "Brier": brier}


def decile_table(y, p, n: int = 10) -> pd.DataFrame:
    """Rank customers into risk deciles (1 = riskiest) and report capture / lift."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    t = df.groupby("decile", observed=True).agg(customers=("y", "size"), defaults=("y", "sum"),
                                                avg_pd=("p", "mean"))
    t["default_rate"] = t["defaults"] / t["customers"]
    t["cum_capture"] = t["defaults"].cumsum() / t["defaults"].sum()
    t["lift"] = t["default_rate"] / df["y"].mean()
    return t.round(4)


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between two score distributions (<0.1 stable, >0.25 shifted)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bootstrap_auc_diff(y, p_a, p_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap test of AUC(b) - AUC(a) on the same customers."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            diffs[i] = np.nan
            continue
        diffs[i] = roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx])
    diffs = diffs[~np.isnan(diffs)]
    observed = roc_auc_score(y, p_b) - roc_auc_score(y, p_a)
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"auc_diff": observed, "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975),
            "p_value": max(p_value, 1 / len(diffs))}
