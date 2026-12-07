"""Weight-of-Evidence (WoE) binning, Information Value (IV) and a points-based scorecard.

This is the standard approach for regulated retail-credit models: every feature
is binned, each bin is replaced by its WoE, a logistic regression is fitted on
the WoE values, and coefficients are converted to additive score points that a
credit officer can read off a table.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

EPS = 0.5  # Laplace smoothing for empty good/bad cells


@dataclass
class FeatureBins:
    name: str
    edges: np.ndarray | None  # None => categorical
    table: pd.DataFrame       # one row per bin: bin, n, bad_rate, woe, iv
    iv: float

    def transform(self, x: pd.Series) -> np.ndarray:
        keys = self._keys(x)
        woe = self.table.set_index("bin")["woe"]
        return keys.map(woe).fillna(0.0).to_numpy()

    def _keys(self, x: pd.Series) -> pd.Series:
        if self.edges is None:
            return x.astype(str)
        idx = np.searchsorted(self.edges, x.to_numpy(float), side="right")
        return pd.Series(idx, index=x.index)


def _woe_table(keys: pd.Series, y: pd.Series) -> pd.DataFrame:
    g = pd.DataFrame({"bin": keys, "y": y}).groupby("bin")["y"].agg(n="size", bad="sum")
    g["good"] = g["n"] - g["bad"]
    dist_bad = (g["bad"] + EPS) / (g["bad"].sum() + EPS * len(g))
    dist_good = (g["good"] + EPS) / (g["good"].sum() + EPS * len(g))
    g["bad_rate"] = g["bad"] / g["n"]
    g["woe"] = np.log(dist_good / dist_bad)  # positive WoE = safer than average
    g["iv"] = (dist_good - dist_bad) * g["woe"]
    return g.reset_index()


def fit_bins(x: pd.Series, y: pd.Series, categorical: bool, max_bins: int = 6,
             min_bin_frac: float = 0.05) -> FeatureBins:
    if categorical:
        keys, edges = x.astype(str), None
    else:
        # Supervised binning: a shallow tree picks cut points that separate default rates.
        tree = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=min_bin_frac, random_state=0)
        tree.fit(x.to_frame(), y)
        thr = tree.tree_.threshold[tree.tree_.feature >= 0]
        edges = np.sort(np.unique(thr))
        keys = pd.Series(np.searchsorted(edges, x.to_numpy(float), side="right"), index=x.index)
    table = _woe_table(keys, y)
    if edges is not None:
        lo = np.r_[-np.inf, edges]
        hi = np.r_[edges, np.inf]
        table["range"] = [f"({lo[int(b)]:.3g}, {hi[int(b)]:.3g}]" for b in table["bin"]]
    else:
        table["range"] = table["bin"]
    return FeatureBins(x.name, edges, table, float(table["iv"].sum()))


@dataclass
class Scorecard:
    """Logistic regression on WoE features, scaled to points.

    Score = offset + factor * ln(odds of good); PDO points double the odds.
    """
    pdo: float = 20.0
    base_score: float = 600.0
    base_odds: float = 50.0
    min_iv: float = 0.02
    max_corr: float = 0.7
    bins: dict = field(default_factory=dict)
    features: list = field(default_factory=list)
    model: LogisticRegression | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, categorical: list[str]):
        self.bins = {c: fit_bins(X[c], y, c in categorical) for c in X.columns}
        iv = pd.Series({c: b.iv for c, b in self.bins.items()}).sort_values(ascending=False)
        self.iv_ = iv

        # Keep informative features, dropping one of any highly correlated WoE pair (keep higher IV).
        W = self._woe_frame(X, iv.index[iv >= self.min_iv])
        keep = []
        for c in W.columns:
            if all(abs(np.corrcoef(W[c], W[k])[0, 1]) < self.max_corr for k in keep):
                keep.append(c)
        self.features = keep

        self.model = LogisticRegression(C=1.0, max_iter=1000)
        self.model.fit(W[keep], y)
        # A sign flip means a WoE feature is acting against its own univariate direction; drop it and refit.
        while (self.model.coef_[0] > 0).any():  # y=1 is bad; WoE>0 is good, so coefficients must be negative
            worst = self.features[int(np.argmax(self.model.coef_[0]))]
            self.features.remove(worst)
            self.model.fit(W[self.features], y)
        return self

    def _woe_frame(self, X: pd.DataFrame, cols) -> pd.DataFrame:
        return pd.DataFrame({c: self.bins[c].transform(X[c]) for c in cols}, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._woe_frame(X, self.features))[:, 1]

    # ---- points ---------------------------------------------------------
    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def points_table(self) -> pd.DataFrame:
        n = len(self.features)
        b0 = self.model.intercept_[0]
        rows = []
        for coef, c in zip(self.model.coef_[0], self.features):
            t = self.bins[c].table
            # ln(odds good) = -(b0 + sum b_i * woe_i); spread intercept/offset evenly across features.
            pts = self.factor * (-coef * t["woe"] - b0 / n) + self.offset / n
            rows.append(pd.DataFrame({"feature": c, "bin": t["bin"], "range": t["range"], "n": t["n"],
                                      "bad_rate": t["bad_rate"].round(4), "woe": t["woe"].round(4),
                                      "points": pts.round().astype(int)}))
        return pd.concat(rows, ignore_index=True)

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        """Points per feature for each customer; 'score' column is the total."""
        pt = self.points_table()
        out = {}
        for c in self.features:
            lookup = pt[pt.feature == c].set_index("bin")["points"]
            out[c] = self.bins[c]._keys(X[c]).map(lookup).fillna(lookup.median()).to_numpy()
        df = pd.DataFrame(out, index=X.index)
        df["score"] = df.sum(axis=1)
        return df

    def reason_codes(self, X: pd.DataFrame, top_k: int = 3) -> list[list[str]]:
        """Adverse-action style reasons: features where the customer lost the most points vs. the best bin."""
        pt = self.points_table()
        best = pt.groupby("feature")["points"].max()
        pts = self.score(X)[self.features]
        gap = best[self.features].to_numpy() - pts.to_numpy()
        order = np.argsort(-gap, axis=1)[:, :top_k]
        return [[self.features[j] for j in row if gap[i, j] > 0] for i, row in enumerate(order)]
