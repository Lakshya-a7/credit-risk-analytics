"""Train and evaluate the credit-default models, then measure their business impact.

Models compared on the same held-out test set:
  1. Rule baseline    - flag customers who are currently 2+ months behind (what a bank does without a model)
  2. WoE scorecard    - interpretable logistic scorecard (the regulatory workhorse)
  3. Gradient boosting - HistGradientBoostingClassifier tuned with cross-validation

Every decision threshold is chosen on out-of-fold *training* predictions and only then
applied to the test set, so the reported test numbers are honest.

Run:  python src/train.py
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

import metrics
from data import FIGURES, PROCESSED, ROOT, TARGET, load_credit
from features import CATEGORICAL, build_features
from scorecard import Scorecard

SEED = 42
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

# --- Business assumptions for the early-warning programme (amounts in NT$, the dataset's currency) ---
# Flagged customers get a proactive call plus a temporary limit freeze.
POLICY = {
    "lgd": 0.65,                # loss given default on unsecured card balances
    "prevent_rate": 0.25,       # share of a defaulter's loss avoided by early intervention
    "contact_cost": 150.0,      # cost per flagged account (agent time, SMS, letters)
    "good_revenue_loss": 0.03,  # revenue lost on a wrongly flagged good customer, as share of balance
}

COLORS = {"Rule baseline": "#9aa0a6", "WoE scorecard": "#1a66b8", "Gradient boosting": "#e8710a"}


def net_benefit(y, flag, ead, policy=POLICY) -> float:
    y, flag, ead = map(np.asarray, (y, flag, ead))
    tp, fp = flag & (y == 1), flag & (y == 0)
    saved = policy["prevent_rate"] * policy["lgd"] * ead[tp].sum()
    cost = policy["contact_cost"] * flag.sum() + policy["good_revenue_loss"] * ead[fp].sum()
    return float(saved - cost)


def best_cutoff(y, p, ead) -> tuple[float, pd.DataFrame]:
    """Sweep the share of customers flagged and return the PD cutoff with the highest net benefit."""
    rows = []
    for share in np.linspace(0.01, 0.60, 60):
        cut = np.quantile(p, 1 - share)
        rows.append({"share_flagged": share, "cutoff": cut, "net_benefit": net_benefit(y, p >= cut, ead)})
    curve = pd.DataFrame(rows)
    return float(curve.loc[curve["net_benefit"].idxmax(), "cutoff"]), curve


def oof_scorecard(X, y, folds) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in folds.split(X, y):
        sc = Scorecard().fit(X.iloc[tr], y.iloc[tr], CATEGORICAL)
        oof[va] = sc.predict_proba(X.iloc[va])
    return oof


def main():
    for d in (PROCESSED, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)

    raw = load_credit()
    feats = build_features(raw)
    X, y = feats.drop(columns=TARGET), feats[TARGET]
    ead = raw["BILL_AMT1"].clip(lower=0)  # exposure at default = current statement balance

    X_tr, X_te, y_tr, y_te, ead_tr, ead_te = train_test_split(
        X, y, ead, test_size=0.3, stratify=y, random_state=SEED)
    feats.assign(split=np.where(feats.index.isin(X_te.index), "test", "train")).to_csv(
        PROCESSED / "features.csv", index_label="customer_id")
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    print(f"train {len(y_tr):,}  test {len(y_te):,}  default rate {y.mean():.1%}")

    # 1. Rule baseline: delinquency status as the score, flag = 2+ months behind
    p_rule_te = X_te["status_latest"].to_numpy(float)
    flag_rule_te = X_te["status_latest"].to_numpy() >= 2

    # 2. WoE scorecard
    sc = Scorecard().fit(X_tr, y_tr, CATEGORICAL)
    p_sc_tr, p_sc_te = sc.predict_proba(X_tr), sc.predict_proba(X_te)
    oof_sc = oof_scorecard(X_tr, y_tr, folds)
    print(f"scorecard keeps {len(sc.features)} of {X.shape[1]} features: {sc.features}")

    # 3. Gradient boosting, tuned by 5-fold CV AUC
    X_gb_tr, X_gb_te = X_tr.astype(float), X_te.astype(float)
    cat_mask = [c in CATEGORICAL for c in X.columns]
    grid = GridSearchCV(
        HistGradientBoostingClassifier(categorical_features=cat_mask, early_stopping=False, random_state=SEED),
        {"learning_rate": [0.03, 0.06], "max_iter": [300], "max_leaf_nodes": [15, 31],
         "min_samples_leaf": [50, 200], "l2_regularization": [0.0, 1.0]},
        scoring="roc_auc", cv=folds, n_jobs=-1)
    grid.fit(X_gb_tr, y_tr)
    gb = grid.best_estimator_
    print(f"GBM best params {grid.best_params_}  CV AUC {grid.best_score_:.4f}")
    p_gb_tr, p_gb_te = gb.predict_proba(X_gb_tr)[:, 1], gb.predict_proba(X_gb_te)[:, 1]
    oof_gb = cross_val_predict(gb, X_gb_tr, y_tr, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]

    # ---- Discrimination, stability, significance ----
    scores_te = {"Rule baseline": p_rule_te, "WoE scorecard": p_sc_te, "Gradient boosting": p_gb_te}
    perf = pd.DataFrame({k: metrics.summary(y_te, v, is_prob=k != "Rule baseline") for k, v in scores_te.items()}).T
    perf["PSI train→test"] = [np.nan, metrics.psi(p_sc_tr, p_sc_te), metrics.psi(p_gb_tr, p_gb_te)]
    tests = {
        "scorecard_vs_rule": metrics.bootstrap_auc_diff(y_te, p_rule_te, p_sc_te),
        "gbm_vs_scorecard": metrics.bootstrap_auc_diff(y_te, p_sc_te, p_gb_te),
    }
    print(perf.round(4).to_string())
    print(json.dumps(tests, indent=1, default=float))

    # ---- Business impact: cutoffs picked on out-of-fold train predictions ----
    cut_sc, curve_sc = best_cutoff(y_tr, oof_sc, ead_tr)
    cut_gb, curve_gb = best_cutoff(y_tr, oof_gb, ead_tr)
    flags = {"Rule baseline": flag_rule_te, "WoE scorecard": p_sc_te >= cut_sc, "Gradient boosting": p_gb_te >= cut_gb}
    total_loss = POLICY["lgd"] * ead_te[y_te == 1].sum()
    impact = []
    for name, f in flags.items():
        nb = net_benefit(y_te, f, ead_te)
        impact.append({"model": name, "flagged": int(f.sum()), "share_flagged": f.mean(),
                       "defaulters_caught": (f & (y_te == 1)).sum() / (y_te == 1).sum(),
                       "precision": (f & (y_te == 1)).sum() / max(f.sum(), 1),
                       "net_benefit_NT$": nb, "net_benefit_pct_of_expected_loss": nb / total_loss})
    impact = pd.DataFrame(impact).set_index("model")
    print(impact.round(3).to_string())

    # ---- Explainability ----
    deciles = metrics.decile_table(y_te, p_gb_te)
    perm = permutation_importance(gb, X_gb_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)

    # ---- Save artefacts ----
    with open(MODELS / "scorecard.pkl", "wb") as fh:
        pickle.dump(sc, fh)
    with open(MODELS / "gbm.pkl", "wb") as fh:
        pickle.dump(gb, fh)
    sc.points_table().to_csv(REPORTS / "scorecard_points.csv", index=False)
    sc.iv_.rename("IV").to_csv(REPORTS / "information_value.csv")
    deciles.to_csv(REPORTS / "decile_table_gbm.csv")
    results = {
        "n_train": len(y_tr), "n_test": len(y_te), "default_rate": float(y.mean()),
        "scorecard_features": sc.features, "gbm_params": grid.best_params_, "gbm_cv_auc": grid.best_score_,
        "performance": perf.to_dict(orient="index"), "auc_tests": tests,
        "policy": POLICY, "cutoffs": {"WoE scorecard": cut_sc, "Gradient boosting": cut_gb},
        "impact": impact.to_dict(orient="index"), "test_expected_loss_NT$": float(total_loss),
        "permutation_importance": importance.head(10).to_dict(),
    }
    (REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=float))

    # ---- Figures ----
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

    fig, ax = plt.subplots(figsize=(6, 4))
    iv = sc.iv_.sort_values()
    ax.barh(iv.index, iv.values, color=["#1a66b8" if c in sc.features else "#c5cbd3" for c in iv.index])
    ax.axvline(0.02, ls="--", lw=0.8, color="#666")
    ax.set_xlabel("Information Value"); ax.set_title("Feature strength (IV); blue = kept in scorecard")
    fig.tight_layout(); fig.savefig(FIGURES / "information_value.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, p in scores_te.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC {perf.loc[name, 'AUC']:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="#999")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC, test set")
    ax.legend(loc="lower right", frameon=False); fig.tight_layout(); fig.savefig(FIGURES / "roc.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(deciles.index.astype(str), deciles["default_rate"], color="#e8710a")
    ax.axhline(y_te.mean(), ls="--", color="#666", lw=0.8, label=f"portfolio average {y_te.mean():.0%}")
    ax.set_xlabel("Risk decile (1 = highest predicted risk)"); ax.set_ylabel("Actual default rate")
    ax.set_title("Gradient boosting: actual default rate by risk decile"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "deciles.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, p in [("WoE scorecard", p_sc_te), ("Gradient boosting", p_gb_te)]:
        frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", ms=3, color=COLORS[name], label=name)
    ax.plot([0, 1], [0, 1], ls=":", color="#999")
    ax.set_xlabel("Predicted PD"); ax.set_ylabel("Observed default rate"); ax.set_title("Calibration, test set")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIGURES / "calibration.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, curve in [("WoE scorecard", curve_sc), ("Gradient boosting", curve_gb)]:
        ax.plot(curve["share_flagged"] * 100, curve["net_benefit"] / 1e6, color=COLORS[name], label=name)
    ax.set_xlabel("% of customers flagged"); ax.set_ylabel("Net benefit (NT$ million)")
    ax.set_title("Choosing the cutoff: net benefit on out-of-fold training data"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "net_benefit_curve.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    top = importance.head(10).sort_values()
    ax.barh(top.index, top.values, color="#e8710a")
    ax.set_xlabel("Drop in test AUC when shuffled"); ax.set_title("Gradient boosting: permutation importance")
    fig.tight_layout(); fig.savefig(FIGURES / "permutation_importance.png"); plt.close(fig)
    print("saved reports/ and models/")


if __name__ == "__main__":
    main()
