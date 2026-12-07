"""Forecast US revolving consumer credit (mostly credit-card balances) 12 months ahead.

Data: FRED series REVOLNS, monthly, not seasonally adjusted, $ billions after scaling.
Models: seasonal naive (benchmark), damped-trend ETS, SARIMA and Prophet, all on log balances.
Evaluation: rolling-origin backtest - refit at each origin, forecast 12 months, score
MAPE and MASE - so the model is judged the way it would be used in planning.

Run:  python src/forecast.py
"""
import itertools
import json
import logging
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from prophet import Prophet

from data import FIGURES, ROOT, load_revolving_credit

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
H = 12            # forecast horizon, months
START = "2005-01-01"
N_ORIGINS = 10    # backtest origins, every 6 months, ending 12 months before the last observation
REPORTS = ROOT / "reports"


def snaive(y: pd.Series, h: int) -> pd.Series:
    idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")
    return pd.Series(np.tile(y.iloc[-12:].to_numpy(), h // 12 + 1)[:h], index=idx)


def fit_ets(y: pd.Series):
    return ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                    seasonal_periods=12).fit(disp=False)


def select_sarima(y: pd.Series):
    """Pick SARIMA(p,1,q)(P,1,Q)12 by AIC using data before the first backtest origin only."""
    best = None
    for p, q, P, Q in itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1]):
        try:
            res = SARIMAX(y, order=(p, 1, q), seasonal_order=(P, 1, Q, 12)).fit(disp=False)
        except Exception:
            continue
        if best is None or res.aic < best[0]:
            best = (res.aic, (p, 1, q), (P, 1, Q, 12))
    return best[1], best[2]


def fit_sarima(y, order, sorder):
    return SARIMAX(y, order=order, seasonal_order=sorder).fit(disp=False)


def fit_prophet_forecast(y: pd.Series, h: int) -> pd.Series:
    """Prophet with yearly seasonality on monthly data (weekly/daily terms are meaningless here)."""
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode="additive")
    m.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}))
    fut = m.make_future_dataframe(h, freq="MS", include_history=False)
    return pd.Series(m.predict(fut)["yhat"].to_numpy(), index=fut["ds"])


def mase_scale(y: pd.Series) -> float:
    return float(np.mean(np.abs(y.diff(12).dropna())))


def main():
    s = (load_revolving_credit() / 1000).loc[START:]  # $ billions
    log_s = np.log(s)
    last = s.index[-1]
    origins = [last - pd.DateOffset(months=H + 6 * k) for k in range(N_ORIGINS)][::-1]

    order, sorder = select_sarima(log_s.loc[:origins[0]])
    print(f"SARIMA selected on pre-backtest data: {order} x {sorder}")

    rows = []
    for o in origins:
        train, actual = log_s.loc[:o], s.loc[o + pd.offsets.MonthBegin(): o + pd.DateOffset(months=H)]
        scale = mase_scale(s.loc[:o])
        fc = {
            "Seasonal naive": np.exp(snaive(train, H)),
            "ETS (damped)": np.exp(fit_ets(train).forecast(H)),
            "SARIMA": np.exp(fit_sarima(train, order, sorder).forecast(H)),
            "Prophet": np.exp(fit_prophet_forecast(train, H)),
        }
        for name, f in fc.items():
            err = actual.to_numpy() - f.to_numpy()[: len(actual)]
            rows.append({"origin": o.date(), "model": name,
                         "MAPE": float(np.mean(np.abs(err) / actual.to_numpy())),
                         "MASE": float(np.mean(np.abs(err)) / scale)})
    bt = pd.DataFrame(rows)
    summary = bt.groupby("model")[["MAPE", "MASE"]].mean().sort_values("MAPE")
    print(summary.round(4).to_string())
    best = summary.index[0]

    # Final forecast with intervals from the best statsmodels model (ETS or SARIMA)
    model_name = next(m for m in summary.index if m in ("SARIMA", "ETS (damped)"))
    res = fit_ets(log_s) if model_name.startswith("ETS") else fit_sarima(log_s, order, sorder)
    pred = res.get_prediction(start=len(log_s), end=len(log_s) + H - 1)
    if model_name.startswith("ETS"):
        sf = pred.summary_frame(alpha=0.2)
        mean, lo, hi = sf["mean"], sf["pi_lower"], sf["pi_upper"]
    else:
        mean, ci = pred.predicted_mean, pred.conf_int(alpha=0.2)
        lo, hi = ci.iloc[:, 0], ci.iloc[:, 1]
    fc = pd.DataFrame({"forecast": np.exp(mean), "lo80": np.exp(lo), "hi80": np.exp(hi)})
    fc.index.name = "month"
    fc.round(1).to_csv(REPORTS / "revolving_credit_forecast.csv")
    bt.to_csv(REPORTS / "forecast_backtest.csv", index=False)
    out = {"series": "FRED REVOLNS ($bn, NSA)", "last_obs": str(last.date()), "last_value_bn": float(s.iloc[-1]),
           "sarima_order": [order, sorder], "backtest_origins": len(origins), "horizon": H,
           "backtest": summary.to_dict(orient="index"), "best_model": best, "final_model": model_name,
           "forecast_end": str(fc.index[-1].date()), "forecast_end_bn": float(fc["forecast"].iloc[-1]),
           "growth_vs_last_obs": float(fc["forecast"].iloc[-1] / s.iloc[-1] - 1)}
    (REPORTS / "forecast_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))

    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    hist = s.loc["2016":]
    ax.plot(hist.index, hist, color="#333", lw=1.2, label="Actual")
    ax.plot(fc.index, fc["forecast"], color="#1a66b8", lw=1.6, label=f"{model_name} forecast")
    ax.fill_between(fc.index, fc["lo80"], fc["hi80"], color="#1a66b8", alpha=0.18, label="80% interval")
    ax.set_ylabel("$ billions"); ax.set_title("US revolving consumer credit: 12-month forecast")
    ax.legend(frameon=False, loc="upper left"); fig.tight_layout()
    fig.savefig(FIGURES / "forecast.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    piv = bt.pivot(index="origin", columns="model", values="MAPE") * 100
    for name, c in zip(["Seasonal naive", "Prophet", "ETS (damped)", "SARIMA"],
                       ["#9aa0a6", "#2e9e5b", "#e8710a", "#1a66b8"]):
        ax.plot(piv.index.astype(str), piv[name], "o-", ms=3, color=c, label=name)
    ax.set_ylabel("12-month MAPE (%)"); ax.set_xlabel("Forecast origin")
    ax.set_title("Rolling-origin backtest"); ax.tick_params(axis="x", rotation=45); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "forecast_backtest.png"); plt.close(fig)


if __name__ == "__main__":
    main()
