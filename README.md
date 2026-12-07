# Credit card default risk

I wanted a project that looks like the work a retail bank's analytics team actually does, not just "fit XGBoost, report accuracy". So this repo goes from raw card data to a decision a bank could take:

- predict which customers will default next month (a classic WoE scorecard and a gradient boosting model)
- turn the predictions into an early-warning policy and estimate how much loss it saves
- forecast credit card balances 12 months out (SARIMA vs ETS vs Prophet)
- use an LLM to write plain-English explanations of each customer's score, without letting it make anything up

Everything runs on public data with `./run_all.sh`.

## Data

- [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 card customers of a Taiwanese bank, 6 months of repayment status, bills and payments (Apr-Sep 2005). Target is default in the following month, 22.1% of customers.
- [FRED REVOLNS](https://fred.stlouisfed.org/series/REVOLNS): US revolving consumer credit (mostly credit cards), monthly, not seasonally adjusted. I use 2005 to Sep 2026.

## Features

The raw data is six monthly snapshots per customer. Banks score behaviour over time, so I built features along those lines (`src/features.py`):

- delinquency: current status, months late in the last 6, worst delinquency, months since last late payment
- repayment: share of last bill paid, average share paid, months where they paid under 10% of the bill
- utilisation: balance / limit (latest, average, max) and its trend
- capacity: credit limit, average payment, average bill

I left sex and marital status out of the models on purpose.

## Models

**Scorecard** (`src/scorecard.py`). I wrote the WoE binning myself instead of using a package, mainly to understand it properly:

- each feature is binned with a shallow decision tree (min 5% of customers per bin), then WoE and Information Value are calculated per bin
- features with IV < 0.02 are dropped, and so is the weaker one of any pair with correlation above 0.7
- if a coefficient comes out with the wrong sign the feature is removed and the model refit
- logistic regression on the WoE values, then scaled to points (600 at 50:1 odds, 20 points to double the odds)

10 of 17 features survive. The final [points table](reports/scorecard_points.csv) is easy to read, e.g. a customer who is 2+ months behind gets 15 points for that feature vs 64 for someone who pays on time. The same table gives reason codes: the features where a customer lost the most points.

**Gradient boosting**: sklearn `HistGradientBoostingClassifier`, small grid search with 5-fold stratified CV (CV AUC 0.787).

**Baseline**: what a bank would do with no model, flag everyone who is currently 2+ months behind.

## Results

70/30 stratified split, all numbers on the 9,000-customer test set.

| | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Rule: 2+ months behind | 0.683 | 0.367 | 0.360 | - |
| Scorecard | 0.762 | 0.524 | 0.402 | 0.139 |
| Gradient boosting | 0.780 | 0.559 | 0.434 | 0.135 |

To check the differences aren't noise I ran a paired bootstrap on the test set (2,000 resamples):

- scorecard vs rule: AUC +0.078, 95% CI [0.067, 0.090]
- boosting vs scorecard: AUC +0.018, 95% CI [0.012, 0.023]

Both are significant (p < 0.001). Other checks:

- the top risk decile defaults at 69% vs 22% overall (3.1x lift), and the top 30% contains 64% of all defaulters ([decile table](reports/decile_table_gbm.csv))
- both models are well calibrated ([plot](reports/figures/calibration.png))
- PSI between train and test scores is ~0.001, so the score distribution is stable

AUC around 0.78 is roughly the ceiling people report on this dataset, so I didn't push the tuning further.

![ROC](reports/figures/roc.png) ![Deciles](reports/figures/deciles.png)

## What is it worth?

AUC doesn't tell a business anything, so I simulated an early-warning programme: flagged customers get a call and a temporary limit freeze. The assumptions are at the top of `src/train.py` and easy to change:

- loss given default 65%
- the intervention avoids 25% of a defaulter's loss
- NT$150 contact cost per flagged account
- a good customer who gets flagged costs 3% of their balance in lost revenue

The cutoff for each model is chosen on out-of-fold predictions on the training set, then applied to the test set once.

| Policy | Flagged | Defaulters caught | Net benefit (NT$) |
|---|---|---|---|
| Rule | 10% | 32% | 6.03M |
| Scorecard | 36% | 66% | 7.43M (+23%) |
| Gradient boosting | 43% | 74% | 7.91M (+31%) |

The models catch more than twice as many defaulters as the rule. One thing I found useful: the [net benefit curve](reports/figures/net_benefit_curve.png) is almost flat between 25% and 50% flagged, so if the collections team can only handle ~25% of customers you lose very little by flagging fewer.

Scorecard or boosting? Boosting ranks better (+0.018 AUC, ~6% more net benefit), but the scorecard is transparent and gives reason codes directly. In practice I'd use the scorecard for decisions and keep boosting as a challenger model to monitor against.

## Forecasting card balances

`src/forecast.py` forecasts US revolving credit 12 months ahead (on log scale). To compare models fairly I used a rolling-origin backtest: 10 forecast origins, 6 months apart, refit every model at each origin, forecast 12 months, score MAPE and MASE. The SARIMA order is picked by AIC using only data before the first origin, so there's no leakage. It picked (1,1,1)x(0,1,1,12).

| Model | MAPE | MASE |
|---|---|---|
| SARIMA | 3.1% | 0.70 |
| ETS (damped trend) | 3.1% | 0.72 |
| Seasonal naive | 7.1% | 1.65 |
| Prophet | 11.0% | 2.56 |

I expected Prophet to do better. It's designed for daily data with holidays and multiple seasonalities, and here it keeps extending the latest trend changepoint, which hurts a lot around the 2020 COVID drop. Tuning `changepoint_prior_scale` down to 0.005 got it to 7.0% MAPE, which is still only as good as the naive forecast.

SARIMA forecast for Sep 2027: $1,375bn, +3.9% on Sep 2026 ([csv with 80% intervals](reports/revolving_credit_forecast.csv)).

![Forecast](reports/figures/forecast.png)

## LLM explanations

Banks have to explain credit decisions, and writing those explanations is a reasonable GenAI use case as long as the model can't invent facts. `src/explain.py` does this:

1. The scorecard gives score, PD, risk band and the top 3 reason codes, which get converted into plain sentences ("is currently 2 months behind on payments").
2. Those facts go to an LLM (Claude via the Anthropic API, JSON output), which writes a short note for the credit officer, a message to the customer and suggested next steps.
3. Every number in the generated text is checked against the facts. Anything that isn't there gets flagged.

The decision itself never comes from the LLM. Without an API key the script falls back to a simple template so the rest of the pipeline still runs. [Example output](reports/example_explanations.md).

```bash
export ANTHROPIC_API_KEY=...
python src/explain.py --llm
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

```
src/
  data.py           loading and cleaning
  features.py       behavioural features
  scorecard.py      WoE binning, IV, scorecard, points, reason codes
  metrics.py        AUC / Gini / KS / PSI / deciles / bootstrap test
  train.py          training, evaluation, policy simulation, plots
  forecast.py       SARIMA / ETS / Prophet backtest and forecast
  explain.py        LLM explanations + grounding check
reports/            results, plots, example explanations
```

## Limitations

- One bank, a 6-month window from 2005, and a random split. A real model would be validated out-of-time on later vintages.
- The cost assumptions are illustrative. The point is the method; a bank would plug in its own LGD and costs.
- The forecast is univariate. Adding interest rates and unemployment (SARIMAX) is the obvious next step.

Data: Yeh & Lien (2009), UCI ML Repository, CC BY 4.0. Federal Reserve Board via FRED.
