"""GenAI layer: plain-English explanations of a customer's risk score.

The *decision* stays with the scorecard - points and reason codes are computed
deterministically. The LLM only turns those facts into
  - a short note for the credit officer, and
  - a respectful message the bank could send the customer,
and every number it writes is checked against the facts it was given.

Run:  python src/explain.py            # template text, no API needed
      python src/explain.py --llm      # LLM writes the text (needs ANTHROPIC_API_KEY)
"""
import argparse
import json
import pickle
import re

import numpy as np
import pandas as pd

from data import PROCESSED, ROOT, TARGET

MODEL = "claude-opus-5-5"
REPORTS = ROOT / "reports"

# How each scorecard feature is described to a human; value -> sentence.
DESCRIBE = {
    "status_latest": lambda v: ("is currently " + f"{int(v)} month{'s' if v > 1 else ''} behind on payments"
                                if v >= 1 else "is up to date on payments this month"),
    "max_delinquency_6m": lambda v: f"was at most {int(v)} months behind in the last 6 months" if v >= 1
                                    else "has not been behind in the last 6 months",
    "pay_ratio_latest": lambda v: f"paid {v:.0%} of last month's bill",
    "pay_ratio_avg_5m": lambda v: f"paid on average {v:.0%} of each bill over the last 5 months",
    "min_pay_months_5m": lambda v: f"paid less than 10% of the bill in {int(v)} of the last 5 months",
    "util_avg_6m": lambda v: f"used on average {v:.0%} of the credit limit over 6 months",
    "util_trend_6m": lambda v: (f"credit-limit usage rose by {v:.1%} points per month" if v > 0
                                else f"credit-limit usage fell by {abs(v):.1%} points per month"),
    "limit_bal": lambda v: f"has a credit limit of NT${v:,.0f}",
    "log_avg_payment": lambda v: f"paid on average NT${np.expm1(v):,.0f} per month",
    "education": lambda v: f"education category {v}",
}

SYSTEM = """You write short explanations of credit-card risk scores for a bank's credit operations team.

Rules:
- Use only the facts provided. Do not invent numbers, dates, causes or personal circumstances.
- Every number you write must appear in the facts.
- officer_summary: 2-3 sentences for a credit officer: risk level, the main drivers, and what to check.
- customer_message: 3-4 sentences addressed to the customer, polite and non-judgemental, explaining which
  account behaviours affect their standing and what would help. Never mention the model, scores,
  probabilities, or education. Do not threaten or promise any credit decision.
- suggested_actions: 1-3 concrete next steps for the bank, consistent with the facts."""

SCHEMA = {
    "type": "object",
    "properties": {
        "officer_summary": {"type": "string"},
        "customer_message": {"type": "string"},
        "suggested_actions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["officer_summary", "customer_message", "suggested_actions"],
    "additionalProperties": False,
}


def risk_band(pd_: float) -> str:
    return "high" if pd_ >= 0.5 else "elevated" if pd_ >= 0.25 else "moderate" if pd_ >= 0.12 else "low"


def customer_facts(sc, row: pd.DataFrame) -> dict:
    pts = sc.score(row).iloc[0]
    pd_ = float(sc.predict_proba(row)[0])
    reasons = sc.reason_codes(row)[0]
    return {
        "score": int(pts["score"]),
        "probability_of_default": round(pd_, 2),
        "risk_band": risk_band(pd_),
        "main_drivers": [DESCRIBE[f](row[f].iloc[0]) for f in reasons],
        "other_facts": [DESCRIBE[f](row[f].iloc[0]) for f in sc.features
                        if f not in reasons and f != "education"],
    }


def template_text(facts: dict) -> dict:
    drivers = "; ".join(facts["main_drivers"])
    return {
        "officer_summary": f"Risk band {facts['risk_band']} (score {facts['score']}). Main drivers: the customer {drivers}.",
        "customer_message": "We review accounts regularly to help customers stay on track. Our records show that "
                            f"the account holder {drivers}. Paying more of each bill, on time, will strengthen "
                            "the account's standing.",
        "suggested_actions": ["Review recent repayment history before any limit change."],
    }


def llm_text(client, facts: dict) -> dict:
    import anthropic

    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the request is declined, the API retries on a fallback model
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": "Facts:\n" + json.dumps(facts, indent=2)}],
    )
    if response.stop_reason == "refusal":
        raise anthropic.AnthropicError(f"request declined: {response.stop_details}")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def ungrounded_numbers(output: dict, facts: dict) -> list[str]:
    """Numbers in the generated text that do not appear anywhere in the facts."""
    fact_text = json.dumps(facts)
    allowed = set(re.findall(r"\d[\d,]*\.?\d*", fact_text))
    allowed |= {a.replace(",", "") for a in allowed}
    found = re.findall(r"\d[\d,]*\.?\d*", json.dumps(output))
    return sorted({n for n in found if n.rstrip(".") not in allowed and n.replace(",", "").rstrip(".") not in allowed})


def pick_customers(df: pd.DataFrame, sc, n: int) -> pd.DataFrame:
    """A spread of test customers from highest to moderate risk."""
    p = sc.predict_proba(df[sc.features + [c for c in df.columns if c not in sc.features]])
    order = np.argsort(-p)
    idx = order[np.linspace(0, len(order) // 2, n).astype(int)]
    return df.iloc[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="use the LLM instead of the template")
    ap.add_argument("-n", type=int, default=4, help="number of example customers")
    args = ap.parse_args()

    with open(ROOT / "models" / "scorecard.pkl", "rb") as fh:
        sc = pickle.load(fh)
    feats = pd.read_csv(PROCESSED / "features.csv", index_col="customer_id")
    test = feats[feats["split"] == "test"].drop(columns=["split", TARGET])
    sample = pick_customers(test, sc, args.n)

    client = None
    if args.llm:
        import anthropic
        client = anthropic.Anthropic()

    lines = ["# Example risk explanations", "",
             f"Generated by `src/explain.py{' --llm' if args.llm else ''}` "
             f"({'Claude ' + MODEL if args.llm else 'template mode, no LLM'}). "
             "Scores and reason codes come from the WoE scorecard; the text only rephrases them.", ""]
    for cid, _ in sample.iterrows():
        row = sample.loc[[cid]]
        facts = customer_facts(sc, row)
        out = llm_text(client, facts) if client else template_text(facts)
        bad = ungrounded_numbers(out, facts)
        lines += [f"## Customer {cid}: {facts['risk_band']} risk, score {facts['score']}, "
                  f"PD {facts['probability_of_default']:.0%}", "",
                  "**Facts given to the writer**", "", "```json", json.dumps(facts, indent=2), "```", "",
                  f"**Officer note:** {out['officer_summary']}", "",
                  f"**Customer message:** {out['customer_message']}", "",
                  "**Suggested actions:**", *[f"- {a}" for a in out["suggested_actions"]], "",
                  f"**Grounding check:** {'passed' if not bad else 'numbers not in facts: ' + ', '.join(bad)}", ""]
        print(f"customer {cid}: {facts['risk_band']}, grounding {'ok' if not bad else bad}")
    (REPORTS / "example_explanations.md").write_text("\n".join(lines))
    print("wrote reports/example_explanations.md")


if __name__ == "__main__":
    main()
