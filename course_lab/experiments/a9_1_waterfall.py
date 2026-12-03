"""A9.1 experiment: gross -> net on the desk's simulated returns. Management fee, performance fee, high-water mark, hurdle and fixed fund expenses.

Run (numpy + pandas only; about 3 seconds, deterministic):
    python3 course_lab/experiments/a9_1_waterfall.py

INPUTS ARE [ILLUSTRATIVE]. The fee rates, the hurdle and the fixed fund expense below are teaching inputs, not real fee data and not a market quote.
Replace them with the terms in your own documents. Not legal, tax or regulatory advice.
  MGMT 1.0% of start-of-period NAV, accrued monthly   |   PERF 20% of the gain above the bar, crystallised each year end
  HURDLE 3% a year (variant)                           |   FIXED_EXP US$75,000 a year (administrator, audit, legal placeholder) on a US$5m fund

Returns (all simulated, net of simulated trading costs, Y01-Y12, 144 months):
  desk    the A3.6 ensemble book v1       outputs/L3/a3/book_curves_monthly.csv  (column desk_nav)   Sharpe ~1.06, vol 9.5%
  i8book  the I8.6 six-limit book         outputs/L2/i8/book_curves_monthly.csv  (column "book (six limits, no-trade zone)")   Sharpe 1.63, vol 3.2%

Outputs (course_lab/outputs/L3/a9/):
  a9_1_fee_arms.csv       per book and per rule: end NAV multiple, CAGR, fees, investor profit, cents kept per dollar of gross profit
  a9_1_waterfall.csv      the desk, US$5m, 12 years, gross profit -> investor profit (high-water mark rule): the chart in lesson A9.1
  a9_1_by_year.csv        the desk year by year: gross return, investor return with and without a high-water mark
  a9_1_aum_sweep.csv      the same fixed expense on US$1m ... US$100m: fixed costs are a drag that shrinks with size
  a9_1_hwm_shuffle.csv    12 annual blocks of the desk's returns shuffled 2,000 times (seed 3): what the high-water mark saves across orderings
  a9_1_summary.json       headline numbers
"""
import importlib.util
import os

import numpy as np
import pandas as pd

import a9_common as C

spec = importlib.util.spec_from_file_location("a9_1_fee_waterfall", os.path.join(C.LAB, "demos", "a9_1_fee_waterfall.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
investor_net = mod.investor_net

MGMT, PERF, HURDLE, FIXED = 0.01, 0.20, 0.03, 75_000.0
AUM = 5_000_000.0
RULES = [
    ("1 no fees, no expenses", dict()),
    ("2 + fund expenses", dict(fixed_exp=FIXED)),
    ("3 + management fee", dict(fixed_exp=FIXED, mgmt=MGMT)),
    ("4 + performance fee, NO high-water mark", dict(fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=False)),
    ("5 + performance fee, high-water mark", dict(fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True)),
    ("6 + high-water mark and 3% hurdle", dict(fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True, hurdle=HURDLE)),
]


def cagr(end, start, years):
    return (end / start) ** (1 / years) - 1


def main():
    books = {"desk (A3.6)": C.desk_monthly()["ret"].to_numpy(), "I8.6 book": C.i8_book_monthly()["ret"].to_numpy()}
    years = 12
    rows = []
    for bname, r in books.items():
        for rname, kw in RULES:
            t = investor_net(r, 12, AUM, **kw)
            gp = t["gross_profit"]
            nofee = AUM * (np.prod(1 + r) - 1)                      # what the same book earns with no fees and no expenses
            rows.append({"book": bname, "rule": rname, "end_nav_x": t["end_nav"] / AUM, "cagr_pct": 100 * cagr(t["end_nav"], AUM, years),
                         "expenses_usd": t["expenses"], "mgmt_fee_usd": t["mgmt_fee"], "perf_fee_usd": t["perf_fee"], "gross_profit_usd": gp,
                         "investor_profit_usd": t["investor_profit"], "cents_kept_per_dollar_earned": 100 * t["investor_profit"] / nofee, "no_fee_profit_usd": nofee})
    arms = pd.DataFrame(rows)
    C.save_csv("a9_1_fee_arms", arms)

    d = books["desk (A3.6)"]
    t = investor_net(d, 12, AUM, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True)
    nofee_d = AUM * (np.prod(1 + d) - 1)
    wf = pd.DataFrame([
        {"step": "Book profit, no fees (after trading costs)", "value": nofee_d},
        {"step": "Compounding lost on money paid out", "value": -(nofee_d - t["gross_profit"])},
        {"step": "Fund expenses", "value": -t["expenses"]},
        {"step": "Management fee", "value": -t["mgmt_fee"]},
        {"step": "Performance fee", "value": -t["perf_fee"]},
        {"step": "Investor profit", "value": t["investor_profit"], "total": True},
    ])
    wf["total"] = wf["total"].eq(True)
    C.save_csv("a9_1_waterfall", wf)

    # year by year: prefix runs are identical to the full run because the function is sequential
    yr = []
    prev = {k: AUM for k in ("hwm", "nohwm", "gross")}
    for y in range(1, years + 1):
        pre = d[: 12 * y]
        a = investor_net(pre, 12, AUM, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True)["end_nav"]
        b = investor_net(pre, 12, AUM, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=False)["end_nav"]
        g = AUM * np.prod(1 + pre)
        yr.append({"year": f"Y{y:02d}", "gross_pct": 100 * (g / prev["gross"] - 1), "investor_hwm_pct": 100 * (a / prev["hwm"] - 1), "investor_no_hwm_pct": 100 * (b / prev["nohwm"] - 1)})
        prev = {"hwm": a, "nohwm": b, "gross": g}
    C.save_csv("a9_1_by_year", pd.DataFrame(yr))

    sweep = []
    for aum in (1e6, 5e6, 25e6, 100e6):
        s = investor_net(d, 12, aum, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True)
        sweep.append({"aum_usd": aum, "fixed_expense_pct_of_aum": 100 * FIXED / aum, "net_cagr_pct": 100 * cagr(s["end_nav"], aum, years),
                      "cents_kept_per_dollar_earned": 100 * s["investor_profit"] / (aum * (np.prod(1 + d) - 1))})
    C.save_csv("a9_1_aum_sweep", pd.DataFrame(sweep))

    rng = np.random.default_rng(3)
    blocks = d.reshape(12, 12)
    sh = []
    for i in range(2000):
        r = blocks[rng.permutation(12)].ravel()
        a = investor_net(r, 12, AUM, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=True)
        b = investor_net(r, 12, AUM, fixed_exp=FIXED, mgmt=MGMT, perf=PERF, hwm=False)
        sh.append({"perm": i, "perf_fee_hwm": a["perf_fee"], "perf_fee_no_hwm": b["perf_fee"], "end_nav_hwm": a["end_nav"], "end_nav_no_hwm": b["end_nav"]})
    sh = pd.DataFrame(sh)
    sh["saving_usd"] = sh["end_nav_hwm"] - sh["end_nav_no_hwm"]
    C.save_csv("a9_1_hwm_shuffle", sh)

    def row(b, k):
        return arms[(arms.book == b) & (arms.rule.str.startswith(k))].iloc[0].to_dict()
    summ = {"inputs_ILLUSTRATIVE": {"mgmt_pct": 100 * MGMT, "perf_pct": 100 * PERF, "hurdle_pct": 100 * HURDLE, "fixed_expense_usd": FIXED, "aum_usd": AUM},
            "desk_months": len(d), "desk_gross_cagr_pct": row("desk (A3.6)", "1")["cagr_pct"],
            "desk_cagr_pct_by_rule": {r["rule"]: round(r["cagr_pct"], 2) for r in rows if r["book"] == "desk (A3.6)"},
            "i8_cagr_pct_by_rule": {r["rule"]: round(r["cagr_pct"], 2) for r in rows if r["book"] == "I8.6 book"},
            "desk_cents_kept": {r["rule"]: round(r["cents_kept_per_dollar_earned"], 1) for r in rows if r["book"] == "desk (A3.6)"},
            "i8_cents_kept": {r["rule"]: round(r["cents_kept_per_dollar_earned"], 1) for r in rows if r["book"] == "I8.6 book"},
            "shuffle": {"perms": 2000, "median_saving_usd": float(sh.saving_usd.median()), "p10_saving_usd": float(sh.saving_usd.quantile(0.10)),
                        "p90_saving_usd": float(sh.saving_usd.quantile(0.90)), "share_hwm_better": float((sh.saving_usd > 0).mean()),
                        "median_perf_fee_hwm": float(sh.perf_fee_hwm.median()), "median_perf_fee_no_hwm": float(sh.perf_fee_no_hwm.median())},
            "waterfall_usd": {r["step"]: round(r["value"]) for r in wf.to_dict("records")},
            "label": "SIMULATED returns; ILLUSTRATIVE fee inputs; not real fee data"}
    C.save_json("a9_1_summary", summ)
    print(arms.to_string(float_format=lambda x: f"{x:,.2f}"))
    print(wf.to_string())
    print(pd.DataFrame(yr).round(2).to_string())
    print(pd.DataFrame(sweep).round(2).to_string())
    print(summ["shuffle"])


if __name__ == "__main__":
    main()
