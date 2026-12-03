"""A4.1b: the A3.6 ensemble book's first week on the desk simulator, attributed (the hand-off from A3.6 to A4.1).

Run:   python3 course_lab/experiments/a4_1b_ensemble_week.py        (numpy + pandas; about 1 minute)

The A3.6 ensemble (momentum + 200-day trend + market hold, volatility budgets 6/3/3, US$5m, 3 children per order, the A3.6 execution settings) starts flat on Ground-Truth
day 189, a rebalance day. Days 190-194 are its first five sessions (synthetic dates). a4_common.attribute_day splits each day's broker P&L; the residual must be zero.
A3's code is imported read-only. Outputs (course_lab/outputs/L3/a4/): ens_week_waterfall.csv, ens_week_summary.json
"""
from __future__ import annotations
import numpy as np, pandas as pd
import a3_6_ensemble_book as A36
from a4_4c_order_sequencing import build
from a4_common import FIXED_CLOCK, LedgerRunner, RunConfig, SimConfig, attribute_day, save_csv, save_json, trailing_beta
from desk import DayMap

FIRST, LAST = A36.FIRST, 194


def main():
    c = build()
    w = c["w"]
    book = A36.EnsembleBook(w.market, c["W21"], c["Ru21"], c["m"], c["cov"], c["shadow"])
    dm = DayMap.from_gtm_dates(w.g.dates)
    late = lambda rng: float(rng.choice([0, 5, 15, 30, 60], p=[0.7, 0.1, 0.1, 0.07, 0.03]))  # noqa: E731
    r = LedgerRunner(w.market, dm, book, RunConfig(equity=A36.EQUITY, seed=0, n_slices=3, delay_minutes=late, keep_orders=True), SimConfig())
    r.run(dates=[dm.session(d).date for d in range(FIRST, LAST + 1)])
    beta = trailing_beta(w.g)
    rows = [{"day": d, **{k: v for k, v in attribute_day(r, d, beta).items() if k != "day"}} for d in range(FIRST + 1, LAST + 1)]
    df = pd.DataFrame(rows)
    save_csv("ens_week_waterfall", df)
    cols = ["pnl_broker", "beta", "alpha", "not_filled", "delay", "timing", "spread", "forced_buyin", "fees_stamp", "residual", "traded_notional"]
    tot = df[cols].sum()
    out = {k: float(tot[k]) for k in cols}
    out.update({"equity": A36.EQUITY, "pnl_bps": float(tot.pnl_broker / A36.EQUITY * 1e4), "alpha_bps": float(tot.alpha / A36.EQUITY * 1e4), "max_abs_daily_residual": float(df.residual.abs().max()),
                "days": list(range(FIRST + 1, LAST + 1)), "rejects_week": int(sum(sum(l.rejects.values()) for l in r.logs)), "as_of": FIXED_CLOCK()})
    save_json("ens_week_summary", out)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(1).to_string(index=False)); print(out)

if __name__ == "__main__":
    main()
