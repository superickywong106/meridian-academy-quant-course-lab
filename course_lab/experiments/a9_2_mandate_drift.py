"""A9.2 experiment: write the mandate as constraints and count the days the desk would have broken it.

Run (numpy + pandas only; under 2 seconds, deterministic):
    python3 course_lab/experiments/a9_2_mandate_drift.py

The book is the A3.6 ensemble (outputs/L3/a3/book_telemetry_daily.csv: daily NAV, gross by sleeve, trailing book volatility). The MANDATE below is an
[ILLUSTRATIVE] set of three constraints chosen for teaching: gross <= 2.0 x NAV, trailing 60-day volatility <= 10%, drawdown from peak no worse than 15%.
They are not anyone's real mandate. The point: a mandate in prose is a hope, a mandate in the risk gate is a test. Not legal, tax or regulatory advice.

Outputs (course_lab/outputs/L3/a9/):
  a9_2_mandate_drift.csv      one row per constraint and per tightness (cap x 0.75, x 1.0 (the illustrative mandate), x 1.25): share of days over the cap
  a9_2_mandate_summary.json   headline numbers and the NAV drawdown from peak
"""
import numpy as np
import pandas as pd

import a9_common as C

MANDATE = {"gross_x_nav": 2.0, "vol_pct": 10.0, "drawdown_pct": 15.0}   # [ILLUSTRATIVE]


def main():
    t = pd.read_csv(f"{C.OUT}/../a3/book_telemetry_daily.csv")
    gross = (t.gross_mom + t.gross_trend + t.gross_mkt).to_numpy()
    vol = t.book_vol_pct.to_numpy()
    nav = t.nav.to_numpy()
    dd = -(nav / np.maximum.accumulate(nav) - 1) * 100            # drawdown from the running peak, % (positive)
    rows = []
    for name, series, cap in (("gross_x_nav", gross, MANDATE["gross_x_nav"]), ("vol_pct", vol, MANDATE["vol_pct"]), ("drawdown_pct", dd, MANDATE["drawdown_pct"])):
        for k in (0.75, 1.0, 1.25):
            rows.append({"constraint": name, "cap": cap * k, "tightness": k, "days_over": int((series > cap * k).sum()), "pct_days_over": 100 * float((series > cap * k).mean()),
                         "worst": float(series.max())})
    df = pd.DataFrame(rows)
    C.save_csv("a9_2_mandate_drift", df)
    base = df[df.tightness == 1.0].set_index("constraint")
    summ = {"days": len(t), "mandate_ILLUSTRATIVE": MANDATE,
            "pct_days_gross_over_cap": float(base.loc["gross_x_nav", "pct_days_over"]), "days_gross_over_cap": int(base.loc["gross_x_nav", "days_over"]),
            "max_gross": float(gross.max()), "pct_days_vol_over_cap": float(base.loc["vol_pct", "pct_days_over"]), "days_vol_over_cap": int(base.loc["vol_pct", "days_over"]),
            "max_vol_pct": float(vol.max()), "max_drawdown_pct": float(dd.max()), "days_drawdown_over_cap": int(base.loc["drawdown_pct", "days_over"]),
            "pct_days_drawdown_over_10": 100 * float((dd > 10).mean()), "label": "SIMULATED book; ILLUSTRATIVE mandate"}
    C.save_json("a9_2_mandate_summary", summ)
    print(df.round(2).to_string())
    print(summ)


if __name__ == "__main__":
    main()
