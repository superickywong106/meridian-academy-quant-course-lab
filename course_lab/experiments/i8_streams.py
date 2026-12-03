"""I8 data step: the daily return streams every Module I8 lesson allocates across. Writes the one file the other I8 experiments read.

Run (numpy + pandas; about 40 seconds, deterministic):
    python3 course_lab/experiments/i8_streams.py

Nothing new is searched here. Every stream is a daily NET return series (1x costs, trade at the next open, Y01-Y12, 3,024 days) that an earlier lesson already produced:
  momentum, event_drift, short_variance, value, residual_reversal, raw_reversal   the six columns of the Module I4 family files (fam_*.csv); the bake-off
                                      asserted that these ARE the official runs. event_drift and value and short_variance run on SIMULATED EXTENSIONS
                                      (Module I4), exactly as in the bake-off.
  breakout, ma_cross_50_200, ts_momentum_60   the three Course 1 trend-style books, rebuilt through gtm.pnl_from_weights (lesson E8.2's definitions)
  market                              the market factor, zero cost (an index-fund proxy, as in lesson E8.5)
  momentum_delist0, momentum_delist30  the 120/5 momentum book on copies of the market whose distress-delisting day carries 0% / -30% instead of -50%
                                      (Module I4.1's restate_delistings, imported read-only). These are scenarios, not new variants: nothing is searched.
A stream is a tape that already exists. Counting trials is the job of the registries that made them (N = 236 at the end of the bake-off).

Outputs (course_lab/outputs/L2/i8/)
  streams_daily.csv      3,024 rows, one column per stream
  streams_summary.json   net Sharpe, volatility, worst day, skewness, bake-off verdict, the correlation matrix, the average gross exposure of each stock book and the
                         cost of moving one unit of capital into it (gross exposure x the market's average half-spread of about 18.9 bps)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i8_common as C  # noqa: E402
from i8_common import I4, L1, START  # noqa: E402

import gtm  # noqa: E402
import strategies as S  # noqa: E402


def main() -> None:
    cols = {}
    fam = {"momentum": ("fam_momentum.csv", "momentum_120_5"), "event_drift": ("fam_events.csv", "event_timestamp_hold20_thr1.28"),
           "short_variance": ("fam_vol.csv", "short_var_m1.15_lam0.94"), "value": ("fam_value.csv", "value_bp"),
           "residual_reversal": ("fam_statarb.csv", "rev_beta_sector_5d_every2_largecap"), "raw_reversal": ("fam_statarb.csv", "rev_raw_5d_every1")}
    for name, (f, col) in fam.items():
        cols[name] = pd.read_csv(os.path.join(I4, f))[col].to_numpy()

    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    books = {"breakout": S.breakout(g, 20, 10, pit), "ma_cross_50_200": S.ma_cross(g, 50, 200, pit), "ts_momentum_60": S.ts_momentum(g, 60, pit)}
    for k, w in books.items():
        cols[k] = gtm.pnl_from_weights(g, w, "t+1_open")["net"][START:]
    cols["market"] = g.mkt[START:]

    # delisting-return scenarios for momentum (Module I4.1's helper, read-only)
    from factory import FactoryConfig, evaluate, momentum_120_5, panel_from_gtm
    from factory.data import GTMData
    import i4_momentum as MOM
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    for tag, r in (("momentum_delist0", 0.0), ("momentum_delist30", -0.30)):
        cols[tag] = evaluate(momentum_120_5(), cfg, data=MOM.restate_delistings(panel, r)).net_returns

    # average gross exposure of each stock book, and the cost of moving one unit of capital into it: gross x the market's average half-spread
    hs_mean = float(np.nanmean(g.half_spread_bps[pit]))
    from factory import Context
    import i4_events as EV
    g_ev, events = EV.build_world(g)
    pe = panel_from_gtm(g_ev)
    ev_w = MOM.strategy_weights(EV.event_strategy(events, g.r.shape, "timestamp", EV.HOLD_HONEST), pe, cfg)
    mom_w = MOM.strategy_weights(momentum_120_5(), panel, cfg)
    gross_of = {"momentum": mom_w, "event_drift": ev_w, "breakout": books["breakout"], "ma_cross_50_200": books["ma_cross_50_200"], "ts_momentum_60": books["ts_momentum_60"]}
    sleeve_gross = {k: round(float(np.abs(np.nan_to_num(w[START:])).sum(axis=1).mean()), 3) for k, w in gross_of.items()}
    sleeve_gross.update({"market": 0.0, "short_variance": 0.0})            # an index sleeve and a variance swap: no stock trading (their own costs are inside their net returns)
    df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()})
    assert len(df) == 3024 and np.isfinite(df.to_numpy()).all()
    want = {"momentum": 0.54, "event_drift": 1.53, "short_variance": 0.63, "value": 0.17, "residual_reversal": -1.46, "raw_reversal": -8.37, "breakout": 0.01,
            "ma_cross_50_200": 0.43, "market": 0.50, "momentum_delist0": -0.23, "momentum_delist30": 0.25}
    got = {k: round(C.sharpe(df[k]), 2) for k in want}
    assert got == want, (got, want)
    os.makedirs(C.OUT, exist_ok=True)
    df.to_csv(os.path.join(C.OUT, "streams_daily.csv"), index=False, float_format="%.7g")

    verdict = {"momentum": "HOLD", "event_drift": "HOLD", "short_variance": "KILL", "value": "KILL", "residual_reversal": "KILL", "raw_reversal": "KILL", "breakout": "KILL"}
    summ = {"days": len(df), "average_half_spread_bps_pit": round(hs_mean, 2), "average_gross_exposure_x": sleeve_gross,
            "realloc_cost_bps_per_unit_of_capital_moved": {k: round(v * hs_mean, 1) for k, v in sleeve_gross.items()}, "streams": {}}
    for k in df.columns:
        x = df[k].to_numpy()
        sd = x.std(ddof=1)
        summ["streams"][k] = {"net_sharpe": got.get(k, round(C.sharpe(x), 2)), "vol_pct": round(float(sd * np.sqrt(252) * 100), 1), "worst_day_pct": round(float(x.min() * 100), 2),
                              "worst_day_in_sds": round(float((x.min() - x.mean()) / sd), 1), "skew": round(float(((x - x.mean()) ** 3).mean() / sd ** 3), 2),
                              "max_dd_pct": round(float(qk_dd(x) * 100), 1), "bake_off_verdict": verdict.get(k, "not in the bake-off")}
    core = ["momentum", "event_drift", "short_variance", "ma_cross_50_200", "market", "breakout", "ts_momentum_60"]
    summ["correlation"] = {a: {b: round(float(np.corrcoef(df[a], df[b])[0, 1]), 2) for b in core} for a in core}
    C.save_json("streams_summary", summ)
    print({k: v["net_sharpe"] for k, v in summ["streams"].items()})
    print(pd.DataFrame(summ["correlation"]).to_string())


def qk_dd(x: np.ndarray) -> float:
    return C.qk.max_drawdown(x)


if __name__ == "__main__":
    main()
