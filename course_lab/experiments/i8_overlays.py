"""I8.5 experiment: tail-risk overlays and a crisis playbook, tested on the Y05 crash of the Ground-Truth Market.

Run (numpy + pandas + scipy + scikit-learn; about 40 seconds, deterministic; run i8_streams.py and i8_allocation.py first):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn \
        python course_lab/experiments/i8_overlays.py

TWO BOOKS (daily net returns from i8_allocation.py's walk-forward, Y02-Y12, the first 252 days being the estimation window):
  Book A  'the diversified-looking book': equal capital across the five strategies of lesson I8.4 (60% of the capital in three long-only trend books). The book that is
          diversified until the day it isn't.
  Book B  'the winners-only book': the status-gated equal-risk book (momentum 120/5 + event drift; KILL and UNTESTED strategies at zero).
FOUR OVERLAYS, all fixed in advance and causal (the scale applied on day t is decided with data through the close of t-1); every change of scale pays the book's gross
exposure x the average half-spread (18.9 bps) per unit of exposure traded:
  O1 volatility scaling   scale = clip(median trailing sigma-hat over 252 days / sigma-hat, 0.25, 1.0), sigma-hat = 60-day standard deviation of the book. De-risk only, never lever.
  O2 drawdown-state de-gross   cut exposure to 50% when the OVERLAID book is 8% below its high-water mark; restore it when the drawdown is back inside 4%.
  O3 tail hedge (SIMULATED)    each 21-day month buy a put spread on the market factor, struck 5% and 20% below, on a notional equal to the book's market exposure (60% for Book A).
                          No option prices exist in the simulator, so the premium is not assumed: the BREAK-EVEN premium is the average monthly payoff over the 12 years (fair only in
                          hindsight), and the book is scored at 0.5x, 1x, 1.5x and 2x that price.
  O4 panic rule (lesson I4.1, pre-registered there)  exposure 0.5 on days after the causal panic label (bear market and high volatility, q = 0.70) is on.
NULLS for O1, O2 and O4 (as in lesson I4.1): (a) flat exposure equal to the overlay's average exposure; (b) the SAME exposure series circularly shifted by 1,000 different
lags (same average, same number of episodes, wrong dates). An overlay worth keeping must beat the shifted nulls on drawdown, not only on Sharpe.
Also: correlations among the five strategies inside the crash window versus outside, a correlations-to-0.9 stress of each book's volatility ([MATH], illustrative), and the
winners-only book in lesson I4.1's SIMULATED snap-back world (a V-shaped rebound after the crash; momentum replaced by its snap-back stream, event drift unchanged).

Outputs (course_lab/outputs/L2/i8/)
  ov_table.csv            book x overlay: net Sharpe, max drawdown, longest underwater, crash-window return, worst day, average exposure, scale changes per year, cost drag
  ov_nulls.csv            observed versus flat and shifted nulls for O1, O2, O4 on both books
  ov_hedge.csv            the tail hedge: break-even premium, payoffs in the crash month, net Sharpe and drawdown at 0.5x, 1x, 1.5x, 2x the break-even premium
  ov_crash_timeline.csv   Book A around the crash (stream evaluation days 1043 to 1328; the crash itself is 1083 to 1128): equity and each overlay's exposure and equity
  ov_correlation.json     average pairwise correlation inside the crash window and outside it; the correlation-to-0.9 stress of each book's volatility
  ov_snapback.csv         the winners-only book in the base world and the snap-back world, with and without each overlay (60-day rebound window and the whole sample)
  ov_summary.json         the facts quoted in the lesson (crash window definition, VaR recap, trigger dates of O2 on Book A)
  trials_i8_5.jsonl       every overlay x book run here, fixed-clock registry
Simulated data. Nothing here is a real-world number.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i8_common as C  # noqa: E402
import i8_allocation as A  # noqa: E402
from i8_common import START  # noqa: E402

import gtm  # noqa: E402

HS = 18.92
WIN = A.WINDOW
CE = C.CRASH_EVAL
K1, K2 = -0.05, -0.20
HEDGE_RATIO = 0.60


# ---------------------------------------------------------------------------
# overlays: each returns the exposure series s_t that multiplies the book's return on day t
# ---------------------------------------------------------------------------
def scale_vol(r, win=60, ref_win=252, floor=0.25):
    sd = pd.Series(r).rolling(win).std().shift(1)
    ref = sd.rolling(ref_win, min_periods=60).median()
    s = (ref / sd).clip(lower=floor, upper=1.0).fillna(1.0).to_numpy()
    return s


def scale_dd(r, trigger=-0.08, reentry=-0.04, cut=0.5, cost_per_unit=0.0):
    """State machine on the OVERLAID equity. Returns the exposure series and the overlaid net returns (cost included)."""
    T = len(r)
    eq = peak = 1.0
    s, prev = 1.0, 1.0
    out, scale = np.zeros(T), np.zeros(T)
    for t in range(T):
        scale[t] = s
        out[t] = s * r[t] - abs(s - prev) * cost_per_unit
        prev = s
        eq *= 1 + out[t]
        peak = max(peak, eq)
        dd = eq / peak - 1
        if s == 1.0 and dd <= trigger:
            s = cut
        elif s == cut and dd >= reentry:
            s = 1.0
    return scale, out


def scale_panic(mkt_abs, T, exposure=0.5, q=0.70):
    st = C_panic(mkt_abs, q)
    s = np.ones(T)
    for d in range(T):
        if st[START + d - 1]:
            s[d] = exposure
    return s


def C_panic(mkt_abs, q):
    import i4_common as C4
    return C4.panic_state(mkt_abs, q=q)


def apply(r, s, cost_per_unit):
    prev = np.concatenate([[1.0], s[:-1]])
    return s * r - np.abs(s - prev) * cost_per_unit


def metrics(x, s, cost_per_unit, label, book):
    t = C.tear(x)
    prev = np.concatenate([[1.0], s[:-1]])
    n = len(x)
    return {"book": book, "overlay": label, "net_sharpe": C.sharpe(x), "vol_pct": t["vol_pct"], "max_dd_pct": t["max_dd_pct"], "longest_underwater_days": t["longest_underwater_days"],
            "crash_window_return_pct": 100 * float(np.prod(1 + x[CE[0] - WIN:CE[1] - WIN]) - 1) if len(x) > CE[1] - WIN else float("nan"), "worst_day_pct": 100 * float(x.min()),
            "avg_exposure": float(np.mean(s)), "scale_changes_per_year": float((np.abs(s - prev) > 1e-9).sum() * 252 / n), "cost_drag_pct_per_year": float(np.abs(s - prev).mean() * cost_per_unit * 252 * 100),
            "cagr_pct": t["cagr_pct"]}


def null_test(r, s, cost_per_unit, rng):
    obs = apply(r, s, cost_per_unit)
    flat = np.full_like(s, s.mean())
    flat_x = flat * r
    sh, dd = [], []
    T = len(r)
    for k in rng.choice(np.arange(100, T - 100), size=1000, replace=False):
        sk = np.roll(s, int(k))
        x = apply(r, sk, cost_per_unit)
        sh.append(C.sharpe(x))
        dd.append(C.tear(x)["max_dd_pct"])
    sh, dd = np.array(sh), np.array(dd)
    to = C.tear(obs)
    return {"observed_net_sharpe": C.sharpe(obs), "flat_exposure_net_sharpe": C.sharpe(flat_x), "shifted_sharpe_p05": float(np.percentile(sh, 5)), "shifted_sharpe_p50": float(np.percentile(sh, 50)),
            "shifted_sharpe_p95": float(np.percentile(sh, 95)), "share_shifted_with_sharpe_at_least_observed_pct": 100 * float((sh >= C.sharpe(obs)).mean()),
            "observed_max_dd_pct": to["max_dd_pct"], "flat_exposure_max_dd_pct": C.tear(flat_x)["max_dd_pct"], "shifted_max_dd_p05": float(np.percentile(dd, 5)), "shifted_max_dd_p50": float(np.percentile(dd, 50)),
            "shifted_max_dd_p95": float(np.percentile(dd, 95)), "share_shifted_with_max_dd_at_least_as_good_pct": 100 * float((dd >= to["max_dd_pct"]).mean())}


def books():
    X = C.streams(A.BENCH).to_numpy()
    summ = json.load(open(os.path.join(C.OUT, "streams_summary.json")))
    costs = np.array([summ["realloc_cost_bps_per_unit_of_capital_moved"][b] for b in A.BENCH])
    gross = np.array([summ["average_gross_exposure_x"][b] for b in A.BENCH])
    out = {}
    for name, m in (("A equal-capital five", "equal capital"), ("B winners-only", "status-gated")):
        net, targets, days, _ = A.walk(X, costs, lambda R, m=m: A.target(m, R))
        out[name] = {"r": net[WIN:], "G": float((targets @ gross).mean()), "targets": targets, "method": m}
    return X, costs, gross, out, summ


def main():
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_5")
    g = gtm.generate()
    X, costs, gross, B, summ = books()
    mk = g.mkt[START + WIN:]
    T = len(B["A equal-capital five"]["r"])
    rng = np.random.default_rng(8501)
    rows, nulls, timeline = [], [], {}
    panic_abs = g.mkt
    blocks = T // 21
    for book, d in B.items():
        r, G = d["r"], d["G"]
        cpu = G * HS / 1e4
        beta = float(np.cov(r, mk)[0, 1] / mk.var())
        ov = {"none": np.ones(T), "O1 volatility scaling": scale_vol(r), "O4 panic rule (I4.1)": scale_panic(panic_abs, T + WIN)[WIN:]}
        s2, x2 = scale_dd(r, cost_per_unit=cpu)
        ov["O2 drawdown-state de-gross"] = s2
        res = {}
        for label, s in ov.items():
            x = r if label == "none" else (x2 if label.startswith("O2") else apply(r, s, cpu))
            res[label] = x
            row = metrics(x, s, cpu, label, book)
            row["book_beta_to_market"] = beta
            rows.append(row)
            C.log_trial(reg, "I8.5", f"{book}__{label}", C.sharpe(x), tape="GTM seed 3", book=book, overlay=label)
            if label in ("O1 volatility scaling", "O2 drawdown-state de-gross", "O4 panic rule (I4.1)"):
                nulls.append({"book": book, "overlay": label, **null_test(r, s, cpu, rng)})
        if book.startswith("A"):
            # tail hedge on the market factor (SIMULATED put spread), monthly blocks
            R = np.array([np.prod(1 + mk[j * 21:(j + 1) * 21]) - 1 for j in range(blocks)])
            pay = HEDGE_RATIO * np.minimum(np.maximum(K1 - R, 0.0), K1 - K2)
            fair = float(pay.mean())
            hrows = []
            for mult in (0.0, 0.5, 1.0, 1.5, 2.0):
                x = r.copy()
                for j in range(blocks):
                    x[j * 21] -= mult * fair                          # premium paid on the first day of the month
                    x[(j + 1) * 21 - 1] += pay[j]                     # payoff arrives on the last day
                if mult == 0.0:
                    continue
                t = C.tear(x)
                hrows.append({"premium_multiple_of_break_even": mult, "premium_pct_of_book_per_year": 100 * mult * fair * 12, "net_sharpe": C.sharpe(x), "max_dd_pct": t["max_dd_pct"],
                              "crash_window_return_pct": 100 * float(np.prod(1 + x[CE[0] - WIN:CE[1] - WIN]) - 1), "cagr_pct": t["cagr_pct"], "longest_underwater_days": t["longest_underwater_days"]})
                C.log_trial(reg, "I8.5", f"A__O3 tail hedge at {mult}x", C.sharpe(x), tape="GTM seed 3", book=book, premium_multiple=mult)
            hedge = pd.DataFrame(hrows)
            hedge["break_even_premium_pct_of_book_per_year"] = 100 * fair * 12
            hedge["months_with_payoff"] = int((pay > 0).sum())
            hedge["months"] = blocks
            hedge["largest_monthly_payoff_pct"] = 100 * float(pay.max())
            hedge["market_worst_21d_block_pct"] = 100 * float(R.min())
            C.save_csv("ov_hedge", hedge, float_format="%.4f")
            timeline = {"eval_day": np.arange(T) + WIN, "day": np.arange(T), "book_return": r, "market": mk, "book_equity": np.cumprod(1 + r), "O1_exposure": ov["O1 volatility scaling"], "O1_equity": np.cumprod(1 + res["O1 volatility scaling"]),
                        "O2_exposure": ov["O2 drawdown-state de-gross"], "O2_equity": np.cumprod(1 + res["O2 drawdown-state de-gross"]), "O4_exposure": ov["O4 panic rule (I4.1)"],
                        "O4_equity": np.cumprod(1 + res["O4 panic rule (I4.1)"])}
            fired = np.flatnonzero(np.diff(np.concatenate([[1.0], ov["O2 drawdown-state de-gross"]])) < -1e-9)
            o2_fire_days = [int(d) for d in fired]
    tab = pd.DataFrame(rows)
    C.save_csv("ov_table", tab, float_format="%.4f")
    C.save_csv("ov_nulls", pd.DataFrame(nulls), float_format="%.4f")
    tl = pd.DataFrame(timeline)
    lo, hi = CE[0] - WIN - 40, CE[1] - WIN + 200
    C.save_csv("ov_crash_timeline", tl.iloc[lo:hi], float_format="%.5f")

    # ---- correlations in the crash
    inside = slice(CE[0], CE[1])
    Xe = X
    ci = np.corrcoef(Xe[inside], rowvar=False)
    outside_mask = np.ones(len(Xe), bool)
    outside_mask[inside] = False
    co = np.corrcoef(Xe[outside_mask], rowvar=False)
    iu = np.triu_indices(5, 1)
    pairs = {f"{A.LABEL[A.BENCH[i]]} / {A.LABEL[A.BENCH[j]]}": (round(float(co[i, j]), 2), round(float(ci[i, j]), 2)) for i, j in zip(*iu)}
    S_all = C.cov_sample(Xe)
    sdv = np.sqrt(np.diag(S_all))
    stress = {}
    for book, d in B.items():
        w = d["targets"].mean(axis=0)
        v0 = float(np.sqrt(w @ S_all @ w) * np.sqrt(252))
        Rs = np.full((5, 5), 0.9)
        np.fill_diagonal(Rs, 1.0)
        vs = float(np.sqrt(w @ (np.outer(sdv, sdv) * Rs) @ w) * np.sqrt(252))
        stress[book] = {"avg_weights": {A.LABEL[b]: round(float(w[i]), 3) for i, b in enumerate(A.BENCH)}, "vol_pct_normal": 100 * v0, "vol_pct_correlations_0.9": 100 * vs, "ratio": vs / v0}
    # the equity-market stress is a LONG exposure stress: the same stress with the winners-only sign structure is not meaningful, so the ratio is the lesson
    corr = {"avg_pairwise_correlation_outside_crash": float(co[iu].mean()), "avg_pairwise_correlation_inside_crash_window_45d": float(ci[iu].mean()), "pairs_outside_inside": pairs,
            "crash_window_days": CE[1] - CE[0], "stress_correlation_to_0.9": stress,
            "five_strategy_set_effective_bets_outside_crash": C.enb_set(Xe[outside_mask]), "five_strategy_set_effective_bets_inside_crash": C.enb_set(Xe[inside]),
            "market_crash_window_return_pct": 100 * float(np.prod(1 + g.mkt[C.CRASH_START:C.CRASH_END]) - 1)}
    C.save_json("ov_correlation", corr)

    # ---- the snap-back world for the winners-only book (lesson I4.1's simulated extension)
    import i4_common as C4
    from factory import FactoryConfig, evaluate, momentum_120_5, panel_from_gtm
    cfg = FactoryConfig(cost_mult=1.0)
    gs = C4.snapback_world(g, spread=0.5)
    mom_snap = evaluate(momentum_120_5(), cfg, data=panel_from_gtm(gs)).net_returns
    Xs = X.copy()
    Xs[:, A.BENCH.index("momentum")] = mom_snap
    d = B["B winners-only"]
    net_s, targets_s, days_s, _ = A.walk(Xs, costs, lambda R: A.target("status-gated", R))
    rs = net_s[WIN:]
    mks = gs.mkt[START + WIN:]
    cpu = d["G"] * HS / 1e4
    w0, w1 = 1129 - WIN, 1189 - WIN                               # the 60-day rebound window (absolute days 1381-1440)
    srows = []
    for world, r in (("base world", d["r"]), ("snap-back world (assumed)", rs)):
        s_o1, (s_o2, x_o2) = scale_vol(r), scale_dd(r, cost_per_unit=cpu)
        mkt_abs = g.mkt if world == "base world" else gs.mkt
        s_o4 = scale_panic(mkt_abs, T + WIN)[WIN:]
        for label, s, x in (("none", np.ones(T), r), ("O1 volatility scaling", s_o1, apply(r, s_o1, cpu)), ("O2 drawdown-state de-gross", s_o2, x_o2), ("O4 panic rule (I4.1)", s_o4, apply(r, s_o4, cpu))):
            t = C.tear(x)
            srows.append({"world": world, "overlay": label, "rebound_window_60d_return_pct": 100 * float(np.prod(1 + x[w0:w1]) - 1), "market_in_window_pct": 100 * float(np.prod(1 + (mk if world == "base world" else mks)[w0:w1]) - 1),
                          "net_sharpe": C.sharpe(x), "max_dd_pct": t["max_dd_pct"]})
            C.log_trial(reg, "I8.5", f"B snapback test__{world}__{label}", C.sharpe(x), tape="GTM seed 3 (snap-back world: assumed extension)", world=world, overlay=label)
    C.save_csv("ov_snapback", pd.DataFrame(srows), float_format="%.4f")

    var = json.load(open(os.path.join(C.L1, "var_tails.json")))
    sizing = json.load(open(os.path.join(C.L1, "sizing.json")))["vol_targeting"]["market_long_only"]
    C.save_json("ov_summary", {"crash_window_absolute_days": [C.CRASH_START, C.CRASH_END], "crash_window_eval_days": list(C.CRASH_EVAL), "book_estimation_window_days": WIN,
                               "var_recap_L1": var, "market_vol_target_recap_L1": {"raw": sizing["raw"], "vol_targeted_10pct": sizing["vol_targeted_10pct"]},
                               "O2_fire_days_book_A_eval_coordinates_after_estimation_window": o2_fire_days, "avg_gross_exposure_x": {k: v["G"] for k, v in B.items()},
                               "cost_per_unit_of_exposure_change_bps": {k: v["G"] * HS for k, v in B.items()}, "hedge_ratio": HEDGE_RATIO, "put_spread_strikes": [K1, K2]})
    ok, msg = reg.verify()
    assert ok, msg
    pd.set_option("display.width", 270, "display.max_columns", 40)
    print(tab.round(3).to_string(index=False))
    print(pd.DataFrame(nulls).round(2).to_string(index=False))
    print(hedge.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in corr.items() if k != "pairs_outside_inside"}, indent=1, default=float)[:1800])
    print(pd.DataFrame(srows).round(2).to_string(index=False))
    print("O2 fire days", o2_fire_days[:12], "registry:", msg, reg.anchor())


if __name__ == "__main__":
    main()
