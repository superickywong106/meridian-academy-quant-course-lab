"""A3.5 - Timing overlays on alpha books: when (rarely) they pay.  E4.5 found the market-volatility dial is a null result; here it meets the ensemble book.

Run (numpy + pandas; about 1 minute, deterministic):
    python3 course_lab/experiments/a3_5_overlays.py

Book: the volatility-budgeted ensemble of a3_3_budgets.py (mom 6% / trend 3% / mkt 3% volatility budgets, multipliers set every 21 days). 'Equal capital' is the pain-point
baseline (1/3 of NAV in each unit sleeve, no budget).
Overlays (pre-registered; every one halves exposure when its state is ON, the state at the close of t sizes day t+1; entering above the expanding 80th percentile of its own past,
leaving below the 60th, the E4.5 rule):
  market_vol_dial   state = 20-day volatility of the market (g.mkt) - the E4.5 dial
  own_vol_dial      state = 20-day volatility of the sleeve's own unit book
  corr_state        state = implied average pairwise correlation of the stocks, rho = vol20(market)^2 / (average single-name vol20)^2   (a proxy; high = everything moves together)
Targets: alpha (mom only), beta (trend + mkt), book (all three).  Overlay trading cost: |change in the sleeve's multiplier| x average gross exposure x 18.9 bps.
Nulls: the flat null (constant exposure = the overlay's average), and 2,000 shifted-label overlays (the state sequence rotated by 252 days or more, seed 31).
CPCV (evalkit.CPCV, 12 groups, 3 test groups -> 55 paths, embargo 10 days): the setting of the market_vol_dial and of the own_vol_dial is CHOSEN IN TRAINING from the 9 E4.5 settings (entry percentile 70/80/90 x stress
exposure 0.5/0.25/0), the chosen setting's returns on the test groups are assembled into paths, and the overlay-on path Sharpe is compared with the overlay-off path Sharpe built from the same splits.
Pass rule fixed in advance: the 5th percentile of (overlay-on minus overlay-off) path Sharpe must be above zero.
Limit view: A2.2's book loss lines (yellow -2%, orange -3%, red -4% of NAV in a day) counted with and without the overlay on both books.
Outputs (course_lab/outputs/L3/a3/)
  ovl_table.csv         overlay x target: net Sharpe, vol, max drawdown, average exposure, flips per year, cost, shifted-label share, verdict
  ovl_cpcv.csv          per target: overlay-on vs overlay-off path Sharpe (mean, 5th percentile) and the difference
  ovl_limits.csv        days beyond each A2.2 loss line, equal capital vs budgeted, overlay off and on
  ovl_crash.csv         Y05 crash window return, overlay off/on, per book
  ovl_summary.json;  trials_a3_5.jsonl (fixed clock)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402
import a3_3_budgets as B  # noqa: E402
from evalkit import CPCV  # noqa: E402


def vol20(x):
    return pd.Series(x).rolling(20).std().to_numpy() * np.sqrt(252)


def states(vol, enter_q=0.8, exit_q=0.6, min_hist=120):
    T = len(vol)
    st = np.zeros(T, dtype=bool)
    valid = np.flatnonzero(~np.isnan(vol))
    f = valid[0]
    for t in range(f + min_hist, T):
        past = vol[f:t]
        hi, lo = np.quantile(past, [enter_q, exit_q])
        st[t] = vol[t] > hi or (st[t - 1] and vol[t] > lo)
    return st


def book_net(R, m, E, cb):
    """Daily net return: sleeve k earns (m*E)[t-1] * R[t]; cost on the change of the held multiplier."""
    M = m * E
    held = np.vstack([np.zeros((1, R.shape[1])), M[:-1]])
    dm = np.abs(np.diff(np.vstack([np.zeros((1, R.shape[1])), held]), axis=0))
    return (held * R).sum(axis=1) - (dm * cb).sum(axis=1)


def main() -> None:
    w = C.world()
    g = w.g
    reg = C.fresh_registry("a3_5")
    R = w.sleeve_returns(full=True).to_numpy()
    T = len(R)
    names = list(B.BUDGET)
    cb = np.array([w.realloc_cost_bps()[k] for k in names]) / 1e4
    m_b, _ = B.multipliers(R, 21)
    m_eq = np.tile(np.array([1 / 3, 1 / 3, 1 / 3]), (T, 1))
    mk_full = g.mkt
    # states
    st_mkt = states(vol20(mk_full))
    st_own = [states(vol20(R[:, j])) for j in range(3)]
    nm_vol = np.nanmean(pd.DataFrame(np.where(np.isfinite(g.r), g.r, np.nan)).rolling(20, min_periods=15).std().to_numpy(), axis=1) * np.sqrt(252)
    rho = (vol20(mk_full) ** 2) / (nm_vol ** 2)
    st_corr = states(rho)
    cols = {"alpha": [0], "beta": [1, 2], "book": [0, 1, 2]}
    OVL = {"market_vol_dial": lambda j: st_mkt, "own_vol_dial": lambda j: st_own[j], "corr_state": lambda j: st_corr}

    def expo(name, tgt, stress=0.5, flat=None, shift=0):
        E = np.ones((T, 3))
        for j in cols[tgt]:
            s = OVL[name](j)
            if shift:
                s = np.roll(s, shift)
            E[:, j] = np.where(s, stress, 1.0)
        if flat is not None:
            E = np.ones((T, 3))
            E[:, cols[tgt]] = flat
        return E

    rows, summ = [], {}
    rng = np.random.default_rng(31)
    shifts = rng.integers(252, T - 252, size=2000)
    for tgt in cols:
        base = book_net(R, m_b, np.ones((T, 3)), cb)[START:]
        for name in OVL:
            E = expo(name, tgt)
            net = book_net(R, m_b, E, cb)[START:]
            avg = float(E[START:, cols[tgt]].mean())
            flat = book_net(R, m_b, expo(name, tgt, flat=avg), cb)[START:]
            sh = np.array([C.sharpe(book_net(R, m_b, expo(name, tgt, shift=int(k)), cb)[START:]) for k in shifts[:2000:4]])      # 500 rotations
            dd_sh = np.array([C.qk.max_drawdown(book_net(R, m_b, expo(name, tgt, shift=int(k)), cb)[START:]) for k in shifts[:2000:4]])
            flips = float(np.abs(np.diff(E[START:, cols[tgt][0]])).astype(bool).sum() / (3024 / 252))
            dmx = np.abs(np.diff(np.vstack([np.zeros((1, 3)), np.vstack([np.zeros((1, 3)), (m_b * E)[:-1]])]), axis=0))
            cost_pct = float((dmx[START:] * cb).sum(axis=1).mean() * 252 * 100) - float((np.abs(np.diff(np.vstack([np.zeros((1, 3)), np.vstack([np.zeros((1, 3)), m_b[:-1]])]), axis=0))[START:] * cb).sum(axis=1).mean() * 252 * 100)
            rows.append({"target": tgt, "overlay": name, "overlay_off_sharpe": C.sharpe(base), "net_sharpe": C.sharpe(net), "flat_null_sharpe": C.sharpe(flat), "vol_pct": net.std(ddof=1) * 15.8745 * 100,
                         "overlay_off_vol_pct": base.std(ddof=1) * 15.8745 * 100, "max_dd_pct": C.qk.max_drawdown(net) * 100, "overlay_off_max_dd_pct": C.qk.max_drawdown(base) * 100,
                         "flat_null_max_dd_pct": C.qk.max_drawdown(flat) * 100, "avg_exposure": avg, "flips_per_year": flips, "extra_cost_pct_per_year": cost_pct,
                         "state_on_share_pct": float(OVL[name](cols[tgt][0])[START:].mean() * 100),
                         "shifted_share_sharpe_at_least": float((sh >= C.sharpe(net)).mean() * 100), "shifted_share_maxdd_at_least": float((dd_sh >= C.qk.max_drawdown(net)).mean() * 100),
                         "shifted_sharpe_p05": float(np.percentile(sh, 5)), "shifted_sharpe_p95": float(np.percentile(sh, 95))})
            C.log_trial(reg, "A3.5", f"{name}_{tgt}", C.sharpe(net), role="overlay")
    tab = pd.DataFrame(rows)
    C.save_csv("ovl_table", tab.round(4))

    # CPCV: setting chosen in training
    grid = [(q, s) for q in (0.7, 0.8, 0.9) for s in (0.5, 0.25, 0.0)]
    vm = vol20(mk_full)
    st_g = {("market_vol_dial", q, j): states(vm, q, q - 0.2) for q in (0.7, 0.8, 0.9) for j in range(3)}
    for q in (0.7, 0.8, 0.9):
        for j in range(3):
            st_g[("own_vol_dial", q, j)] = states(vol20(R[:, j]), q, q - 0.2)
    n = T - START
    t0 = np.arange(n)
    cv = CPCV(t0, t0 + 1, n_groups=12, k_test=3, embargo=10)
    cp_rows = []
    from collections import Counter
    for ovn in ("market_vol_dial", "own_vol_dial"):
      for tgt in cols:
        ser = {}
        for (q, s_) in grid:
            E = np.ones((T, 3))
            for j in cols[tgt]:
                E[:, j] = np.where(st_g[(ovn, q, j)], s_, 1.0)
            ser[(q, s_)] = book_net(R, m_b, E, cb)[START:]
            C.log_trial(reg, "A3.5", f"grid_{ovn}_{tgt}_{q}_{s_}", C.sharpe(ser[(q, s_)]), role="cpcv grid")
        off = book_net(R, m_b, np.ones((T, 3)), cb)[START:]
        oos_on, oos_off, chosen = [], [], []
        for sp in cv.splits:
            best = max(grid, key=lambda k: C.sharpe(ser[k][sp.train]))
            chosen.append(best)
            oos_on.append(ser[best][sp.test])
            oos_off.append(off[sp.test])
        P_on, P_off = cv.assemble(oos_on), cv.assemble(oos_off)
        s_on = np.array([C.sharpe(p) for p in P_on])
        s_off = np.array([C.sharpe(p) for p in P_off])
        d = s_on - s_off
        top = Counter(chosen).most_common(1)[0]   # ((entry, exposure), count)
        cp_rows.append({"overlay": ovn, "target": tgt, "paths": cv.n_paths, "on_path_sharpe_mean": s_on.mean(), "on_path_sharpe_p05": np.percentile(s_on, 5), "off_path_sharpe_mean": s_off.mean(), "diff_mean": d.mean(),
                        "diff_p05": np.percentile(d, 5), "diff_p95": np.percentile(d, 95), "paths_where_overlay_wins_pct": float((d > 0).mean() * 100), "most_chosen_setting": f"enter {top[0][0]}, stress exposure {top[0][1]}", "times_most_chosen": top[1],
                        "passes_rule": bool(np.percentile(d, 5) > 0)})
    cp = pd.DataFrame(cp_rows)
    C.save_csv("ovl_cpcv", cp.round(4))

    # limits view and crash window: equal capital vs budgeted book
    lim_rows, crash_rows = [], []
    for bk, m in (("equal capital", m_eq), ("volatility-budgeted", m_b)):
        for on in (False, True):
            E = np.ones((T, 3))
            if on:
                E = np.where(st_mkt[:, None], 0.5, 1.0) * np.ones((T, 3))
            net = book_net(R, m, E, cb)
            x = net[START:]
            lim_rows.append({"book": bk, "overlay": "market_vol_dial on all sleeves" if on else "off", "days_below_minus_2pct": int((x <= -0.02).sum()), "days_below_minus_3pct": int((x <= -0.03).sum()),
                             "days_below_minus_4pct": int((x <= -0.04).sum()), "worst_day_pct": float(x.min() * 100), "max_dd_pct": C.qk.max_drawdown(x) * 100, "net_sharpe": C.sharpe(x)})
            crash_rows.append({"book": bk, "overlay": "on" if on else "off", "crash_window_return_pct": float(np.prod(1 + net[C.CRASH[0]:C.CRASH[1]]) * 100 - 100),
                               "dial_on_at_first_crash_day": bool(st_mkt[C.CRASH[0] - 1])})
    C.save_csv("ovl_limits", pd.DataFrame(lim_rows).round(4))
    C.save_csv("ovl_crash", pd.DataFrame(crash_rows).round(4))
    ok, msg = reg.verify()
    C.save_json("ovl_summary", {"table": tab.round(4).to_dict("records"), "cpcv": cp.round(4).to_dict("records"), "limits": lim_rows, "crash": crash_rows, "dial_on_share_pct": float(st_mkt[START:].mean() * 100),
                                "registry": {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}})
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.round(3).to_string()); print(cp.round(3).to_string()); print(pd.DataFrame(lim_rows).round(3).to_string()); print(pd.DataFrame(crash_rows).round(3).to_string()); print(msg)


if __name__ == "__main__":
    main()
