"""E9 experiment (lessons E9.1-E9.5): machine learning on the Ground-Truth Market, graded against the planted truth.

Run (Python 3.12; about 5 minutes on 4 vCPUs):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy \
        --with statsmodels --with lightgbm python course_lab/experiments/e9_ml.py
Writes under course_lab/outputs/L1/e9/ :
  e9_setup.json         the problem definition, the planted-truth ceiling (oracle), the hand-written rule baselines,
                        the truncation test that proves the features are point-in-time
  e9_1_targets.json     E9.1  ML-shaped or not: next-week VOLATILITY (forecastable) vs next-week RETURN (almost not);
                        four label definitions for the same model; an index-direction classifier vs its base rate
  e9_2_leakage.json     E9.2  five leakage pairings: full-sample scaler, shared-day label, centered window,
                        dropna-on-label (survivorship by label), shuffled-fold index result (re-read from ml_shuffle_leak.json)
  e9_3_linear.json      E9.3  ridge, sector-neutral ridge, logistic (calibration), a small neural net; Fama-MacBeth slopes
  e9_4_trees.json       E9.4  LightGBM complexity ladder (in-sample vs out-of-sample), early stopping, a deep tree,
                        importance + SHAP-style contributions, the pure-noise column, a correlated duplicate feature
  e9_5_economics.json   E9.5  accuracy vs net Sharpe; edge vs cost per unit traded; three ways to turn scores into positions;
                        break-even accuracy; the index-level "always up" base rate
  e9_models_table.csv, e9_tree_ladder.csv, e9_calibration.csv, e9_importance.csv, e9_leak_bars.csv,
  e9_positions_table.csv, e9_curves_monthly.csv   chart series

THE PROBLEM (all models, all lessons)
  * Rows: every stock that is eligible at a decision day t = 130, 135, 140, ... (every 5th day; eligible = listed >= 130 days,
    point-in-time, delisted names included until their last trade).
  * Features (all known at close t; cross-sectionally z-scored on that date and clipped at +-3):
        mom   return from t-125 to t-5          rev   return from t-5 to t
        vol   20-day realised volatility        size  log market cap
        noise a pure N(0,1) column (seeded), used only as a debugging probe in E9.4
  * Label: the return you could actually earn: next OPEN (t+1) to the open a week later (t+6), same stock only, and a stock that
    delists in between keeps its delisting return and then sits in cash (NaN -> 0, exactly as gtm.pnl_from_weights accounts it).
    Never dropna() on the label.
  * Walk-forward: train on every week up to the start of a test year minus a 10-day gap (label window), predict that year,
    then roll forward. Test years Y03..Y12 (days 756..3275 = 10 years); Y00..Y02 are the first training window.
  * Positions: weekly rebalance, long the top decile of the score, short the bottom decile (strategies.decile_long_short, gross 2.0),
    traded at the next open with the GTM half-spread cost model (gtm.pnl_from_weights, "t+1_open"). All Sharpe ratios below use
    the 10 test years only, and the hand-written rules are re-scored on the same window.
  * Truth: g.true_mom and g.true_rev are the planted signals. oracle alpha = k_mom*true_mom - k_rev*true_rev (the expected
    idiosyncratic return the simulator itself used). Nothing else in the market is predictable by design.
Deterministic: seeded numpy and LightGBM (deterministic=True, one fixed thread count), seed 3 market, evaluation from index 252
(the first test year starts at 756 = START + 2 years of extra training history).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

warnings.filterwarnings("ignore")
OUT = LAB / "outputs" / "L1" / "e9"
OUT.mkdir(parents=True, exist_ok=True)

START = 252                 # course convention: evaluation years Y01.. start here
OOS0 = 756                  # first test day (Y03); Y00-Y02 are training history
GAP = 10                    # days dropped between the end of training and the start of a test year (label window + margin)
STEP = 5                    # weekly decisions
DEC_FIRST = 130             # first day a stock can be eligible (age >= 130)
K_MOM, K_REV = 0.0020, 0.0100
N_JOBS = 4
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def save_json(name: str, obj) -> None:
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> None:
    df.to_csv(OUT / name, index=index, float_format="%.5f")


# ---------------------------------------------------------------------------
# 1. The panel: features, labels, rows
# ---------------------------------------------------------------------------
def lag(a: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


def lead(a: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    if k == 0:
        return a.astype(float)
    out = np.full(a.shape, fill, dtype=float)
    out[:-k] = a[k:]
    return out


def adj_index(r: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Same formula as gtm.GTM.adjusted_index, but on plain arrays so we can truncate the data."""
    c = np.cumsum(np.log1p(np.nan_to_num(r)), axis=0)
    base = pd.DataFrame(np.where(age == 0, c, np.nan)).ffill().to_numpy()
    return np.exp(c - base)


def raw_features(r: np.ndarray, cap_bn: np.ndarray, age: np.ndarray, centered_rev: bool = False) -> dict:
    """The honest features (trailing windows only). centered_rev=True is the classic pandas bug: rolling(5, center=True)."""
    idx = adj_index(r, age)
    mom = lag(idx, 5) / lag(idx, 125) - 1                       # t-125 -> t-5
    if centered_rev:
        rev = pd.DataFrame(np.nan_to_num(r)).rolling(5, center=True).sum().to_numpy()   # t-2 .. t+2  (2 FUTURE days)
    else:
        rev = idx / lag(idx, 5) - 1                             # t-5 -> t
    vol = pd.DataFrame(r).rolling(20).std().to_numpy()
    vol60 = pd.DataFrame(r).rolling(60).std().to_numpy()
    return {"mom": mom, "rev": rev, "vol": vol, "vol60": vol60, "size": np.log(cap_bn)}


g = gtm.generate()
T, N = g.r.shape
pit = (g.sid >= 0) & (g.age >= 1)
elig = pit & (g.age >= DEC_FIRST)
dec = np.arange(DEC_FIRST, T - 7, STEP)                         # decision days (all multiples of 5)
D = len(dec)
log(f"market generated: {T} days x {N} slots; {D} weekly decision days")

# integrity: my adj_index equals the GTM's
assert np.allclose(adj_index(g.r, g.age), g.adjusted_index(), equal_nan=True)

F = raw_features(g.r, g.cap_bn, g.age)
rng = np.random.default_rng(3)
noise_dense = rng.standard_normal((T, N))

# --- label: open(t+1) -> open(t+6), same stock only, NaN -> 0 (delisted = cash) ---
def sid_lead(k: int) -> np.ndarray:
    if k == 0:
        return g.sid.copy()
    out = np.full((T, N), -2)
    out[:-k] = g.sid[k:]
    return out


def fwd_window(parts: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Compound the returns arr[t+k] for the listed (k, arr), counting a day only if the slot still holds the same stock."""
    acc = np.zeros((T, N))
    for k, arr in parts:
        same = sid_lead(k) == g.sid
        acc += np.where(same, np.log1p(np.nan_to_num(lead(arr, k, 0.0))), 0.0)
    return np.expm1(acc)


LAB_HONEST = fwd_window([(1, g.r_id), (2, g.r), (3, g.r), (4, g.r), (5, g.r), (6, g.r_on)])        # open t+1 -> open t+6
LAB_SHARED = fwd_window([(0, g.r), (1, g.r), (2, g.r), (3, g.r), (4, g.r)])                        # close t-1 -> close t+4 (shares day t)


def cs_z(dense: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score on each decision day (uses only that day's data), clipped at +-3. Returns D x N."""
    A = np.where(mask, dense[dec], np.nan)
    mu = np.nanmean(A, axis=1, keepdims=True)
    sd = np.nanstd(A, axis=1, keepdims=True)
    return np.clip((A - mu) / np.where(sd > 0, sd, np.nan), -3, 3)


def sector_demean(dense: np.ndarray, mask: np.ndarray) -> np.ndarray:
    A = np.where(mask, dense[dec], np.nan)
    out = A.copy()
    sec = g.sector[dec]
    for s in range(g.cfg.n_sectors):
        m = (sec == s) & np.isfinite(A)
        cnt = m.sum(1, keepdims=True)
        mean_s = np.where(cnt > 0, np.where(m, A, 0).sum(1, keepdims=True) / np.maximum(cnt, 1), 0)
        out = np.where(m, A - mean_s, out)
    return out


def full_mask() -> np.ndarray:
    ok = elig[dec].copy()
    for k in ("mom", "rev", "vol", "vol60", "size"):
        ok &= np.isfinite(F[k][dec])
    return ok


M = full_mask()
Z = {k: cs_z(F[k], M) for k in ("mom", "rev", "vol", "vol60", "size")}
Z["noise"] = cs_z(noise_dense, M)
d_idx, i_idx = np.nonzero(M)                                   # rows
rt = dec[d_idx]                                                # decision day of each row
n_rows = len(rt)
log(f"{n_rows:,} rows (stock-weeks)")

# neutral features: sector-demeaned and volatility-scaled, then z-scored
def neutral_feature(kind: str) -> np.ndarray:
    if kind == "rev":
        raw = sector_demean(F["rev"], M) / (np.where(M, F["vol"][dec], np.nan) * np.sqrt(5))
    else:
        raw = sector_demean(F["mom"], M) / (np.where(M, F["vol60"][dec], np.nan) * np.sqrt(120))
    mu = np.nanmean(raw, axis=1, keepdims=True)
    sd = np.nanstd(raw, axis=1, keepdims=True)
    return np.clip((raw - mu) / sd, -3, 3)


Zn = {"mom": neutral_feature("mom"), "rev": neutral_feature("rev")}
cols4 = ["mom", "rev", "vol", "size"]
X4 = np.column_stack([Z[k][d_idx, i_idx] for k in cols4])
X5 = np.column_stack([X4, Z["noise"][d_idx, i_idx]])
X4n = np.column_stack([np.nan_to_num(Zn["mom"][d_idx, i_idx]), np.nan_to_num(Zn["rev"][d_idx, i_idx]), X4[:, 2], X4[:, 3]])

y_raw = LAB_HONEST[rt, i_idx]
y_shared = LAB_SHARED[rt, i_idx]
df_y = pd.DataFrame({"d": d_idx, "y": y_raw, "ys": y_shared})
y_dm = (df_y.y - df_y.groupby("d").y.transform("mean")).to_numpy()
y_dm = np.clip(y_dm, -0.2, 0.2)                                # fixed constant, not fitted on data
ys_dm = np.clip((df_y.ys - df_y.groupby("d").ys.transform("mean")).to_numpy(), -0.2, 0.2)
y_rank = df_y.groupby("d").y.rank(pct=True).to_numpy() - 0.5
y_up = (df_y.y > df_y.groupby("d").y.transform("median")).astype(int).to_numpy()
y_pos = (y_raw > 0).astype(int)
alpha_dense = K_MOM * g.true_mom - K_REV * g.true_rev          # the planted expected idiosyncratic return (sigma units)
alpha_row = alpha_dense[rt, i_idx]

test_starts = list(range(OOS0, T - 7, 252))
OOS_ROWS = rt >= OOS0


# ---------------------------------------------------------------------------
# 2. Evaluation helpers
# ---------------------------------------------------------------------------
def to_dense(vals: np.ndarray, rows_mask: np.ndarray | None = None) -> np.ndarray:
    out = np.full((D, N), np.nan)
    if rows_mask is None:
        out[d_idx, i_idx] = vals
    else:
        out[d_idx[rows_mask], i_idx[rows_mask]] = vals[rows_mask]
    return out


def weekly_ic(pred: np.ndarray, y: np.ndarray, rows_mask: np.ndarray | None = None) -> np.ndarray:
    """Spearman rank correlation of prediction and outcome across stocks, one number per decision day (nan if < 50 pairs)."""
    P, Y = to_dense(pred, rows_mask), to_dense(y, rows_mask)
    valid = np.isfinite(P) & np.isfinite(Y)
    P, Y = np.where(valid, P, np.nan), np.where(valid, Y, np.nan)
    rp, ry = pd.DataFrame(P).rank(axis=1).to_numpy(), pd.DataFrame(Y).rank(axis=1).to_numpy()
    a = rp - np.nanmean(rp, axis=1, keepdims=True)
    b = ry - np.nanmean(ry, axis=1, keepdims=True)
    num = np.nansum(a * b, axis=1)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    ic = np.where(valid.sum(1) >= 50, num / np.where(den > 0, den, np.nan), np.nan)
    return ic


def ic_stats(ic: np.ndarray) -> dict:
    v = ic[np.isfinite(ic)]
    sd = v.std(ddof=1)
    return {"ic": round(float(v.mean()), 4), "ic_t": round(float(v.mean() / sd * np.sqrt(len(v))), 2), "icir_weekly": round(float(v.mean() / sd), 3),
            "n_weeks": int(len(v))}


def paired_t(ic_a: np.ndarray, ic_b: np.ndarray) -> float:
    ok = np.isfinite(ic_a) & np.isfinite(ic_b)
    d = ic_a[ok] - ic_b[ok]
    return round(float(d.mean() / d.std(ddof=1) * np.sqrt(len(d))), 2)


def accuracy(pred: np.ndarray, rows_mask: np.ndarray) -> dict:
    """Share of stock-weeks where 'score above that week's median' matches 'return above that week's median'."""
    P, Y = to_dense(pred, rows_mask), to_dense(y_raw, rows_mask)
    valid = np.isfinite(P) & np.isfinite(Y)
    P, Y = np.where(valid, P, np.nan), np.where(valid, Y, np.nan)
    hit = (P > np.nanmedian(P, axis=1, keepdims=True)) == (Y > np.nanmedian(Y, axis=1, keepdims=True))
    all_acc = float(hit[valid].mean())
    # accuracy on the names actually traded: top and bottom decile of the score
    rk = pd.DataFrame(P).rank(axis=1, pct=True).to_numpy()
    tr = valid & ((rk > 0.9) | (rk <= 0.1))
    return {"accuracy_vs_median_pct": round(100 * all_acc, 2), "accuracy_traded_deciles_pct": round(100 * float(hit[tr].mean()), 2)}


def score_matrix(pred: np.ndarray, rows_mask: np.ndarray | None = None) -> np.ndarray:
    sc = np.full((T, N), np.nan)
    if rows_mask is None:
        sc[rt, i_idx] = pred
    else:
        sc[rt[rows_mask], i_idx[rows_mask]] = pred[rows_mask]
    return sc


def decile_weights(sc: np.ndarray, frac: float = 0.1) -> np.ndarray:
    return S.decile_long_short(sc, elig, frac, STEP)


def rank_weights(sc: np.ndarray, gross: float = 2.0) -> np.ndarray:
    """Dollar-neutral, weights proportional to the centred rank of the score, rebalanced weekly."""
    w = np.zeros((T, N))
    last = np.zeros(N)
    for t in range(T):
        if t % STEP == 0:
            ok = elig[t] & np.isfinite(sc[t])
            last = np.zeros(N)
            if ok.sum() >= 20:
                rk = pd.Series(sc[t, ok]).rank(pct=True).to_numpy() - 0.5
                last[ok] = rk / np.abs(rk).sum() * gross
        else:
            last = np.where(elig[t], last, 0.0)
        w[t] = last
    return w


def buffered_weights(sc: np.ndarray, frac: float = 0.1, exit_frac: float = 0.2, gross: float = 2.0) -> np.ndarray:
    """Enter the top/bottom `frac`, keep a name until it drifts outside the top/bottom `exit_frac` (a no-trade band)."""
    w = np.zeros((T, N))
    last = np.zeros(N)
    held_long = np.zeros(N, bool)
    held_short = np.zeros(N, bool)
    for t in range(T):
        if t % STEP == 0:
            ok = elig[t] & np.isfinite(sc[t])
            n = int(ok.sum())
            last = np.zeros(N)
            if n >= 20:
                k = max(int(n * frac), 1)
                pct = np.full(N, np.nan)
                pct[ok] = pd.Series(sc[t, ok]).rank(pct=True).to_numpy()
                keep_l = held_long & ok & (pct >= 1 - exit_frac)
                keep_s = held_short & ok & (pct <= exit_frac)
                order = np.argsort(np.where(ok, sc[t], np.nan))          # ascending, nan last
                valid_order = order[:n]
                longs = list(np.nonzero(keep_l)[0])
                for i in valid_order[::-1]:
                    if len(longs) >= k:
                        break
                    if i not in longs and not keep_s[i]:
                        longs.append(i)
                shorts = list(np.nonzero(keep_s)[0])
                for i in valid_order:
                    if len(shorts) >= k:
                        break
                    if i not in shorts and i not in longs:
                        shorts.append(i)
                held_long = np.zeros(N, bool); held_long[longs] = True
                held_short = np.zeros(N, bool); held_short[shorts] = True
                last[longs] = (gross / 2) / len(longs)
                last[shorts] = -(gross / 2) / len(shorts)
        else:
            last = np.where(elig[t], last, 0.0)
        w[t] = last
    return w


def econ(w: np.ndarray, execution: str = "t+1_open") -> dict:
    p = gtm.pnl_from_weights(g, w, execution)
    p2 = gtm.pnl_from_weights(g, w, execution, cost_mult=2.0)
    sg, sn, s2 = (gtm.stats(p["gross"], start=OOS0), gtm.stats(p["net"], start=OOS0), gtm.stats(p2["net"], start=OOS0))
    turn = float(p["turnover"][OOS0:].mean() * 252)
    g_ann = float(p["gross"][OOS0:].mean() * 252)
    c_ann = float(p["cost"][OOS0:].mean() * 252)
    return {"gross_sharpe": sg["sharpe"], "net_sharpe": sn["sharpe"], "net_sharpe_2x_costs": s2["sharpe"],
            "net_cagr_pct": sn["cagr_pct"], "net_max_dd_pct": sn["max_dd_pct"], "turnover_x_per_year": round(turn, 1),
            "edge_bps_per_unit_traded": round(1e4 * g_ann / turn, 1) if turn > 0 else None,
            "cost_bps_per_unit_traded": round(1e4 * c_ann / turn, 1) if turn > 0 else None,
            "break_even_cost_multiple": round(g_ann / c_ann, 2) if c_ann > 0 else None,
            "_pnl": p}


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def walk(fit_predict, X: np.ndarray, y: np.ndarray, with_insample: bool = False):
    """Expanding-window walk-forward. fit_predict(Xtr, ytr, Xte, rows_tr_mask, rows_te_mask) -> (pred_te, [pred_tr])."""
    pred = np.full(n_rows, np.nan)
    ins = np.full(n_rows, np.nan)
    for t0 in test_starts:
        tr = rt <= t0 - GAP
        te = (rt >= t0) & (rt < t0 + 252)
        out = fit_predict(X[tr], y[tr], X[te], tr, te)
        if with_insample:
            pred[te], ins[tr] = out[0], out[1]
        else:
            pred[te] = out if not isinstance(out, tuple) else out[0]
    return (pred, ins) if with_insample else pred


def ridge_fp(alpha=100.0):
    from sklearn.linear_model import Ridge

    def fp(Xtr, ytr, Xte, tr, te):
        return Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xte)
    return fp


def full_eval(name: str, pred: np.ndarray, with_pnl: bool = True) -> dict:
    rows = np.isfinite(pred) & OOS_ROWS
    ic = weekly_ic(pred, y_raw, rows)
    truth = weekly_ic(pred, alpha_row, rows)
    out = {"model": name, **ic_stats(ic), "truth_alignment": round(float(np.nanmean(truth)), 3), **accuracy(pred, rows)}
    if with_pnl:
        out.update(econ(decile_weights(score_matrix(pred, rows))))
    return out, ic, rows


# ---------------------------------------------------------------------------
# 3. Setup: the planted-truth ceiling, the rules, the truncation test
# ---------------------------------------------------------------------------
log("setup: oracle, rules, truncation test")
setup: dict = {}
rows_oos = OOS_ROWS
ic_oracle = weekly_ic(alpha_row, y_raw, rows_oos)
ic_tmom = weekly_ic(g.true_mom[rt, i_idx], y_raw, rows_oos)
ic_trev = weekly_ic(-g.true_rev[rt, i_idx], y_raw, rows_oos)
pear_oracle = float(np.corrcoef(alpha_row[rows_oos], y_dm[rows_oos])[0, 1])
r2_oracle = pear_oracle ** 2

# hand-written rules score the RAW feature (no clipping: clipped z-scores tie in the tails and would change which names a decile picks)
RULE = {"rule_momentum": F["mom"][rt, i_idx], "rule_reversal": -F["rev"][rt, i_idx],
        "rule_low_vol_artifact": -F["vol"][rt, i_idx], "rule_size_artifact": F["size"][rt, i_idx]}
rules = {}
for nm, sc in [*RULE.items(), ("noise_column", X5[:, 4]), ("oracle_planted_alpha", alpha_row)]:
    ev, ic, rows = full_eval(nm, np.where(rows_oos, sc, np.nan))
    rules[nm] = strip(ev)
    if nm in ("rule_momentum", "rule_reversal"):
        rules[nm]["_ic_series"] = ic
_orc = np.where(rows_oos, alpha_row, np.nan)
_orc_sc = score_matrix(_orc, np.isfinite(_orc))
setup["oracle_positions"] = {"decile": strip(econ(decile_weights(_orc_sc))), "rank_weighted": strip(econ(rank_weights(_orc_sc))), "no_trade_band": strip(econ(buffered_weights(_orc_sc)))}
setup["rules_and_oracle"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in rules.items()}
# full-sample reference for the momentum rule (Y01..Y12, every decision day to the end of the sample) so the lessons tie back to E5-E7
sc_ref = np.full((T, N), np.nan)
for t_ in range(DEC_FIRST, T, STEP):
    sc_ref[t_] = np.where(elig[t_] & np.isfinite(F["mom"][t_]), F["mom"][t_], np.nan)
p_ref = gtm.pnl_from_weights(g, decile_weights(sc_ref), "t+1_open")
setup["rule_momentum_y01_y12_check"] = {"gross_sharpe": gtm.stats(p_ref["gross"], start=START)["sharpe"], "net_sharpe": gtm.stats(p_ref["net"], start=START)["sharpe"],
                                       "note": "equals outputs/L1/real_edge_momentum.json (gross 1.32 / net 0.54): same rule, same window. The ML tables below score only decision days that have a full label window (up to day 3268), so their rule row covers Y03-Y12."}
# truncation test: features at day t must not change when the future is deleted
def trunc_test(centered: bool) -> int:
    """Number of (stock, feature, cut) cells whose value changes when the data after day t is deleted. 0 = no look-ahead."""
    changed = 0
    full = raw_features(g.r, g.cap_bn, g.age, centered_rev=centered)
    for cut in (800, 1500, 2600):
        part = raw_features(g.r[:cut + 1], g.cap_bn[:cut + 1], g.age[:cut + 1], centered_rev=centered)
        for k in ("mom", "rev", "vol", "size"):
            a, b = full[k][cut], part[k][cut]
            same = (np.isfinite(a) == np.isfinite(b)) & (~np.isfinite(a) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) < 1e-12))
            changed += int((~same).sum())
    return changed


setup["truncation_test"] = {"honest_features_cells_changed": trunc_test(False), "centered_rev_cells_changed": trunc_test(True),
                            "cells_checked_per_feature": 3 * N,
                            "note": "features recomputed from data cut at day t (t = 800, 1500, 2600) vs full data; 0 changed cells means the future is not used"}
# how fast does each feature rewrite itself? week-to-week rank correlation of the same stock's feature (turnover starts here)
def persistence(dense_z: np.ndarray) -> float:
    cors = []
    for d in range(D - 1):
        same = (g.sid[dec[d]] == g.sid[dec[d + 1]]) & np.isfinite(dense_z[d]) & np.isfinite(dense_z[d + 1])
        if same.sum() >= 50:
            a = pd.Series(dense_z[d][same]).rank().to_numpy()
            b = pd.Series(dense_z[d + 1][same]).rank().to_numpy()
            cors.append(np.corrcoef(a, b)[0, 1])
    return round(float(np.mean(cors)), 3)


setup["feature_persistence_weekly_rank_corr"] = {k: persistence(Z[k]) for k in ("mom", "rev", "vol", "size")}
setup["problem"] = {"rows_stock_weeks": int(n_rows), "decision_days": int(D), "oos_weeks": int(len(np.unique(rt[rows_oos]))),
                    "avg_eligible_stocks_per_week": round(float(M.sum(1).mean()), 1),
                    "oos_window": "days 756-3275 (Y03-Y12, 10 years)", "label": "open(t+1) -> open(t+6), same stock, delisting return kept, NaN -> 0",
                    "features": ["mom (t-125 -> t-5)", "rev (t-5 -> t)", "vol (20d)", "size (log cap)", "noise (probe)"],
                    "gap_days": GAP, "retrain": "every 252 days, expanding window"}
setup["ceiling"] = {"oracle_rank_ic": ic_stats(ic_oracle), "true_mom_rank_ic": ic_stats(ic_tmom), "true_rev_rank_ic": ic_stats(ic_trev),
                    "oracle_pearson_ic": round(pear_oracle, 4), "oracle_r2_pct": round(100 * r2_oracle, 4),
                    "fundamental_law_math": {"breadth_stock_weeks_per_year": int(round(M.sum(1).mean() * 52)),
                                             "sqrt_breadth": round(float(np.sqrt(M.sum(1).mean() * 52)), 1),
                                             "ic_x_sqrt_breadth": round(float(ic_stats(ic_oracle)["ic"] * np.sqrt(M.sum(1).mean() * 52)), 2)}}
save_json("e9_setup.json", setup)
log(f"oracle rank IC {setup['ceiling']['oracle_rank_ic']}; truncation test {setup['truncation_test']}")

# ---------------------------------------------------------------------------
# 4. Fit the main honest models once (reused by E9.1, E9.3, E9.4, E9.5)
# ---------------------------------------------------------------------------
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402
import lightgbm as lgb  # noqa: E402
import sklearn, scipy  # noqa: E402

models: dict[str, np.ndarray] = {}
log("fitting ridge / logistic / mlp")
models["ridge"] = walk(ridge_fp(), X4, y_dm)
models["ridge_neutral"] = walk(ridge_fp(), X4n, y_dm)
SLOW = [0, 2, 3]                                                # mom, vol, size: the features that do not rewrite themselves every week
models["ridge_slow_features"] = walk(ridge_fp(), X4[:, SLOW], y_dm)


def logit_fp(Xtr, ytr, Xte, tr, te):
    return LogisticRegression(C=1.0, max_iter=200).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


models["logistic"] = walk(logit_fp, X4, y_up)


def mlp_fp(Xtr, ytr, Xte, tr, te):
    m = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=4096, max_iter=12, learning_rate_init=1e-3, random_state=3)
    return m.fit(Xtr, ytr * 20).predict(Xte)


models["mlp_32_16"] = walk(mlp_fp, X4, y_dm)                    # same four features as the plain ridge
models["mlp_32_16_cleaned"] = walk(mlp_fp, X4n, y_dm)           # same cleaned features as ridge_neutral
log("mlp done")

# --------------------------------------------------------------------------------------------
# E9.3 (linear) -- built first because the main table needs it
# --------------------------------------------------------------------------------------------
def fama_macbeth(Xm: np.ndarray, y: np.ndarray, rows: np.ndarray) -> dict:
    slopes = []
    for d in np.unique(d_idx[rows]):
        m = rows & (d_idx == d)
        if m.sum() < 100:
            continue
        A = np.column_stack([np.ones(m.sum()), Xm[m]])
        beta = np.linalg.lstsq(A, y[m], rcond=None)[0]
        slopes.append(beta[1:])
    s = np.array(slopes)
    return {"mean_bps_per_1sd": [round(float(v) * 1e4, 2) for v in s.mean(0)],
            "t_stat": [round(float(v), 2) for v in s.mean(0) / s.std(0, ddof=1) * np.sqrt(len(s))], "n_weeks": int(len(s))}


tr_rows = rt <= OOS0 - GAP
fm_train = fama_macbeth(X5, y_dm, tr_rows)
fm_oos = fama_macbeth(X5, y_dm, OOS_ROWS)
final_ridge = Ridge(alpha=100.0).fit(X4[tr_rows], y_dm[tr_rows])
last_ridge = Ridge(alpha=100.0).fit(X4[rt <= test_starts[-1] - GAP], y_dm[rt <= test_starts[-1] - GAP])
sd_y = float(y_dm[tr_rows].std())
coef_first = dict(zip(cols4, [round(float(c) * 1e4, 2) for c in final_ridge.coef_]))
coef_last = dict(zip(cols4, [round(float(c) * 1e4, 2) for c in last_ridge.coef_]))
ridge_n_last = Ridge(alpha=100.0).fit(X4n[rt <= test_starts[-1] - GAP], y_dm[rt <= test_starts[-1] - GAP])
coef_neutral_last = dict(zip(cols4, [round(float(c) * 1e4, 2) for c in ridge_n_last.coef_]))
ridge_slow_last = Ridge(alpha=100.0).fit(X4[rt <= test_starts[-1] - GAP][:, SLOW], y_dm[rt <= test_starts[-1] - GAP])
coef_slow_last = dict(zip(["mom", "vol", "size"], [round(float(c) * 1e4, 2) for c in ridge_slow_last.coef_]))

# calibration of the logistic probabilities (out of sample)
rows_lo = np.isfinite(models["logistic"]) & OOS_ROWS
cal = pd.DataFrame({"p": models["logistic"][rows_lo], "up": y_up[rows_lo], "d": d_idx[rows_lo]})
cal["bin"] = pd.qcut(cal.p, 10, labels=False, duplicates="drop") + 1
calib = cal.groupby("bin").agg(mean_predicted=("p", "mean"), realised_frequency=("up", "mean"), n=("p", "size")).reset_index()
calib["se"] = np.sqrt(calib.realised_frequency * (1 - calib.realised_frequency) / calib.n)
save_csv("e9_calibration.csv", calib)

# --------------------------------------------------------------------------------------------
# E9.4 (trees): ladder, early stopping, deep tree, importance, noise probe, correlated duplicate
# --------------------------------------------------------------------------------------------
log("trees: complexity ladder")
LADDER = [5, 10, 25, 50, 100, 200]
ladder_oos = {k: np.full(n_rows, np.nan) for k in LADDER}
ladder_is_ic = {k: [] for k in LADDER}
lgb_big_params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
                      colsample_bytree=1.0, n_jobs=N_JOBS, verbose=-1, random_state=3, deterministic=True, force_row_wise=True)
imp_big, shap_big = [], []
for t0 in test_starts:
    tr = rt <= t0 - GAP
    te = (rt >= t0) & (rt < t0 + 252)
    mdl = lgb.train(lgb_big_params, lgb.Dataset(X5[tr], y_dm[tr]), num_boost_round=max(LADDER))
    imp_big.append(mdl.feature_importance("gain"))
    shap_big.append(np.abs(mdl.predict(X5[te][:20000], pred_contrib=True)[:, :-1]).mean(0))
    for k in LADDER:
        ladder_oos[k][te] = mdl.predict(X5[te], num_iteration=k)
        pin = np.full(n_rows, np.nan)
        pin[tr] = mdl.predict(X5[tr], num_iteration=k)
        ladder_is_ic[k].append(np.nanmean(weekly_ic(pin, y_raw, tr)))
    log(f"  ladder fold {t0}: done")
ladder_rows = []
for k in LADDER:
    rows_k = np.isfinite(ladder_oos[k]) & OOS_ROWS
    icv = weekly_ic(ladder_oos[k], y_raw, rows_k)
    ladder_rows.append({"trees": k, "in_sample_ic": round(float(np.mean(ladder_is_ic[k])), 4), "out_of_sample_ic": ic_stats(icv)["ic"], "oos_ic_t": ic_stats(icv)["ic_t"]})
ladder = pd.DataFrame(ladder_rows)
save_csv("e9_tree_ladder.csv", ladder)
models["lgbm_overfit_200"] = ladder_oos[200]

log("trees: regularised + early stopping")
best_iters: list[int] = []
imp_reg, shap_reg = [], []
lgb_reg_params = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_child_samples=5000, subsample=0.7, subsample_freq=1,
                      colsample_bytree=0.8, reg_lambda=10.0, n_jobs=N_JOBS, verbose=-1, random_state=3, deterministic=True, force_row_wise=True)
pred_reg = np.full(n_rows, np.nan)
pred_reg_noes = np.full(n_rows, np.nan)
VAL_DAYS = 260
for t0 in test_starts:
    tr_all = rt <= t0 - GAP
    val = tr_all & (rt > t0 - GAP - VAL_DAYS)
    tr = tr_all & (rt <= t0 - GAP - VAL_DAYS - GAP)
    te = (rt >= t0) & (rt < t0 + 252)
    mdl = lgb.train(lgb_reg_params, lgb.Dataset(X5[tr], y_dm[tr]), num_boost_round=600, valid_sets=[lgb.Dataset(X5[val], y_dm[val])],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iters.append(int(mdl.best_iteration))
    pred_reg[te] = mdl.predict(X5[te], num_iteration=mdl.best_iteration)
    imp_reg.append(mdl.feature_importance("gain"))
    sv = mdl.predict(X5[te][:20000], num_iteration=mdl.best_iteration, pred_contrib=True)[:, :-1]
    shap_reg.append(np.abs(sv).mean(0))
    # same model without early stopping: fixed 600 rounds on the same training block
    mdl2 = lgb.train(lgb_reg_params, lgb.Dataset(X5[tr_all], y_dm[tr_all]), num_boost_round=600)
    pred_reg_noes[te] = mdl2.predict(X5[te])
models["lgbm_regularised_early_stop"] = pred_reg
models["lgbm_regularised_no_early_stop"] = pred_reg_noes
log(f"  best iterations per fold {best_iters}")

log("trees: deep single tree")
def tree_fp(Xtr, ytr, Xte, tr, te):
    m = DecisionTreeRegressor(max_depth=None, min_samples_leaf=1, random_state=3).fit(Xtr, ytr)
    return m.predict(Xte), m.predict(Xtr)


models["deep_tree"], deep_is = walk(tree_fp, X5, y_dm, with_insample=True)
deep_is_ic = float(np.nanmean(weekly_ic(deep_is, y_raw, np.isfinite(deep_is))))

log("trees: correlated duplicate of the reversal feature")
rng_d = np.random.default_rng(11)
rev_dup_dense = Z["rev"] + 0.3 * rng_d.standard_normal((D, N))
mu_ = np.nanmean(np.where(M, rev_dup_dense, np.nan), axis=1, keepdims=True)
sd_ = np.nanstd(np.where(M, rev_dup_dense, np.nan), axis=1, keepdims=True)
rev_dup_z = np.clip((rev_dup_dense - mu_) / sd_, -3, 3)
X6 = np.column_stack([X5, rev_dup_z[d_idx, i_idx]])
imp_dup, shap_dup = [], []
for t0 in test_starts[-3:]:
    tr_all = rt <= t0 - GAP
    val = tr_all & (rt > t0 - GAP - VAL_DAYS)
    tr = tr_all & (rt <= t0 - GAP - VAL_DAYS - GAP)
    te = (rt >= t0) & (rt < t0 + 252)
    m6 = lgb.train(lgb_reg_params, lgb.Dataset(X6[tr], y_dm[tr]), num_boost_round=600, valid_sets=[lgb.Dataset(X6[val], y_dm[val])], callbacks=[lgb.early_stopping(50, verbose=False)])
    m5 = lgb.train(lgb_reg_params, lgb.Dataset(X5[tr], y_dm[tr]), num_boost_round=600, valid_sets=[lgb.Dataset(X5[val], y_dm[val])], callbacks=[lgb.early_stopping(50, verbose=False)])
    imp_dup.append((m5.feature_importance("gain"), m6.feature_importance("gain")))
    shap_dup.append((np.abs(m5.predict(X5[te][:20000], num_iteration=m5.best_iteration, pred_contrib=True)[:, :-1]).mean(0),
                     np.abs(m6.predict(X6[te][:20000], num_iteration=m6.best_iteration, pred_contrib=True)[:, :-1]).mean(0)))

feat5 = ["mom", "rev", "vol", "size", "noise"]


def share(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / v.sum()


imp_tab = pd.DataFrame({
    "feature": feat5,
    "gain_share_overfit_pct": 100 * share(np.mean([share(v) for v in imp_big], axis=0)),
    "gain_share_regularised_pct": 100 * share(np.mean([share(v) for v in imp_reg], axis=0)),
    "mean_abs_contribution_overfit_bps": 1e4 * np.mean(shap_big, axis=0),
    "mean_abs_contribution_regularised_bps": 1e4 * np.mean(shap_reg, axis=0),
})
save_csv("e9_importance.csv", imp_tab)
dup_names = feat5 + ["rev_copy"]
gain5 = np.mean([share(a) for a, _ in imp_dup], axis=0)
gain6 = np.mean([share(b) for _, b in imp_dup], axis=0)
shap5 = np.mean([share(a) for a, _ in shap_dup], axis=0)
shap6 = np.mean([share(b) for _, b in shap_dup], axis=0)
dup_result = {"gain_share_rev_before_pct": round(100 * float(gain5[1]), 1), "gain_share_rev_after_pct": round(100 * float(gain6[1]), 1),
              "gain_share_rev_copy_after_pct": round(100 * float(gain6[5]), 1),
              "contribution_share_rev_before_pct": round(100 * float(shap5[1]), 1), "contribution_share_rev_after_pct": round(100 * float(shap6[1]), 1),
              "contribution_share_rev_copy_after_pct": round(100 * float(shap6[5]), 1),
              "note": "last 3 test years; rev_copy = reversal feature + 0.3 x noise (corr ~0.96), re-z-scored"}

# ---------------------------------------------------------------------------
# 5. Evaluate every honest model on the same footing
# ---------------------------------------------------------------------------
log("evaluating models")
table_rows, ic_series = [], {}
pnls = {}
all_models = {"rule_momentum": RULE["rule_momentum"], "rule_reversal": RULE["rule_reversal"], **models}
for nm, pr in all_models.items():
    pr = np.where(OOS_ROWS, pr, np.nan)
    ev, ic, rows = full_eval(nm, pr)
    ic_series[nm] = ic
    pnls[nm] = ev.pop("_pnl")
    table_rows.append(ev)
tab = pd.DataFrame(table_rows)
tab["paired_ic_t_vs_ridge"] = [paired_t(ic_series[m], ic_series["ridge"]) if m != "ridge" else 0.0 for m in tab.model]
tab["paired_ic_t_vs_ridge_neutral"] = [paired_t(ic_series[m], ic_series["ridge_neutral"]) if m != "ridge_neutral" else 0.0 for m in tab.model]
save_csv("e9_models_table.csv", tab)
mt = tab.set_index("model").to_dict("index")

# in-sample performance of the overfit and deep models (E9.4 cold open)
in_sample = {}
for k in (200,):
    in_sample["lgbm_overfit_200"] = {"in_sample_ic": float(ladder.loc[ladder.trees == k, "in_sample_ic"].iloc[0])}
in_sample["deep_tree"] = {"in_sample_ic": round(deep_is_ic, 4)}

# monthly curves (net wealth in the 10 test years) for a chart
def monthly_net(x: np.ndarray) -> np.ndarray:
    w = np.cumprod(1 + x[OOS0:])
    return w[np.arange(20, len(w), 21)]


curves = pd.DataFrame({k: monthly_net(pnls[k]["net"]) for k in ("rule_momentum", "ridge", "ridge_neutral", "lgbm_regularised_early_stop", "deep_tree")})
curves.index = [f"Y{(i // 12) + 3:02d}-M{(i % 12) + 1:02d}" for i in range(len(curves))]
curves.index.name = "month"
save_csv("e9_curves_monthly.csv", curves, index=True)

# ---------------------------------------------------------------------------
# E9.1: ML-shaped or not
# ---------------------------------------------------------------------------
log("E9.1")
e91: dict = {}
# (a) next-week volatility: a forecastable target. Same machinery, same walk-forward, same ridge.
sq = np.zeros((T, N))
for k in range(1, 6):
    same = sid_lead(k) == g.sid
    sq += np.where(same, np.nan_to_num(lead(g.r, k, 0.0)) ** 2, 0.0)
rv5 = np.sqrt(sq)
y_vol = np.log(rv5[rt, i_idx] + 1e-4)
Xv = np.column_stack([np.log(F["vol"][rt, i_idx]), np.log(F["vol60"][rt, i_idx]), np.log(np.abs(F["rev"][rt, i_idx]) + 1e-3), np.log(g.cap_bn[rt, i_idx])])
ok_v = np.all(np.isfinite(Xv), axis=1)
Xv = np.where(ok_v[:, None], Xv, 0.0)
pv = np.full(n_rows, np.nan)
for t0 in test_starts:
    trm = (rt <= t0 - GAP) & ok_v
    tem = (rt >= t0) & (rt < t0 + 252) & ok_v
    mu_x, sd_x = Xv[trm].mean(0), Xv[trm].std(0)                     # fitted on the training block only
    pv[tem] = Ridge(alpha=1.0).fit((Xv[trm] - mu_x) / sd_x, y_vol[trm]).predict((Xv[tem] - mu_x) / sd_x)
mo = np.isfinite(pv) & OOS_ROWS
r2_vol = 1 - ((y_vol[mo] - pv[mo]) ** 2).sum() / ((y_vol[mo] - y_vol[mo].mean()) ** 2).sum()
# baseline for volatility: last 20-day vol carried forward (log, no fitting)
base = np.log(F["vol"][rt, i_idx] * np.sqrt(5) + 1e-4)
r2_persist = 1 - ((y_vol[mo] - base[mo]) ** 2).sum() / ((y_vol[mo] - y_vol[mo].mean()) ** 2).sum()
ic_vol = ic_stats(weekly_ic(pv, y_vol, mo))
# (b) next-week return: the ceiling and what ridge gets
p_ridge = np.where(OOS_ROWS, models["ridge"], np.nan)
mo_r = np.isfinite(p_ridge)
r2_ridge = 1 - ((y_dm[mo_r] - p_ridge[mo_r]) ** 2).sum() / ((y_dm[mo_r] - y_dm[mo_r].mean()) ** 2).sum()
e91["volatility_vs_return"] = {
    "target_a_next_week_log_volatility": {"model": "ridge on log vol20, log vol60, log|5d return|, log cap; walk-forward", "oos_r2_pct": round(100 * float(r2_vol), 1),
                                          "baseline_carry_vol20_forward_r2_pct": round(100 * float(r2_persist), 1), **{f"rank_{k}": v for k, v in ic_vol.items()}},
    "target_b_next_week_return": {"oracle_r2_pct": round(100 * r2_oracle, 4), "ridge_oos_r2_pct": round(100 * float(r2_ridge), 4),
                                  "oracle_rank_ic": setup["ceiling"]["oracle_rank_ic"]["ic"], "ridge_rank_ic": mt["ridge"]["ic"]}}
# (c) four label definitions, same ridge, same features
tdef = {}
for nm, yy in [("raw_return", np.clip(y_raw, -0.2, 0.5)), ("demeaned_return", y_dm), ("rank_label", y_rank * 0.1)]:
    pr = walk(ridge_fp(), X4, yy)
    pr = np.where(OOS_ROWS, pr, np.nan)
    ev, ic, rows = full_eval(nm, pr)
    ev.pop("_pnl")
    mdl_t = Ridge(alpha=100.0).fit(X4[tr_rows], yy[tr_rows])
    coef = mdl_t.coef_ / np.abs(mdl_t.coef_).sum()
    ev["standardised_coef_share_pct"] = dict(zip(cols4, [round(100 * float(c), 1) for c in coef]))
    tdef[nm] = ev
ev = {k: v for k, v in mt["logistic"].items()}
mdl_l = LogisticRegression(C=1.0, max_iter=200).fit(X4[tr_rows], y_up[tr_rows])
cl = mdl_l.coef_[0] / np.abs(mdl_l.coef_[0]).sum()
ev["standardised_coef_share_pct"] = dict(zip(cols4, [round(100 * float(c), 1) for c in cl]))
tdef["up_down_label_logistic"] = ev
e91["label_definitions"] = tdef
# (d) the same ridge as a signal: lag sensitivity (how fast does the edge decay with delay?)
w_ridge = decile_weights(score_matrix(np.where(OOS_ROWS, models["ridge"], np.nan)))
e91["ridge_lag_table_gross_sharpe"] = {ex: gtm.stats(gtm.pnl_from_weights(g, w_ridge, ex)["gross"], start=OOS0)["sharpe"] for ex in ("t+1_close", "t+1_open", "t+2_open")}
w_mom = decile_weights(score_matrix(np.where(OOS_ROWS, RULE["rule_momentum"], np.nan)))
e91["momentum_rule_lag_table_gross_sharpe"] = {ex: gtm.stats(gtm.pnl_from_weights(g, w_mom, ex)["gross"], start=OOS0)["sharpe"] for ex in ("t+1_close", "t+1_open", "t+2_open")}
# (e) sample-size arithmetic
weeks_oos = len(np.unique(rt[OOS_ROWS]))
e91["sample_sizes"] = {"index_weekly_observations_12y": 12 * 52, "oos_weeks": weeks_oos, "stock_weeks_total": int(n_rows),
                       "stock_weeks_oos": int(OOS_ROWS.sum()), "avg_stocks_per_week": round(float(M.sum(1).mean()), 1)}
# (f) index-level direction classifier vs its base rate (the "54%" case)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

mk_l = np.log1p(g.mkt)
cs = np.concatenate([[0.0], np.cumsum(mk_l)])
def msum(a: int, b: int) -> np.ndarray:                                          # sum of log market returns over days a..b-1 relative to dec
    return cs[np.clip(dec + b, 0, T)] - cs[np.clip(dec + a, 0, T)]
y_idx_ret = np.expm1(msum(1, 6))                                                  # days t+1..t+5, close to close
f_idx = np.column_stack([msum(-4, 1), msum(-59, 1), pd.Series(g.mkt).rolling(20).std().to_numpy()[dec]])
okd = np.isfinite(f_idx).all(1) & (dec >= 130)
up_idx = (y_idx_ret > 0).astype(int)
pi = np.full(D, np.nan)
for t0 in test_starts:
    trm = okd & (dec <= t0 - GAP)
    tem = okd & (dec >= t0) & (dec < t0 + 252)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=1.0))]).fit(f_idx[trm], up_idx[trm])
    pi[tem] = pipe.predict_proba(f_idx[tem])[:, 1]
mi = np.isfinite(pi) & (dec >= OOS0)
acc_idx = float(((pi[mi] > 0.5) == (up_idx[mi] == 1)).mean())
base_up = float(up_idx[mi].mean())
long_flag = pi[mi] > 0.5
wk = y_idx_ret[mi]
def sharpe_w(x):
    return float(x.mean() / x.std(ddof=1) * np.sqrt(52))
e91["index_direction_classifier"] = {"model": "logistic on index 5d return, 60d return, 20d vol; scaler inside a Pipeline; walk-forward", "oos_weeks": int(mi.sum()),
                                      "accuracy_pct": round(100 * acc_idx, 1), "always_up_accuracy_pct": round(100 * base_up, 1),
                                      "share_of_weeks_model_says_up_pct": round(100 * float(long_flag.mean()), 1),
                                      "timing_sharpe_long_or_cash": round(sharpe_w(np.where(long_flag, wk, 0.0)), 2),
                                      "buy_and_hold_sharpe": round(sharpe_w(wk), 2),
                                      "note": "weekly close-to-close index returns, no trading costs modelled; the base rate is the benchmark for accuracy"}
save_json("e9_1_targets.json", e91)
log(f"E9.1 vol R2 {e91['volatility_vs_return']['target_a_next_week_log_volatility']['oos_r2_pct']}%; index acc {acc_idx:.3f} base {base_up:.3f}")

# ---------------------------------------------------------------------------
# E9.2: leakage pairings
# ---------------------------------------------------------------------------
log("E9.2")
e92: dict = {"ceiling_rank_ic": setup["ceiling"]["oracle_rank_ic"]["ic"]}
# (1) scaler: raw (not cross-sectionally standardised) features, fitted on everything vs train only
Xraw = np.column_stack([F["mom"][rt, i_idx], F["rev"][rt, i_idx], F["vol"][rt, i_idx], F["size"][rt, i_idx]])
mu_all, sd_all = Xraw.mean(0), Xraw.std(0)
pred_full = np.full(n_rows, np.nan)
pred_tr = np.full(n_rows, np.nan)
shift_sd = []
for t0 in test_starts:
    trm = rt <= t0 - GAP
    tem = (rt >= t0) & (rt < t0 + 252)
    pred_full[tem] = Ridge(alpha=100.0).fit((Xraw[trm] - mu_all) / sd_all, y_dm[trm]).predict((Xraw[tem] - mu_all) / sd_all)
    mu_t, sd_t = Xraw[trm].mean(0), Xraw[trm].std(0)
    pred_tr[tem] = Ridge(alpha=100.0).fit((Xraw[trm] - mu_t) / sd_t, y_dm[trm]).predict((Xraw[tem] - mu_t) / sd_t)
    shift_sd.append(np.abs(mu_all - mu_t) / sd_all)
sc_full = ic_stats(weekly_ic(pred_full, y_raw, np.isfinite(pred_full) & OOS_ROWS))
sc_tr = ic_stats(weekly_ic(pred_tr, y_raw, np.isfinite(pred_tr) & OOS_ROWS))
e92["scaler"] = {"full_sample_scaler": sc_full, "train_only_scaler_pipeline": sc_tr,
                 "ic_difference": round(sc_full["ic"] - sc_tr["ic"], 4),
                 "paired_t_of_difference": paired_t(weekly_ic(pred_full, y_raw, np.isfinite(pred_full) & OOS_ROWS), weekly_ic(pred_tr, y_raw, np.isfinite(pred_tr) & OOS_ROWS)),
                 "mean_scaler_shift_in_sd_by_feature": dict(zip(cols4, [round(float(v), 3) for v in np.mean(shift_sd, axis=0)])),
                 "note": "features NOT cross-sectionally standardised here, so the scaler really matters; ridge and trees are nearly scale-blind",
                 "numbers_the_scaler_knows": 2 * len(cols4)}

# (2) shared-day label (off-by-one): label = close(t-1) -> close(t+4) contains the day-t return that is inside the features
def fit_eval_leak(name: str, X: np.ndarray, y_train: np.ndarray, y_eval: np.ndarray) -> tuple[dict, np.ndarray]:
    pr = walk(ridge_fp(), X, y_train)
    pr = np.where(OOS_ROWS, pr, np.nan)
    rows = np.isfinite(pr)
    ic_claimed = ic_stats(weekly_ic(pr, y_eval, rows))
    ic_true = ic_stats(weekly_ic(pr, y_raw, rows))
    econ_true = strip(econ(decile_weights(score_matrix(pr, rows))))
    mdl = Ridge(alpha=100.0).fit(X[tr_rows], y_train[tr_rows])
    return {"claimed_ic_vs_leaky_label": ic_claimed["ic"], "claimed_ic_t": ic_claimed["ic_t"], "true_ic_vs_honest_label": ic_true["ic"],
            "coef_bps_per_sd": dict(zip(cols4, [round(float(c) * 1e4, 2) for c in mdl.coef_])), **{f"true_{k}": v for k, v in econ_true.items()}}, pr


leak_shared, pr_shared = fit_eval_leak("shared_day_label", X4, ys_dm, np.clip(y_shared, -0.5, 0.5))
e92["shared_day_label"] = leak_shared
# (3) centered window feature (two future days inside the feature)
Fc = raw_features(g.r, g.cap_bn, g.age, centered_rev=True)
Zc_rev = cs_z(Fc["rev"], M)
X4c = X4.copy()
X4c[:, 1] = np.nan_to_num(Zc_rev[d_idx, i_idx])
leak_center, pr_center = fit_eval_leak("centered_window", X4c, y_dm, y_raw)
e92["centered_window_feature"] = leak_center
# the lag test on the centered leak: a leak collapses when you add delay
w_c = decile_weights(score_matrix(pr_center, np.isfinite(pr_center)))
e92["centered_window_feature"]["gross_sharpe_by_execution"] = {ex: gtm.stats(gtm.pnl_from_weights(g, w_c, ex)["gross"], start=OOS0)["sharpe"] for ex in ("t+1_open", "t+2_open")}
e92["centered_window_feature"]["truncation_test_cells_changed"] = setup["truncation_test"]["centered_rev_cells_changed"]
e92["honest_reference"] = {"true_ic": mt["ridge"]["ic"], "gross_sharpe": mt["ridge"]["gross_sharpe"], "net_sharpe": mt["ridge"]["net_sharpe"],
                           "coef_bps_per_sd_last_fold": coef_last}
# (4) dropna on the label = survivorship by label availability
surv_next = np.ones((T, N), bool)
for k in range(1, 7):
    surv_next &= sid_lead(k) == g.sid
keep_row = surv_next[rt, i_idx]
mom_all = np.where(OOS_ROWS, RULE["rule_momentum"], np.nan)
mom_dropna = np.where(OOS_ROWS & keep_row, RULE["rule_momentum"], np.nan)
e_all = strip(econ(decile_weights(score_matrix(mom_all, np.isfinite(mom_all)))))
e_drop = strip(econ(decile_weights(score_matrix(mom_dropna, np.isfinite(mom_dropna)))))
death_tab = {}
for fname, fvals in (("momentum", RULE["rule_momentum"]), ("volatility", F["vol"][rt, i_idx]), ("size", F["size"][rt, i_idx])):
    dd = pd.DataFrame({"d": d_idx, "f": fvals, "dies": ~keep_row})[OOS_ROWS]
    dd["decile"] = dd.groupby("d").f.rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
    death_tab[fname] = [round(float(v), 2) for v in (dd.groupby("decile").dies.mean() * 100).to_list()]
death = pd.Series(death_tab["momentum"])
e92["dropna_on_label"] = {"rows_dropped_pct": round(100 * float((~keep_row[OOS_ROWS]).mean()), 2), "momentum_rule_all_rows": e_all, "momentum_rule_after_dropna_on_label": e_drop,
                          "share_of_stock_weeks_that_delist_next_week_by_decile_pct": death_tab,
                          "note": "decile 1 = lowest value of the feature. The label of a stock that delists next week is its delisting return, never NaN."}
# (5) shuffled folds: re-read, do not recompute
with open(LAB / "outputs" / "L1" / "ml_shuffle_leak.json") as f:
    e92["index_shuffled_fold_result_from_ml_shuffle_leak_json"] = json.load(f)
# the bar chart for the cold open
bars = pd.DataFrame([
    {"setup": "Honest: train-only, trailing windows", "ic": mt["ridge"]["ic"]},
    {"setup": "Full-sample scaler", "ic": sc_full["ic"]},
    {"setup": "Centered 5-day window in a feature", "ic": leak_center["true_ic_vs_honest_label"]},
    {"setup": "Label shares the day-t return", "ic": leak_shared["claimed_ic_vs_leaky_label"]},
    {"setup": "Planted-truth ceiling", "ic": setup["ceiling"]["oracle_rank_ic"]["ic"]}])
save_csv("e9_leak_bars.csv", bars)
save_json("e9_2_leakage.json", e92)
log(f"E9.2 shared {leak_shared['claimed_ic_vs_leaky_label']}  centered {leak_center['true_ic_vs_honest_label']}")

# ---------------------------------------------------------------------------
# E9.3 output
# ---------------------------------------------------------------------------
w_ridge_n = decile_weights(score_matrix(np.where(OOS_ROWS, models["ridge_neutral"], np.nan)))
e93 = {"truth": {"planted": "momentum (+) and 5-day reversal (-). Nothing else.", "ceiling_rank_ic": setup["ceiling"]["oracle_rank_ic"]},
       "fama_macbeth_train_window_Y00_Y02": {"features": feat5, **fm_train},
       "fama_macbeth_test_window_Y03_Y12": {"features": feat5, **fm_oos},
       "ridge_coef_bps_per_sd_first_fit": coef_first, "ridge_coef_bps_per_sd_last_fit": coef_last, "ridge_neutral_coef_bps_per_sd_last_fit": coef_neutral_last, "ridge_slow_features_coef_bps_per_sd_last_fit": coef_slow_last,
       "feature_persistence_weekly_rank_corr": setup["feature_persistence_weekly_rank_corr"],
       "models": {m: mt[m] for m in ("rule_momentum", "rule_reversal", "ridge", "ridge_neutral", "ridge_slow_features", "logistic", "mlp_32_16", "mlp_32_16_cleaned")},
       "logistic_probability_range": {"min": round(float(np.nanmin(models["logistic"][OOS_ROWS])), 4), "max": round(float(np.nanmax(models["logistic"][OOS_ROWS])), 4),
                                      "p01": round(float(np.nanpercentile(models["logistic"][OOS_ROWS], 1)), 4), "p99": round(float(np.nanpercentile(models["logistic"][OOS_ROWS], 99)), 4)},
       "calibration": calib.round(4).to_dict("records"),
       "ridge_lag_table_gross_sharpe": e91["ridge_lag_table_gross_sharpe"]}
save_json("e9_3_linear.json", e93)

# ---------------------------------------------------------------------------
# E9.4 output
# ---------------------------------------------------------------------------
e94 = {"ladder": ladder.round(4).to_dict("records"), "in_sample": in_sample,
       "regularised_early_stop": {"best_iteration_per_fold": best_iters, **{k: mt["lgbm_regularised_early_stop"][k] for k in ("ic", "ic_t", "gross_sharpe", "net_sharpe", "truth_alignment", "paired_ic_t_vs_ridge")}},
       "regularised_no_early_stop_600_rounds": {k: mt["lgbm_regularised_no_early_stop"][k] for k in ("ic", "ic_t", "gross_sharpe", "net_sharpe", "paired_ic_t_vs_ridge")},
       "overfit_200_trees": {k: mt["lgbm_overfit_200"][k] for k in ("ic", "ic_t", "gross_sharpe", "net_sharpe", "truth_alignment", "turnover_x_per_year", "paired_ic_t_vs_ridge")},
       "deep_tree": {k: mt["deep_tree"][k] for k in ("ic", "ic_t", "gross_sharpe", "net_sharpe", "truth_alignment", "turnover_x_per_year", "paired_ic_t_vs_ridge")},
       "ridge_reference": {k: mt["ridge"][k] for k in ("ic", "ic_t", "gross_sharpe", "net_sharpe", "truth_alignment")},
       "importance": imp_tab.round(2).to_dict("records"), "correlated_duplicate": dup_result,
       "noise_rank_overfit": int(1 + (imp_tab.gain_share_overfit_pct > imp_tab.gain_share_overfit_pct[4]).sum()),
       "noise_rank_regularised": int(1 + (imp_tab.gain_share_regularised_pct > imp_tab.gain_share_regularised_pct[4]).sum()),
       "lightgbm_params_overfit": {k: lgb_big_params[k] for k in ("learning_rate", "num_leaves", "min_child_samples")},
       "lightgbm_params_regularised": {k: lgb_reg_params[k] for k in ("learning_rate", "num_leaves", "min_child_samples", "reg_lambda")}}
save_json("e9_4_trees.json", e94)

# ---------------------------------------------------------------------------
# E9.5: economics
# ---------------------------------------------------------------------------
log("E9.5")
e95: dict = {"models": {m: mt[m] for m in ("rule_momentum", "rule_reversal", "ridge", "ridge_neutral", "ridge_slow_features", "logistic", "mlp_32_16", "lgbm_regularised_early_stop", "lgbm_overfit_200", "deep_tree")}}
# rank of models by accuracy vs by net Sharpe
cmp = pd.DataFrame({m: {"accuracy": mt[m]["accuracy_vs_median_pct"], "ic": mt[m]["ic"], "net_sharpe": mt[m]["net_sharpe"]} for m in e95["models"]}).T
e95["rank_correlation_accuracy_vs_net_sharpe"] = round(float(cmp.accuracy.rank().corr(cmp.net_sharpe.rank())), 2)
e95["rank_correlation_ic_vs_net_sharpe"] = round(float(cmp.ic.rank().corr(cmp.net_sharpe.rank())), 2)
# positions: the same scores, three ways to hold them
pos_rows = []
for nm in ("rule_momentum", "ridge", "ridge_neutral", "ridge_slow_features", "logistic"):
    pr = np.where(OOS_ROWS, all_models[nm], np.nan)
    rows = np.isfinite(pr)
    sc = score_matrix(pr, rows)
    for kind, wmat in [("top/bottom decile", decile_weights(sc)), ("rank-weighted, all names", rank_weights(sc)), ("decile with a no-trade band (exit at 20%)", buffered_weights(sc))]:
        pos_rows.append({"model": nm, "positions": kind, **strip(econ(wmat))})
pos = pd.DataFrame(pos_rows)
save_csv("e9_positions_table.csv", pos)
e95["positions"] = pos.to_dict("records")
# break-even accuracy arithmetic: [MATH] on measured inputs
avg_abs = float(np.abs(y_dm[OOS_ROWS]).mean())
cost_unit = mt["ridge"]["cost_bps_per_unit_traded"] / 1e4
p_star = 0.5 + (2 * cost_unit) / (2 * avg_abs)                    # replace a position fully: sell old (1 unit) + buy new (1 unit)
e95["break_even_accuracy_math"] = {"avg_abs_weekly_demeaned_move_pct": round(100 * avg_abs, 2), "cost_bps_per_unit_traded_ridge": mt["ridge"]["cost_bps_per_unit_traded"],
                                   "formula": "p* = 1/2 + c_round_trip / (2 m), c_round_trip = 2 x cost per unit traded, m = average absolute move",
                                   "break_even_accuracy_pct": round(100 * p_star, 1),
                                   "gross_edge_per_name_at_54pct_bps": round(1e4 * (2 * 0.54 - 1) * avg_abs, 1),
                                   "round_trip_cost_bps": round(2 * 1e4 * cost_unit, 1)}
e95["oracle_accuracy"] = mt["oracle_planted_alpha"] if "oracle_planted_alpha" in mt else setup["rules_and_oracle"]["oracle_planted_alpha"]
e95["stock_week_up_rate_pct"] = round(100 * float(y_pos[OOS_ROWS].mean()), 2)
e95["index_direction"] = e91["index_direction_classifier"]
e95["fundamental_law_math"] = setup["ceiling"]["fundamental_law_math"]
save_json("e9_5_economics.json", e95)

meta = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "lightgbm": lgb.__version__, "seed": 3, "runtime_seconds": round(time.time() - T0, 1)}
save_json("e9_meta.json", meta)
log("done " + json.dumps(meta))
print(tab.drop(columns=[]).to_string())
