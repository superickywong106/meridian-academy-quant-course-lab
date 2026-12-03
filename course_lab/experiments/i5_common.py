"""Shared helpers for the Module I5 experiments (ML that survives costs). Not run on its own.

Imported by i5_labels.py, i5_selection.py, i5_search.py, i5_retrain.py, i5_trades.py, i5_lab.py and by the demos i5_*.py. Run those from the repo root, e.g.

    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy python course_lab/experiments/i5_labels.py

THE PROBLEM (shared by all six lessons; it is Course 1's lesson E9 problem, so I5 builds on E9 instead of repeating it)
  * Ground-Truth Market, seed 3, evaluation from index 252 (Y01) and out-of-sample scoring from index 756 (Y03), exactly as e9_ml.py.
  * Rows: every stock that is eligible (listed >= 130 days, point-in-time, delisted names kept until their last trade) on every 5th trading day.
    Rows with a complete E9 label (5-day) number 306,905, the same count as e9_ml.py (asserted below in parity_check()).
  * Features (E9's, all known at the close of day t and z-scored across stocks ON THAT DATE, clipped at +-3):
        mom  return t-125 -> t-5      rev  return t-5 -> t      vol  20-day realised volatility      size  log market cap      noise_j  pure N(0,1)
  * Labels, all starting at the NEXT OPEN (the T+1 rule) and ending at an open, same stock only, a delisting return kept (no dropna):
        dm{h}   h-day return minus the date's average, clipped at +-0.2*sqrt(h/5) (a fixed constant, never a fitted percentile)   [regression]
        up{h}   1 if the h-day return is above that date's median                                                                   [classification]
        sg{h}   1 if the h-day return is positive (the 'next-day sign' when h = 1)                                                   [classification]
        tb{H}c{c}  the triple-barrier label: +-c*sigma*sqrt(H) barriers around the entry open, a time exit after H days, 1 if the exit return > 0
  * Truth: the Ground-Truth Market plants ONE expected-return formula, alpha = K_MOM*true_mom - K_REV*true_rev (idiosyncratic sigma per day).
    A score is graded by its rank correlation with that formula (truth alignment), and with each planted piece separately.
  * Walk-forward: annual refits (unless a lesson says otherwise), training rows must have their label finished (t + h + 5 <= refit day).
Deterministic: seeded numpy, LightGBM deterministic=True with a fixed thread count; trial registries use a FIXED clock so files regenerate byte for byte.
gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are imported or read, never edited.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB not in sys.path:
    sys.path.insert(0, LAB)

import factory  # noqa: E402  (puts gtm, strategies and quantkit on sys.path)
import evalkit  # noqa: E402
import gtm  # noqa: E402
from factory import FactoryConfig, Strategy, TrialRegistry, evaluate  # noqa: E402
from factory.contracts import Context, Panel  # noqa: E402
from factory.data import GTMData, panel_from_gtm  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(LAB, "outputs", "L2", "i5")
L1 = os.path.join(LAB, "outputs", "L1")
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"   # noqa: E731
START, OOS0, STEP, DEC_FIRST = 252, 756, 5, 130
K_MOM, K_REV = 0.0020, 0.0100
N_JOBS = int(os.environ.get("I5_JOBS", "4"))                  # LightGBM deterministic=True gives the same model for any thread count; use fewer when running two jobs at once
SEED = 3

LGB_BASE = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_child_samples=5000, subsample=0.7, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=10.0, n_jobs=N_JOBS, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)


# ---------------------------------------------------------------------------
# small I/O helpers
# ---------------------------------------------------------------------------
def ensure_out() -> str:
    os.makedirs(OUT, exist_ok=True)
    return OUT


def save_json(name: str, obj) -> None:
    ensure_out()
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save_csv(name: str, df: pd.DataFrame, index: bool = False, fmt: str = "%.5f") -> None:
    ensure_out()
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=index, float_format=fmt)


def fresh_registry(name: str) -> TrialRegistry:
    """A new append-only registry in outputs/L2/i5/<name>.jsonl with a FIXED clock (regenerates byte for byte)."""
    ensure_out()
    path = os.path.join(OUT, f"{name}.jsonl")
    if os.path.exists(path):
        os.remove(path)
    return TrialRegistry(path, clock=FIXED_CLOCK)


def sharpe_of(x) -> float:
    return round(float(evalkit.sharpe_ratio(np.asarray(x, dtype=float), 252)), 2)


# ---------------------------------------------------------------------------
# E9's features, rebuilt on plain arrays (e9_ml.py raw_features) so they can be recomputed on a truncated market
# ---------------------------------------------------------------------------
def lag(a: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


def lead(a: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    if k == 0:
        return a.astype(float)
    out = np.full(a.shape, fill, dtype=float)
    if k < len(a):
        out[:-k] = a[k:]
    return out


def raw_features(g, idx: np.ndarray) -> dict:
    return {"mom": lag(idx, 5) / lag(idx, 125) - 1, "rev": idx / lag(idx, 5) - 1,
            "vol": pd.DataFrame(g.r).rolling(20).std().to_numpy(), "vol60": pd.DataFrame(g.r).rolling(60).std().to_numpy(),
            "size": np.log(g.cap_bn)}


def cs_z(A: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score on each row (date), using only that date's values; clipped at +-3."""
    A = np.where(mask, A, np.nan)
    mu = np.nanmean(A, axis=1, keepdims=True)
    sd = np.nanstd(A, axis=1, keepdims=True)
    return np.clip((A - mu) / np.where(sd > 0, sd, np.nan), -3, 3)


def rank_ic_by_date(P: np.ndarray, Y: np.ndarray, min_n: int = 50) -> np.ndarray:
    """Spearman rank correlation of P and Y across stocks, one number per row (date) of two D x N arrays; nan if fewer than min_n pairs."""
    valid = np.isfinite(P) & np.isfinite(Y)
    P, Y = np.where(valid, P, np.nan), np.where(valid, Y, np.nan)
    rp, ry = pd.DataFrame(P).rank(axis=1).to_numpy(), pd.DataFrame(Y).rank(axis=1).to_numpy()
    a = rp - np.nanmean(rp, axis=1, keepdims=True)
    b = ry - np.nanmean(ry, axis=1, keepdims=True)
    num = np.nansum(a * b, axis=1)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    return np.where(valid.sum(1) >= min_n, num / np.where(den > 0, den, np.nan), np.nan)


def ic_stats(ic: np.ndarray) -> dict:
    v = ic[np.isfinite(ic)]
    if len(v) < 3:
        return {"ic": float("nan"), "ic_t": float("nan"), "n_weeks": int(len(v))}
    sd = v.std(ddof=1)
    return {"ic": round(float(v.mean()), 4), "ic_t": round(float(v.mean() / sd * math.sqrt(len(v))), 2), "n_weeks": int(len(v))}


# ---------------------------------------------------------------------------
# The world: one market, its decision rows, features, labels, truth
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLSpec:
    """Everything that defines a fitted score. Frozen so its key() names the run."""
    name: str
    feats: tuple
    label: str
    model: str                                  # ridge | logit | lgbm_reg | lgbm_clf
    params: tuple = ()                          # sorted (key, value) pairs
    refit_every: int = 252
    window: int | None = None                   # rolling window in days; None = expanding
    first_oos: int = OOS0
    es_days: int = 0                            # early-stopping block (days at the end of the training window); 0 = none
    max_rounds: int = 300
    patience: int = 30

    def key(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()[:12]

    def p(self) -> dict:
        return dict(self.params)


def label_horizon(label: str) -> int:
    for pre in ("dm", "up", "sg"):
        if label.startswith(pre):
            return int(label[len(pre):])
    if label.startswith("tb"):
        return int(label[2:].split("c")[0])
    raise ValueError(label)


class World:
    def __init__(self, panel: Panel, n_noise: int = 2):
        self.panel = panel
        g = self.g = panel.g
        T, N = g.r.shape
        self.T, self.N = T, N
        self.pit = panel.pit
        self.elig = self.pit & (g.age >= DEC_FIRST)
        self.dec = np.arange(DEC_FIRST, T, STEP)
        self.D = len(self.dec)
        self.raw = raw_features(g, panel.adj_index)
        ok = self.elig[self.dec].copy()
        for k in ("mom", "rev", "vol", "vol60", "size"):
            ok &= np.isfinite(self.raw[k][self.dec])
        self.M = ok
        self.d_idx, self.i_idx = np.nonzero(ok)
        self.rt = self.dec[self.d_idx]
        self.n_rows = len(self.rt)
        # z-scored feature columns, row vectors
        self.col: dict[str, np.ndarray] = {}
        for k in ("mom", "rev", "vol", "vol60", "size"):
            self.col[k] = cs_z(self.raw[k][self.dec], ok)[self.d_idx, self.i_idx]
        for j in range(n_noise):
            noise = np.random.default_rng([SEED, j]).standard_normal((T, N))          # row t of a longer draw equals row t of a shorter one
            self.col[f"noise{j + 1}"] = cs_z(noise[self.dec], ok)[self.d_idx, self.i_idx]
        # planted truth, per row (known at the close of the decision day)
        self.truth_mom = g.true_mom[self.rt, self.i_idx]
        self.truth_rev = -g.true_rev[self.rt, self.i_idx]                             # sign flipped: higher = more bullish
        self.alpha = K_MOM * g.true_mom[self.rt, self.i_idx] - K_REV * g.true_rev[self.rt, self.i_idx]
        self._fwd: dict[int, np.ndarray] = {}
        self._acum: dict[int, np.ndarray] = {}
        self._lab: dict[str, np.ndarray] = {}
        self._tb: dict[tuple, dict] = {}
        self._scores: dict[str, tuple] = {}

    # ---- labels ----------------------------------------------------------------
    def _sid_lead(self, k: int) -> np.ndarray:
        if k == 0:
            return self.g.sid.copy()
        out = np.full((self.T, self.N), -2)
        if 0 < k < self.T:
            out[:-k] = self.g.sid[k:]
        return out

    def fwd_dense(self, h: int) -> np.ndarray:
        """h-day return from the OPEN of t+1 to the OPEN of t+1+h, same stock only (a delisting keeps its return, then cash)."""
        if h not in self._fwd:
            g = self.g
            parts = [(1, g.r_id)] + [(k, g.r) for k in range(2, h + 1)] + [(h + 1, g.r_on)]
            acc = np.zeros((self.T, self.N))
            for k, arr in parts:
                same = self._sid_lead(k) == g.sid
                acc += np.where(same, np.log1p(np.nan_to_num(lead(arr, k, 0.0))), 0.0)
            self._fwd[h] = np.expm1(acc)
        return self._fwd[h]

    def alpha_cum(self, h: int) -> np.ndarray:
        """The planted expected return over an h-day holding window that starts at the next open, in idiosyncratic-sigma units (a row vector).
        alpha[d] (= K_MOM*true_mom[d] - K_REV*true_rev[d], known at the close of day d) drives day d+1; a share `a` of each day's alpha is earned
        overnight. Entering at the open of t+1 captures the intraday part (1-a) of alpha[t], all of alpha[t+1..t+h-1], and the overnight part a of
        alpha[t+h]. Only the grader may use this: it is the answer key, summed over the future."""
        if h not in self._acum:
            g, a = self.g, self.g.cfg.overnight_share
            al = K_MOM * g.true_mom - K_REV * g.true_rev
            acc = (1 - a) * al
            for j in range(1, h):
                acc = acc + np.where(self._sid_lead(j) == g.sid, lead(al, j, 0.0), 0.0)
            acc = acc + a * np.where(self._sid_lead(h) == g.sid, lead(al, h, 0.0), 0.0)
            self._acum[h] = acc[self.rt, self.i_idx]
        return self._acum[h]

    def complete(self, h: int) -> np.ndarray:
        """rows whose h-day label window ends inside the data (open of t+1+h exists)."""
        return (self.rt + h + 1) <= (self.T - 1)

    def label(self, label: str) -> np.ndarray:
        """Row-aligned label vector (float); NaN where the window is not finished."""
        if label in self._lab:
            return self._lab[label]
        h = label_horizon(label)
        comp = self.complete(h)
        if label.startswith("tb"):
            H, c = h, float(label.split("c")[1])
            tb = self.barrier(H, c)
            y = np.where(tb["sign"][self.d_idx, self.i_idx] > 0, 1.0, 0.0)
        else:
            raw = self.fwd_dense(h)[self.rt, self.i_idx]
            df = pd.DataFrame({"d": self.d_idx, "y": raw})
            if label.startswith("dm"):
                clip = 0.2 * math.sqrt(h / 5)
                y = np.clip(raw - df.groupby("d").y.transform("mean").to_numpy(), -clip, clip)
            elif label.startswith("up"):
                y = (raw > df.groupby("d").y.transform("median").to_numpy()).astype(float)
            else:
                y = (raw > 0).astype(float)
        y = np.where(comp, y, np.nan)
        self._lab[label] = y
        return y

    def barrier(self, H: int = 21, c: float = 1.0) -> dict:
        """Triple-barrier outcome for every (decision day, slot), as if a position were opened at the next open.
        barrier = +-c*sigma*sqrt(H), sigma = the 20-day volatility known at the decision close; checked at each daily CLOSE after entry; time exit after H days.
        Returns D x N arrays: k (days until the barrier was touched, 0 = never), side (+1 upper, -1 lower, 0 none), sign (label: touch side, else the sign
        of the exit return), exit_ret (entry open -> exit open, the exit open being the open after the touch / after the H-th day), t1 (last day the label looks at)."""
        key = (H, c)
        if key in self._tb:
            return self._tb[key]
        g, dec, D, N = self.g, self.dec, self.D, self.N
        sig = self.raw["vol"][dec]                                     # D x N, known at the decision close
        b = c * sig * math.sqrt(H)
        cum = np.ones((D, N))
        alive = np.isfinite(b) & (g.sid[dec] >= 0)
        k_hit = np.zeros((D, N), dtype=int)
        side = np.zeros((D, N), dtype=int)
        last_k = np.zeros((D, N), dtype=int)                           # last day index offset on which the stock still existed
        for k in range(1, H + 1):
            day = np.minimum(dec + k, self.T - 1)
            inside = (dec + k) <= (self.T - 1)
            same = (g.sid[day] == g.sid[dec]) & inside[:, None]
            rk = np.nan_to_num((g.r_id if k == 1 else g.r)[day])
            step = alive & same
            cum = np.where(step, cum * (1.0 + rk), cum)
            last_k = np.where(step, k, last_k)
            up = step & (cum - 1.0 >= b)
            dn = step & (cum - 1.0 <= -b)
            first = up | dn
            k_hit = np.where(first, k, k_hit)
            side = np.where(first, np.where(up, 1, -1), side)
            alive = alive & ~first & same
        # exit open: the open of the day after the touch (or after the H-th day); add that overnight move if the stock still exists then
        exit_day = np.minimum(dec[:, None] + np.where(k_hit > 0, k_hit, H) + 1, self.T - 1)
        still = (g.sid[exit_day, np.arange(N)[None, :]] == g.sid[dec]) & ((dec[:, None] + np.where(k_hit > 0, k_hit, H) + 1) <= self.T - 1)
        on = np.where(still, np.nan_to_num(g.r_on[exit_day, np.arange(N)[None, :]]), 0.0)
        exit_ret = (1.0 + (cum - 1.0)) * (1.0 + on) - 1.0
        sign = np.where(k_hit > 0, side, np.sign(exit_ret))
        t1 = dec[:, None] + np.where(k_hit > 0, k_hit, H) + 1
        complete = (dec + H + 1) <= (self.T - 1)
        bad = ~complete[:, None] | ~np.isfinite(b)
        exit_ret = np.where(bad, np.nan, exit_ret)
        out = {"k": k_hit, "side": side, "sign": np.where(bad, 0.0, sign), "exit_ret": exit_ret, "t1": t1, "last_k": last_k, "b": b}
        self._tb[key] = out
        return out

    # ---- design matrices -----------------------------------------------------------
    def X(self, feats: tuple) -> np.ndarray:
        return np.column_stack([self.col[f] for f in feats]).astype(np.float64)

    def to_dense(self, vals: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Scatter row values into a D x N array (nan elsewhere)."""
        out = np.full((self.D, self.N), np.nan)
        if rows is None:
            out[self.d_idx, self.i_idx] = vals
        else:
            out[self.d_idx[rows], self.i_idx[rows]] = vals[rows]
        return out

    def to_scores(self, vals: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Scatter row values into the T x N score matrix the factory's Signal contract expects (nan except on scored decision rows)."""
        out = np.full((self.T, self.N), np.nan)
        if rows is None:
            out[self.rt, self.i_idx] = vals
        else:
            out[self.rt[rows], self.i_idx[rows]] = vals[rows]
        return out

    def ic(self, pred: np.ndarray, target: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return rank_ic_by_date(self.to_dense(pred, rows), self.to_dense(target, rows))

    def grade(self, pred: np.ndarray, rows: np.ndarray, y_ref: np.ndarray | None = None, h: int | None = None) -> dict:
        """Out-of-sample report card on `rows`: IC vs a realised label, and truth alignment (mean rank correlation across stocks, by date) with the
        planted pieces: truth = next-day planted alpha (E9's definition), mom, rev, and, if h is given, truth_h = the planted return over the h-day window."""
        out = {}
        if y_ref is not None:
            out.update({f"ic_{k}": v for k, v in ic_stats(self.ic(pred, y_ref, rows)).items() if k != "n_weeks"})
        for nm, tr in (("truth", self.alpha), ("mom", self.truth_mom), ("rev", self.truth_rev)):
            out[f"align_{nm}"] = round(float(np.nanmean(self.ic(pred, tr, rows))), 3)
        if h:
            out[f"align_truth{h}"] = round(float(np.nanmean(self.ic(pred, self.alpha_cum(h), rows))), 3)
        return out

    # ---- fitting ------------------------------------------------------------------------
    def scores(self, spec: MLSpec, X: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Walk-forward out-of-sample scores for every decision row on or after spec.first_oos. Returns (row vector with nan elsewhere, info)."""
        key = spec.key()
        if X is None and key in self._scores:
            return self._scores[key]
        Xm = self.X(spec.feats) if X is None else X
        y = self.label(spec.label)
        h = label_horizon(spec.label)
        refits = list(range(spec.first_oos, self.T, spec.refit_every))
        pred = np.full(self.n_rows, np.nan)
        info = {"refit_days": [], "n_train": [], "best_iter": [], "coef": []}
        for j, r in enumerate(refits):
            r_next = refits[j + 1] if j + 1 < len(refits) else self.T
            tr = (self.rt + h + 5 <= r) & np.isfinite(y)
            if spec.window:
                tr &= self.rt > r - spec.window
            te = (self.rt >= r) & (self.rt < r_next)
            if tr.sum() < 3000 or not te.any():
                continue
            p, extra = fit_predict(spec, Xm, y, tr, te, self.rt, h)
            pred[te] = p
            info["refit_days"].append(int(r))
            info["n_train"].append(int(tr.sum()))
            info["best_iter"].append(extra.get("best_iter"))
            info["coef"].append(extra.get("coef"))
        if X is None:
            self._scores[key] = (pred, info)
        return pred, info


def fit_predict(spec: MLSpec, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, rt: np.ndarray, h: int):
    """Fit on rows `tr`, predict rows `te`. Early stopping (lightgbm) uses the last spec.es_days days of the training window after a gap."""
    p = spec.p()
    if spec.model == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=p.get("alpha", 100.0)).fit(X[tr], y[tr])
        return m.predict(X[te]), {"coef": [float(c) for c in m.coef_]}
    if spec.model == "logit":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=p.get("C", 1.0), max_iter=200).fit(X[tr], y[tr])
        return m.predict_proba(X[te])[:, 1], {"coef": [float(c) for c in m.coef_[0]]}
    if spec.model in ("lgbm_reg", "lgbm_clf"):
        import lightgbm as lgb
        prm = dict(LGB_BASE) | {k: v for k, v in p.items() if k not in ("rounds",)}
        if spec.model == "lgbm_clf":
            prm["objective"] = "binary"
        rounds = int(p.get("rounds", 150))
        if spec.es_days:
            last = rt[tr].max()
            va = tr & (rt > last - spec.es_days)
            fit = tr & (rt <= last - spec.es_days - (h + 5))
            ds, dv = lgb.Dataset(X[fit], y[fit]), lgb.Dataset(X[va], y[va])
            mdl = lgb.train(prm, ds, num_boost_round=spec.max_rounds, valid_sets=[dv], callbacks=[lgb.early_stopping(spec.patience, verbose=False)])
            return mdl.predict(X[te], num_iteration=mdl.best_iteration), {"best_iter": int(mdl.best_iteration)}
        mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), num_boost_round=rounds)
        return mdl.predict(X[te]), {"best_iter": rounds}
    raise ValueError(spec.model)


_WORLDS: dict[str, World] = {}


def world_for(panel: Panel) -> World:
    """One World per distinct market (panel.version is a content hash, so a truncated or restated market gets its own World)."""
    v = panel.version
    if v not in _WORLDS:
        if len(_WORLDS) >= 3:
            _WORLDS.pop(next(iter(_WORLDS)))
        _WORLDS[v] = World(panel)
    return _WORLDS[v]


def load_world(seed: int = 3) -> tuple[World, Panel]:
    panel = GTMData().load(FactoryConfig(cost_mult=1.0, market_seed=seed))
    return world_for(panel), panel


def parity_check(W: World) -> dict:
    """Assert that the rows, features and 5-day label reproduce e9_ml.py: 306,905 stock-weeks and the 120/5 rule's out-of-sample rank IC 0.0048 (t 1.62, 502 weeks)."""
    comp = W.complete(5) & (W.rt <= W.T - 8)
    n5 = int(comp.sum())
    rows = comp & (W.rt >= OOS0)
    y5 = W.fwd_dense(5)[W.rt, W.i_idx]
    st = ic_stats(W.ic(W.raw["mom"][W.rt, W.i_idx], y5, rows))
    e9 = json.load(open(os.path.join(L1, "e9", "e9_setup.json")))["rules_and_oracle"]["rule_momentum"]
    assert n5 == 306905, f"row count {n5} != e9 306905"
    assert st["ic"] == e9["ic"] and st["ic_t"] == e9["ic_t"] and st["n_weeks"] == e9["n_weeks"], f"IC parity failed: {st} vs {e9['ic']}, {e9['ic_t']}, {e9['n_weeks']}"
    return {"rows_e9_label": n5, "rule_momentum_ic": st["ic"], "rule_momentum_ic_t": st["ic_t"], "weeks": st["n_weeks"], "matches_e9_setup_json": True}


# ---------------------------------------------------------------------------
# Factory glue: a stored score matrix as a Signal; portfolios that respect the Portfolio contract
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ScoreSignal:
    """The 'model' of the Signal contract, already fitted walk-forward: a T x N matrix of out-of-sample scores (nan = no opinion)."""
    scores: np.ndarray

    def score(self, ctx: Context, features):
        return self.scores


@dataclass(frozen=True, eq=False)
class MLSignal:
    """A Signal that FITS inside score(): features, labels and the walk-forward all come from ctx.panel, so deleting the future from the panel
    deletes it from the pipeline too (the whole-pipeline truncation test of lesson I3.6 applies to a fitted model)."""
    spec: MLSpec

    def score(self, ctx: Context, features):
        W = world_for(ctx.panel)
        pred, _ = W.scores(self.spec)
        return W.to_scores(pred)


def decision_days(scores: np.ndarray) -> np.ndarray:
    return np.isfinite(scores).any(axis=1)


def _rank_pct(sc: np.ndarray, ok: np.ndarray) -> np.ndarray:
    pct = np.full(sc.shape, np.nan)
    pct[ok] = pd.Series(sc[ok]).rank(pct=True).to_numpy()
    return pct


@dataclass(frozen=True)
class BandBook:
    """Dollar-neutral long/short on the decision grid with a no-trade band: enter the top/bottom `frac_in`, keep a name until it leaves the
    top/bottom `frac_out`. frac_out = frac_in is the plain decile book. `every` = rebalance on every k-th decision day (4 -> about monthly).
    Weights are equal within a side and sum to gross/2 per side; names that stop trading drop out of the book the next day."""
    frac_in: float = 0.10
    frac_out: float = 0.10
    every: int = 1
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        T, N = scores.shape
        uni = ctx.universe
        dec = decision_days(scores)
        w = np.zeros((T, N))
        last = np.zeros(N)
        held_l = np.zeros(N, bool)
        held_s = np.zeros(N, bool)
        nth = -1
        for t in range(T):
            if dec[t]:
                nth += 1
            if dec[t] and nth % self.every == 0:
                sc = scores[t]
                ok = uni[t] & np.isfinite(sc)
                n = int(ok.sum())
                last = np.zeros(N)
                held_l &= ok
                held_s &= ok
                if n >= 20:
                    k = max(int(n * self.frac_in), 1)
                    pct = _rank_pct(sc, ok)
                    keep_l = held_l & (pct >= 1 - self.frac_out)
                    keep_s = held_s & (pct <= self.frac_out)
                    order = np.argsort(np.where(ok, sc, np.nan))[:n]            # ascending, nan last
                    longs = list(np.flatnonzero(keep_l))
                    for i in order[::-1]:
                        if len(longs) >= k:
                            break
                        if i not in longs and not keep_s[i]:
                            longs.append(i)
                    shorts = list(np.flatnonzero(keep_s))
                    for i in order:
                        if len(shorts) >= k:
                            break
                        if i not in shorts and i not in longs:
                            shorts.append(i)
                    held_l = np.zeros(N, bool)
                    held_l[longs] = True
                    held_s = np.zeros(N, bool)
                    held_s[shorts] = True
                    last[longs] = (self.gross / 2) / len(longs)
                    last[shorts] = -(self.gross / 2) / len(shorts)
                else:
                    held_l[:] = False
                    held_s[:] = False
            else:
                last = np.where(uni[t], last, 0.0)
            w[t] = last
        return w


@dataclass(frozen=True)
class BarrierBook:
    """Long/short book that exits the way a desk does: a stop, a profit target and a time exit.
    On each decision day, open a position in the top/bottom `frac` of the scores (select='decile') or in every name whose score is +1/-1
    (select='sign'); skip names already held. Each position closes at the first of: a barrier (+-c*sigma*sqrt(H), checked at daily closes, executed
    at the next open), or H days (c=None means time exit only). Every position has the same size, (gross/2)/max_per_side, so the book's gross
    exposure floats below `gross`; at most max_per_side names per side. Decisions use data up to the close; an exit uses the path up to that close."""
    H: int = 21
    c: float | None = 1.0
    frac: float = 0.10
    select: str = "decile"
    max_per_side: int = 120
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        W = world_for(ctx.panel)
        g = ctx.panel.g
        T, N = scores.shape
        uni = ctx.universe
        dec = decision_days(scores)
        # exit offsets by decision day (index into W.dec): barrier touch day, or H
        dpos = {int(d): j for j, d in enumerate(W.dec)}
        if self.c is not None:
            tb = W.barrier(self.H, self.c)
            exit_k = np.where(tb["k"] > 0, tb["k"], self.H)
        else:
            exit_k = np.full((W.D, N), self.H)
        w = np.zeros((T, N))
        pos = np.zeros(N)
        exit_day = np.full(N, 10 ** 9)
        entry_sid = np.full(N, -1)
        size = (self.gross / 2) / self.max_per_side
        for t in range(T):
            if (pos != 0).any():
                gone = (pos != 0) & (~uni[t] | (g.sid[t] != entry_sid))
                done = (pos != 0) & (exit_day <= t)
                pos[gone | done] = 0.0
            if dec[t] and t in dpos:
                sc = scores[t]
                ok = uni[t] & np.isfinite(sc)
                n = int(ok.sum())
                if n >= (20 if self.select == "decile" else 1):
                    if self.select == "decile":
                        k = max(int(n * self.frac), 1)
                        order = np.argsort(np.where(ok, sc, np.nan))[:n]
                        want_l = np.zeros(N, bool)
                        want_s = np.zeros(N, bool)
                        want_l[order[-k:]] = True
                        want_s[order[:k]] = True
                        rank_key = sc
                    else:
                        want_l = ok & (sc > 0)
                        want_s = ok & (sc < 0)
                        rank_key = np.abs(sc)
                    for want, sgn in ((want_l, 1.0), (want_s, -1.0)):
                        free = want & (pos == 0)
                        room = self.max_per_side - int((pos == sgn).sum())
                        idx = np.flatnonzero(free)
                        if len(idx) > room:
                            idx = idx[np.argsort(-np.abs(rank_key[idx]))[:max(room, 0)]]
                        pos[idx] = sgn
                        entry_sid[idx] = g.sid[t, idx]
                        exit_day[idx] = t + exit_k[dpos[t], idx]
            w[t] = pos * size
        return w


def make_strategy(name: str, family: str, scores: np.ndarray, portfolio) -> Strategy:
    return Strategy(name=name, family=family, features=(), signal=ScoreSignal(scores), portfolio=portfolio)


def run(name: str, family: str, scores: np.ndarray, portfolio, panel: Panel, reg: TrialRegistry, cfg: FactoryConfig):
    """One variant = one evaluate() call = one registry row. The only way a number in an I5 script is produced."""
    ts = evaluate(make_strategy(name, family, scores, portfolio), cfg, data=panel, registry=reg)
    ts.cite()                                                    # raises for an unregistered run: nothing quotable leaves without its N
    return ts


def cfg_for(cost_mult: float = 1.0, start: int = OOS0, commission_bps: float = 0.0, lags: tuple = (), cost_sweep: tuple = (2.0,), monkeys: int = 0) -> FactoryConfig:
    return FactoryConfig(cost_mult=cost_mult, start=start, commission_bps=commission_bps, lags=lags, cost_sweep=cost_sweep, monkeys=monkeys)


def row_of(ts, extra: dict | None = None) -> dict:
    edge = float(np.mean(ts.gross_returns) * 252) / ts.turnover_x * 1e4 if ts.turnover_x > 0 else float("nan")        # bps of gross return per unit traded
    cost = ts.cost_drag_pct / 100 / ts.turnover_x * 1e4 if ts.turnover_x > 0 else float("nan")
    d = {"strategy": ts.strategy, "trial": ts.n_trials, "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"],
         "net_sharpe_2x": ts.cost_net_sharpe.get("2x"), "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct,
         "edge_bps_per_unit": round(edge, 1), "cost_bps_per_unit": round(cost, 1),
         "net_cagr_pct": ts.net["cagr_pct"], "net_max_dd_pct": ts.net["max_dd_pct"]}
    if extra:
        d.update(extra)
    return d


def paired_ci(a, b, seed: int = 0) -> dict:
    """Bootstrap interval for the annualised Sharpe of the DIFFERENCE of two daily net-return series (a - b): is the gap bigger than noise?"""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    ci = evalkit.sharpe_ci(d, n_boot=2000, seed=seed)
    return {"diff_sharpe": round(ci["point"], 2), "lo": round(ci["lo"], 2), "hi": round(ci["hi"], 2), "p_below_zero": round(ci["p_below_zero"], 3)}
