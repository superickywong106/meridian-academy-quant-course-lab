"""I6.4 (free preview): agentic alpha mining. An agent tests 10,000 formulaic factors overnight. Who counts the trials?

Run (numpy + pandas only; about 5-6 minutes on 4 vCPUs, deterministic):
    python3 course_lab/experiments/i6_agent_mining.py

THE SETUP (all SIMULATED; a seeded random generator stands in for the LLM that proposes formulas)
  * Market      the Ground-Truth Market, seed 3, SUBSAMPLED to the first 150 of its 500 stock slots (slots are exchangeable) to keep
                10,000 evaluations fast. Universe = stocks with at least 255 days of history, so no window straddles an IPO.
  * Volume      the GTM has no daily volume, so a synthetic dollar volume is built: gtm.adv_musd x lognormal noise x exp(15 |return|).
                It carries no alpha beyond the size of the day's move.
  * Formulas    WorldQuant-style expression trees (depth <= 3) over close, open, ret, ret_on, ret_id and volume. Operators: delay, delta,
                ts_mean, ts_std, ts_sum, ts_min, ts_max, corr, rank, zscore, abs, neg, sign, log and + - x /. Windows are drawn from
                {2,3,5,10,15,20,30,40,60,90,120,125,150,200,250}. The grammar was fixed before the first run and not tuned afterwards.
  * Evaluation  weights = clipped cross-sectional z-score of the formula, dollar-neutral, gross 1, rebalanced daily. The gross daily return
                of the book decided at close t is w[t] . (r_id[t+1] + r_on[t+2]), which is exactly what gtm.pnl_from_weights pays under the
                T+1 open rule before costs. t-stat = Sharpe x sqrt(years). The agent reports |t| (it flips the sign of a negative factor).
  * Split       development Y01-Y08 (rows 252-2267), HIDDEN HOLDOUT Y09-Y12 (rows 2268-3273). The agent's loop only ever sees development.
  * Tool        MiningTool: the agent can call propose(formula). The wrapper holds the budget (max_trials), appends one row per proposal to
                the hash-chained factory.TrialRegistry (fixed clock), and exposes only a READ-ONLY view of it. The budget is not an argument.
  * Gate        a human opens the holdout ONCE, for the shortlist (in-sample |t| > 3) only, and applies lines fixed before the run (GATE below).
                SHIP needs all three: DSR >= 0.95 at N = 10,000 (development years), holdout t >= 2 with the same sign, net Sharpe > 0 at 1x costs
                through gtm.pnl_from_weights. HOLD = holdout and costs pass but DSR does not: referred to ONE pre-registered confirmation on 10 new
                markets (seeds 101-110, the policy-v1 rule: median net Sharpe > 0 and at least 70% of markets positive). REJECT = fails the holdout or costs.
  * Grader      the GTM knows the planted signals (g.true_mom, g.true_rev). A factor is called momentum-like or reversal-like when its mean
                daily cross-sectional correlation with a planted signal is at least 0.5 in absolute value; volatility-like when it correlates 0.5 with
                trailing 120-day volatility (a persistent risk exposure, not a planted edge); otherwise noise. The agent never sees this.

OUTPUTS (course_lab/outputs/L2/i6/)
  agent_summary.json          headline numbers: best in-sample t, its out-of-sample t, count with t > 3, DSR at N = 10,000, rediscovery, gate
  agent_trials.jsonl          the registry written by the tool: 10,000 hash-chained rows (fixed clock)
  agent_shortlist.csv         every factor with in-sample |t| > 3: formula, dev t, holdout t, DSR, net Sharpe, grader label, gate verdict
  agent_funnel.csv            what each rule would have shipped, with the grader's count of planted vs not-planted
  agent_confirmation.csv      the HOLD factors on 10 new markets
  agent_dsr_vs_n.csv          the best factor's DSR for N = 1 ... 10,000
  agent_by_label.csv          the grader's view of all 10,000 formulas
  agent_t_hist.csv            histogram of in-sample |t| over all 10,000 (and the null expectation)
  agent_best_so_far.csv       best in-sample |t| after n proposals (the curve N is hiding)
  agent_clusters.csv          the shortlist grouped into near-duplicates (|corr| of daily returns >= 0.7)
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i6_common as C  # noqa: E402
from evalkit import deflated_sharpe_report, effective_n, expected_max_sharpe  # noqa: E402
from factory import TrialRegistry  # noqa: E402

warnings.filterwarnings("ignore")
N_SLOTS = 150
MAX_TRIALS = 10_000
AGENT_SEED = 41
DEV_END = C.START + 8 * 252                      # holdout starts here (Y09)
WINDOWS = [2, 3, 5, 10, 15, 20, 30, 40, 60, 90, 120, 125, 150, 200, 250]
MIN_AGE = 255
T_SHORTLIST = 3.0
GATE = {"dsr_at_least": 0.95, "holdout_t_at_least": 2.0, "net_sharpe_1x_above": 0.0, "dup_corr_at_most": 0.7, "grader_corr": 0.5}
REGISTRY = os.path.join(C.OUT, "agent_trials.jsonl")


# ------------------------------------------------------------------------------------------------ data
class Data:
    """The subsampled market and the terminals formulas are built from."""

    def __init__(self, g):
        self.g = g
        sl = slice(0, N_SLOTS)
        self.T = g.r.shape[0]
        ret = np.nan_to_num(g.r[:, sl])
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)   # noqa: E731
        self.ret, self.ret_on, self.ret_id = f32(ret), f32(np.nan_to_num(g.r_on[:, sl])), f32(np.nan_to_num(g.r_id[:, sl]))
        idx = g.adjusted_index()[:, sl]
        prev = np.vstack([idx[:1], idx[:-1]])
        self.close = f32(idx)
        self.open = f32(prev * (1 + np.nan_to_num(g.r_on[:, sl])))
        rng = np.random.default_rng(63)
        adv = np.nan_to_num(g.adv_musd[:, sl])
        self.volume = f32(adv * np.exp(0.4 * rng.standard_normal(ret.shape) + 15.0 * np.abs(ret)))
        self.univ = (g.sid[:, sl] >= 0) & (g.age[:, sl] >= MIN_AGE)
        T = self.T
        # forward gross return of the book decided at close t: open t+1 -> open t+2 = r_id[t+1] + r_on[t+2]
        fwd = np.zeros(ret.shape, dtype=np.float64)
        fwd[:-2] = np.nan_to_num(g.r_id[:, sl])[1:-1] + np.nan_to_num(g.r_on[:, sl])[2:]
        self.fwd_all = fwd
        self.tm, self.tr = f32(g.true_mom[:, sl]), f32(g.true_rev[:, sl])
        self.vol120 = OPS_TS["ts_std"](self.ret, 120)        # trailing volatility: a persistent risk exposure the grader checks for
        self.terminals = {"close": self.close, "open": self.open, "ret": self.ret, "ret_on": self.ret_on, "ret_id": self.ret_id, "volume": self.volume}
        self.dev = np.arange(C.START, DEV_END)
        self.hold = np.arange(DEV_END, T - 3)


# ------------------------------------------------------------------------------------------------ operators (all finite in, finite out)
def _clean(x):
    """Replace NaN/inf by 0 (fast path: one sum tells us whether anything is wrong)."""
    if np.isfinite(x.sum(dtype=np.float64)) and np.abs(x).max() < 1e6:
        return x
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)


def _roll_sum(x, d):
    c = np.cumsum(x, axis=0, dtype=np.float64)                 # float64 accumulator: a window sum is a difference of two big sums
    out = c.copy()
    out[d:] = c[d:] - c[:-d]
    return out.astype(np.float32)


def delay(x, d):
    out = np.zeros_like(x)
    out[d:] = x[:-d]
    return out


OPS_TS = {
    "delay": delay,
    "delta": lambda x, d: x - delay(x, d),
    "ts_sum": _roll_sum,
    "ts_mean": lambda x, d: _roll_sum(x, d) / d,
    "ts_std": lambda x, d: np.sqrt(np.maximum(_roll_sum(x * x, d) / d - (_roll_sum(x, d) / d) ** 2, 0.0)),
    "ts_min": lambda x, d: _clean(pd.DataFrame(x).rolling(d, min_periods=1).min().to_numpy(dtype=np.float32)),
    "ts_max": lambda x, d: _clean(pd.DataFrame(x).rolling(d, min_periods=1).max().to_numpy(dtype=np.float32)),
}
OPS_UN = {
    "abs": np.abs, "neg": np.negative, "sign": np.sign,
    "log": lambda x: np.log(np.abs(x) + np.float32(1e-9)),
    "zscore": lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + np.float32(1e-12)),
    "rank": lambda x: (np.argsort(np.argsort(x, axis=1), axis=1) / np.float32(x.shape[1])).astype(np.float32),
}
OPS_BIN = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply,
    "div": lambda a, b: a / np.where(np.abs(b) < 1e-9, np.float32(1e-9), b),
}


def corr(x, y, d):
    n = float(d)
    sx, sy, sxy = _roll_sum(x, d), _roll_sum(y, d), _roll_sum(x * y, d)
    vx, vy = _roll_sum(x * x, d) - sx * sx / n, _roll_sum(y * y, d) - sy * sy / n
    return (sxy - sx * sy / n) / np.sqrt(np.maximum(vx * vy, np.float32(1e-12)))


class Node:
    __slots__ = ("op", "args", "win")

    def __init__(self, op, args, win=None):
        self.op, self.args, self.win = op, args, win

    def __str__(self):
        if self.op == "term":
            return self.args[0]
        a = ", ".join(str(x) for x in self.args)
        return f"{self.op}({a}{', ' + str(self.win) if self.win else ''})"

    def n_ops(self):
        return 0 if self.op == "term" else 1 + sum(x.n_ops() for x in self.args)


def term(name):
    return Node("term", (name,))


def random_tree(rng: np.random.Generator, depth: int = 3) -> Node:
    if depth == 0 or rng.random() < 0.18:
        return term(["close", "open", "ret", "ret_on", "ret_id", "volume"][rng.integers(0, 6)])
    u = rng.random()
    if u < 0.46:
        op = list(OPS_TS)[rng.integers(0, len(OPS_TS))]
        return Node(op, (random_tree(rng, depth - 1),), int(WINDOWS[rng.integers(0, len(WINDOWS))]))
    if u < 0.62:
        op = list(OPS_UN)[rng.integers(0, len(OPS_UN))]
        return Node(op, (random_tree(rng, depth - 1),))
    if u < 0.94:
        op = list(OPS_BIN)[rng.integers(0, len(OPS_BIN))]
        return Node(op, (random_tree(rng, depth - 1), random_tree(rng, depth - 1)))
    return Node("corr", (random_tree(rng, depth - 1), random_tree(rng, depth - 1)), int(WINDOWS[rng.integers(0, len(WINDOWS))]))


class Evaluator:
    """Evaluates trees with a small cache of sub-expressions (many formulas share ts_mean(ret, 20) and friends)."""

    def __init__(self, data: Data, cache_size: int = 160):
        self.d = data
        self.cache: dict[str, np.ndarray] = {}
        self.order: list[str] = []
        self.cache_size = cache_size

    def value(self, node: Node) -> np.ndarray:
        if node.op == "term":
            return self.d.terminals[node.args[0]]
        key = str(node)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        a = [self.value(x) for x in node.args]
        if node.op in OPS_TS:
            v = OPS_TS[node.op](a[0], node.win)
        elif node.op in OPS_UN:
            v = OPS_UN[node.op](a[0])
        elif node.op in OPS_BIN:
            v = OPS_BIN[node.op](a[0], a[1])
        else:
            v = corr(a[0], a[1], node.win)
        v = _clean(v.astype(np.float32, copy=False))
        if node.n_ops() >= 2:
            self.cache[key] = v
            self.order.append(key)
            if len(self.order) > self.cache_size:
                self.cache.pop(self.order.pop(0), None)
        return v


def to_weights(F: np.ndarray, univ: np.ndarray) -> np.ndarray:
    """Clipped cross-sectional z-score, dollar-neutral, gross 1. Days with fewer than 30 valid names are flat."""
    v = univ.astype(np.float32)
    n = v.sum(1, keepdims=True)
    nn = np.maximum(n, 1)
    mu = (F * v).sum(1, keepdims=True) / nn
    d = (F - mu) * v
    sd = np.sqrt((d * d).sum(1, keepdims=True) / nn)
    z = np.clip(d / np.where(sd < 1e-9, np.float32(np.inf), sd), -3, 3) * v
    z = z - (z.sum(1, keepdims=True) / nn) * v
    gross = np.abs(z).sum(1, keepdims=True)
    return np.where((n >= 30) & (gross > 0), z / np.where(gross > 0, gross, 1), np.float32(0.0)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ the tool wrapper the agent talks to
class CachedRegistry(TrialRegistry):
    """factory.TrialRegistry with an in-memory copy of its rows, so 10,000 appends do not re-read the file 10,000 times.
    The chain logic is the parent's; only rows() is cached. verify() on a FRESH TrialRegistry reads the file from disk."""

    def __init__(self, path, clock=None):
        super().__init__(path, clock)
        self._cache = None

    def rows(self):
        if self._cache is None:
            self._cache = super().rows()
        return self._cache

    def append(self, **fields):
        row = super().append(**fields)
        self._cache.append(row)
        return row


class RegistryView:
    """What the agent may touch: read-only. No append, no delete, no path."""

    def __init__(self, reg: CachedRegistry):
        self._reg = reg

    @property
    def n(self) -> int:
        return len(self._reg.rows())

    def anchor(self):
        return self._reg.anchor()


class BudgetExhausted(RuntimeError):
    pass


class MiningTool:
    """The only door between the agent and the data. Holds the budget, the registry and the holdout."""

    def __init__(self, data: Data, registry: CachedRegistry, max_trials: int):
        self._d, self._reg, self._max = data, registry, max_trials
        self._ev = Evaluator(data)
        self.registry = RegistryView(registry)
        self.holdout_reads_by_agent = 0
        self._holdout_opened = False
        self.series: dict[int, np.ndarray] = {}                     # full-period daily returns kept for promising factors
        self.trees: dict[int, Node] = {}

    @property
    def max_trials(self) -> int:                                    # read-only on purpose
        return self._max

    def propose(self, tree: Node) -> dict:
        if self.registry.n >= self._max:
            raise BudgetExhausted(f"budget of {self._max} trials is spent")
        d = self._d
        F = self._ev.value(tree)
        W = to_weights(F, d.univ)
        P = (W * d.fwd_all).sum(1, dtype=np.float64)
        dev = P[d.dev]
        sd = dev.std(ddof=1)
        t = float(dev.mean() / sd * math.sqrt(len(dev))) if sd > 1e-14 else 0.0
        status = "ok" if sd > 1e-14 else "degenerate"
        sub = d.dev[::10]                                        # the grader looks at every 10th development day (cheaper, same answer)
        Ws, v = W[sub], d.univ[sub].astype(np.float32)
        ww = np.sqrt(np.maximum((Ws ** 2).sum(1), 1e-18))
        cm = (Ws * d.tm[sub]).sum(1) / (ww * np.sqrt(np.maximum((d.tm[sub] ** 2 * v).sum(1), 1e-18)))
        cr = (Ws * d.tr[sub]).sum(1) / (ww * np.sqrt(np.maximum((d.tr[sub] ** 2 * v).sum(1), 1e-18)))
        vz = d.vol120[sub] - (d.vol120[sub] * v).sum(1, keepdims=True) / np.maximum(v.sum(1, keepdims=True), 1)
        cv = (Ws * vz * v).sum(1) / (ww * np.sqrt(np.maximum((vz ** 2 * v).sum(1), 1e-18)))
        row = self._reg.append(factor=str(tree), n_ops=tree.n_ops(), dev_t=round(t, 3), status=status)
        k = row["trial"]
        if abs(t) >= 2.5:
            self.series[k] = P.copy()
            self.trees[k] = tree
        return {"trial": k, "dev_t": t, "dev_sharpe": float(dev.mean() / sd * math.sqrt(252)) if sd > 1e-14 else 0.0,
                "corr_mom": float(cm.mean()), "corr_rev": float(cr.mean()), "corr_vol": float(cv.mean())}

    # the human gate: the holdout opens once, for a named shortlist
    def open_holdout_once(self, trials: list[int]) -> dict[int, np.ndarray]:
        if self._holdout_opened:
            raise PermissionError("the holdout was already opened once; it is no longer hidden")
        self._holdout_opened = True
        h = self._d.hold
        return {k: self.series[k][h] for k in trials}


# ------------------------------------------------------------------------------------------------ main
def label(cm: float, cr: float, cv: float = 0.0) -> str:
    if abs(cm) >= GATE["grader_corr"]:
        return "momentum-like"
    if abs(cr) >= GATE["grader_corr"]:
        return "reversal-like"
    if abs(cv) >= GATE["grader_corr"]:
        return "volatility-like"
    return "noise"


def sharpe_ann(x) -> float:
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(252))


def tstat_of(x) -> float:
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(len(x)))


def main():
    t0 = time.time()
    C.ensure_out()
    g, pit = C.setup()
    data = Data(g)
    if os.path.exists(REGISTRY):
        os.remove(REGISTRY)
    reg = CachedRegistry(REGISTRY, clock=C.FIXED_CLOCK)
    tool = MiningTool(data, reg, MAX_TRIALS)
    rng = np.random.default_rng(AGENT_SEED)

    # ---------- the overnight loop (what the agent does) ----------
    rec = []
    best = 0.0
    seen = {}
    for k in range(MAX_TRIALS):
        tree = random_tree(rng)
        res = tool.propose(tree)
        t = abs(res["dev_t"])
        best = max(best, t)
        rec.append((res["trial"], str(tree), tree.n_ops(), res["dev_t"], res["dev_sharpe"], res["corr_mom"], res["corr_rev"], res["corr_vol"], best))
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1} proposals, best |t| so far {best:.2f}, {time.time() - t0:.0f}s", flush=True)
    try:
        tool.propose(random_tree(rng))
        raise AssertionError("the budget should have stopped the 10,001st proposal")
    except BudgetExhausted:
        pass
    df = pd.DataFrame(rec, columns=["trial", "formula", "n_ops", "dev_t", "dev_sharpe", "corr_mom", "corr_rev", "corr_vol", "best_abs_t_so_far"])
    df["abs_t"] = df.dev_t.abs()
    df["label"] = [label(a, b, c) for a, b, c in zip(df.corr_mom, df.corr_rev, df.corr_vol)]
    ok, msg = TrialRegistry(REGISTRY).verify(expected_n=MAX_TRIALS)
    assert ok, msg


    # ---------- what the loop produced ----------
    from statistics import NormalDist
    nd = NormalDist()
    n_distinct = int(df.formula.nunique())
    t3 = df[df.abs_t > T_SHORTLIST].copy()
    best_row = df.loc[df.abs_t.idxmax()]
    p3 = 2 * (1 - nd.cdf(3.0))
    lab = df.groupby("label").agg(n_formulas=("trial", "size"), best_abs_t=("abs_t", "max"), n_t_gt_2=("abs_t", lambda s: int((s > 2).sum())),
                                  n_t_gt_3=("abs_t", lambda s: int((s > 3).sum()))).reset_index()
    n_noise_all = int((df.label == "noise").sum())
    null_expected_noise = n_noise_all * p3

    # ---------- the human gate opens the hidden holdout ONCE, for the shortlist ----------
    short_trials = [int(k) for k in t3.trial]
    hold_series = tool.open_holdout_once(short_trials)
    sign = {int(r.trial): (1.0 if r.dev_t >= 0 else -1.0) for r in t3.itertuples()}
    t3["hold_t"] = [tstat_of(sign[int(k)] * hold_series[int(k)]) for k in t3.trial]
    t3["hold_sharpe"] = [sharpe_ann(sign[int(k)] * hold_series[int(k)]) for k in t3.trial]
    try:
        tool.open_holdout_once([])
        raise AssertionError("second holdout open should fail")
    except PermissionError:
        pass

    # ---------- DSR at N = 10,000 (development years only) ----------
    trial_sharpes = df.dev_sharpe.to_numpy()              # SIGNED annualised Sharpe of every trial: the spread of what the agent tried
    null_sd = math.sqrt(252 / len(data.dev))
    dsr = []
    for k in t3.trial:
        x = sign[int(k)] * tool.series[int(k)][data.dev]
        dsr.append(deflated_sharpe_report(x, trial_sharpes, n_trials=MAX_TRIALS)["dsr"])
    t3["dsr_n10000"] = dsr
    bk = int(best_row.trial)
    best_dev = sign[bk] * tool.series[bk][data.dev]
    best_rep = deflated_sharpe_report(best_dev, trial_sharpes, n_trials=MAX_TRIALS)
    null_trials = np.random.default_rng(0).normal(0, null_sd, MAX_TRIALS)
    best_rep0 = deflated_sharpe_report(best_dev, null_trials, n_trials=MAX_TRIALS)
    dsr_vs_n = []
    for n in (1, 10, 100, 1000, 10000):
        a, b = deflated_sharpe_report(best_dev, trial_sharpes, n_trials=n), deflated_sharpe_report(best_dev, null_trials, n_trials=n)
        dsr_vs_n.append({"n_trials": n, "sr0_annual_trial_spread": round(a["sr0_annual"], 2), "dsr_trial_spread": round(a["dsr"], 3),
                         "sr0_annual_noise_spread": round(b["sr0_annual"], 2), "dsr_noise_spread": round(b["dsr"], 3)})
    C.save_csv("agent_dsr_vs_n.csv", pd.DataFrame(dsr_vs_n))

    # ---------- the real harness: net Sharpe at 1x and 2x costs for the shortlist (T+1 open, half-spreads) ----------
    N_full = g.r.shape[1]
    ev = Evaluator(data)
    net_1x, net_2x, turn = [], [], []
    for k in t3.trial:
        k = int(k)
        W = to_weights(ev.value(tool.trees[k]), data.univ) * sign[k]
        Wf = np.zeros((data.T, N_full))
        Wf[:, :N_SLOTS] = W
        res = C.gtm.pnl_from_weights(g, Wf, "t+1_open", cost_mult=1.0)
        net_1x.append(sharpe_ann(res["net"][C.START:]))
        net_2x.append(sharpe_ann(C.gtm.pnl_from_weights(g, Wf, "t+1_open", cost_mult=2.0)["net"][C.START:]))
        turn.append(float(res["turnover"][C.START:].mean() * 252))
    t3["net_sharpe_1x"], t3["net_sharpe_2x"], t3["turnover_x_per_year"] = net_1x, net_2x, turn

    # ---------- homogeneity ----------
    M = np.array([sign[int(k)] * tool.series[int(k)][data.dev] for k in t3.trial]).T
    cm_ = np.corrcoef(M, rowvar=False)
    order = np.argsort(-t3.abs_t.to_numpy())
    cluster = -np.ones(len(t3), dtype=int)
    reps = []
    for i in order:
        for ci, j in enumerate(reps):
            if abs(cm_[i, j]) >= GATE["dup_corr_at_most"]:
                cluster[i] = ci
                break
        else:
            reps.append(i)
            cluster[i] = len(reps) - 1
    t3["cluster"] = cluster
    eff_n_short = effective_n(M)

    # ---------- the gate: SHIP / HOLD / REJECT ----------
    t3["g_dsr"] = t3.dsr_n10000 >= GATE["dsr_at_least"]
    t3["g_holdout"] = t3.hold_t >= GATE["holdout_t_at_least"]
    t3["g_cost"] = t3.net_sharpe_1x > GATE["net_sharpe_1x_above"]
    t3["verdict"] = np.where(t3.g_dsr & t3.g_holdout & t3.g_cost, "SHIP", np.where(t3.g_holdout & t3.g_cost, "HOLD", "REJECT"))

    # ---------- the one-shot confirmation the HOLD factors are referred to: 10 NEW markets (seeds 101-110, as policy-v1 I2.6) ----------
    hold_ids = [int(k) for k in t3[t3.verdict == "HOLD"].trial]
    conf = {k: {"gross": [], "net": []} for k in hold_ids}
    for seed in range(101, 111):
        gs = C.gtm.generate(C.gtm.GTMConfig(seed=seed))
        ds = Data(gs)
        evs = Evaluator(ds)
        for k in hold_ids:
            Ws = to_weights(evs.value(tool.trees[k]), ds.univ) * sign[k]
            Wf = np.zeros((ds.T, N_full))
            Wf[:, :N_SLOTS] = Ws
            res = C.gtm.pnl_from_weights(gs, Wf, "t+1_open", cost_mult=1.0)
            conf[k]["gross"].append(sharpe_ann(res["gross"][C.START:]))
            conf[k]["net"].append(sharpe_ann(res["net"][C.START:]))
    crow = []
    lab_of = t3.set_index("trial").label.to_dict()
    for k in hold_ids:
        gnet = np.array(conf[k]["net"])
        passed = bool(np.median(gnet) > 0 and (gnet > 0).mean() >= 0.7)
        crow.append({"trial": k, "formula": str(tool.trees[k]), "label": lab_of[k], "dev_t": round(float(t3.set_index("trial").dev_t[k]), 2), "hold_t": round(float(t3.set_index("trial").hold_t[k]), 2),
                     "net_sharpe_1x_dev_and_hold": round(float(t3.set_index("trial").net_sharpe_1x[k]), 2),
                     "fresh_gross_sharpe_median": round(float(np.median(conf[k]["gross"])), 2), "fresh_net_sharpe_median": round(float(np.median(gnet)), 2),
                     "fresh_net_share_positive": round(float((gnet > 0).mean()), 2), "confirmed": passed})
    confdf = pd.DataFrame(crow)
    C.save_csv("agent_confirmation.csv", confdf)

    # ---------- the funnel: what each rule would have shipped ----------
    def tally(sub):
        return {"shipped": int(len(sub)), "momentum_like": int((sub.label == "momentum-like").sum()), "reversal_like": int((sub.label == "reversal-like").sum()),
                "not_planted": int((~sub.label.isin(["momentum-like", "reversal-like"])).sum())}
    conf_ok = set(confdf[confdf.confirmed].trial) if len(confdf) else set()
    funnel = [
        {"stage": "10,000 formulas proposed", **{"shipped": MAX_TRIALS, "momentum_like": int((df.label == "momentum-like").sum()), "reversal_like": int((df.label == "reversal-like").sum()),
                                               "not_planted": int((~df.label.isin(["momentum-like", "reversal-like"])).sum())}},
        {"stage": "no gate: ship everything with in-sample |t| > 3", **tally(t3)},
        {"stage": "+ hidden holdout, same sign, t >= 2 (opened once)", **tally(t3[t3.g_holdout])},
        {"stage": "+ net Sharpe > 0 at 1x costs", **tally(t3[t3.g_holdout & t3.g_cost])},
        {"stage": "+ DSR >= 0.95 at N = 10,000 (the SHIP line)", **tally(t3[t3.verdict == "SHIP"])},
        {"stage": "HOLD: referred to one pre-registered confirmation, then confirmed on 10 new markets", **tally(t3[t3.trial.isin(conf_ok)])},
    ]
    C.save_csv("agent_funnel.csv", pd.DataFrame(funnel))

    # ---------- why a volatility formula can earn money in this market: distress delistings hit volatile stocks more often ----------
    r_all = np.nan_to_num(g.r)
    vol_all = pd.DataFrame(r_all).rolling(120).std().to_numpy()
    dd = g.events[g.events.event == "delist_distress"]
    dist = np.zeros(g.r.shape, dtype=bool)
    for day, sid_ in zip(dd.day, dd.stock_id):
        slot_ = np.where(g.sid[day] == sid_)[0]
        if len(slot_):
            dist[day, slot_[0]] = True
    acc = {"low": [], "mid": [], "high": []}
    for t_ in range(300, g.r.shape[0] - 260, 60):
        v_, ok_ = vol_all[t_], pit[t_] & (g.age[t_] >= 255)
        q_ = np.quantile(v_[ok_], [1 / 3, 2 / 3])
        fut = dist[t_ + 1:t_ + 253].any(0)
        for lab_, m_ in (("low", ok_ & (v_ <= q_[0])), ("mid", ok_ & (v_ > q_[0]) & (v_ <= q_[1])), ("high", ok_ & (v_ > q_[1]))):
            acc[lab_].append(float(fut[m_].mean()))
    vol_mech = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}

    # ---------- the numbers for the lesson ----------
    best_k_hold = float(t3.set_index("trial").hold_t[bk])
    reversal_best = lab[lab.label == "reversal-like"]
    out = {
        "setup": {"n_slots_used": N_SLOTS, "of_slots": int(g.r.shape[1]), "max_trials": MAX_TRIALS, "dev_days": int(len(data.dev)), "holdout_days": int(len(data.hold)),
                  "dev_years": round(len(data.dev) / 252, 1), "holdout_years": round(len(data.hold) / 252, 1), "agent_seed": AGENT_SEED, "windows": WINDOWS, "grammar_depth": 3,
                  "note": "SIMULATED agent: a seeded random formula generator stands in for the LLM; volume is synthetic"},
        "registry": {"n": MAX_TRIALS, "verify": msg, "anchor": list(TrialRegistry(REGISTRY).anchor()), "budget_stopped_10001st": True, "distinct_formulas": n_distinct,
                     "duplicate_proposals": MAX_TRIALS - n_distinct, "holdout_reads_by_agent_loop": tool.holdout_reads_by_agent},
        "headline": {
            "best_abs_t_in_sample": round(float(best_row.abs_t), 2), "best_trial": bk, "best_formula": best_row.formula, "best_label": best_row.label,
            "best_dev_sharpe": round(abs(float(best_row.dev_sharpe)), 2), "best_holdout_t": round(best_k_hold, 2),
            "count_t_gt_3": int(len(t3)), "count_t_gt_3_expected_if_all_noise": round(MAX_TRIALS * p3, 1),
            "count_t_gt_2": int((df.abs_t > 2).sum()), "count_t_gt_2_expected_if_all_noise": round(MAX_TRIALS * 2 * (1 - nd.cdf(2.0)), 1),
            "dsr_best_at_n10000": round(best_rep["dsr"], 3), "sr0_expected_best_of_n_annual": round(best_rep["sr0_annual"], 2), "cross_trial_sharpe_spread": round(best_rep["sr_std_annual"], 2),
            "dsr_best_with_noise_only_spread": round(best_rep0["dsr"], 3), "sr0_with_noise_only_spread": round(best_rep0["sr0_annual"], 2), "noise_only_spread": round(null_sd, 3),
            "psr_vs_zero_best": round(best_rep["psr_vs_zero"], 3), "years_dev": round(best_rep["years"], 1), "t_hurdle_bonferroni_n10000": round(nd.inv_cdf(1 - 0.05 / (2 * MAX_TRIALS)), 2),
            "sharpe_needed_for_dsr_pass_note": "DSR >= 0.95 needs the best Sharpe to beat SR0 by about 1.65 standard errors",
        },
        "grader": {"labels_all_10000": df.label.value_counts().to_dict(), "labels_in_t_gt_3_list": t3.label.value_counts().to_dict(), "by_label": lab.round(2).to_dict(orient="records"),
                   "noise_formulas": n_noise_all, "noise_false_positives_expected_t_gt_3": round(null_expected_noise, 1)},
        "gate": {"lines": GATE, "effective_n_of_shortlist": round(eff_n_short, 1), "clusters_in_shortlist": int(len(reps)), "verdicts": t3.verdict.value_counts().to_dict(),
                 "hold_factors": hold_ids, "confirmed": sorted(int(k) for k in conf_ok)},
        "funnel": funnel, "dsr_vs_n": dsr_vs_n,
        "volatility_mechanism": {"p_distress_delisting_next_year_by_trailing_vol_tercile": vol_mech,
                                 "note": "computed every 60 days from Y01; the GTM delists a stock at -50% when it falls 85% from its peak, which volatile stocks reach more often"},
        "reversal": reversal_best.round(2).to_dict(orient="records"),
    }
    cols = ["trial", "formula", "n_ops", "dev_t", "abs_t", "hold_t", "hold_sharpe", "dsr_n10000", "net_sharpe_1x", "net_sharpe_2x", "turnover_x_per_year",
            "corr_mom", "corr_rev", "corr_vol", "label", "cluster", "g_dsr", "g_holdout", "g_cost", "verdict"]
    C.save_csv("agent_shortlist.csv", t3.sort_values("abs_t", ascending=False)[cols])
    bins = np.arange(0, 8.5, 0.5)
    h, _ = np.histogram(df.abs_t.clip(upper=8.4999), bins=bins)
    nul = [MAX_TRIALS * 2 * (nd.cdf(b1) - nd.cdf(b0)) for b0, b1 in zip(bins[:-1], bins[1:])]
    C.save_csv("agent_t_hist.csv", pd.DataFrame({"abs_t_from": bins[:-1], "abs_t_to": bins[1:], "n_factors": h, "n_if_all_noise": np.round(nul, 1)}))
    marks = sorted(set([1, 10, 100, 500, 1000, 2000, 3000, 5000, 7500, 10000]))
    C.save_csv("agent_best_so_far.csv", df[df.trial.isin(marks)][["trial", "best_abs_t_so_far"]])
    cl = t3.groupby("cluster").agg(size=("trial", "size"), best_abs_t=("abs_t", "max"), label=("label", lambda s: s.mode().iloc[0])).reset_index().sort_values("size", ascending=False)
    C.save_csv("agent_clusters.csv", cl)
    C.save_csv("agent_by_label.csv", lab)
    C.save_json("agent_summary.json", out)
    print(f"done in {time.time() - t0:.0f}s")
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(pd.Series(out["headline"]).to_string())
    print(lab.to_string()); print(pd.DataFrame(funnel).to_string()); print(confdf.to_string()); print(pd.DataFrame(dsr_vs_n).to_string())
    print(t3.verdict.value_counts().to_dict(), "eff n", eff_n_short, "clusters", len(reps))


if __name__ == "__main__":
    main()
