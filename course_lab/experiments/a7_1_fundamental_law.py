"""A7.1 The Fundamental Law of Active Management: IR = TC x IC x sqrt(breadth), measured in the Ground-Truth Market.

Run (about 3 minutes, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_1_fundamental_law.py

Signals. TRADABLE = factory Momentum(120, 5) (what a PM can compute). PLANTED = gtm.true_mom, the standardised momentum of the idiosyncratic
shocks that actually drives the planted alpha (what nobody can see in real life). Both are scored cross-sectionally as rank z-scores.
Returns are close-to-close, signal known at close t, return of day t+1 (the IC convention of A5). "Realised IR" below is the annualised Sharpe of a
close-to-close, zero-cost book: the law is a gross, pre-cost, pre-T+1 statement. Costs and the T+1 open are charged ONCE, in Part E, on the live book.
Weights of the reference ("unconstrained") book: w_i proportional to z_i / sigma_i, dollar-neutral, gross 2.0 (alpha = vol x IC x score; R3 1.1 #2),
sigma = trailing 60-day SPECIFIC vol known at the decision (World.specific_vol: r minus its sector's same-day mean).

Part A  IC per period with its sampling error (seed 3): horizons 1, 5, 21 days (non-overlapping samples), law IR = IC x sqrt(N x 252/h).
Part B  breadth counted (seed 3): participation ratio (sum lambda)^2 / sum lambda^2 of the correlation matrix of daily returns, per year, on slots
        alive all year: raw; after removing the market; after removing market + sector (cross-sectional demeaning within sector). And the IR of the
        same book run on random subsets of n names (10 seeded draws each): the "IC vs breadth" curve.
Part C  transfer coefficient, 20 seeds (3..22), PLANTED signal as the alpha vector so that the unconstrained book IS the optimum:
        TC_t = corr(w_t * sigma, z_t) across names on EVERY day (the weights actually held that day, against that day's score; diagonal-risk form of
        Clarke-de Silva-Thorley; R3 1.1 #4), averaged. A book that trades once a month is stale on most days, so even the 21-day reference has TC < 1;
        the table reports TC relative to that reference (tc_rel) next to the IR ratio, which is the like-for-like comparison.
        Books: decile long-short; decile with exit buffer (the desk's BufferedDecile); long-only tilt vs an equal-weight benchmark at several active
        gross levels; one-way turnover caps (fraction of gross per rebalance, partial adjustment toward the target); position cap in % of ADV at
        several AUM / median-ADV multiples (water-filling; OUR construction of "TC at your AUM": R3 1.3 says the AUM-dependence is an inference).
Part D  realised versus predicted risk: kappa_IC = std(IC_1d) x sqrt(N) (Qian-Hua eq. 2 form; R3 1.1 #6) and realised vol / diagonal-model vol of the
        reference book, 20 seeds, both signals.
Part E  the live candidate (A1 book: Momentum(120,5), BufferedDecile every 21 days, exit buffer 1.0, gross 2.0) through the factory at 1x costs,
        next to the law's number for the same signal (seed 3).
Part F  [MATH] R3 1.2 worked example (IC 0.05, breadth 1,000, risk ratio 1.5, TC 0.7 and 0.3) and the signal-count table (m signals, correlation rho).

Outputs (course_lab/outputs/L3/a7/): fl_ic.csv fl_breadth_years.csv fl_subset_sweep.csv fl_tc_table.csv fl_tc_aum.csv fl_risk_ratio.csv
  fl_worked.csv fl_signals.csv fl_live_book.csv fl_summary.json
Dollars are SYNTHETIC dollars. Simulated data. Not investment advice.
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403
import gtm  # noqa: E402
from i7_common import adv_prev, momentum_scores, run_fills, trailing_vol  # noqa: E402
from factory import panel_from_gtm, FactoryConfig, GTMExecution  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402
from a5_common import _Ctx  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = list(range(3, 23))
REB = 21


# ------------------------------------------------------------------------------------------------ building blocks
class World:
    def __init__(self, seed: int):
        self.g = gtm.generate(gtm.GTMConfig(seed=seed))
        self.panel = panel_from_gtm(self.g)
        self.T, self.N = self.g.r.shape
        self.sig = self.specific_vol()
        self.pit = self.panel.pit
        r = np.nan_to_num(self.g.r)
        self.nxt = np.vstack([r[1:], np.zeros((1, self.N))])           # return of day t+1 seen from close t
        self.seg = np.cumsum(self.g.age == 0, axis=0)
        self.signals = {"tradable": momentum_scores(self.panel), "planted": self.g.true_mom}
        self._cache = {}

    def specific_vol(self, window: int = 60, min_obs: int = 20) -> np.ndarray:
        """Trailing specific (idiosyncratic) vol known at the decision: std of r minus the same-day mean of r in its sector (removes market and
        sector moves), lagged one day, floored 0.5%, capped 8%. The planted alpha scales with idiosyncratic vol, so THIS is the risk the law divides by."""
        r, sec = self.g.r, self.g.sector
        eps = np.full(r.shape, np.nan)
        for s_ in np.unique(sec):
            m = (sec == s_) & np.isfinite(r)
            cnt = m.sum(axis=1, keepdims=True)
            mean = np.where(m, r, 0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1)
            eps = np.where(m, r - mean, eps)
        sd = pd.DataFrame(eps).rolling(window, min_periods=min_obs).std().shift(1).to_numpy()
        med = np.nanmedian(sd, axis=1, keepdims=True)
        sd = np.where(np.isfinite(sd), sd, med)
        sd = np.where(np.isfinite(sd), sd, 0.02)
        return np.clip(sd, 0.005, 0.08)

    def score(self, name: str):
        """(ok mask, rank z-score) for a signal."""
        if name in self._cache:
            return self._cache[name]
        S = self.signals[name]
        ok = self.pit & np.isfinite(S) & (S != 0)
        R = pd.DataFrame(np.where(ok, S, np.nan)).rank(axis=1)
        Rm = R.sub(R.mean(axis=1), axis=0)
        Z = np.where(ok, Rm.div(Rm.std(axis=1), axis=0).to_numpy(), 0.0)
        self._cache[name] = (ok, Z)
        return ok, Z

    def fwd(self, h: int) -> np.ndarray:
        """Forward h-day simple return of the name held at close t (stops at a delisting; never leaks into a replacement stock)."""
        acc = np.zeros((self.T, self.N))
        lr = np.nan_to_num(np.log1p(self.g.r))
        for k in range(1, h + 1):
            same = np.zeros((self.T, self.N), bool)
            same[:-k] = self.seg[k:] == self.seg[:-k]
            add = np.zeros((self.T, self.N))
            add[:-k] = lr[k:]
            acc += np.where(same, add, 0.0)
        return np.expm1(acc)


def ir_of(p) -> float:
    p = np.asarray(p)[START:-1]
    return float(p.mean() / p.std() * np.sqrt(PPY))


def rank_ic(ok, Z, F):
    s = pd.DataFrame(np.where(ok, Z, np.nan))
    f = pd.DataFrame(np.where(ok, F, np.nan))
    okk = s.notna() & f.notna()
    sr, fr = s.where(okk).rank(axis=1), f.where(okk).rank(axis=1)
    sm, fm = sr.sub(sr.mean(axis=1), axis=0), fr.sub(fr.mean(axis=1), axis=0)
    ic = (sm * fm).sum(axis=1) / np.sqrt((sm**2).sum(axis=1) * (fm**2).sum(axis=1))
    n = okk.sum(axis=1).to_numpy()
    return np.where(n >= 50, ic.to_numpy(), np.nan), n


def unc_target(Z, sig, ok_t):
    x = np.where(ok_t, Z / sig, 0.0)
    x = np.where(ok_t, x - x[ok_t].mean(), 0.0)
    gs = np.abs(x).sum()
    return 2.0 * x / gs if gs > 0 else x


def decile_target(Z, ok_t, frac=0.1):
    n = int(ok_t.sum())
    w = np.zeros(len(Z))
    if n < 50:
        return w
    k = max(int(n * frac), 1)
    o = np.argsort(np.where(ok_t, Z, np.nan))[:n]
    w[o[-k:]] = 1.0 / k
    w[o[:k]] = -1.0 / k
    return w


def hold_targets(world, ok, fn):
    """Rebalance every REB days with target fn(t, current weights); hold share counts as constant weights in between (close-to-close model)."""
    T, N = world.T, world.N
    W, cur = np.zeros((T, N)), np.zeros(N)
    for t in range(T):
        cur = np.where(ok[t], cur, 0.0)
        if t % REB == 0:
            cur = fn(t, cur)
        W[t] = cur
    return W


def tc_mean(W, world, ok, Z, bench=None):
    out = []
    for t in range(START, world.T - 1):
        m = ok[t]
        if m.sum() < 50:
            continue
        a = W[t][m] - (0.0 if bench is None else bench[t][m])
        if a.std() == 0:
            continue
        out.append(np.corrcoef(a * world.sig[t][m], Z[t][m])[0, 1])
    return float(np.nanmean(out))


def pnl(W, world, bench=None):
    a = W if bench is None else W - bench
    return (a * world.nxt).sum(axis=1)


def cap_positions(w, cap):
    """Water-filling: clip |w_i| at cap_i, rescale the uncapped names on each side to restore that side's gross, repeat."""
    w = w.copy()
    for side in (1, -1):
        idx = np.where(np.sign(w) == side)[0]
        if len(idx) == 0:
            continue
        tgt = np.abs(w[idx]).sum()
        a = np.abs(w[idx])
        c = cap[idx]
        free = np.ones(len(idx), bool)
        for _ in range(30):
            if free.sum() == 0:
                break
            room = tgt - np.minimum(a, c)[~free].sum()
            sc = room / a[free].sum() if a[free].sum() > 0 else 0
            new = a.copy()
            new[free] = a[free] * sc
            over = free & (new > c)
            new = np.minimum(new, c)
            if not over.any():
                a = new
                break
            free = free & ~over
            a = np.where(free, a, c)
            a = np.where(~free, np.minimum(a, c), a)
        w[idx] = side * np.minimum(a, c)
    return w


# ------------------------------------------------------------------------------------------------ Part A
def part_a(W0: World):
    rows = []
    for sname in ("planted", "tradable"):
        ok, Z = W0.score(sname)
        for h in (1, 5, 21):
            ic, n = rank_ic(ok, Z, W0.fwd(h))
            x = ic[START:W0.T - h][::h]
            x = x[np.isfinite(x)]
            nbar = float(n[START:].mean())
            rows.append({"signal": sname, "horizon_days": h, "n_periods": len(x), "ic_mean": float(x.mean()), "ic_std": float(x.std()),
                         "ic_se": float(x.std() / np.sqrt(len(x))), "t_stat": float(x.mean() / x.std() * np.sqrt(len(x))),
                         "names": nbar, "law_ir": float(x.mean() * np.sqrt(nbar * PPY / h)),
                         "law_ir_lo": float((x.mean() - x.std() / np.sqrt(len(x))) * np.sqrt(nbar * PPY / h)),
                         "law_ir_hi": float((x.mean() + x.std() / np.sqrt(len(x))) * np.sqrt(nbar * PPY / h))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Part B
def participation_ratio(C):
    lam = np.linalg.eigvalsh(C)
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / (lam**2).sum())


def part_b(W0: World):
    g, rows = W0.g, []
    r = g.r
    for y in range(1, 13):
        lo, hi = y * 252, (y + 1) * 252
        sid = g.sid[lo:hi]
        alive = (sid >= 0).all(axis=0) & (sid == sid[0]).all(axis=0) & np.isfinite(r[lo:hi]).all(axis=0) & (g.age[lo] >= 1)
        x = r[lo:hi][:, alive]
        sec = g.sector[lo][alive]
        m = x.mean(axis=1, keepdims=True)
        raw = np.corrcoef(x.T)
        ex_mkt = x - m
        ex_sec = x.copy()
        for s in np.unique(sec):
            cols = sec == s
            ex_sec[:, cols] = x[:, cols] - x[:, cols].mean(axis=1, keepdims=True)
        # market-removed: beta-adjust each name to the equal-weight market
        beta = ((x - x.mean(0)) * (m - m.mean())).sum(0) / ((m - m.mean()) ** 2).sum()
        res_m = x - beta * m
        res_s = res_m.copy()
        for s in np.unique(sec):
            cols = sec == s
            res_s[:, cols] = res_m[:, cols] - res_m[:, cols].mean(axis=1, keepdims=True)
        rows.append({"year": y, "names": int(alive.sum()), "pr_raw": participation_ratio(raw),
                     "pr_market_removed": participation_ratio(np.corrcoef(res_m.T)),
                     "pr_market_and_sector_removed": participation_ratio(np.corrcoef(res_s.T)),
                     "avg_corr_raw": float((raw.sum() - len(raw)) / (len(raw) ** 2 - len(raw))),
                     "avg_corr_market_removed": float((lambda c: (c.sum() - len(c)) / (len(c) ** 2 - len(c)))(np.corrcoef(res_m.T)))})
    return pd.DataFrame(rows)


def subset_sweep(W0: World, ns=(10, 25, 50, 100, 200, 400), draws=10):
    ok, Z = W0.score("tradable")
    rng = np.random.default_rng(3)
    allw = unc_target  # reference book on a subset: same rule, fewer names
    out = []
    # full set reference, daily rebalanced (close-to-close, zero cost) so that the curve is not dominated by rebalance timing
    def book(mask_cols):
        W = np.zeros((W0.T, W0.N))
        for t in range(W0.T):
            okt = ok[t] & mask_cols
            if okt.sum() >= 5:
                W[t] = unc_target(Z[t], W0.sig[t], okt)
        return W
    base = ir_of(pnl(book(np.ones(W0.N, bool)), W0))
    out.append({"names": int(ok[START:].sum(axis=1).mean()), "ir_mean": base, "ir_se_across_draws": 0.0, "ir_over_full": 1.0, "sqrt_law": 1.0})
    nbar = ok[START:].sum(axis=1).mean()
    for n in ns:
        irs = []
        for _ in range(draws):
            cols = np.zeros(W0.N, bool)
            cols[rng.choice(W0.N, size=int(round(n * W0.N / nbar)), replace=False)] = True
            irs.append(ir_of(pnl(book(cols), W0)))
        out.append({"names": n, "ir_mean": float(np.mean(irs)), "ir_se_across_draws": float(np.std(irs, ddof=1) / np.sqrt(draws)),
                    "ir_over_full": float(np.mean(irs) / base), "sqrt_law": float(np.sqrt(n / nbar))})
    return pd.DataFrame(out).sort_values("names").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ Part C / D (per seed)
def per_seed(seed: int, aum_mults, caps, lo_gross):
    w = World(seed)
    res = {"seed": seed}
    adv = adv_prev(w.g)
    med_adv = float(np.median(adv[START:][w.pit[START:]]))
    # ---- risk ratio and kappa for both signals (reference book, rebalanced daily, as the law assumes)
    for sname in ("planted", "tradable"):
        ok, Z = w.score(sname)
        W = np.zeros((w.T, w.N))
        pred = np.zeros(w.T)
        for t in range(w.T):
            if ok[t].sum() >= 50:
                W[t] = unc_target(Z[t], w.sig[t], ok[t])
                pred[t] = np.sqrt(((W[t] * w.sig[t]) ** 2).sum())
        p = pnl(W, w)
        res[f"{sname}_ir_unc_daily"] = ir_of(p)
        res[f"{sname}_vol_ratio"] = float(p[START:-1].std() / np.sqrt((pred[START:-1] ** 2).mean()))
        ic, n = rank_ic(ok, Z, w.nxt)
        x = ic[START:-1]
        x = x[np.isfinite(x)]
        res[f"{sname}_kappa_ic"] = float(x.std() * np.sqrt(n[START:].mean()))
        res[f"{sname}_ic1"] = float(x.mean())
    # ---- TC on the PLANTED signal, REB-day holding
    ok, Z = w.score("planted")
    ref = hold_targets(w, ok, lambda t, cur: unc_target(Z[t], w.sig[t], ok[t]))
    res["ref_ir"] = ir_of(pnl(ref, w))
    res["ref_tc"] = tc_mean(ref, w, ok, Z)
    res["ref_turnover_x"] = float(np.abs(np.diff(ref, axis=0)).sum(axis=1)[START:].mean() * PPY / 2)

    def add(name, W, bench=None):
        res[f"{name}_ir"] = ir_of(pnl(W, w, bench))
        res[f"{name}_tc"] = tc_mean(W, w, ok, Z, bench)

    add("decile", hold_targets(w, ok, lambda t, cur: decile_target(Z[t], ok[t])))
    bd = BufferedDecile(0.1, 1, 1.0, 2.0)                                   # step() is the desk's own rule; rebalance every REB days here
    add("decile_buffer", hold_targets(w, ok, lambda t, cur: bd.step(cur, Z[t], ok[t])))
    for c in caps:
        def f(t, cur, c=c):
            tgt = unc_target(Z[t], w.sig[t], ok[t])
            d = tgt - cur
            tot = np.abs(d).sum()
            return cur + d * min(1.0, c * 2.0 / tot) if tot > 0 else cur
        W = hold_targets(w, ok, f)
        add(f"turncap{int(c*100)}", W)
        res[f"turncap{int(c*100)}_turnover_x"] = float(np.abs(np.diff(W, axis=0)).sum(axis=1)[START:].mean() * PPY / 2)
    bench = np.where(ok, 1.0, 0.0)
    bench = bench / np.maximum(bench.sum(axis=1, keepdims=True), 1)
    for G in lo_gross:
        def f(t, cur, G=G):
            u = unc_target(Z[t], w.sig[t], ok[t]) * (G / 2.0)
            x = np.maximum(bench[t] + u, 0.0) * ok[t]
            return x / x.sum() if x.sum() > 0 else x
        add(f"longonly{G:g}", hold_targets(w, ok, f), bench)
    for A in aum_mults:
        def f(t, cur, A=A):
            tgt = unc_target(Z[t], w.sig[t], ok[t])
            cap = 0.20 * adv[t] / (A * med_adv)                     # 20% of ADV per name, AUM = A x median ADV
            return cap_positions(tgt, cap)
        add(f"poscap{A:g}", hold_targets(w, ok, f))
    return res


# ------------------------------------------------------------------------------------------------ main
def main():
    W3 = World(3)
    out = {"fixed_clock": FIXED_CLOCK(), "seed": 3}
    # Part A
    ic_tab = part_a(W3)
    save_csv("fl_ic", ic_tab)
    # Part B
    by = part_b(W3)
    save_csv("fl_breadth_years", by)
    sweep = subset_sweep(W3)
    save_csv("fl_subset_sweep", sweep)
    # Part C / D
    aum_mults, caps, lo_gross = [1, 3, 10, 30, 100], [0.5, 0.25, 0.10], [0.1, 0.5, 2.0]
    rows = [per_seed(s, aum_mults, caps, lo_gross) for s in SEEDS]
    S = pd.DataFrame(rows)
    rng = np.random.default_rng(3)

    def ratio(name):
        a, b = S[f"{name}_ir"].to_numpy(), S["ref_ir"].to_numpy()
        est = a.mean() / b.mean()
        boots = [a[i].mean() / b[i].mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(500))]
        return est, float(np.std(boots))

    labels = [("ref", "Unconstrained optimum (alpha / variance), dollar-neutral"), ("decile", "Decile long-short, equal weight"),
              ("decile_buffer", "Decile long-short with exit buffer 1.0 (desk rule)")]
    labels += [(f"turncap{int(c*100)}", f"Unconstrained, turnover cap {int(c*100)}% of gross per rebalance") for c in caps]
    labels += [(f"longonly{G:g}", f"Long-only vs equal-weight benchmark, active gross {G:g}") for G in lo_gross]
    tc_rows = []
    for key, lab in labels:
        if key == "ref":
            est, se, tc = 1.0, 0.0, S["ref_tc"].mean()
            ir_mean = S["ref_ir"].mean()
        else:
            est, se = ratio(key)
            tc, ir_mean = S[f"{key}_tc"].mean(), S[f"{key}_ir"].mean()
        tc_rows.append({"book": key, "label": lab, "tc_mean": float(tc), "tc_rel": float(tc / S["ref_tc"].mean()), "ir_mean": float(ir_mean), "ir_ratio_to_optimum": est, "ir_ratio_se": se})
    save_csv("fl_tc_table", pd.DataFrame(tc_rows))
    aum_rows = []
    for A in aum_mults:
        est, se = ratio(f"poscap{A:g}")
        aum_rows.append({"aum_over_median_adv": A, "tc_mean": float(S[f"poscap{A:g}_tc"].mean()), "tc_rel": float(S[f"poscap{A:g}_tc"].mean() / S["ref_tc"].mean()), "ir_mean": float(S[f"poscap{A:g}_ir"].mean()),
                         "ir_ratio_to_optimum": est, "ir_ratio_se": se})
    save_csv("fl_tc_aum", pd.DataFrame(aum_rows))
    S.to_csv(os.path.join(OUT, "fl_per_seed.csv"), index=False, float_format="%.6g")
    risk = pd.DataFrame([{"signal": s, "kappa_ic_mean": float(S[f"{s}_kappa_ic"].mean()), "kappa_ic_se": float(S[f"{s}_kappa_ic"].std(ddof=1) / np.sqrt(len(S))),
                          "vol_ratio_mean": float(S[f"{s}_vol_ratio"].mean()), "vol_ratio_se": float(S[f"{s}_vol_ratio"].std(ddof=1) / np.sqrt(len(S))),
                          "ic1_mean": float(S[f"{s}_ic1"].mean()), "ir_unc_daily_mean": float(S[f"{s}_ir_unc_daily"].mean()),
                          "ir_unc_daily_se": float(S[f"{s}_ir_unc_daily"].std(ddof=1) / np.sqrt(len(S)))} for s in ("planted", "tradable")])
    save_csv("fl_risk_ratio", risk)

    # Part E: live book on seed 3
    panel = W3.panel
    scores = momentum_scores(panel)
    wts = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    fills = GTMExecution().run(panel, wts, FactoryConfig(cost_mult=1.0))
    live = {"gross_sharpe": ann_sharpe(fills.gross), "net_sharpe": ann_sharpe(fills.net),
            "turnover_x": float(fills.turnover[START:].mean() * PPY)}
    ok_t, Z_t = W3.score("tradable")
    ref_t = hold_targets(W3, ok_t, lambda t, cur: unc_target(Z_t[t], W3.sig[t], ok_t[t]))
    live["reference_ir_close_to_close_tradable"] = ir_of(pnl(ref_t, W3))
    live["buffered_book_ir_close_to_close"] = ir_of(pnl(hold_targets(W3, ok_t, lambda t, cur: BufferedDecile(0.1, 1, 1.0, 2.0).step(cur, Z_t[t], ok_t[t])), W3))
    save_csv("fl_live_book", pd.DataFrame([live]))

    # Part F: [MATH]
    ic0, brd, kap = 0.05, 1000, 1.5
    ir0 = ic0 * np.sqrt(brd)
    worked = pd.DataFrame([
        {"step": "textbook law", "ir": ir0, "note": "IC 0.05 x sqrt(1,000)"},
        {"step": "divide by realised/model risk 1.5", "ir": ir0 / kap, "note": "Qian-Hua kappa, R3 1.1 #7"},
        {"step": "x TC 0.7", "ir": 0.7 * ir0 / kap, "note": "long-short with sensible turnover limits"},
        {"step": "x TC 0.3", "ir": 0.3 * ir0 / kap, "note": "turnover cap + no shorting + cap neutrality (press-reported case)"}])
    save_csv("fl_worked", worked)
    sig_rows = [{"m": m, **{f"rho_{r}": 0.03 * np.sqrt(m / (1 + (m - 1) * r)) for r in (0.0, 0.3, 0.5, 0.8)}} for m in (3, 10, 20)]
    save_csv("fl_signals", pd.DataFrame(sig_rows))

    out.update({
        "ic": ic_tab.round(5).to_dict("records"),
        "breadth_mean": by.drop(columns="year").mean().to_dict(),
        "subset_sweep": sweep.to_dict("records"),
        "tc_table": tc_rows, "tc_aum": aum_rows, "risk": risk.to_dict("records"),
        "live": live, "worked": worked.to_dict("records"),
        "n_seeds": len(SEEDS), "ref_ir_mean": float(S["ref_ir"].mean()), "ref_ir_se": float(S["ref_ir"].std(ddof=1) / np.sqrt(len(S))),
        "ref_turnover_x": float(S["ref_turnover_x"].mean())})
    save_json("fl_summary", out)
    pd.set_option("display.width", 200)
    print(ic_tab.round(4).to_string())
    print(by.round(2).to_string())
    print(by.drop(columns="year").mean().round(2).to_string())
    print(sweep.round(3).to_string())
    print(pd.DataFrame(tc_rows).round(3).to_string())
    print(pd.DataFrame(aum_rows).round(3).to_string())
    print(risk.round(3).to_string())
    print(live)
    print(worked.round(3).to_string())
    print(pd.DataFrame(sig_rows).round(3).to_string())
    print("ref IR mean", out["ref_ir_mean"], out["ref_ir_se"], "turnover", out["ref_turnover_x"])


if __name__ == "__main__":
    main()
