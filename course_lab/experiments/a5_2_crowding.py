"""A5.2 Crowding and cannibalization: three "different" sleeves, funds that hold the same book, and a forced unwind.

Run (about 1 minute, deterministic):
    python3 course_lab/experiments/a5_2_crowding.py

SIMULATED EXTENSION 2 (labelled; the GTM has no other funds in it): the other funds are parameters, not agents with a history.
  * Part A  cannibalization: three momentum sleeves (lookbacks 90, 120, 180 days, skip 5, same buffered decile rule) of one house. Measures net-return
            correlation, dollar overlap of positions, and the cost of trading the same names on the same day three ways (separately, each paying the
            displacement of the house's same-direction flow = co-impact inside the house, and netted by one desk).
  * Part B  co-impact from a crowd: the I7 square-root impact engine (i7_common.CostEngine, read-only) with participation multiplied by
            (own AUM + crowd AUM) / own AUM. Net Sharpe at a fixed own AUM versus crowd AUM, and the arithmetic that the crowd's AUM subtracts from
            your capacity one for one.
  * Part C  forced unwind: M funds hold the SAME book (the A1 live candidate's weights on day D) at gross 2.0. One fund is forced to cut its book.
            Sales displace prices by  Y * sigma_i * sqrt(Q_i / ADV_i)  (sigma = trailing 60-day vol, ADV of the previous close, both from i7_common) on
            the names being sold, against the holders; the displacement persists during the cascade. Each other fund follows a stop-loss rule:
            if its cumulative cascade loss exceeds theta of NAV it sells 25% of its remaining book the next day. ILLUSTRATIVE rules, not measured.
            Also reproduces the R3 section 3.3 toy spiral exactly (deterministic, no random numbers).
  * Part D  comomentum proxy (Lou-Polk idea): the average pairwise correlation of market-model residuals among the loser decile of the momentum
            score over the trailing 252 days. A crowd-flow term is added to returns: r' = r + gamma_t * sigma_i * c_t * s_i, c_t ~ N(0,1) (seeded),
            s_i = +1 in the winner decile, -1 in the loser decile at the last rebalance, 0 otherwise; gamma ramps linearly from 0 to gamma_max
            between day 1764 and day 2520 ("a crowd builds"), GAMMAS = 0, 0.10, 0.20. The term has zero mean: it adds common noise, not edge.
Dollars are SYNTHETIC dollars. Y (impact constant) is 0.5 unless stated: the I7 convention bracket is Y in {0.5, 1.0}.

Outputs (course_lab/outputs/L3/a5/): crowd_cannibal.csv crowd_cannibal_summary.json crowd_coimpact.csv crowd_cascade_grid.csv crowd_cascade_days.csv
  crowd_spiral_toy.csv crowd_comomentum.csv crowd_summary.json
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a5_common import *  # noqa: E402,F401,F403
from a5_common import _Ctx  # noqa: E402
from i7_common import CostEngine, adv_prev, trailing_vol  # noqa: E402

Y = 0.5
D_UNWIND = 2331                      # a rebalance day (111 * 21) in Y09
GAMMAS = (0.0, 0.10, 0.20)


def sleeve(g, panel, window, skip=5):
    scores = Momentum(window, skip).compute(panel)
    w = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    return scores, GTMExecution().run(panel, w, FactoryConfig(cost_mult=1.0))


def part_a(g, panel):
    sl = {wd: sleeve(g, panel, wd) for wd in (90, 120, 180)}
    nets = pd.DataFrame({f"mom_{k}": v[1].net for k, v in sl.items()}).iloc[START:]
    corr = nets.corr()
    pairs = [(90, 120), (90, 180), (120, 180)]
    ov = []
    for a, b in pairs:
        wa, wb = sl[a][1].exec_w[START:], sl[b][1].exec_w[START:]
        same = np.sign(wa) == np.sign(wb)
        ov.append(float((np.minimum(np.abs(wa), np.abs(wb)) * same).sum() / np.abs(wa).sum()))
    ws = [v[1].exec_w for v in sl.values()]
    prevs = [np.vstack([np.zeros((1, w.shape[1])), w[:-1]]) for w in ws]
    gross_comb = np.mean([v[1].gross for v in sl.values()], axis=0)
    spread_sep = np.mean([v[1].cost for v in sl.values()], axis=0)
    comb_w = np.mean(ws, axis=0)
    eng = CostEngine(g, comb_w)
    spread_net = eng.spread_cost(1.0)
    d = [np.abs(w - p) for w, p in zip(ws, prevs)]          # each sleeve's traded fraction of ITS OWN NAV
    sig, adv = eng.sigma, eng.adv
    rows = []
    for aum in (10, 50, 100, 200):
        a_s = aum / 3.0
        # (a) separate: each sleeve pays the displacement of its own order only
        imp_sep = sum((di * Y * sig * np.sqrt(di * a_s / adv)).sum(axis=1) for di in d) / 3.0
        # (c) house co-impact: every sleeve pays the displacement of the house's same-direction flow in that name that day
        signed = [(w - p) * a_s for w, p in zip(ws, prevs)]
        pos = sum(np.maximum(s, 0) for s in signed)
        neg = sum(np.maximum(-s, 0) for s in signed)
        imp_co = 0.0
        for s_ in signed:
            same_dir = np.where(s_ >= 0, pos, neg)
            imp_co = imp_co + (np.abs(s_) / a_s * Y * sig * np.sqrt(same_dir / adv)).sum(axis=1) / 3.0
        # (b) netted: one desk trades the net of the three, one order per name
        imp_net = eng.impact_cost(aum, Y)
        for nm, sp, im in (("separate", spread_sep, imp_sep), ("house_co_impact", spread_sep, imp_co), ("netted_one_desk", spread_net, imp_net)):
            net = gross_comb - sp - im
            rows.append({"aum_musd": aum, "execution": nm, "net_sharpe": sharpe(net), "spread_pct_yr": float(sp[START:].mean() * PPY * 100),
                         "impact_pct_yr": float(np.asarray(im)[START:].mean() * PPY * 100)})
    tab = pd.DataFrame(rows)
    save_csv("crowd_cannibal", tab)
    summ = {"net_return_corr": {f"{a}_{b}": float(corr.loc[f"mom_{a}", f"mom_{b}"]) for a, b in pairs},
            "avg_pairwise_net_corr": float(np.mean([corr.loc[f"mom_{a}", f"mom_{b}"] for a, b in pairs])),
            "dollar_overlap_same_sign": {f"{a}_{b}": o for (a, b), o in zip(pairs, ov)}, "avg_dollar_overlap": float(np.mean(ov)),
            "sleeve_net_sharpe": {f"mom_{k}": sharpe(v[1].net) for k, v in sl.items()},
            "equal_weight_house_gross_sharpe": sharpe(gross_comb), "y": Y}
    save_json("crowd_cannibal_summary", summ)
    return summ, tab, ws[1]


def part_b(g, panel):
    scores = Momentum(120, 5).compute(panel)
    w = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    f = GTMExecution().run(panel, w, FactoryConfig(cost_mult=1.0))
    eng = CostEngine(g, f.exec_w)
    gross_mean = float(f.gross[START:].mean() * PPY * 100)
    spread = float(f.cost[START:].mean() * PPY * 100)
    k = float(eng.impact_cost(1.0, Y)[START:].mean() * PPY * 100)           # impact drag in %/yr at AUM = 1 (cost scales with sqrt(A + C))
    own = 50.0
    rows = []
    for crowd in (0, 25, 50, 100, 200, 400):
        pm = (own + crowd) / own
        s, i, _ = eng.total(own, Y, part_mult=pm)
        net = f.gross - s - i
        rows.append({"own_aum_musd": own, "crowd_aum_musd": crowd, "participation_multiple": pm, "net_sharpe": sharpe(net),
                     "impact_pct_yr": float(i[START:].mean() * PPY * 100), "net_mean_pct_yr": float(net[START:].mean() * PPY * 100)})
    tab = pd.DataFrame(rows)
    total_be = ((gross_mean - spread) / k) ** 2           # break-even TOTAL AUM (own + crowd), closed form
    tab["break_even_own_aum_musd"] = np.maximum(total_be - tab.crowd_aum_musd, 0.0)
    # numeric check of the closed form for one case
    c = 100.0
    a_be = total_be - c
    s, i, _ = eng.total(a_be, Y, part_mult=(a_be + c) / a_be)
    chk = float((f.gross - s - i)[START:].mean() * PPY * 100)
    assert abs(chk) < 1e-6, chk
    save_csv("crowd_coimpact", tab)
    return {"gross_mean_pct": gross_mean, "spread_pct": spread, "impact_pct_at_1m": k, "break_even_total_aum_musd": total_be, "check_net_mean_at_break_even": chk}, tab, f


def toy_spiral(L=6.0, shock=0.02, phi=0.0, rounds=200):
    E, G = 1.0, L * 1.0
    E -= G * shock
    G *= 1 - shock
    n = 0
    for r in range(1, rounds + 1):
        sell = max(G - L * E, 0.0)
        if sell < 1e-12:
            break
        f = sell / G
        adverse = phi * f
        G -= sell
        E -= G * adverse
        G *= 1 - adverse
        n = r
        if E <= 0:
            break
    return E, G, n


def part_c(g, fills):
    sig, adv = trailing_vol(g)[D_UNWIND], adv_prev(g)[D_UNWIND]
    w = fills.exec_w[D_UNWIND]
    held = np.flatnonzero(w)
    LEV = 2.0                                  # every fund runs gross 2.0 x NAV and restores it when its rule fires (the R3 toy's "constant leverage")

    def cascade(M, E, theta_crowd, theta_ours, f0=0.5, ndays=250, precut=0.0):
        """Fund 0 is forced to cut f0 of its book on day 1 (a redemption, a margin call, a colleague's risk rule). Fund 1 is OURS (rule theta_ours;
        inf = no rule). Funds 2..M-1 use theta_crowd. A fund whose cumulative cascade loss exceeds its theta sells enough to restore gross = 2.0 x its
        current equity the next day. Returns the day-by-day history for fund 1."""
        theta = np.array([np.inf, theta_ours] + [theta_crowd] * (M - 2))[:M]
        size = np.ones(M)                       # remaining fraction of each fund's book
        size[1] = 1.0 - precut                  # precut: OUR fund de-grossed BEFORE the shock (a pre-written crowding trigger), in calm
        sell = np.zeros(M)
        sell[0] = f0
        cum = np.zeros(M)                       # cumulative loss as a fraction of the fund's STARTING NAV
        disp = np.zeros(len(w))
        hist, sold, above = [], 0.0, 0.0
        for d in range(1, ndays + 1):
            q = np.zeros(len(w))
            for m in range(M):
                q[held] += sell[m] * size[m] * np.abs(w[held]) * E
            sold += float(q.sum())
            part = q[held] / adv[held]
            above += float(q[held][part > 0.10].sum())
            delta = np.zeros(len(w))
            delta[held] = Y * sig[held] * np.sqrt(part)
            disp += delta
            size = size * (1 - sell)
            loss = (np.abs(w[held]) * delta[held]).sum()
            cum += loss * size
            hist.append({"day": d, "crowd_sold_usd_m": float(q.sum()), "ours_cum_loss_pct": float(cum[1] * 100), "ours_book_left": float(size[1]),
                         "p95_displacement_bps": float(np.percentile(disp[held], 95) * 1e4)})
            equity = 1.0 - cum
            want = np.clip(1.0 - equity / np.maximum(size, 1e-9), 0.0, 1.0)      # fraction to sell to get back to gross = LEV x equity
            sell = np.where((cum > theta) & (want > 0.003), want, 0.0)          # minimum trade: 0.3% of the book (no dust orders)
            sell[0] = 0.0
            if sell.max() < 1e-4:
                break
        return hist, sold / (M * E * LEV), above / max(sold, 1e-9)

    rows, days = [], []
    for M in (2, 4, 8):
        for E in (10.0, 25.0, 50.0):
            for ours, pre in ((np.inf, 0.0), (0.01, 0.0), (0.005, 0.0), (np.inf, 0.5)):
                hist, sold_share, above = cascade(M, E, 0.002, ours, precut=pre)
                rows.append({"funds": M, "nav_each_musd": E, "crowd_total_musd": M * E, "our_rule": ("pre-cut 50% before the shock" if pre else ("none" if ours == np.inf else f"loss trigger {ours}")),
                             "our_trough_loss_pct": hist[-1]["ours_cum_loss_pct"], "cascade_days": len(hist), "settled_within_250_days": bool(len(hist) < 250), "crowd_sold_share_of_gross": sold_share,
                             "our_book_left": hist[-1]["ours_book_left"], "p95_displacement_bps": hist[-1]["p95_displacement_bps"],
                             "share_of_sales_above_10pct_adv": above})
    hist, *_ = cascade(8, 25.0, 0.002, np.inf)
    for h in hist:
        days.append({"funds": 8, "nav_each_musd": 25.0, **h})
    grid = pd.DataFrame(rows)
    save_csv("crowd_cascade_grid", grid)
    save_csv("crowd_cascade_days", pd.DataFrame(days))
    toy = []
    for L in (4.0, 6.0, 8.0):
        for phi in (0.0, 0.05, 0.10, 0.15):
            E, G, n = toy_spiral(L, 0.02, phi)
            toy.append({"leverage": L, "phi": phi, "equity_loss_pct": (E - 1) * 100, "rounds": n, "wiped_out": bool(E <= 0)})
    save_csv("crowd_spiral_toy", pd.DataFrame(toy))
    return grid, pd.DataFrame(toy), {"n_names_held_on_D": int(len(held)), "median_adv_musd_held": float(np.median(adv[held])), "median_sigma_pct": float(np.median(sig[held]) * 100),
                                      "book_gross_on_D": float(np.abs(w).sum()), "theta_crowd": 0.002, "initiator_cut": 0.5}


def comomentum(g, panel, scores, gamma_max, rng_seed=3):
    """Monthly comomentum (average pairwise correlation of market-model residuals in the loser decile) and the book's rolling vol, with/without a crowd."""
    T, N = g.r.shape
    sigma = trailing_vol(g)
    rng = np.random.default_rng(rng_seed)
    c = rng.standard_normal(T)
    uni = panel.pit & np.isfinite(scores) & (scores != 0)
    s_sign = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        if t % 21 == 0:
            ok = uni[t]
            if ok.sum() >= 50:
                x = np.where(ok, scores[t], np.nan)
                lo, hi = np.nanpercentile(x, 10), np.nanpercentile(x, 90)
                cur = np.where(x >= hi, 1.0, np.where(x <= lo, -1.0, 0.0))
        s_sign[t] = cur
    gam = np.clip((np.arange(T) - PUB_DAY) / (2520 - PUB_DAY), 0, 1) * gamma_max
    r = np.nan_to_num(g.r) + gam[:, None] * sigma * c[:, None] * np.vstack([np.zeros((1, N)), s_sign[:-1]])
    r = np.where(panel.pit, r, np.nan)
    out = []
    for t in range(1260, T, 21):
        lo_t = t - 251
        ok = uni[t] & (g.age[t] >= 260) & np.all(np.isfinite(r[lo_t:t + 1]), axis=0)
        x = np.where(ok, scores[t], np.nan)
        if ok.sum() < 100:
            continue
        loser = np.flatnonzero(ok & (x <= np.nanpercentile(x, 10)))
        winner = np.flatnonzero(ok & (x >= np.nanpercentile(x, 90)))
        m = g.mkt[lo_t:t + 1]
        res = {}
        for nm, idx in (("loser", loser), ("winner", winner)):
            R = r[lo_t:t + 1][:, idx]
            X = np.column_stack([np.ones(len(m)), m])
            beta = np.linalg.lstsq(X, R, rcond=None)[0]
            E = R - X @ beta
            C = np.corrcoef(E.T)
            res[nm] = float((C.sum() - len(idx)) / (len(idx) * (len(idx) - 1)))
        out.append({"day": t, "year": t // 252, "comom_loser": res["loser"], "comom_winner": res["winner"], "gamma": float(gam[t])})
    return pd.DataFrame(out), r


def part_d(g, panel, fills):
    scores = Momentum(120, 5).compute(panel)
    rows = []
    for gm in GAMMAS:
        df, r = comomentum(g, panel, scores, gm)
        df["crowd_gamma_max"] = gm
        gross_book = (fills.exec_w * np.nan_to_num(r)).sum(axis=1)
        df["book_gross_vol_pct_yr_full_sample_after_ramp"] = float(gross_book[2520:].std(ddof=1) * np.sqrt(PPY) * 100)
        df["book_gross_mean_pct_yr_after_ramp"] = float(gross_book[2520:].mean() * PPY * 100)
        rows.append(df)
    allv = pd.concat(rows, ignore_index=True)
    save_csv("crowd_comomentum", allv)
    return allv


def main():
    g, panel = gtm.generate(), None
    panel = panel_from_gtm(g)
    sa, tabA, _ = part_a(g, panel)
    sb, tabB, fills = part_b(g, panel)
    grid, toy, cinfo = part_c(g, fills)
    com = part_d(g, panel, fills)
    pre = com[(com.day < PUB_DAY)]
    summ = {"label": "SIMULATED EXTENSION: other funds are parameters (crowding term), not agents; Ground-Truth Market seed 3; synthetic dollars",
            "cannibalization": sa, "coimpact": sb, "cascade_context": cinfo, "unwind_day": D_UNWIND, "y": Y,
            "comomentum_mean_loser_by_gamma_max": {str(k): {"pre_ramp": float(v[v.day < PUB_DAY].comom_loser.mean()), "end_of_ramp_to_end": float(v[v.day >= 2520].comom_loser.mean()),
                                                           "book_gross_vol_pct_yr_after_ramp": float(v.book_gross_vol_pct_yr_full_sample_after_ramp.iloc[0]),
                                                           "book_gross_mean_pct_yr_after_ramp": float(v.book_gross_mean_pct_yr_after_ramp.iloc[0]),
                                                           "monthly_sd_comom_loser_after_ramp": float(v[v.day >= 2520].comom_loser.std(ddof=1))}
                                                for k, v in com.groupby("crowd_gamma_max")},
            "fixed_clock": FIXED_CLOCK()}
    save_json("crowd_summary", summ)
    print(json.dumps(sa, indent=1))
    print(tabA.round(3).to_string(index=False))
    print(json.dumps(sb, indent=1)); print(tabB.round(3).to_string(index=False))
    print(cinfo)
    print(grid.round(3).to_string(index=False))
    print(toy.round(3).to_string(index=False))
    print(json.dumps(summ["comomentum_mean_loser_by_gamma_max"], indent=1))


if __name__ == "__main__":
    main()
