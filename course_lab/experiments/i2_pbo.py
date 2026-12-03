"""I2.4 probability of backtest overfitting (CSCV) on Course 1's grids.

Run (numpy + pandas only, about 1 minute, deterministic):
    python3 course_lab/experiments/i2_pbo.py

CSCV recap: cut the 3,024 days (Y01-Y12) into S = 16 contiguous blocks of 189 days. For each of the C(16,8) = 12,870 ways to
call 8 blocks "in-sample": find the in-sample best configuration, then see where it ranks among ALL configurations on the
other 8 blocks. PBO = share of those 12,870 splits in which the in-sample winner lands at or below the out-of-sample median.
PBO is about SELECTION, not about quality: a family of bad strategies can have a low PBO if their ranking is stable.

Grids (daily net returns, rebuilt in i2_common.py and asserted against Course 1's published numbers):
  breakout   60 settings (12 look-backs x 5 holds), net, T+1 open, point-in-time universe
  ma         50 moving-average timing rules on the market (gross timing; no costs in Course 1's version)
  ma_active  the same 50 rules as ACTIVE return over buy-and-hold
  momentum   28 cells (7 look-backs x 4 skips), net
  registry   all 89 rows of E10's capstone trial registry (60 breakout + 28 momentum + 1 reversal), net
  coin_flips 1,000 zero-skill timing strategies over 5 years (S = 16 blocks of 78 days; 3,000 sampled combinations)
Also: PBO of pure iid noise (100 draws, N = 60, 3,024 days) so you can see how noisy a single PBO is; a sweep over the number of
blocks; and the 'AI shrank the grid' trap (PBO after pruning the grid to its ten best in-sample members).

Outputs (course_lab/outputs/L2/i2/):
  pbo_summary.json / pbo_table.csv   headline numbers per grid
  pbo_logit_hist.csv                 histogram of the rank logits per grid (bins of 0.5 from -4 to 4): the 'rank-logit distribution'
  pbo_noise_draws.csv                PBO of 100 pure-noise grids
  pbo_block_sweep.csv                PBO against the number of blocks S (4, 8, 12, 16, 20)
  pbo_pruned_grid.csv                PBO of the full grid vs the grid pruned to its ten best in-sample members
  pbo_grid_sharpes_full.csv          full-period Sharpe of every cell of the three grids (row_param, col_param: breakout = look-back, hold; momentum = look-back, skip; ma = fast, slow)
  pbo_two_half.csv                   the two simplest splits, both directions: where does the winner of one half rank on the other?
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import effective_n, pbo_cscv  # noqa: E402

S_BLOCKS = 16
PP = np.sqrt(252)
BINS = np.arange(-4.0, 4.01, 0.5)


def neighbours_ratio(table: pd.DataFrame, best_row, best_col) -> tuple[float, float]:
    """(mean Sharpe of the winner's grid neighbours, winner's Sharpe). Neighbours = the up-to-8 adjacent cells."""
    i, j = table.index.get_loc(best_row), table.columns.get_loc(best_col)
    vals = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if (di or dj) and 0 <= i + di < table.shape[0] and 0 <= j + dj < table.shape[1]:
                v = table.iat[i + di, j + dj]
                if np.isfinite(v):
                    vals.append(v)
    return float(np.mean(vals)), float(table.iat[i, j])


def sharpe_table(df: pd.DataFrame, rows: slice, parse) -> pd.DataFrame:
    x = df.to_numpy()[rows]
    sr = x.mean(0) / x.std(0, ddof=1) * PP
    recs = [(*parse(c), s) for c, s in zip(df.columns, sr)]
    t = pd.DataFrame(recs, columns=["r", "c", "v"]).pivot(index="r", columns="c", values="v")
    return t


def run(name: str, M: np.ndarray, **kw) -> dict:
    r = pbo_cscv(M, n_blocks=S_BLOCKS, **kw)
    win = r.winner_counts()
    top = int(win.argmax())
    hist, _ = np.histogram(r.logits, bins=np.concatenate([[-np.inf], BINS[1:-1], [np.inf]]))
    return {"name": name, "result": r, "top_winner": top, "top_winner_share": float(win[top] / r.n_combos), "n_distinct_winners": int((win > 0).sum()), "hist": hist,
            "n_eff": effective_n(M)}


def main() -> None:
    t_start = time.time()
    g, pit = C.load_gtm()
    grids = C.build_grids(g, pit)
    C.verify_grids(grids)
    flips = C.coin_flip_returns(g)
    bh = g.mkt[C.START:]
    bo, ma, mo = grids["breakout"], grids["ma"], grids["momentum"]
    ma_act = ma.sub(bh, axis=0)
    registry = pd.concat([bo, mo, grids["reversal"]], axis=1)
    assert registry.shape[1] == 89

    runs = [run("breakout", bo.to_numpy()), run("ma", ma.to_numpy()), run("ma_active", ma_act.to_numpy()), run("momentum", mo.to_numpy()),
            run("registry_89", registry.to_numpy()), run("coin_flips_1000", flips, max_combos=3000, seed=1)]
    names = {"breakout": list(bo.columns), "ma": list(ma.columns), "ma_active": list(ma.columns), "momentum": list(mo.columns),
             "registry_89": list(registry.columns), "coin_flips_1000": [f"flip{i}" for i in range(1000)]}

    # plateau vs spike: how much worse are the winner's grid neighbours than the winner? (full-period Sharpe tables)
    def p_bo(c): L, H = c.replace("high", "").split("_hold"); return int(L), int(H)
    def p_mo(c): L, k = c.replace("mom", "").split("_skip"); return int(L), int(k)
    def p_ma(c): f, s = c.replace("ma", "").split("_"); return int(f), int(s)
    plateau, grid_rows = {}, []
    for nm, df, parse in (("breakout", bo, p_bo), ("momentum", mo, p_mo), ("ma", ma, p_ma)):
        t = sharpe_table(df, slice(None), parse)
        for r_ in t.index:
            for c_ in t.columns:
                if np.isfinite(t.at[r_, c_]):
                    grid_rows.append({"grid": nm, "row_param": int(r_), "col_param": int(c_), "sharpe_full_period": float(t.at[r_, c_])})
        bi, bj = np.unravel_index(np.nanargmax(t.to_numpy()), t.shape)
        nb, w = neighbours_ratio(t, t.index[bi], t.columns[bj])
        plateau[nm] = {"winner_cell": [int(t.index[bi]), int(t.columns[bj])], "winner_sharpe": round(w, 2), "mean_neighbour_sharpe": round(nb, 2),
                       "gap": round(w - nb, 2), "grid_sharpe_sd": round(float(np.nanstd(t.to_numpy(), ddof=1)), 2),
                       "gap_in_grid_sds": round((w - nb) / float(np.nanstd(t.to_numpy(), ddof=1)), 2)}

    # pure noise: how noisy is ONE PBO when there is nothing to find?
    rng = np.random.default_rng(2026)
    noise = [pbo_cscv(rng.standard_normal((3024, 60)) * 0.01, n_blocks=S_BLOCKS).pbo for _ in range(100)]
    noise_df = pd.DataFrame({"draw": np.arange(100), "pbo": noise})

    # block sweep
    sweep = []
    for nm, M in (("breakout", bo.to_numpy()), ("ma", ma.to_numpy()), ("momentum", mo.to_numpy())):
        for S in (4, 8, 12, 16, 20):
            sweep.append({"grid": nm, "n_blocks": S, "pbo": pbo_cscv(M, n_blocks=S).pbo})
    sweep = pd.DataFrame(sweep)

    # the 'AI shrank the grid' trap: prune to the ten best in-sample (Y01-Y06) members, then recompute
    pr = []
    for nm, df in (("breakout", bo), ("ma", ma), ("momentum", mo)):
        x = df.to_numpy()
        is_sr = x[: C.SPLIT - C.START].mean(0) / x[: C.SPLIT - C.START].std(0, ddof=1)
        keep = np.argsort(is_sr)[-10:]
        pr.append({"grid": nm, "n_full": x.shape[1], "pbo_full": pbo_cscv(x, n_blocks=S_BLOCKS).pbo, "n_pruned": 10, "pbo_pruned": pbo_cscv(x[:, keep], n_blocks=S_BLOCKS).pbo,
                   "trials_the_registry_must_still_count": x.shape[1]})
    pr = pd.DataFrame(pr)

    # the two simplest splits: train on one half, rank the winner on the other, both directions (Y01-Y06 | Y07-Y12)
    h = C.SPLIT - C.START
    two = []
    for nm, df in (("ma", ma), ("breakout", bo), ("momentum", mo)):
        M = df.to_numpy()
        a, b = M[:h].mean(0) / M[:h].std(0, ddof=1) * PP, M[h:].mean(0) / M[h:].std(0, ddof=1) * PP
        for direction, ins, oos in (("train Y01-Y06, rank on Y07-Y12", a, b), ("train Y07-Y12, rank on Y01-Y06", b, a)):
            w = int(ins.argmax())
            two.append({"grid": nm, "n_configs": M.shape[1], "direction": direction, "winner": df.columns[w], "winner_in_sample_sharpe": ins[w],
                        "winner_out_of_sample_sharpe": oos[w], "out_of_sample_rank_1_is_best": int((oos > oos[w]).sum()) + 1})
    two = pd.DataFrame(two)

    rows, hist_rows = [], []
    for rr in runs:
        r, nm = rr["result"], rr["name"]
        rows.append({"grid": nm, "n_configs": r.n_configs, "n_blocks": r.n_blocks, "n_combos": r.n_combos, "block_days": r.block_len, "pbo": r.pbo,
                     "prob_oos_loss": r.prob_oos_loss, "winner_is_sharpe_ann": r.mean_is_sharpe * PP, "winner_oos_sharpe_ann": r.mean_oos_sharpe * PP,
                     "top_winner": names[nm][rr["top_winner"]], "top_winner_share": rr["top_winner_share"], "distinct_winners": rr["n_distinct_winners"], "effective_n": rr["n_eff"]})
        for lo, hi, c in zip(BINS[:-1], BINS[1:], rr["hist"]):
            hist_rows.append({"grid": nm, "logit_bin_lo": lo, "logit_bin_hi": hi, "combos": int(c), "share": c / r.n_combos})
    table = pd.DataFrame(rows)
    hist = pd.DataFrame(hist_rows)

    summary = {"n_blocks": S_BLOCKS, "combinations": 12870, "grids": table.round(3).to_dict("records"), "plateau_vs_spike": plateau,
               "pure_noise_60_configs": {"draws": 100, "mean_pbo": round(float(np.mean(noise)), 3), "p5": round(float(np.percentile(noise, 5)), 3),
                                         "p95": round(float(np.percentile(noise, 95)), 3), "min": round(float(np.min(noise)), 3), "max": round(float(np.max(noise)), 3)},
               "block_sweep": sweep.round(3).to_dict("records"), "pruned_grid_trap": pr.round(3).to_dict("records"), "two_half_splits": two.round(3).to_dict("records"),
               "course1_rank_corr_is_vs_oos": {"breakout": 0.98, "ma": 0.55, "source": "parameter_mining.json, ma_timing_grid.json"}}
    C.save_csv("pbo_table.csv", table)
    C.save_csv("pbo_logit_hist.csv", hist)
    C.save_csv("pbo_noise_draws.csv", noise_df)
    C.save_csv("pbo_block_sweep.csv", sweep)
    C.save_csv("pbo_pruned_grid.csv", pr)
    C.save_csv("pbo_two_half.csv", two)
    C.save_csv("pbo_grid_sharpes_full.csv", pd.DataFrame(grid_rows))
    C.save_json("pbo_summary.json", summary)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    print(plateau)
    print(summary["pure_noise_60_configs"])
    print(sweep.pivot(index="n_blocks", columns="grid", values="pbo").round(3).to_string())
    print(pr.round(3).to_string(index=False))
    print(two.round(2).to_string(index=False))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
