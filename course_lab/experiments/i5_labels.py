"""I5.1 experiment: labels (fixed-horizon vs triple-barrier) and meta-labeling, graded against the planted truth.

Run (Python 3.12; about 4 minutes):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy python course_lab/experiments/i5_labels.py
Writes to course_lab/outputs/L2/i5/ :
  labels_trials.jsonl       the registry: one row per variant, hash-chained, fixed clock (every number below came out of an evaluate() call)
  labels_table.csv          Part A: four labels, one model class, one exit process: what each model learned (coefficients, truth alignment), IC against the
                            outcome of the game actually played, and net Sharpe at 1x and 2x under barrier exits and under a plain time exit
  labels_barrier_shares.csv Part B: how the share of upper / lower / time-out labels moves with the barrier width, and the TB model traded with a matching exit
  labels_meta.csv           Part C: momentum primary and a coin-flip primary, each with no meta model, a side-blind meta model, and a side-aware meta model
  labels_summary.json       headline numbers, paired intervals, parity with Course 1 (E9) and with the factory, N

THE GAME (pre-registered before any run; it is what the desk does, not what the label does):
  decide at the close, trade the next open; hold until the first of  a profit target +c*sigma*sqrt(H),  a stop -c*sigma*sqrt(H),  or H = 20 days
  (c = 1; sigma = the 20-day volatility known at the decision close; barriers checked at daily closes, executed at the next open);
  weekly decision grid; top/bottom 10% of the scores; costs from the half-spread model at 1x (and 2x in the sweep). `BarrierBook` in i5_common.py.
PART A  four labels, same four features (E9's mom, rev, vol, size), same model (logistic regression), same walk-forward (annual refit, label finished before refit):
  sg1 = next-day sign, sg5 = week sign, sg20 = four-week sign, tb20c1.0 = triple-barrier sign. Plus the 120/5 momentum rule itself as the reference.
PART B  barrier width c in {0.5, 1, 1.5, 2}: label composition; the TB model re-trained and traded with a matching exit for c in {0.5, 2}.
PART C  meta-labeling. Primary A = the 120/5 momentum rule (its top/bottom 10%); primary B = a seeded coin flip (a random 10%/10%, same count).
  Meta label = 1 if the primary's side made money at the exit of the game. Meta model = small LightGBM classifier, annual refit, same gap.
  Side-blind features: |mom|, |rev|, volatility, size, market volatility.  Side-aware: those plus the side and side*mom, side*rev.
  Pre-registered rule: act when P(win) >= the training window's win rate. A stricter primary (top/bottom 5%) is the 'threshold in disguise' control.
N counts every row of the registry. Nothing is tuned: each configuration was fixed before the run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from i5_common import (BarrierBook, LGB_BASE, MLSpec, OOS0, cfg_for, fresh_registry, load_world, paired_ci, parity_check, row_of, run,
                       save_csv, save_json)

H, C0, FEATS = 20, 1.0, ("mom", "rev", "vol", "size")
GAME = BarrierBook(H=H, c=C0, frac=0.10)
PLAIN = BarrierBook(H=H, c=None, frac=0.10)
LABELS = {"sg1": "next-day sign", "sg5": "week sign", "sg20": "four-week sign", "up20": "four-week, above the date's median",
          "dm20": "four-week, demeaned (ridge)", f"tb{H}c{C0}": "triple barrier"}


def meta_features(W, side: np.ndarray, kind: str) -> np.ndarray:
    mktvol = pd.Series(np.nanmean(W.raw["vol"][W.dec], axis=1))[W.d_idx].to_numpy()
    cols = [np.abs(W.col["mom"]), np.abs(W.col["rev"]), W.col["vol"], W.col["size"], mktvol]
    if kind == "aware":
        cols += [side, side * W.col["mom"], side * W.col["rev"]]
    return np.column_stack(cols)


def meta_walk(W, X, y, cand, h):
    """Annual walk-forward of a small LightGBM classifier on the primary's candidate rows only. Returns (P(win) per row, training win rate per row)."""
    import lightgbm as lgb
    P = np.full(W.n_rows, np.nan)
    thr = np.full(W.n_rows, np.nan)
    prm = dict(LGB_BASE) | {"objective": "binary", "num_leaves": 7, "min_child_samples": 300, "learning_rate": 0.03}
    refits = list(range(OOS0, W.T, 252))
    for j, r in enumerate(refits):
        nxt = refits[j + 1] if j + 1 < len(refits) else W.T
        tr = cand & (W.rt + h + 5 <= r) & np.isfinite(y)
        te = cand & (W.rt >= r) & (W.rt < nxt)
        if tr.sum() < 3000 or not te.any():
            continue
        mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), num_boost_round=150)
        P[te] = mdl.predict(X[te])
        thr[te] = y[tr].mean()
    return P, thr


def side_of(W, kind: str, frac: float = 0.10) -> np.ndarray:
    """+1 / -1 for the primary's candidates on each decision day, 0 otherwise."""
    if kind == "coin":
        score = np.random.default_rng([3, 515]).random(W.n_rows)                       # a seeded coin flip per stock-week
    else:
        score = W.raw["mom"][W.rt, W.i_idx]                                            # the 120/5 momentum rule (raw, unclipped)
    pct = pd.Series(score).groupby(W.d_idx).rank(pct=True).to_numpy()
    return np.where(pct >= 1 - frac, 1.0, np.where(pct <= frac, -1.0, 0.0))


def main():
    W, panel = load_world()
    summary = {"parity_with_e9": parity_check(W)}
    reg = fresh_registry("labels_trials")
    cfg = cfg_for()
    tb = W.barrier(H, C0)
    exit_ret = tb["exit_ret"][W.d_idx, W.i_idx]
    oos = W.rt >= OOS0
    rets, cites = {}, {}

    # ------------------------------------------------------------------ Part A
    rows_a = []
    entries = [("rule_mom_120_5", None)] + [(lab, lab) for lab in LABELS]
    models = {"dm20": "ridge"}
    for nm, lab in entries:
        if lab is None:
            pred = np.where(oos, W.col["mom"], np.nan)
            coef = None
        else:
            mk = models.get(lab, "logit")
            spec = MLSpec(f"{mk}_{lab}", FEATS, lab, mk, (("alpha", 100.0),) if mk == "ridge" else (("C", 1.0),))
            pred, info = W.scores(spec)
            coef = info["coef"][-1]
        rows = np.isfinite(pred) & oos & np.isfinite(exit_ret)
        gr = W.grade(pred, rows, y_ref=exit_ret, h=H)
        sc = W.to_scores(pred, np.isfinite(pred) & oos)
        t_game = run(f"i51_{nm}_barrier_exits", "ml_labels", sc, GAME, panel, reg, cfg)
        t_plain = run(f"i51_{nm}_time_exit_only", "ml_labels", sc, PLAIN, panel, reg, cfg)
        rets[nm] = t_game.net_returns
        cites[nm] = t_game.cite()
        r = row_of(t_game, {"label": nm, "what": LABELS.get(lab, "the rule"), "net_sharpe_time_exit_only": t_plain.net["sharpe"],
                            "net_2x_time_exit_only": t_plain.cost_net_sharpe["2x"], "turnover_time_exit_only": t_plain.turnover_x,
                            "ic_game": gr.get("ic_ic"), "ic_game_t": gr.get("ic_ic_t"), "align_truth": gr["align_truth"], "align_mom": gr["align_mom"],
                            "align_rev": gr["align_rev"], f"align_truth{H}": gr[f"align_truth{H}"]})
        if coef is not None:
            r.update({f"coef_{f}": round(c, 4) for f, c in zip(FEATS, coef)})
        rows_a.append(r)
        print(f"A  {nm:<16} game net {t_game.net['sharpe']:>5.2f} (2x {t_game.cost_net_sharpe['2x']:>5.2f}, {t_game.turnover_x:>5.1f}x)   time-exit-only net {t_plain.net['sharpe']:>5.2f}"
              f"   ic_game {gr.get('ic_ic')}   align mom {gr['align_mom']} rev {gr['align_rev']} truth20 {gr[f'align_truth{H}']}", flush=True)
    A = pd.DataFrame(rows_a)
    save_csv("labels_table", A)
    summary["paired_game_net_sharpe"] = {
        "tb_vs_sg1": paired_ci(rets[f"tb{H}c{C0}"], rets["sg1"]),
        "tb_vs_sg20": paired_ci(rets[f"tb{H}c{C0}"], rets["sg20"]),
        "sg20_vs_sg1": paired_ci(rets["sg20"], rets["sg1"]),
        "tb_vs_rule": paired_ci(rets[f"tb{H}c{C0}"], rets["rule_mom_120_5"])}

    # ------------------------------------------------------------------ Part B
    rows_b = []
    comp = W.complete(H)
    for c in (0.5, 1.0, 1.5, 2.0):
        t_ = W.barrier(H, c)
        k = t_["k"][W.d_idx, W.i_idx][comp]
        sd = t_["side"][W.d_idx, W.i_idx][comp]
        rb = {"c": c, "share_upper_pct": round(100 * float((sd == 1).mean()), 1), "share_lower_pct": round(100 * float((sd == -1).mean()), 1),
              "share_time_out_pct": round(100 * float((k == 0).mean()), 1), "mean_days_to_touch": round(float(k[k > 0].mean()), 1),
              "label_positive_pct": round(100 * float(np.nanmean(W.label(f"tb{H}c{c}"))), 1)}
        if c != C0:
            spec = MLSpec(f"logit_tb{H}c{c}", FEATS, f"tb{H}c{c}", "logit", (("C", 1.0),))
            pred, _ = W.scores(spec)
            sc = W.to_scores(pred, np.isfinite(pred) & oos)
            ts = run(f"i51_tb{H}c{c}_matching_exits", "ml_labels", sc, BarrierBook(H=H, c=c, frac=0.10), panel, reg, cfg)
            rb.update({"net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x})
        else:
            g1 = A[A.label == f"tb{H}c{C0}"].iloc[0]
            rb.update({"net_sharpe": g1.net_sharpe, "net_sharpe_2x": g1.net_sharpe_2x, "turnover_x": g1.turnover_x})
        rows_b.append(rb)
        print("B ", rb, flush=True)
    B = pd.DataFrame(rows_b)
    save_csv("labels_barrier_shares", B)

    # ------------------------------------------------------------------ Part C
    rows_c = []
    for kind, frac in (("mom", 0.10), ("mom", 0.05), ("coin", 0.10)):
        side = side_of(W, kind, frac)
        cand = side != 0
        y_meta = np.where(np.isfinite(exit_ret), (side * exit_ret > 0).astype(float), np.nan)
        variants = [("no_meta", None)]
        if frac == 0.10:
            variants += [("meta_side_blind", "blind"), ("meta_side_aware", "aware")]
        for vn, mk in variants:
            act = cand & oos
            accepted_share = 1.0
            if mk is not None:
                P, thr = meta_walk(W, meta_features(W, side, mk), y_meta, cand, H)
                scored = cand & oos & np.isfinite(P)
                act = scored & (P >= thr)
                accepted_share = float(act.sum() / scored.sum())
            sc = W.to_scores(np.where(act, side, np.nan), act)
            name = f"i51_primary_{kind}{int(frac * 100)}_{vn}"
            ts = run(name, "ml_meta", sc, BarrierBook(H=H, c=C0, select="sign"), panel, reg, cfg)
            allc = cand & oos & np.isfinite(y_meta)
            sa = side * W.alpha_cum(H) * 100                                     # planted return over the 20-day hold, hundredths of a daily sigma
            rej = allc & ~act
            rows_c.append(row_of(ts, {"primary": kind + (" 5%" if frac == 0.05 else ""), "meta": vn, "accepted_share_pct": round(100 * accepted_share, 1),
                                      "win_rate_accepted_pct": round(100 * float(np.nanmean(y_meta[act & np.isfinite(y_meta)])), 2),
                                      "win_rate_all_candidates_pct": round(100 * float(np.nanmean(y_meta[allc])), 2),
                                      "planted_20d_accepted": round(float(np.nanmean(sa[act & allc])), 2),
                                      "planted_20d_rejected": round(float(np.nanmean(sa[rej])) if rej.any() else float("nan"), 2)}))
            rets[name] = ts.net_returns
            print(f"C  {name:<36} net {ts.net['sharpe']:>5.2f} (2x {ts.cost_net_sharpe['2x']:>5.2f}) turn {ts.turnover_x:>5.1f}x accepted {100 * accepted_share:>5.1f}%"
                  f"  win {rows_c[-1]['win_rate_accepted_pct']}%  planted20 accepted {rows_c[-1]['planted_20d_accepted']} rejected {rows_c[-1]['planted_20d_rejected']}  edge {rows_c[-1]['edge_bps_per_unit']} cost {rows_c[-1]['cost_bps_per_unit']}", flush=True)
    Cdf = pd.DataFrame(rows_c)
    save_csv("labels_meta", Cdf)
    pm = lambda s: f"i51_primary_{s}"                                             # noqa: E731
    summary["paired_meta"] = {"mom_meta_blind_vs_primary": paired_ci(rets[pm("mom10_meta_side_blind")], rets[pm("mom10_no_meta")]),
                              "mom_meta_aware_vs_primary": paired_ci(rets[pm("mom10_meta_side_aware")], rets[pm("mom10_no_meta")]),
                              "coin_meta_aware_vs_coin": paired_ci(rets[pm("coin10_meta_side_aware")], rets[pm("coin10_no_meta")]),
                              "coin_meta_blind_vs_coin": paired_ci(rets[pm("coin10_meta_side_blind")], rets[pm("coin10_no_meta")]),
                              "mom5_vs_mom10": paired_ci(rets[pm("mom5_no_meta")], rets[pm("mom10_no_meta")])}
    ok, msg = reg.verify(expected_n=reg.n)
    assert ok, msg
    summary.update({"n_trials": reg.n, "registry_verify": msg, "anchor": list(reg.anchor()), "data_version": panel.version,
                    "game": {"H": H, "c": C0, "frac": 0.10, "book": "BarrierBook", "evaluation_from_day": OOS0},
                    "barrier_label_share_pct": B[B.c == C0].iloc[0].to_dict(), "label_rows": int(np.isfinite(W.label(f"tb{H}c{C0}")).sum()),
                    "cite_examples": cites})
    save_json("labels_summary", summary)
    print("N =", reg.n, "|", msg)


if __name__ == "__main__":
    main()
