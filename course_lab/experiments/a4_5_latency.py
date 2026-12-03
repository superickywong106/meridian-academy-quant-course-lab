"""A4.5: latency budgets for strategies that are not HFT. What decision-to-fill delay costs the momentum book and the reversal book.

Run:   python3 course_lab/experiments/a4_5_latency.py        (numpy + pandas, about 20 s)

Books: the Course 1 books exactly as e7_false_edges.build_books builds them (momentum 120/5, rebalanced every 5 days; reversal 5-day, rebalanced daily),
point-in-time universe, Y01-Y12. Their gross Sharpe at T+1 close / T+1 open / T+2 open is the Course 1 tplus_table (1.34/1.32/1.39 and 1.05/0.66/0.51).
Delay model: the decision is taken at the close of day t. The "alpha clock" of a day is 0.4 overnight then 0.6 intraday (the GTM's overnight_share = 0.4).
  C(k)    the book trades at the close of day t+k          (C(0) is the T+1-close convention)
  I(k,f)  the book trades at fraction f of the session of day t+1+k   (I(0,0) is the T+1 open; I(1,0) the T+2 open)
Returns inside a session are linear in time (the desk simulator's px_at does the same), so f minutes after the open = f x 390 minutes. This is a stylised
clock, not a measured one. Costs: half-spread on every switch, as the factory charges. Impact is not charged.
Outputs (course_lab/outputs/L3/a4/)
  latency_grid.csv     book x entry point: delay on the alpha clock, minutes after the open, gross and net Sharpe, turnover
  latency_summary.json half-lives, Sharpe lost per 30 minutes, the budget rule
"""
from __future__ import annotations
import numpy as np, pandas as pd
from a4_common import FIXED_CLOCK, gtm, qk, save_csv, save_json, START
from e7_false_edges import build_books

ON = 0.4
GRID = [("C(0) close t", 0.0, "C", 0, 0.0)]
for f in (0.0, 5 / 390, 30 / 390, 120 / 390, 0.5, 0.75):
    GRID.append((f"I(0,{f * 390:.0f}min)", ON + (1 - ON) * f, "I", 0, f))
GRID += [("C(1) close t+1", 1.0, "C", 1, 0.0), ("I(1,0) T+2 open", 1.4, "I", 1, 0.0), ("I(1,0.5)", 1.7, "I", 1, 0.5), ("C(2)", 2.0, "C", 2, 0.0),
         ("I(2,0)", 2.4, "I", 2, 0.0), ("C(4)", 4.0, "C", 4, 0.0)]


def shift(W, n):
    out = np.zeros_like(W)
    if n < len(W):
        out[n:] = W[: len(W) - n]
    return out


def run(g, W, kind, k, f):
    ron, rid = np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
    hs = np.nan_to_num(g.half_spread_bps, nan=0.0)
    if kind == "C":
        w1, w0 = shift(W, 1 + k), shift(W, 2 + k)
        gross = (w1 * (ron + rid)).sum(1)
    else:
        w0, w1 = shift(W, 2 + k), shift(W, 1 + k)
        gross = (w0 * ron).sum(1) + (w0 * f * rid).sum(1) + (w1 * (1 - f) * rid).sum(1)
    tr = np.abs(w1 - w0)
    cost = (tr * hs).sum(1) / 1e4
    return gross, gross - cost, tr.sum(1)


def main():
    g = gtm.generate()
    pit, books = build_books(g)
    rows = []
    for name in ("momentum_120_5_longshort", "reversal_5d_longshort"):
        W = np.nan_to_num(books[name])
        for lab, d, kind, k, f in GRID:
            gr, nt, to = run(g, W, kind, k, f)
            rows.append({"book": name.split("_")[0], "entry": lab, "delay_alpha_days": d, "minutes_after_open": (f * 390 if kind == "I" else np.nan),
                         "gross_sharpe": qk.sharpe(gr[START:]), "net_sharpe": qk.sharpe(nt[START:]), "turnover_x_per_year": float(to[START:].mean() * 252)})
    df = pd.DataFrame(rows)
    save_csv("latency_grid", df)
    out = {"as_of": FIXED_CLOCK()}
    for b in ("momentum", "reversal"):
        d = df[df.book == b].sort_values("delay_alpha_days")
        s0 = float(d.iloc[0].gross_sharpe)
        po = d[d.entry == "I(0,0min)"].iloc[0]
        p30 = d[d.entry == "I(0,30min)"].iloc[0]
        c1 = d[d.entry.str.startswith("C(1)")].iloc[0]
        t2 = d[d.entry.str.startswith("I(1,0) T+2")].iloc[0]
        half = None
        for _, r in d.iterrows():
            if r.gross_sharpe <= s0 / 2:
                half = float(r.delay_alpha_days); break
        out[b] = {"gross_close": s0, "gross_open": float(po.gross_sharpe), "gross_t2_open": float(t2.gross_sharpe), "net_close": float(d.iloc[0].net_sharpe),
                  "net_open": float(po.net_sharpe), "net_t2_open": float(t2.net_sharpe), "gross_open_plus_30min": float(p30.gross_sharpe),
                  "net_open_plus_30min": float(p30.net_sharpe), "sharpe_lost_30min_gross": float(po.gross_sharpe - p30.gross_sharpe),
                  "first_grid_delay_below_half_gross_alpha_days": half, "turnover_x": float(po.turnover_x_per_year)}
    save_json("latency_summary", out)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False)); print(out)

if __name__ == "__main__":
    main()
