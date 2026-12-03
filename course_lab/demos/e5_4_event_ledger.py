"""E5.4 demo: an event ledger, prices adjusted only for splits KNOWN at simulated time t, and what a vendor "adjusted close" smuggles in.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 1.5.6):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==1.5.6 python course_lab/demos/e5_4_event_ledger.py

Ground-Truth Market, seed 3. The simulator has exactly one kind of corporate action: a 2-for-1 split when the unadjusted price passes 150
(so a real ledger would also hold dividends, rights, specials and spin-offs; the table below has a `kind` column for that reason).
Part 1  the event ledger as a table
Part 2  adjust as of a date t: divide by the splits with  s < ex_date <= t  and nothing later. A vendor file downloaded on the LAST day is the same
        formula with t = last day: it is applied to the whole past.
Part 3  one concrete stock: as traded vs vendor-adjusted, and how it passes a "price under $15" screen it should fail
Part 4  never adjust an adjusted close twice
Part 5  rerun the "buy stocks under $15" rule both ways and compare with course_lab/outputs/L1/adjusted_price_trap.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402
import strategies as S  # noqa: E402
import l1_experiments as L1  # noqa: E402  (read-only: we reuse its month-end and holding helpers)

g = gtm.generate()
T, N = g.r.shape
print(f"duckdb {duckdb.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

# ---------- the price file: as traded (unadjusted), one row per listed stock-day ----------
tt, ii = np.nonzero(g.sid >= 0)
prices = pd.DataFrame({"t": tt, "slot": ii, "date": g.dates[tt], "stock_id": g.sid[tt, ii].astype("int64"), "traded": g.close[tt, ii]})

# ---------- Part 1: the ledger ----------
sp = g.events[g.events.event == "split_2for1"]
sp_in = sp[sp.day < T]
ledger = pd.DataFrame({"stock_id": sp_in.stock_id.astype("int64").to_numpy(), "ex_date": g.dates[sp_in.day.astype(int).to_numpy()],
                       "kind": "split", "ratio": 2.0})
con = duckdb.connect()
con.register("prices", prices)
con.register("ledger_raw", ledger)
con.execute("CREATE TABLE ledger AS SELECT stock_id::INTEGER AS stock_id, ex_date::DATE AS ex_date, kind, ratio FROM ledger_raw")
print("\nPART 1: the event ledger (one row per corporate action; ex_date = first day the price trades split)")
print(f"  ledger rows: {len(ledger)} (events in the simulator: {len(sp)}; {len(sp) - len(sp_in)} fall after the sample ends)")
print(con.sql("SELECT * FROM ledger ORDER BY ex_date LIMIT 3").df().to_string(index=False))

# ---------- Part 2: adjust as of t ----------
ASOF_SQL = """
    SELECT p.t, p.slot, p.stock_id, p.date, p.traded,
           p.traded / coalesce(product(l.ratio), 1.0) AS adj
    FROM prices p
    LEFT JOIN ledger l ON l.stock_id = p.stock_id AND l.ex_date > p.date::DATE AND l.ex_date <= ?
    GROUP BY p.t, p.slot, p.stock_id, p.date, p.traded
"""


def adjusted_as_of(asof: pd.Timestamp) -> pd.DataFrame:
    return con.execute(ASOF_SQL, [asof.date()]).df()


print("\nPART 2: adjust as of a date: divide by the splits with  s < ex_date <= t")
last = g.dates[-1]
vendor_today = adjusted_as_of(last)                                    # what a vendor file downloaded on the last day shows
bac = g.back_adjusted_close()
grid = np.full((T, N), np.nan)
grid[vendor_today.t.to_numpy(), vendor_today.slot.to_numpy()] = vendor_today.adj.to_numpy()
ok = ~np.isnan(bac)
print(f"  adjusted_as_of(last day) vs gtm.back_adjusted_close(): max abs difference {np.nanmax(np.abs(grid[ok] - bac[ok])):.2e} over {ok.sum():,} cells")
t_dec = 252 * 3
decision = g.dates[t_dec]
as_of_dec = adjusted_as_of(decision)
today_row = as_of_dec[as_of_dec.date == decision]
print(f"  adjusted_as_of({decision.date()}) on that very day: {int((np.abs(today_row.adj - today_row.traded) < 1e-12).sum())} of {len(today_row)} prices equal the as-traded price")
contaminated = float((np.abs(vendor_today.adj - vendor_today.traded) > 1e-9).mean())
print(f"  share of ALL stock-days whose vendor-adjusted price differs from the price anyone saw: {100 * contaminated:.1f}%")

# ---------- Part 3: a concrete stock ----------
print("\nPART 3: one stock, one month-end, the 'under $15' screen")
me = L1.month_end_mask(g)
vend_px, asof_px = bac, g.close
cand = np.argwhere(me[:, None] & (g.age >= 1) & (g.sid >= 0) & (vend_px < 15.0) & (asof_px >= 15.0))
# a typical case: the stock splits once more AFTER the screen date, so the vendor halves its past price. Take the traded price just under $28.
gap = [(asof_px[t, i], t, i) for t, i in cand if t > 252 and abs(asof_px[t, i] / vend_px[t, i] - 2.0) < 1e-9 and asof_px[t, i] < 28.0]
price0, t0, i0 = max(gap)
sid0 = int(g.sid[t0, i0])
ratio = asof_px[t0, i0] / vend_px[t0, i0]
rows = ledger[ledger.stock_id == sid0].sort_values("ex_date")
print(f"  stock {sid0} on {g.dates[t0].date()}: traded ${asof_px[t0, i0]:.2f} -> vendor-adjusted ${vend_px[t0, i0]:.2f}  (a {ratio:.0f}-fold gap)")
print(f"  its later splits in the ledger: {[str(d.date()) for d in rows.ex_date]}")
print(f"  rule 'price < $15':  as traded -> {'BUY' if asof_px[t0, i0] < 15 else 'no'}   |   vendor-adjusted -> {'BUY' if vend_px[t0, i0] < 15 else 'no'}")
n_cand = len(gap)
print(f"  month-end stock-days like this one (traded $15-$28, exactly one later split): {n_cand:,}")

# ---------- Part 4: never adjust twice ----------
print("\nPART 4: double adjustment, and a guard that keeps vendor 'adj' columns out of signals")
twice = vend_px[t0, i0] / ratio
print(f"  as traded ${asof_px[t0, i0]:.2f} | vendor-adjusted ${vend_px[t0, i0]:.2f} | adjusted AGAIN with the same ledger ${twice:.2f}  (wrong by a factor of {asof_px[t0, i0] / twice:.0f})")


def refuse_vendor_adjusted(frame: pd.DataFrame) -> None:
    bad = [c for c in frame.columns if "adj" in c.lower()]
    if bad:
        raise ValueError(f"vendor-adjusted column(s) {bad} in a signal input: use traded prices + the event ledger")


vendor_style = pd.DataFrame(columns=["date", "open", "high", "low", "close", "adj_close", "volume"])
try:
    refuse_vendor_adjusted(vendor_style)
except ValueError as e:
    print("  guard fired:", e)

# ---------- Part 5: the signal both ways ----------
print("\nPART 5: 'each month-end, equal-weight every stock priced under $15', both ways (T+1 open, net of costs, point-in-time universe)")
pit = (g.sid >= 0) & (g.age >= 1)
w_asof = L1.periodic_weights(g, S._equal_weight(pit & (g.close < 15.0)), me)
w_vend = L1.periodic_weights(g, S._equal_weight(pit & (bac < 15.0)), me)
sa = gtm.stats(gtm.pnl_from_weights(g, w_asof, "t+1_open")["net"], start=252)
sv = gtm.stats(gtm.pnl_from_weights(g, w_vend, "t+1_open")["net"], start=252)
pub = json.loads((LAB / "outputs" / "L1" / "adjusted_price_trap.json").read_text())
print(f"  prices as they were      : CAGR {sa['cagr_pct']:5.1f}%  Sharpe {sa['sharpe']:.2f}   (published json: {pub['using_prices_as_they_were']['cagr_pct']}% / {pub['using_prices_as_they_were']['sharpe']})")
print(f"  vendor-adjusted prices   : CAGR {sv['cagr_pct']:5.1f}%  Sharpe {sv['sharpe']:.2f}   (published json: {pub['using_vendor_split_adjusted_prices']['cagr_pct']}% / {pub['using_vendor_split_adjusted_prices']['sharpe']})")
split_ids = set(ledger.stock_id)
for label, sel in [("as traded", pit & (g.close < 15.0)), ("vendor-adjusted", pit & (bac < 15.0))]:
    ids = set(np.unique(g.sid[sel]).tolist())
    print(f"  names ever picked, {label:<16}: {len(ids):>3} | later split: {100 * len(ids & split_ids) / len(ids):.1f}%")
phantom = (pit & (bac < 15.0) & ~(g.close < 15.0))
print(f"  stock-days passing the screen ONLY because of a future split: {int(phantom.sum()):,} of {int((pit & (bac < 15.0)).sum()):,} vendor-adjusted passes "
      f"({100 * phantom.sum() / (pit & (bac < 15.0)).sum():.1f}%)")
print(f"  the gap is the look-ahead: {sv['cagr_pct'] - sa['cagr_pct']:+.1f} points of CAGR")
