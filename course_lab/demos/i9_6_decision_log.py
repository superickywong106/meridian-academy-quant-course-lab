"""I9.6 demo: structured JSON logs, and 'why did we hold stock X on day t?' answered from the log files ALONE (no strategy code, no market data).

Run (Python 3.12, pandas 3.0.5, duckdb 2.0.0, pyarrow 26.0.0; about 3 s; reads the files written by course_lab/experiments/i9_observability.py):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 python course_lab/demos/i9_6_decision_log.py

*** The run is the I3.6 lab candidate on the Ground-Truth Market (seed 3): no real decisions, no real orders. Dates are synthetic labels. Hypothetical backtest on simulated data. Not investment advice.
"""
import io
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import i9_obs_lib as O  # noqa: E402

OUT = LAB / "outputs" / "L2" / "i9"
pd.set_option("display.width", 230, "display.max_colwidth", 60)

print("PART 1  the logger: the standard library's `logging` with a JSON formatter (no extra package)")
log = O.RunLogger("demo0001", io.StringIO())
log.event("decision", day=2562, t="2021-10-27", symbol=468, sector=5, signal=0.033333, feature=-0.368745, prev_w=-0.025, target_w=-0.024390243902439025, reason=["KEEP_SHORT"])
log.event("decision", day=2562, t="2021-10-27", symbol=77, sector=2, signal=0.974359, feature=0.612331, prev_w=0.0, target_w=0.024390243902439025, reason=["ENTER_LONG"])
print(log.text().rstrip())
print("  keys sorted, no spaces, simulation date not wall clock, weights exact, one line per decision.\n")

man = {k: json.load(open(OUT / f"obs_manifest_{k}.json")) for k in "ABC"}
print("PART 2  the run manifest says what run_id means")
m = man["A"]
for k in ("run_id", "strategy", "config_hash", "data_version", "code_version", "lock_sha256_12", "seed", "universe", "decisions_logged", "decision_log_sha256_16", "net_sharpe"):
    print(f"  {k:<24} {m[k]}")

print("\nPART 3  why did we hold stock X on day t?  (DuckDB over the Parquet log; as-of join on the decision day)")
ask = json.load(open(OUT / "obs_why.json"))["asked"]
con = duckdb.connect()
con.execute(f"CREATE VIEW decisions AS SELECT * FROM read_parquet('{OUT / 'obs_decisions.parquet'}')")
SQL = f"""
WITH q AS (SELECT {ask['symbol']}::INTEGER AS symbol, {ask['day']}::INTEGER AS day)
SELECT q.day AS asked_day, d.day AS decided_day, d.t AS decided_date, q.day - d.day AS days_ago, d.reason, d.signal, d.feature, d.prev_w, d.target_w
FROM q ASOF JOIN decisions d ON q.symbol = d.symbol AND q.day >= d.day"""
print(SQL.strip())
ans = con.execute(SQL).df()
print(ans.to_string(index=False))
print(f"\n  asked: stock {ask['symbol']} on {ask['date']} (day {ask['day']}). The book held {ans.target_w.iloc[0]:+.4f} because on {ans.decided_date.iloc[0]} it was decided {ans.reason.iloc[0]}, "
      f"signal {ans.signal.iloc[0]} (a within-sector percentile: 0 = weakest), momentum feature {ans.feature.iloc[0]:+.3f}. Run {m['run_id']}, data {m['data_version']}.")
print("  the three decisions before it:")
print(con.execute(f"SELECT day, t, reason, signal, prev_w, target_w FROM decisions WHERE symbol = {ask['symbol']} AND day <= {ask['day']} ORDER BY day DESC LIMIT 3").df().to_string(index=False))
chk = json.load(open(OUT / "obs_why.json"))["checks"]
print(f"  cross-check against a recomputation from the strategy (done once, in the experiment): {chk}")

print("\nPART 4  the log has a SCHEMA, and a test that runs on every run")
df = con.execute("SELECT * FROM decisions").df()
required = ["day", "t", "symbol", "sector", "signal", "feature", "prev_w", "target_w", "reason"]
bad_enter = df[df.reason.str.startswith("ENTER") & ((df.prev_w != 0) | (df.target_w == 0))]
bad_exit = df[df.reason.str.startswith("EXIT") & ((df.prev_w == 0) | (df.target_w != 0))]
bad_keep = df[df.reason.str.startswith("KEEP") & ((df.prev_w == 0) | (df.target_w == 0))]
print(f"  rows {len(df):,} | missing columns {[c for c in required if c not in df.columns]} | null symbols {int(df.symbol.isna().sum())} | reason codes {sorted(set(df.reason))}")
print(f"  reason code contradicts the weights: ENTER {len(bad_enter)}, EXIT {len(bad_exit)}, KEEP {len(bad_keep)}   <- the codes are derived from the weights, so they cannot lie")
s = json.load(open(OUT / "obs_summary.json"))
print(f"  same run twice -> identical log bytes: {s['same_run_twice_identical_log_bytes']} | replaying the decisions rebuilds the real weights exactly: {s['replaying_decisions_rebuilds_the_book_exactly']}")
print(f"  size: {s['decision_lines']:,} decision lines = {s['log_bytes_jsonl'] / 1e6:.1f} MB as JSON lines, {s['decisions_parquet_bytes'] / 1e3:.0f} KB as zstd Parquet; {s['rebalance_days']} rebalance days, median {s['decisions_per_rebalance_median']:.0f} decisions each")

print("\nPART 5  metrics beside the decisions (the first four evaluation years of the daily metrics file; year 1 = Y01)")
mt = con.execute(f"""SELECT day // 252 AS year, round(avg(gross_exposure), 2) AS gross, round(avg(n_long), 1) AS longs, round(avg(n_short), 1) AS shorts,
                     round(sum(turnover), 1) AS turnover_units, round(sum(cost_bps), 0) AS cost_bps, round(sum(net_pnl_bps), 0) AS net_pnl_bps
                     FROM read_parquet('{OUT / 'obs_metrics.parquet'}') WHERE day >= 252 GROUP BY 1 ORDER BY 1 LIMIT 4""").df()
print(mt.to_string(index=False))

print("\nPART 6  two runs gave different answers. Diff the MANIFESTS first, then the decisions, then the metrics.")
d = json.load(open(OUT / "obs_diff.json"))
ab, ac = d["A_vs_B"], d["A_vs_C"]
print(f"  A (Monday) vs B (Friday): manifest fields that differ {ab['manifest_fields_that_differ']} | decisions identical: {ab['decision_logs_identical']} ({ab['decisions_A']:,} vs {ab['decisions_B']:,}) | "
      f"days where daily P&L differs: {ab['days_where_daily_net_pnl_differs']} (all restated delisting days: {ab['of_which_are_a_restated_delisting_day']}) | largest one-day gap {ab['largest_one_day_pnl_difference_bps']} bps | net Sharpe {ab['net_sharpe_A']} -> {ab['net_sharpe_B']}")
con.execute(f"CREATE VIEW dec_c AS SELECT * FROM read_parquet('{OUT / 'obs_decisions_C.parquet'}')")
DIFF = """
SELECT coalesce(a.day, c.day) AS day, coalesce(a.t, c.t) AS t, coalesce(a.symbol, c.symbol) AS symbol, a.reason AS a_reason, a.target_w AS a_w, c.reason AS c_reason, c.target_w AS c_w
FROM decisions a FULL OUTER JOIN dec_c c ON a.day = c.day AND a.symbol = c.symbol
WHERE a.target_w IS DISTINCT FROM c.target_w
ORDER BY day, symbol LIMIT 4"""
print("  the first differing decisions, A against C (a full outer join of the two logs):")
print(con.execute(DIFF).df().to_string(index=False))
print(f"  A (pit) vs C (survivors): manifest fields that differ {ac['manifest_fields_that_differ']} | decisions {ac['decisions_A']:,} vs {ac['decisions_C']:,}, in both {ac['decisions_in_both']:,} | "
      f"stocks ever held: {ac['symbols_ever_decided_A']} vs {ac['symbols_ever_decided_C']} ({ac['symbols_only_in_A']} only in A, {ac['symbols_only_in_C']} only in C) | net Sharpe {ac['net_sharpe_A']} -> {ac['net_sharpe_C']}")
