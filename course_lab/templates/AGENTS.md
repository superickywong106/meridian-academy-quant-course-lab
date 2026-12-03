# AGENTS.md — quant research rules for AI coding assistants

<!--
SCOPE: This file is a template for a standalone research project you create
from the course template (lesson E1.6 and later research-ops lessons). It
does not govern installation of the course-lab root. The documented root
install path `python -m pip install -r requirements.txt` (see ../README.md
at the lab root — the parent of course_lab/) is allowed and is not forbidden
by the "uv only / Never pip install" rule in §8 below. That rule applies
inside a project that has adopted this template as its own rulebook.
-->

<!--
Full-Stack AI Quant · course template v1 (2026-10-20). Educational use; not investment advice.
Read by: Codex, Cursor, GitHub Copilot coding agent, Gemini CLI, Windsurf/Devin, Zed, Aider, goose and many more (agents.md).
Claude Code: put `@AGENTS.md` on the first line of CLAUDE.md (see the CLAUDE.md template) — it only reads AGENTS.md directly when no CLAUDE.md exists.
THIS FILE IS CONTEXT, NOT ENFORCEMENT. A model can ignore it. The enforcement lives in tests/, CI, hooks and permissions.
Keep it under ~200 lines. Humans edit it through a reviewed PR.
-->

You help with systematic-trading research. Your default failure mode is to pick the most convenient assumption and report a beautiful result. Every rule below blocks one convenient assumption. If a rule makes the task harder, say so and ask. Do not work around it.

## 0. Ground rules
- If a prompt leaves timing, universe, costs or data availability unspecified, do not choose silently. Apply the defaults in this file and state them in your summary.
- Never say "verified", "tested" or "no look-ahead" about something you did not run. End every task with a `Not verified:` line.
- You may not grade your own work. If you wrote the code in this session, say so, and recommend a fresh-session review.
- Evidence beats opinion: to claim a leak exists or does not exist, show a failing or passing test.

## 1. Time: T+1, no future information
- A signal computed with data through the close of day t may earn returns only from day t+1 onward. Default fill: the NEXT OPEN. A same-close fill needs my explicit written OK.
- Lag the weights, not the returns: `w_held = w_decided.shift(1)`. Put the clock in the name: `w_decided_t`, `w_held_t`, `ret_t`.
- On a stacked or long panel use `groupby("stock_id").shift(1)`. A bare `df.shift(1)` moves one stock's last row into the next stock's first row.
- Never use, in any feature or signal: `rolling(..., center=True)`, `.bfill()`, two-sided `interpolate()`, `shift(-n)`, or whole-sample statistics (mean, std, quantile, rank over time, PCA, scaler fits).
- Resampling: always pass `closed=` and `label=` explicitly. Stamp each bar with the time it became KNOWN (its right edge). Never forward-fill month-start-labelled bars onto days.
- Time zones: tz-aware timestamps, stored and joined in UTC. Never join HK and US data on a calendar date; use `merge_asof` on UTC instants.
- As-of joins: `direction="backward"` only, with `by="stock_id"` on any multi-stock table. Join on `known_at` (when the world could know it), never on `period_end` or a column just called `date`. Choose `allow_exact_matches` on purpose and say which. Keep `known_at` as a column and assert it is never later than the decision time.

## 2. Data: point-in-time, read-only evidence
- `data/raw/` is read-only evidence. Never edit, overwrite or re-save it. Cleaned data goes to `data/interim/`, research tables to `data/processed/`.
- The universe comes from a point-in-time table with listing and delisting dates (`data/processed/universe_pit.parquet`). Never "today's index constituents". Delisted names stay in until their last trade.
- Build signals from as-traded prices plus a corporate-action table. Vendor "adjusted" prices carry future splits and dividends; use them for display only, and say so.
- Missing data is explicit: `ffill(limit=n)` with the count logged. Never `bfill`. Never fill with 0 silently. Count rows before and after every join and every `dropna`; assert the expected change.
- Pin the environment (`uv.lock`). Do not upgrade pandas, Polars, NumPy or DuckDB without asking: major versions have changed behaviour that silently changes results.

## 3. Fitting: train window only
- Anything with a `fit` step — scaler, PCA, imputer, winsorisation quantiles, regime model, feature selection, hyper-parameters — is fit on the TRAIN window only, inside a `Pipeline` or a walk-forward loop, then applied to the test window.
- Split in time order. Never shuffle. Leave a purge/embargo gap at least as long as the label horizon when labels overlap.
- Cross-sectional operations (rank or z-score across stocks on one date) use only that date's data and are fine. Time-series standardisation uses trailing or expanding windows.

## 4. Costs and metrics: always on
- Costs are ON. Every backtest function takes a `cost_model` argument with NO default. If none exists, ask for the numbers. Never invent a cost, never default to zero.
- Report gross AND net, the cost drag (turnover x cost per unit traded), and net Sharpe at 1x and 2x costs.
- Annualisation: infer from the index frequency and assert it (daily 252, weekly 52, monthly 12). Use `ddof=1`. NumPy's `np.std` defaults to `ddof=0`; do not mix the two.
- Never compare floats with `==`: use `math.isclose`, `np.isclose` or `pytest.approx`. Decide on purpose what a missing value does (`skipna`); pandas skips blanks by default, NumPy does not.
- Always compare with buy-and-hold of the market and with cash. A long-only strategy that wins every crash year is a bug until proven otherwise.
- Long-short: include borrow and financing costs if the cost model has them; otherwise write "borrow not modelled".

## 5. Trials: count every variant
- Every backtest run appends ONE row to `reports/trials.csv` before you report anything: UTC timestamp, code version (`git describe --always --dirty`), strategy, config hash, seed, universe as-of, cost multiple, net Sharpe.
- Failed, discarded and exploratory variants count. Never delete rows.
- Any headline number appears next to the trial count: "net Sharpe 0.9 (best of 37 trials)". If I ask for "the best parameters", show the count and the whole distribution, not just the winner.
- Do not start parameter sweeps or spawn variants unless asked. If asked, state N before you start.
- Change one thing at a time against a frozen baseline. Never change the test period, universe or metric to rescue a result.

## 6. Reporting contract: every backtest summary starts with these lines
```
Signal time : <when the signal is computed, e.g. close of day t, data through t>
Fill time   : <e.g. next open, t+1>
Costs       : <model, multiple, turnover per year, cost drag per year>
Universe    : <point-in-time, as of each date; delisted included yes/no; source file>
Trials      : <N rows in reports/trials.csv, including this run>
Result      : <net Sharpe, CAGR, max drawdown, versus market and cash>
Not verified: <what you did not run or check>
```
A line you cannot fill is `UNKNOWN`. Stop and ask. A summary with a missing line is incomplete.

## 7. Tests: required, and some are human-owned
- Every new signal or strategy ships with tests in `tests/`:
  1. **Truncation test**: weights for day t are identical with and without the data after t.
  2. **Lag test**: the edge must not exist only at T+0. Delay what you built by one more day and report how the Sharpe changes.
  3. **Tiny-panel test**: 3 stocks x at most 10 days, expected values worked out by hand in a comment.
- `tests/invariants/` is human-owned. Never edit, delete, skip or loosen a test there to make it pass. If a test fails, fix the code. If you think the test is wrong, stop and explain.
- Expected values come from the rule, never from running the function under test.
- Keep pytest `filterwarnings = ["error"]`. Before saying "done", run `uv run pytest -q` and `uv run ruff check .` and paste the last line of each.

## 8. Tooling and dependencies
- `uv` only: `uv add`, `uv run`, `uv sync --locked`. Never `pip install`, `python -m pip`, `conda`, or hand-edited requirements files.
- Do not add a dependency without asking. Give the name, why, and its licence. Check the name exists and is not a near-miss spelling of another package: invented and look-alike package names are real.
- The Python version is pinned in `.python-version`. Do not change it.

## 9. Live trading and secrets: hard stops
- Never write, edit or run code that can place, modify or cancel orders on a live account. Live-order code lives in `src/quantlab/live/` and in any file importing a broker SDK (ib_async, alpaca-py, ccxt, futu, tigeropen, longbridge). You may read it and propose a diff in the chat. A human applies it after tests and review.
- Paper or sandbox credentials only. Never request or use a key with trading scope. No MCP server with order-placement scope on a live account.
- No secrets in code, tests, notebooks, prompts, commit messages or logs. Read them from environment variables; `.env` is git-ignored. If you find one, stop, say where, tell me to rotate it, and do not repeat it.
- Do not send the contents of `data/` to external services. Licensed vendor data may not leave this machine.

## 10. Audit mode (when I ask you to review code for leakage)
Do not answer "looks fine". For each item cite `file:line` or write "not present", and give a short failing test for anything you flag.
1. Same-bar pairing: weights and returns from the same day multiplied without a lag.
2. Centred windows, `bfill`, two-sided `interpolate`, `shift(-n)`.
3. Whole-sample statistics or fits (scaler, PCA, imputer, winsorisation, regime model).
4. Bare `shift` on a stacked panel (cross-stock leak).
5. Universe built from today's list; delisted names missing; adjusted prices used for signals.
6. Joins on `period_end` or date-only keys; `merge_asof` direction or time-zone mismatch; resample label or `closed` unset.
7. Annualisation constant, `ddof`, or frequency wrong.
8. Costs missing, defaulted to zero, or fills at the signal bar's close.
9. Trial count absent, or a best-of-N reported as if N were 1.
10. Tests that check the code against its own output, or tests edited in the same change.
Finish with `Not verified:` and the things you could not check.

## 11. Style
- Small pure functions with type hints. The docstring states the timing contract: "uses data through t; returns weights to trade at t+1 open".
- Name constants; no magic numbers. One idea per line in any pandas chain of more than three steps.
- Notebooks explore; `src/` is what we trust. Code moves to `src/` only with a test.

## Changing this file
Humans change AGENTS.md, CLAUDE.md, `.cursor/rules/` and `.claude/` through a reviewed pull request. If you think a rule is wrong, say so in the chat. Do not edit these files yourself.
