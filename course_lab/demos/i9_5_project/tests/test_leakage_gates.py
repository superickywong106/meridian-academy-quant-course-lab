"""The four gates lesson I9.5 puts in CI. Run: pytest -q   (PIPELINE_PATH=<file> to test another copy of pipeline.py)

  test_banned_patterns         static: no centred windows, back-fills, shift(-n), whole-sample statistics, or a resample without explicit label and closed
  test_truncation_3_days        behavioural: weights for day t are identical with and without the data after t (3 days, as in lesson E1.2)
  test_truncation_24_days       the same test on 24 days: more days = more chances to touch the code path that leaks
  test_pairing_is_next_day      the PR's P&L equals P&L re-computed from its weights by the harness's own T+1 pairing (the lag test), in BOTH directions
  test_golden_headline          the headline gross Sharpe equals the number a human verified on the clean pipeline (course_lab/outputs/L2/i9/ci_golden.json)
"""
import ast
import json

import numpy as np
import pandas as pd

from conftest import LAB

START = 252
TRUNC_3 = (300, 1000, 2500)
TRUNC_24 = tuple(range(200, 3200, 125))


def build(mod, px, open_px):
    return mod.weights(mod.features(px, open_px))


def sharpe(x: pd.Series) -> float:
    x = x.iloc[START:]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def banned_findings(source: str) -> list:
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        kw = {k.arg: k.value for k in node.keywords}
        if "center" in kw and isinstance(kw["center"], ast.Constant) and kw["center"].value is True:
            out.append(f"line {node.lineno}: centred window (center=True)")
        if name == "bfill" or (name == "fillna" and isinstance(kw.get("method"), ast.Constant) and kw["method"].value == "bfill"):
            out.append(f"line {node.lineno}: back-fill copies a future value backwards")
        if name == "shift" and node.args and isinstance(node.args[0], ast.UnaryOp) and isinstance(node.args[0].op, ast.USub):
            out.append(f"line {node.lineno}: shift(-n) reads the future")
        if name in ("mean", "std", "median") and not node.args and not node.keywords and isinstance(node.func, ast.Attribute) and not isinstance(node.func.value, ast.Call):
            out.append(f"line {node.lineno}: whole-sample .{name}() (use expanding() or rolling())")
        if name == "resample" and not {"label", "closed"} <= set(kw):
            out.append(f"line {node.lineno}: resample() without explicit label= and closed=")
    return out


def test_banned_patterns(pipeline):
    mod, path = pipeline
    assert banned_findings(path.read_text()) == []


def _truncation(market, pipeline, days):
    mod, _ = pipeline
    full_ls, full_bo = build(mod, market["px"], market["open"])
    bad = []
    for t in days:
        cut_ls, cut_bo = build(mod, market["px"].iloc[: t + 1], market["open"].iloc[: t + 1])
        if not (np.allclose(full_ls.iloc[t].to_numpy(), cut_ls.iloc[t].to_numpy(), atol=0, rtol=0) and np.allclose(full_bo.iloc[t].to_numpy(), cut_bo.iloc[t].to_numpy(), atol=0, rtol=0)):
            bad.append(t)
    assert not bad, f"weights change when the future is deleted, on days {bad[:5]}"


def test_truncation_3_days(market, pipeline):
    _truncation(market, pipeline, TRUNC_3)


def test_truncation_24_days(market, pipeline):
    _truncation(market, pipeline, TRUNC_24)


def test_pairing_is_next_day(market, pipeline):
    mod, _ = pipeline
    w_ls, w_bo = build(mod, market["px"], market["open"])
    coded = sharpe(mod.pnl(w_ls, w_bo, market["r"]))
    honest = sharpe(0.5 * (w_ls.shift(1) * market["r"]).sum(axis=1) + 0.5 * (w_bo.shift(1) * market["r"]).sum(axis=1))
    # TWO-SIDED on purpose. The first version of this test only asked 'does the PR beat the honest pairing?'. Same-bar pairing on a dip-buying signal shows a LOSS
    # (the stock that fell today is bought today), so the one-sided test passed it. The seeded-bug canary found that; the fix is the abs().
    assert abs(coded - honest) <= 0.3, f"coded Sharpe {coded:.2f} differs from the next-day pairing {honest:.2f}"


def test_golden_headline(market, pipeline):
    mod, _ = pipeline
    w_ls, w_bo = build(mod, market["px"], market["open"])
    got = sharpe(mod.pnl(w_ls, w_bo, market["r"]))
    want = json.loads((LAB / "outputs" / "L2" / "i9" / "ci_golden.json").read_text())["gross_sharpe"]
    assert abs(got - want) <= 0.005, f"headline gross Sharpe {got:.3f} != golden {want:.3f}"
