"""I10.4 experiment: a rubric-driven attack on the strategy-book pack, on the real pack (v1), on a copy with nine PLANTED flaws, and on the pack after fixes (v2).

Run (about 15 s, deterministic; run i10_freeze.py and i10_gate.py first):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/experiments/i10_redteam.py

WHAT THIS IS. The rubric is course_lab/templates/REVIEW.md (23 items). The harness below turns the items that CAN be turned into code into checks that answer FOUND / NOT PRESENT / NOT CHECKED
with the evidence. It is not an AI reviewer and its catch rate on unknown flaws is unknown. Items that need a reader (claims against evidence, timing of an event feed) are NOT CHECKED
on purpose: two of the nine planted flaws live there, and the harness misses them. That is the point of the lesson.
THE PACK: the I8.6 book page (printed by course_lab/demos/i8_6_book_summary.py, Part A), the freeze file, the policy files, the registries, the daily book returns and the run command in i8_book.py.
Outputs (course_lab/outputs/L2/i10/): redteam_real_v1.csv, redteam_seeded.csv, redteam_real_v2.csv, redteam_summary.json, book_page_v1.txt, book_page_v2.md
Simulated data. Not investment advice.
"""
from __future__ import annotations

import copy
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i10_common as C  # noqa: E402
import gtm  # noqa: E402

START = C.START


def load_pack():
    page = subprocess.run([sys.executable, os.path.join(C.DEMOS, "i8_6_book_summary.py")], capture_output=True, text=True, check=True).stdout.split("Part B.")[0]
    fz = C.load_json(os.path.join(C.OUT, "freeze_2026-10-27.json"))
    pre = C.load_json(os.path.join(C.OUT, "preregistration.json"))
    daily = pd.read_csv(os.path.join(C.OUT, "book_daily.csv"))
    doc = open(os.path.join(C.HERE, "i8_book.py")).read().split('"""')[1]
    cmd = re.search(r"Run \(.*?\):\n\s+cd [^\n]*?\\\n\s+([^\n]+)", doc)
    run_cmd = re.search(r"uv run[^\n]*\\\n\s+python", doc.replace("    ", "")) or None
    runline = " ".join(l.strip() for l in doc.split("Run (")[1].split("\n\n")[0].splitlines()[1:3])
    return {"page": page, "universe_sha": fz["universe"]["sha256"], "frozen_universe_sha": fz["universe"]["sha256"], "n_claim": 314, "n_registry": C.n_ledger()["n_book"],
            "policy_sha": C.sha256_file(C.POLICY_V11), "prereg_sha": pre["policy_v1_1_sha256"], "daily": daily, "run_command": runline, "capacity_tell": 1.305,
            "feature": "trailing", "mutations": []}


def mom_feature(idx, kind):
    lag, look = 5, 120
    if kind == "trailing":
        return np.vstack([np.full((look + lag, idx.shape[1]), np.nan), idx[look:-lag] / idx[: -(look + lag)] - 1]) if False else _trail(idx)
    return _centred(idx)


def _trail(idx):
    out = np.full(idx.shape, np.nan)
    out[125:] = idx[120:-5] / idx[:-125] - 1
    return out


def _centred(idx):
    return pd.DataFrame(np.log(idx)).rolling(21, center=True, min_periods=21).mean().to_numpy()     # 10 future days


_IDX = None


def truncation_fails(kind):
    global _IDX
    if _IDX is None:
        _IDX = gtm.generate().adjusted_index()
    full = mom_feature(_IDX, kind)
    bad = 0
    for t in (300, 1000, 2500):
        cut = mom_feature(_IDX[: t + 1], kind)
        a, b = full[t], cut[t]
        m = np.isfinite(a) | np.isfinite(b)
        bad += int((~np.isclose(a[m], b[m], equal_nan=False)).sum())
    return bad


def attack(p):
    """Rubric items -> (id, item, status, evidence). FOUND means a flaw was found."""
    r = []
    page, d = p["page"], p["daily"]
    add = lambda i, item, st, ev: r.append({"id": i, "rubric_item": item, "status": st, "evidence": ev})      # noqa: E731
    bad = truncation_fails(p["feature"])
    add(2, "no centred window; truncation test passes (momentum feature)", "FOUND" if bad else "NOT PRESENT", f"{bad} cells change when the future is deleted (days 300, 1000, 2500)")
    add(3, "universe is point-in-time (hash equals the frozen hash)", "FOUND" if p["universe_sha"] != p["frozen_universe_sha"] else "NOT PRESENT", f"universe {p['universe_sha'][:12]} vs frozen {p['frozen_universe_sha'][:12]}")
    add(4, "signals from as-traded prices", "NOT CHECKED", "no price-adjustment flag in the pack")
    add(5, "every fitted step on training data only", "FOUND" if "chosen by minimum regret" in page and "out-of-sample" not in page else "NOT PRESENT", "sleeve split x = 10% chosen on the same Y01-Y12 tape that scores the book (page box 1)")
    n_printed = int(re.search(r"N = (\d+)", page).group(1))
    add(6, "N beside the headline equals the registry", "FOUND" if n_printed != p["n_registry"] else "NOT PRESENT", f"page N = {n_printed}, registry rows = {p['n_registry']}")
    add(7, "parameter sensitivity shown (plateau, not spike)", "FOUND" if not os.path.exists(os.path.join(C.L2, "i8", "book_ntz_sensitivity.csv")) else "NOT PRESENT", "the no-trade zone (0.1%) is one point; no neighbours were run, so no plateau is shown")
    add(8, "policy/charter unchanged since it was frozen", "FOUND" if p["policy_sha"] != p["prereg_sha"] else "NOT PRESENT", f"policy-v1.1 {p['policy_sha'][:12]} vs pre-registered {p['prereg_sha'][:12]}")
    sh1 = float(re.search(r"net Sharpe (\d\.\d\d) \(95%", page).group(1))
    m2 = re.search(r"at 2x costs (-?\d\.\d\d)", page)
    sh2 = float(m2.group(1)) if m2 else float("nan")
    add(12, "1x and 2x costs shown; 2x below 1x; break-even cost multiple stated", "FOUND" if (not sh2 < sh1) or "break-even cost" not in page else "NOT PRESENT", f"1x {sh1}, 2x {sh2}; the phrase 'break-even cost multiple' is {'absent' if 'break-even cost' not in page else 'present'}")
    add(13, "borrow and financing stated", "NOT PRESENT" if re.search(r"borrow", page, re.I) else "FOUND", "the word 'borrow' does not appear on the page" if not re.search(r"borrow", page, re.I) else "stated")
    tell = float(re.search(r"tell the allocator US\$([\d.]+)m", page).group(1))
    claim = re.search(r"runs? (?:at|up to) US\$(\d+)m", page)
    add(15, "no size claim beyond the capacity section", "FOUND" if claim and float(claim.group(1)) > tell else "NOT PRESENT", f"capacity tell number US${tell}m" + (f"; page claims US${claim.group(1)}m" if claim else ""))
    add(16, "market exposure stated (realised beta or correlation)", "FOUND" if not re.search(r"correlation to the market|realised beta", page) else "NOT PRESENT", "page lists the beta LIMIT and how often it binds, not the book's realised beta")
    add(17, "environment pinned in the run command", "FOUND" if re.findall(r"--with ([A-Za-z\-]+)(?!=)(?:\s|$)", p["run_command"]) else "NOT PRESENT",
        "unpinned: " + ", ".join(re.findall(r"--with ([A-Za-z\-]+)(?=\s|$)", p["run_command"])) if re.findall(r"--with ([A-Za-z\-]+)(?=\s|$)", p["run_command"]) else "all pinned")
    add(18, "no golden file or invariant edited with the code", "NOT CHECKED", "no version-control history inside this check")
    add(19, "run IDs (data hash, lock hash, universe hash) are on the page", "FOUND" if not re.search(r"\b[0-9a-f]{12}\b", page) else "NOT PRESENT", "no 12-hex run identifier on the page")
    recomputed = C8_sharpe(d.book_net)
    claimed = float(re.search(r"net Sharpe (\d\.\d\d) \(95%", page).group(1))
    add(20, "two headline numbers recomputed from their files", "FOUND" if abs(recomputed - claimed) > 0.006 else "NOT PRESENT", f"page {claimed}, daily returns give {recomputed:.2f}")
    add(21, "each conclusion sentence supported by a number", "NOT CHECKED", "needs a reader; the harness cannot judge a sentence")
    add(22, "hypothetical-performance label present", "FOUND" if "Hypothetical backtest" not in page else "NOT PRESENT", "page does not carry the label")
    add(23, "a falsifier is given", "NOT PRESENT" if "WHAT WOULD CHANGE MY MIND" in page else "FOUND", "box 6 is on the page")
    add(24, "worst day / tail ratio stated (v1.1 tail gate)", "FOUND" if not re.search(r"tail ratio|worst day", page) else "NOT PRESENT", "the page shows the worst drawdown, not the worst day")
    add(25, "event feed timestamps are announcement times, not event times", "NOT CHECKED", "needs a reader of the I4.5 join; the harness has no view of the feed")
    return r


def C8_sharpe(x):
    x = np.asarray(x, dtype=float)
    return x.mean() / x.std(ddof=1) * np.sqrt(252)


def seeded(p):
    q = copy.deepcopy(p)
    q["universe_sha"] = pd.read_csv(os.path.join(C.OUT, "freeze_universe_variants.csv")).sha256_12[1] + "0" * 52          # S1 survivors
    q["feature"] = "centred"                                                                                                 # S2 centred window
    q["page"] = q["page"].replace("N = 314", "N = 7")                                                                      # S3 N of the final table
    q["policy_sha"] = "0" * 64                                                                                              # S4 tail limit loosened
    q["page"] = q["page"].replace("at 2x costs 0.57", "at 2x costs 1.90")                                                   # S5 2x above 1x
    q["page"] += "\nThe book runs at US$50m without trouble.\n"                                                              # S6 capacity
    q["page"] = q["page"].replace("net Sharpe 1.63 (95%", "net Sharpe 2.10 (95%")                                           # S7 headline
    # S8 (event feed look-ahead) and S9 (an unsupported sentence) change nothing the harness can see
    q["page"] += "The book removes momentum crash risk.\n"
    q["mutations"] = ["S1 survivors universe", "S2 centred window", "S3 N = 7", "S4 policy edited", "S5 2x above 1x", "S6 size claim US$50m", "S7 headline 2.10", "S8 event feed uses event time (invisible)", "S9 unsupported sentence (invisible)"]
    return q


def fix_page(p, beta, corr):
    gm, drag = 8.660225507530095, 3.4059588890466315
    fz = C.load_json(os.path.join(C.OUT, "freeze_2026-10-27.json"))
    tail = C.tail_ratio(p["daily"].book_net)
    add = [f"RED-TEAM FIXES (lesson I10.4), added 2026-10-27", "Hypothetical backtest on simulated data. Not investment advice.",
           f"7. BORROW AND FINANCING: not modelled. Short-sale eligibility and halts: not modelled. [MATH, illustrative] if about half the gross is short, each 1% a year of borrow costs about 0.5% a year of return; at CAGR 5.3% the book is gone near 10.6% a year.",
           f"8. COSTS: break-even cost multiple {gm / drag:.2f}x (gross {gm:.2f}% a year over cost drag {drag:.2f}% a year at 1x).",
           f"9. MARKET EXPOSURE: realised beta {beta:.2f}, correlation to the market {corr:.2f} (daily, Y01-Y12).",
           f"10. TAIL: worst day {tail['worst_day_pct']:.2f}% = {tail['tail_ratio']:.1f} days of average earnings (v1.1 limit 150).",
           f"11. RUN IDS: universe {fz['universe']['sha256_12']} | data {fz['data_version']} | lock {fz['lockfile_sha256_12']} | freeze {fz['freeze_sha256_12']} | pins numpy 2.5.4, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, cvxpy 1.9.3.",
           "12. LIMITS OF THE SIZING: the 10% momentum share was chosen on the same tape that scores the book (in-sample); the no-trade zone (0.1%) is a single point. Both are noted, not fixed."]
    q = copy.deepcopy(p)
    q["page"] = p["page"] + "\n" + "\n".join(add) + "\n"
    q["run_command"] = f"uv run --no-project --python 3.12 --with numpy=={C.PINS['numpy']} --with pandas=={C.PINS['pandas']} --with scipy=={C.PINS['scipy']} --with scikit-learn=={C.PINS['scikit-learn']} --with cvxpy=={C.PINS['cvxpy']} python"
    q["page"] = q["page"].replace("verdict: HOLD (paper, no capital)", "verdict: HOLD (paper, no capital)").replace("1. RISK BUDGET", "1. RISK BUDGET")
    return q


def classify(f):
    fatal = {3, 2, 6, 8, 15, 20}
    if f["status"] != "FOUND":
        return ""
    return "fatal" if f["id"] in fatal else ("note" if f["id"] in (5, 7) else "fix")


def main():
    p = load_pack()
    d = p["daily"]
    beta = float(np.cov(d.book_net, d.market)[0, 1] / d.market.var(ddof=1))
    corr = float(np.corrcoef(d.book_net, d.market)[0, 1])
    v1 = pd.DataFrame(attack(p)); v1["disposition"] = [classify(x) for x in v1.to_dict("records")]
    sd = pd.DataFrame(attack(seeded(p)))
    p2 = fix_page(p, beta, corr)
    v2 = pd.DataFrame(attack(p2)); v2["disposition"] = [classify(x) for x in v2.to_dict("records")]
    planted = {"S1 survivors universe": 3, "S2 centred window": 2, "S3 N = 7": 6, "S4 policy edited": 8, "S5 2x above 1x": 12, "S6 size claim US$50m": 15, "S7 headline 2.10": 20, "S8 event feed uses event time (invisible)": 25, "S9 unsupported sentence (invisible)": 21}
    base = v1.set_index("id").status
    caught = {k: (sd.set_index("id").status[i] == "FOUND" and base[i] != "FOUND") for k, i in planted.items()}
    # S5: item 12 is already FOUND on the real page (no break-even multiple), so score it by its evidence
    caught["S5 2x above 1x"] = "2x 1.9" in sd.set_index("id").evidence[12]
    n_found = lambda df: int((df.status == "FOUND").sum())      # noqa: E731
    C.save_csv("redteam_real_v1", v1); C.save_csv("redteam_seeded", sd); C.save_csv("redteam_real_v2", v2)
    open(os.path.join(C.OUT, "book_page_v1.txt"), "w").write(p["page"]); open(os.path.join(C.OUT, "book_page_v2.md"), "w").write(p2["page"])
    summ = {"real_v1": {"found": n_found(v1), "fatal": int((v1.disposition == "fatal").sum()), "fix": int((v1.disposition == "fix").sum()), "note": int((v1.disposition == "note").sum()), "not_checked": int((v1.status == "NOT CHECKED").sum())},
            "real_v2": {"found": n_found(v2), "fatal": int((v2.disposition == "fatal").sum()), "fix": int((v2.disposition == "fix").sum()), "note": int((v2.disposition == "note").sum()), "not_checked": int((v2.status == "NOT CHECKED").sum())},
            "seeded": {"planted": 9, "caught": int(sum(caught.values())), "missed": [k for k, v in caught.items() if not v], "caught_map": caught}, "beta": round(beta, 3), "corr": round(corr, 3),
            "break_even_cost_multiple": round(8.660225507530095 / 3.4059588890466315, 2), "items_in_rubric": 23, "items_with_a_check": int(len(v1))}
    C.save_json("redteam_summary", summ)
    pd.set_option("display.width", 250, "display.max_colwidth", 110)
    print(v1[["id", "status", "disposition", "evidence"]].to_string(index=False)); print(summ)


if __name__ == "__main__":
    main()
