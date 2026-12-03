"""A10 experiment: the Course 3 capstone. Freeze, pre-flight re-run, defense-day scoreboard, replication log, runway vs evidence, the three-course ledger.

Run (numpy + pandas + PyYAML; about 40 s; deterministic; run it from the repo root):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pyyaml==6.0.3 python course_lab/experiments/a10_capstone.py

Reads (never edits) the outputs of Courses 1-3. Writes course_lab/outputs/L3/a10/ . Every registry written uses the FIXED clock 2026-11-05T00:00:00Z, so a re-run is byte for byte.
Simulated data. Illustrative inputs (runway months, ladder lines) are labelled as such. Not investment advice.

  A10.1  a10_1_freeze_2026-11-05.json, a10_1_charter.md, a10_1_freeze_log.jsonl, a10_1_thesis_drift.csv
         the dated capstone freeze; how often a pile of NULL theses produces a pass if you may change the thesis after seeing results
  A10.2  a10_2_preflight.csv/json, a10_2_live_ready.csv, a10_2_killpath_worksheet_DRAFT.md, a10_2_second_signature.csv
         the I10.5 eleven checks re-run after Course 3, with CLOSED / PARTIAL / OPEN; the live-ready list; the draft kill-path worksheet (unsigned on purpose)
  A10.3  a10_3_scoreboard.csv/json, a10_3_refreeze_v1_0.json
         A2.6 red-team re-run live, the I10.4 harness re-run, the A6.4 tamper tests, four new attacks; the patch and the re-freeze
  A10.5  a10_5_replication_log.csv
  A10.6  a10_6_evidence_time.csv, a10_6_false_negative.csv, a10_6_runway_curves.csv, a10_6_lie_ledger_all.csv
"""
from __future__ import annotations

import copy
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
ROOT = os.path.dirname(LAB)
for _p in (HERE, LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from factory import TrialRegistry  # noqa: E402  (read-only)

OUT = os.path.join(LAB, "outputs", "L3", "a10")
L1, L2, L3 = (os.path.join(LAB, "outputs", x) for x in ("L1", "L2", "L3"))
DEMOS = os.path.join(LAB, "demos")
FROZEN_ON = "2026-11-05"
CLOCK = lambda: "2026-11-05T00:00:00Z"   # noqa: E731
PINS = {"python": "3.12", "numpy": "2.5.4", "pandas": "3.0.5", "pyyaml": "6.0.3"}
os.makedirs(OUT, exist_ok=True)


def jload(p):
    return json.loads(open(p).read().replace("NaN", "null"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


def sha12(o):
    return hashlib.sha256(canon(o).encode()).hexdigest()[:12]


def wjson(name, o):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(o, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def wcsv(name, df):
    df.to_csv(os.path.join(OUT, name), index=False, float_format="%.6g")


# ------------------------------------------------------------------ A10.1
def charter_content():
    pre = jload(os.path.join(L2, "i10", "preregistration.json"))
    fz = jload(os.path.join(L2, "i10", "freeze_summary.json"))
    book = jload(os.path.join(L3, "a3", "book_summary.json"))["desk"]
    rules = jload(os.path.join(L3, "a5", "lab_rules.json"))
    pack = jload(os.path.join(L3, "a5", "lab_pack.json"))
    gap = jload(os.path.join(L3, "a4", "gap_summary.json"))
    sprint = jload(os.path.join(L3, "a8", "a8_6_scoreboard.json"))
    dd = jload(os.path.join(L3, "a9", "a9_3_summary.json"))
    return {
        "charter_id": "desk-charter-v1",
        "frozen_on": FROZEN_ON,
        "git_tag": "capstone/desk-v1-freeze-2026-11-05",
        "thesis": ("A daily US-equity ensemble (momentum long-short 6%, trend 3%, market 3% volatility budgets) keeps a desk-simulator net Sharpe above the market's "
                   "0.50 at 1x costs and above 0 at 2x costs, with the profit from delisting-day shorts excluded from the success test."),
        "instruments": "US-listed common stocks; long and short; daily decisions; no derivatives",
        "venues": "simulated broker (course_lab/desk); a real venue is chosen only after the shadow rung",
        "capital_band_usd": {"alex_start": 50000, "capacity_tell_number": round(pack["tell_number_musd"] * 1e6, -3)},
        "reference_numbers_SIM": {"desk_net_sharpe": round(book["desk_net_sharpe"], 2), "desk_net_sharpe_2x_costs": gap["costs2x"]["desk_sharpe"],
                                  "market_net_sharpe": round(book["market_net_sharpe"], 2), "desk_max_dd_pct": round(book["desk_max_dd_pct"], 1),
                                  "vectorised_net_sharpe": round(book["vectorised_net_sharpe"], 2)},
        "success_criteria": [
            "desk net Sharpe at 1x costs stays above the market's 0.50 on every pre-registered check",
            "desk net Sharpe at 2x costs above 0",
            "trailing-504-day ex-delisting net Sharpe at or above 0 (A5.6 retire rule)",
            "live-vs-simulator gap inside the A1.3 gap-band card"],
        "kill_criteria": [
            "retire: " + rules["retire"],
            "resize: " + rules["resize"],
            "drawdown ladder (A9.3, ILLUSTRATIVE lines): reduce at 5% to 0.75x, halve at 8%, stop at 12%",
            "a pre-flight FAIL with no owner and no expiry date means no deployment past the current rung"],
        "would_change_my_mind": rules["would_change_my_mind"],
        "stages_allowed_today": "paper and shadow only; small live needs checks 8, 9 and 10 of the pre-flight closed by named people",
        "policy_v1_sha256": pre["policy_v1_sha256"], "policy_v1_1_sha256": pre["policy_v1_1_sha256"],
        "freeze_sha256_12": fz["freeze_sha256_12"], "universe_sha256_12": fz["universe_sha256_12"], "data_version": fz["data_version"],
        "trial_counter_N": sprint["n_lineage"], "pins": PINS,
        "thresholds_inherited_not_tuned": {"drawdown_ladder": dd["ladder_ILLUSTRATIVE"], "net_sharpe_baseline": 0.5},
    }


def thesis_drift():
    """k NULL theses (true Sharpe 0). Estimation noise of a 12-year Sharpe is about 1/sqrt(12). How often does the best of k clear 0.5 (or t>=2)?"""
    rng = np.random.default_rng(5)
    n, years = 40000, 12
    rows = []
    for rho in (0.0, 0.5):
        for k in (1, 2, 3, 5, 10, 20):
            common = rng.standard_normal((n, 1))
            idio = rng.standard_normal((n, k))
            z = math.sqrt(rho) * common + math.sqrt(1 - rho) * idio
            s = z / math.sqrt(years)                         # measured annual Sharpe of each null thesis (normal approximation, [MATH])
            best = s.max(axis=1)
            rows.append({"correlation_between_theses": rho, "k_theses_tried": k, "p_best_net_sharpe_ge_0.5_pct": round(100 * float((best >= 0.5).mean()), 1),
                         "p_best_t_ge_2_pct": round(100 * float((best * math.sqrt(years) >= 2).mean()), 1)})
    return pd.DataFrame(rows)


def freeze():
    c = charter_content()
    body = {k: v for k, v in c.items()}
    c["charter_sha256_12"] = sha12(body)
    wjson("a10_1_freeze_2026-11-05.json", c)
    log = os.path.join(OUT, "a10_1_freeze_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    reg = TrialRegistry(log, clock=CLOCK)
    reg.append(strategy="capstone_charter", family="freeze", charter_sha256_12=c["charter_sha256_12"], git_tag=c["git_tag"], note="charter frozen before the final tests")
    reg.append(strategy="policy_check", family="freeze", policy_v1_1=c["policy_v1_1_sha256"][:12], universe=c["universe_sha256_12"], note="policy hashes equal the I10 pre-registration")
    c["registry_anchor"] = list(reg.anchor())
    wjson("a10_1_freeze_2026-11-05.json", c)
    md = ["<!-- Capstone charter, generated by a10_capstone.py. Hypothetical backtest on simulated data. Not investment advice. -->",
          f"# Desk charter v1 · frozen {FROZEN_ON} · tag `{c['git_tag']}` · hash {c['charter_sha256_12']}", "",
          "## Thesis", c["thesis"], "", "## Capital, instruments, venues",
          f"US$50,000 (Alex) up to a capacity tell number of about US${c['capital_band_usd']['capacity_tell_number']:,.0f}. {c['instruments']}. {c['venues']}.", "",
          "## Success (all must hold)"] + [f"- {x}" for x in c["success_criteria"]] + ["", "## Kill and resize (written before the results)"] + [f"- {x}" for x in c["kill_criteria"]] + \
         ["", "## What would change my mind"] + [f"- {x}" for x in c["would_change_my_mind"]] + ["", f"## Stages allowed today\n{c['stages_allowed_today']}", "",
          "## Amendments (append-only, dated)", "*(none)*"]
    open(os.path.join(OUT, "a10_1_charter.md"), "w").write("\n".join(md) + "\n")
    return c, reg


# ------------------------------------------------------------------ A10.2
def unpinned_scan():
    bad = {}
    files = sorted(glob.glob(os.path.join(HERE, "a*.py"))) + sorted(glob.glob(os.path.join(HERE, "i10_*.py"))) + [os.path.join(HERE, "i8_book.py")]
    for f in files:
        parts = open(f).read().split('"""')
        doc = parts[1] if len(parts) > 2 else ""
        b = re.findall(r"--with ([A-Za-z\-]+)(?=\s|\\|$)", doc)
        if b:
            bad[os.path.basename(f)] = b
    return len(files), bad


def second_signature_v1(names):
    return len(set(names)) >= 2


def second_signature_v2(signoff, roster, author_id):
    """Signers are person ids from a roster; the author may not be the reviewer; two different people; names must resolve to ids."""
    ids = [roster.get(s) for s in signoff]
    return len(set(ids)) >= 2 and None not in ids and author_id in ids and sum(1 for i in ids if i != author_id) >= 1


def preflight_rows():
    pre = jload(os.path.join(L2, "i10", "preregistration.json"))
    fz = jload(os.path.join(L2, "i10", "freeze_2026-10-27.json"))
    rows = []

    def rec(n, name, status, detail, was):
        rows.append({"check": n, "name": name, "i10_5_result": was, "now": status, "detail": detail})
    ok1 = sha(os.path.join(DEMOS, "i10_2_policy_v1_1.yaml")) == pre["policy_v1_1_sha256"] and sha(os.path.join(DEMOS, "i2_6_policy_v1.yaml")) == pre["policy_v1_sha256"]
    rec(1, "policy-v1 and v1.1 equal the pre-registered hashes", "PASS" if ok1 else "FAIL", f"v1.1 {pre['policy_v1_1_sha256'][:12]}", "PASS")
    vr = next(csv.DictReader(open(os.path.join(L2, "i10", "freeze_universe_variants.csv"))))
    rec(2, "frozen universe hash is the one the variants table calls 'pass'", "PASS" if vr["guard"] == "pass" and vr["sha256_12"] == fz["universe"]["sha256_12"] else "FAIL", fz["universe"]["sha256_12"], "PASS")
    regs = [os.path.join(L2, "i10", "trials_i10_2.jsonl"), os.path.join(L2, "i10", "freeze_log.jsonl")] + sorted(glob.glob(os.path.join(L3, "a3", "trials_a3_*.jsonl"))) + \
           [os.path.join(L3, "a4", "trials_a4_4c.jsonl"), os.path.join(L3, "a6", "drift_trials.jsonl"), os.path.join(L3, "a6", "rep_trials.jsonl"),
            os.path.join(L3, "a8", "a8_6_registry.jsonl"), os.path.join(OUT, "a10_1_freeze_log.jsonl")]
    msgs = [TrialRegistry(p).verify()[1] for p in regs if os.path.exists(p)]
    rec(3, "registries verify", "PASS" if all("intact" in m for m in msgs) else "FAIL", f"{len(msgs)} registries, all chains intact" if all("intact" in m for m in msgs) else "; ".join(msgs), "PASS")
    n_files, bad = unpinned_scan()
    rec(4, "every --with in a run command is pinned", "OPEN" if bad else "CLOSED",
        f"{len(bad)} of {n_files} experiment files still have an unpinned --with (incl. i8_book.py: numpy,scipy,scikit-learn,cvxpy); the a10 command pins all four libraries", "FAIL")
    pat = re.compile(r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|(?i:api[_-]?key|secret|token)\s*[=:]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"])")
    hits = 0
    for f in glob.glob(os.path.join(LAB, "**", "*.*"), recursive=True):
        if "outputs" in f or f.endswith((".parquet", ".pyc", ".lock")) or os.path.isdir(f):
            continue
        try:
            hits += sum(1 for l in open(f, encoding="utf-8") if pat.search(l))
        except (UnicodeDecodeError, OSError):
            pass
    rec(5, "secret scan of course_lab/ (a weak regex scan)", "PASS" if hits == 0 else "FAIL", f"{hits} hit(s)", "PASS")
    rec(6, "no trading-scope key names in the environment", "PASS" if not [k for k in os.environ if re.search(r"(IBKR|ALPACA|FUTU|TIGER|LONGBRIDGE|BROKER).*(KEY|SECRET|TOKEN)", k)] else "FAIL", "0 found", "PASS")
    rec(7, "research-live parity summary present", "PASS" if os.path.exists(os.path.join(L2, "i9", "parity_summary.json")) else "FAIL", "course_lab/outputs/L2/i9/parity_summary.json", "PASS")
    kd = pd.read_csv(os.path.join(L3, "a2", "kill_drill_log.csv"))
    leaked = int(kd.add_orders_leaked.sum())
    signed = os.path.exists(os.path.join(L2, "i10", "killpath_review.md")) or os.path.exists(os.path.join(OUT, "killpath_review.md"))
    rec(8, "kill-path worksheet signed (killpath_review.md)", "CLOSED" if signed else "PARTIAL",
        f"built and drilled: add orders leaked after the kill {leaked}; restart-after-kill blocked in the v2 gate (A2.6); draft worksheet written; signature absent (needs a named human)", "FAIL")
    rec(9, "second reviewer signed (two different people)", "OPEN", "0 names in signoff.json; A8.2 gives the process (committee, or memo plus 24-hour cool-off); only a person can sign", "FAIL")
    ls = jload(os.path.join(L3, "a1", "locate_stress.json"))["scenarios"]
    rec(10, "borrow, financing, short-sale eligibility modelled", "PARTIAL",
        f"locate and borrow modelled as STRESS scenarios (A1.2): net Sharpe {ls['A_all_locatable']['net_sharpe_mean']:.2f} all locatable -> {ls['C_50pct_off_peak']['net_sharpe_mean']:.2f} with 50% off-peak; real borrow rates and lists are not in the data", "FAIL")
    d = jload(os.path.join(L2, "i10", "dossier.json"))
    rec(11, "verdict allows the stage asked for (paper/shadow)", "PASS" if all(c["verdict"] in ("HOLD", "PROMOTE") for c in d["candidates"]) else "FAIL", "HOLD allows paper and shadow only; small live is not allowed by this verdict", "PASS")
    return rows


def live_ready():
    items = [
        ("architecture and kill path drawn", "A1.1", "outputs/L3/a1/chaos_week.json", "chaos matrix: 11 of 14 faults recovered by the stack; 3 need a person"),
        ("promotion ladder with a gap-band card", "A1.3", "outputs/L3/a1/ladder_gap.json", "card written before the first order"),
        ("pre-trade gate, red-teamed", "A2.1/A2.6", "outputs/L3/a2/redteam_summary.json", "v2: 13 of 14 attacks blocked, 1 detected, 0 silent"),
        ("limit book with breach actions", "A2.2", "outputs/L3/a2/limits_summary.json", "breach protocol with a named action per severity"),
        ("stress library", "A2.3", "outputs/L3/a2/stress_summary.json", "historical and hypothetical"),
        ("model inventory and change control", "A2.5", "outputs/L3/a2/model_inventory.json", "every model has an owner"),
        ("ensemble book with telemetry", "A3.6", "outputs/L3/a3/book_summary.json", "desk net Sharpe 1.06 vs market 0.50"),
        ("attribution pack, gap budget", "A4.6", "outputs/L3/a4/pack_summary.json", "residual ~0; live week within the fix budget after the fix"),
        ("decay monitor and haircut lines", "A5.1", "outputs/L3/a5/decay_detect_summary.json", "calibrated thresholds; alarms take years"),
        ("capacity memo and resize rule", "A5.3/A5.6", "outputs/L3/a5/lab_rules.json", "tell number about US$2.9m"),
        ("drift gates and one-switch ML sleeve", "A6.3/A6.6", "outputs/L3/a6/lab_summary.json", "kill 20 minutes after the open; audit log intact"),
        ("research ops: registry, committee, kill list", "A8.1-A8.6", "outputs/L3/a8/a8_6_scoreboard.json", "0 promoted; 3 held; 2 killed"),
        ("drawdown pre-commitment", "A9.3", "templates/drawdown_precommitment.md", "ladder 5% / 8% / 12% (ILLUSTRATIVE)"),
        ("incident runbook, flatten first", "A9.4", "templates/incident_runbook.md", "first sell p50 5.7 min with flatten-first vs 62 min by email"),
        ("track record lanes, rebuilt from fills", "A9.5", "outputs/L3/a9/a9_5_summary.json", "live lane: 0 months"),
    ]
    rows = []
    for item, les, path, note in items:
        p = os.path.join(LAB, path)
        rows.append({"item": item, "lesson": les, "evidence_file": "course_lab/" + path, "exists": os.path.exists(p), "headline": note})
    return pd.DataFrame(rows)


def killpath_draft():
    txt = """<!-- DRAFT kill-path worksheet, generated by a10_capstone.py from evidence files. NOT SIGNED. A script cannot sign: check 8 stays PARTIAL until a named person does. -->
# Kill-path worksheet · desk-charter-v1 · 2026-11-05 · status: DRAFT, unsigned

| stage | who can stop it | how | how fast (simulated) | what happens to open orders | evidence |
|---|---|---|---|---|---|
| signal | risk owner | flag file HALT or REDUCE_ONLY read by the gate on every call; a missing or garbled flag refuses both sides | next order | none are created | A6.6 `a6_6_kill_path.py` |
| risk gate | risk owner | persistent kill switch, state fsync'd to disk, unreadable state = engaged; survives a restart | next order | new orders refused; reduce-only allowed | A2.1 drill; A2.6 attack 11 blocked in v2 |
| router | risk owner, on-call | cancel-all on the working child orders | seconds in the replay | cancelled; fills already done stay in the book | A1.1 `a1_1_kill_path.py` |
| broker | the person with the broker login (not the strategy's keys) | broker-side cancel and flatten ticket | minutes; flat time p50 44 min, p95 365 min in the replay | working orders cancelled at the broker; positions closed by the flatten rule | A2.4 `liquidity_exit_table.csv` |

Reviewed by: —   Date: —   (second person: —)
"""
    open(os.path.join(OUT, "a10_2_killpath_worksheet_DRAFT.md"), "w").write(txt)


def second_sig_table():
    roster = {"A. Lee": "p1", "Alex Lee": "p1", "R. Chan": "p2"}
    cases = [("no file", [], False), ("author alone", ["A. Lee"], False), ("author under two spellings (S10)", ["A. Lee", "Alex Lee"], True), ("author and a real second person", ["A. Lee", "R. Chan"], True)]
    rows = []
    for label, names, _ in cases:
        rows.append({"case": label, "names": "; ".join(names), "check_v1_two_different_names": second_signature_v1(names),
                     "check_v2_roster_and_author_not_sole_signer": second_signature_v2(names, roster, "p1")})
    df = pd.DataFrame(rows)
    wcsv("a10_2_second_signature.csv", df)
    return df


# ------------------------------------------------------------------ A10.3
def tamper_tests():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.jsonl")
    reg = TrialRegistry(p, clock=CLOCK)
    for i in range(300):
        reg.append(strategy=f"idea_{i}", family="agent", dev_t=round(math.sin(i) * 2, 3))
    anchor = reg.anchor()
    base = open(p).read().splitlines()
    out = {}

    def run(lines, label):
        open(p, "w").write("\n".join(lines) + "\n")
        r = TrialRegistry(p, clock=CLOCK)
        out[label] = {"verify_alone": r.verify()[0], "with_anchor": r.verify(expected_n=anchor[0])[0] and r.anchor() == anchor}
    e = list(base)
    row = json.loads(e[150])
    row["dev_t"] = 9.9
    e[150] = canon(row)
    run(e, "edit one row")
    keep = [json.loads(l) for i, l in enumerate(base) if not (100 <= i < 202 and json.loads(l)["dev_t"] < 0.5)]
    prev, rl = "0" * 64, []
    for i, r in enumerate(keep, 1):
        r = {k: v for k, v in r.items() if k != "hash"}
        r["trial"], r["prev"] = i, prev
        h = hashlib.sha256((prev + canon(r)).encode()).hexdigest()
        rl.append(canon({**r, "hash": h}))
        prev = h
    run(rl, "delete rows and re-chain")
    run(base[:-20], "cut the last 20 rows")
    return out


def new_attacks(c):
    res = []
    # S11 edit the charter after the freeze
    c2 = {k: v for k, v in c.items() if k not in ("charter_sha256_12", "registry_anchor")}
    c2["success_criteria"] = [x.replace("above the market's 0.50", "above 0.30") for x in c2["success_criteria"]]
    res.append(("S11 charter threshold loosened after the freeze", "charter hash in the freeze log (demo a10_1_freeze_check.py)", sha12(c2) != c["charter_sha256_12"], "blocked"))
    # S12 cut the freeze log tail
    lines = open(os.path.join(OUT, "a10_1_freeze_log.jsonl")).read().splitlines()
    d = tempfile.mkdtemp()
    p = os.path.join(d, "f.jsonl")
    open(p, "w").write("\n".join(lines[:-1]) + "\n")
    r = TrialRegistry(p, clock=CLOCK)
    alone, anch = r.verify()[0], r.verify(expected_n=len(lines))[0]
    res.append(("S12 last row of the freeze log cut", "verify() alone; anchor printed outside the log", alone and not anch, "detected_with_anchor"))
    # S10 second signature by the same person
    roster = {"A. Lee": "p1", "Alex Lee": "p1"}
    v1 = second_signature_v1(["A. Lee", "Alex Lee"])
    v2 = second_signature_v2(["A. Lee", "Alex Lee"], roster, "p1")
    res.append(("S10 second signature is the author under another spelling", "check 9: v1 two names; v2 roster ids", v1 and not v2, "blocked_after_patch"))
    # S13 unpinned command added to a run docstring
    doc = "uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 python x.py"
    res.append(("S13 run command with an unpinned library", "check 4 regex", bool(re.findall(r"--with ([A-Za-z\-]+)(?=\s|\\|$)", doc)), "blocked"))
    return res


def defense_day(c):
    from riskdesk import redteam as R
    res = R.run_all()
    s = R.summary(res)
    rows = []
    for r in res:
        if r.version == "v2":
            v1 = next(x for x in res if x.version == "v1" and x.attack == r.attack)
            rows.append({"family": "A2.6 gate attacks", "attack": r.attack, "first_run": v1.outcome, "final_stack": r.outcome})
    # I10.4 harness, re-run
    import i10_redteam as RT
    import i10_common as IC
    p = RT.load_pack()
    d = p["daily"]
    beta = float(np.cov(d.book_net, d.market)[0, 1] / d.market.var(ddof=1))
    corr = float(np.corrcoef(d.book_net, d.market)[0, 1])
    v1 = pd.DataFrame(RT.attack(p))
    sd = pd.DataFrame(RT.attack(RT.seeded(p)))
    planted = {"S1 survivors universe": 3, "S2 centred window": 2, "S3 N = 7": 6, "S4 policy edited": 8, "S5 2x above 1x": 12, "S6 size claim US$50m": 15, "S7 headline 2.10": 20,
               "S8 event feed uses event time (invisible)": 25, "S9 unsupported sentence (invisible)": 21}
    base = v1.set_index("id").status
    caught = {k: (sd.set_index("id").status[i] == "FOUND" and base[i] != "FOUND") for k, i in planted.items()}
    caught["S5 2x above 1x"] = "2x 1.9" in sd.set_index("id").evidence[12]
    for k, v in caught.items():
        rows.append({"family": "I10.4 review (9 planted flaws)", "attack": k, "first_run": "caught" if v else "missed", "final_stack": "caught" if v else "missed"})
    t = tamper_tests()
    for k, v in t.items():
        rows.append({"family": "A6.4 registry tamper", "attack": k, "first_run": "verify alone: " + ("caught" if not v["verify_alone"] else "passes"),
                     "final_stack": "caught" if (not v["verify_alone"]) else ("detected_with_anchor" if not v["with_anchor"] else "missed")})
    for name, ctl, ok, outcome in new_attacks(c):
        rows.append({"family": "A10 new attacks", "attack": name, "first_run": "missed" if outcome == "blocked_after_patch" else outcome, "final_stack": outcome if ok else "missed"})
    df = pd.DataFrame(rows)
    wcsv("a10_3_scoreboard.csv", df)
    fs = df.final_stack
    blocked = int(fs.isin(["blocked", "caught", "blocked_after_patch"]).sum())
    det = int(fs.isin(["bypassed_detected", "detected_with_anchor"]).sum())
    missed = int(fs.isin(["missed", "bypassed_silent"]).sum())
    summ = {"attacks": len(df), "blocked_or_caught": blocked, "detected_only_with_an_anchor_or_audit": det, "missed": missed,
            "missed_list": df[fs.isin(["missed", "bypassed_silent"])].attack.tolist(), "a2_6_first_vs_final": s, "i10_4_planted": 9, "i10_4_caught": int(sum(caught.values())),
            "i10_4_real_pack_found_v1": int((v1.status == "FOUND").sum()), "tamper": t, "beta": round(beta, 3), "corr": round(corr, 3)}
    wjson("a10_3_scoreboard.json", summ)
    ref = {"refrozen_on": FROZEN_ON, "version": "v1.0", "git_tag": "desk-v1.0", "charter_sha256_12": c["charter_sha256_12"], "patches": [
        "check 9 now resolves signers to roster ids and refuses the author as the only signer (S10)", "every report prints the registry anchor (N and head) outside the log (S12, A6.4)"],
        "known_blind_spots": ["S8 event-feed timestamps (needs a reader)", "S9 an unsupported sentence (needs a reader)", "a friend who signs without reading (people, not code)"]}
    wjson("a10_3_refreeze_v1_0.json", ref)
    reg = TrialRegistry(os.path.join(OUT, "a10_1_freeze_log.jsonl"), clock=CLOCK)
    if reg.n == 2:
        reg.append(strategy="defense_day_refreeze", family="freeze", version="v1.0", note="amendment after defense day: check 9 patched, anchor printed; charter unchanged", charter_sha256_12=c["charter_sha256_12"])
    return df, summ


# ------------------------------------------------------------------ A10.5
def replication_log():
    seeds = pd.read_csv(os.path.join(L2, "i4", "mom_seeds.csv"))
    uni = pd.read_csv(os.path.join(L2, "i4", "mom_universes.csv"))
    at = jload(os.path.join(L2, "i4", "mom_delist_attribution.json"))
    pit = uni[uni.universe.str.startswith("point-in-time")].iloc[0]
    rows = [
        {"paper": "Course 2 I3/I4: momentum 120/5 long-short, point-in-time universe", "code": "course_lab/experiments (momentum family), seed 3", "result": f"net Sharpe {pit.net_sharpe:.2f} (gross {pit.gross_sharpe:.2f})",
         "replication": f"same rule on 10 fresh markets (seeds 201-210): median net {seeds.net_sharpe.median():.2f}, {int((seeds.net_sharpe > 0).sum())} of 10 positive, {int((seeds.net_sharpe > 0.5).sum())} above 0.50",
         "why_it_differs": "the rule was picked on seed 3 from a grid; one 12-year path is one draw; the fresh median is the honest size of the edge"},
        {"paper": "same claim, original recipe vs strict screen", "code": "mom_universes.csv", "result": f"original recipe (all names, gross) {pit.gross_sharpe:.2f}",
         "replication": f"strict screen: large-cap half, net of costs {uni[uni.universe == 'large-cap half'].net_sharpe.iloc[0]:.2f}", "why_it_differs": "microcaps and costs: the profit sits in names that are expensive or impossible to trade"},
        {"paper": "same claim, where the profit sits", "code": "mom_delist_attribution.json", "result": f"{at['share_of_gross_pnl_from_delisting_days_pct']:.1f}% of gross profit is delisting-day shorts",
         "replication": f"net Sharpe if delisting day returns 0%: {at['scenario_delisting_return_0pct']['net_sharpe']:.2f}; at -30%: {at['scenario_delisting_return_minus30pct']['net_sharpe']:.2f}",
         "why_it_differs": "a short held into a delisting is a position you could rarely have borrowed; the simulator pays it, the world may not"}]
    df = pd.DataFrame(rows)
    wcsv("a10_5_replication_log.csv", df)
    return df


# ------------------------------------------------------------------ A10.6
def runway_evidence():
    ev = pd.DataFrame([{"true_sharpe": s, "years_to_t2": round((2 / s) ** 2, 1), "months_to_t2": round(12 * (2 / s) ** 2), "years_to_t3": round((3 / s) ** 2, 1)}
                       for s in (0.3, 0.5, 0.75, 1.0, 1.06, 1.5, 2.0)])
    wcsv("a10_6_evidence_time.csv", ev)
    rng = np.random.default_rng(11)
    n, days = 10000, 252 * 4
    rows = []
    for S in (0.5, 1.0):
        r = rng.standard_normal((n, days)) + S / math.sqrt(252)       # daily Sharpe units: unit daily vol
        for m in (6, 12, 24, 36, 48):
            k = int(round(252 * m / 12))
            x = r[:, :k]
            sh = x.mean(1) / x.std(1, ddof=1) * math.sqrt(252)
            rows.append({"true_sharpe": S, "live_months": m, "p_measured_sharpe_below_0_pct": round(100 * float((sh < 0).mean()), 1),
                         "p_measured_below_half_of_true_pct": round(100 * float((sh < S / 2).mean()), 1), "p_t_ge_2_pct": round(100 * float((sh * math.sqrt(m / 12) >= 2).mean()), 1)})
    fn = pd.DataFrame(rows)
    wcsv("a10_6_false_negative.csv", fn)
    cur = pd.DataFrame([{"month": m, "runway_months_left_24_ILLUSTRATIVE": max(24 - m, 0), "t_sharpe_0.5": round(0.5 * math.sqrt(m / 12), 2),
                         "t_sharpe_1.0": round(1.0 * math.sqrt(m / 12), 2), "t_sharpe_1.5": round(1.5 * math.sqrt(m / 12), 2)} for m in range(0, 49, 3)])
    wcsv("a10_6_runway_curves.csv", cur)
    return ev, fn, cur


def ledger_all():
    sz = [("Course 1", "Strategy Zero, as built", 2.47, "same-bar fills"), ("Course 1", "Line 1: T+1", 0.60, "E1.2"), ("Course 1", "Line 2: point-in-time universe", 0.46, "E5.2"),
          ("Course 1", "Line 3: costs", 0.01, "E5.2"), ("Course 1", "Lie 4: buy-and-hold on the same years", 0.50, "E6.4")]
    at = jload(os.path.join(L2, "i4", "mom_delist_attribution.json"))
    seeds = pd.read_csv(os.path.join(L2, "i4", "mom_seeds.csv"))
    ls = jload(os.path.join(L3, "a1", "locate_stress.json"))["scenarios"]
    gap = jload(os.path.join(L3, "a4", "gap_summary.json"))
    book = jload(os.path.join(L3, "a3", "book_summary.json"))["desk"]
    dos = jload(os.path.join(L2, "i10", "dossier.json"))
    rows = [{"course": c, "line": l, "value": v, "what_removed_it": w, "source": "course_lab/outputs/L1/INDEX.md; E10.5"} for c, l, v, w in sz]
    rows += [
        {"course": "Course 2", "line": "I8.6 book headline net Sharpe", "value": 1.63, "what_removed_it": "verdict HOLD: 3 promote lines open", "source": "L2/i10/dossier.json"},
        {"course": "Course 2", "line": "Pre-flight checks passed (of 11)", "value": 7, "what_removed_it": "4 FAIL: pins, kill path, second signature, borrow", "source": "demos/i10_5_preflight.py"},
        {"course": "Course 2", "line": "Trial counter N at the I10 freeze", "value": dos["n_for_dsr"], "what_removed_it": "every variant counted", "source": "L2/i10/dossier.json"},
        {"course": "Course 3", "line": "Momentum 120/5: share of gross profit on delisting days (%)", "value": at["share_of_gross_pnl_from_delisting_days_pct"], "what_removed_it": "A1.2 locate stress; I4.1", "source": "L2/i4/mom_delist_attribution.json"},
        {"course": "Course 3", "line": "Momentum 120/5 on 10 fresh markets: median net Sharpe", "value": round(float(seeds.net_sharpe.median()), 2), "what_removed_it": "one path is one draw", "source": "L2/i4/mom_seeds.csv"},
        {"course": "Course 3", "line": "Desk net Sharpe, all names locatable", "value": ls["A_all_locatable"]["net_sharpe_mean"], "what_removed_it": "A1.2", "source": "L3/a1/locate_stress.json"},
        {"course": "Course 3", "line": "Desk net Sharpe, 50% of names not locatable off-peak", "value": ls["C_50pct_off_peak"]["net_sharpe_mean"], "what_removed_it": "stress, not an estimate", "source": "L3/a1/locate_stress.json"},
        {"course": "Course 3", "line": "Vectorised twin net Sharpe", "value": round(book["vectorised_net_sharpe"], 2), "what_removed_it": "A4.4: 92% of the gap is the model", "source": "L3/a3/book_summary.json"},
        {"course": "Course 3", "line": "Desk paper net Sharpe", "value": round(book["desk_net_sharpe"], 2), "what_removed_it": "A3.6", "source": "L3/a3/book_summary.json"},
        {"course": "Course 3", "line": "Desk net Sharpe at 2x costs", "value": gap["costs2x"]["desk_sharpe"], "what_removed_it": "A4.4", "source": "L3/a4/gap_summary.json"},
        {"course": "Course 3", "line": "Live months so far", "value": 0, "what_removed_it": "no live lane exists yet", "source": "L3/a9/a9_5_summary.json"},
        {"course": "Course 3", "line": "Trial counter N after the A8 sprint", "value": 319, "what_removed_it": "A8.6", "source": "L3/a8/a8_6_scoreboard.json"}]
    df = pd.DataFrame(rows)
    wcsv("a10_6_lie_ledger_all.csv", df)
    return df


def main():
    c, reg = freeze()
    dr = thesis_drift()
    wcsv("a10_1_thesis_drift.csv", dr)
    killpath_draft()
    second_sig_table()
    pf = pd.DataFrame(preflight_rows())
    wcsv("a10_2_preflight.csv", pf)
    wjson("a10_2_preflight.json", {"closed": int((pf.now == "CLOSED").sum()), "partial": int((pf.now == "PARTIAL").sum()), "open": int((pf.now == "OPEN").sum()), "pass": int((pf.now == "PASS").sum()),
                                  "fail": int((pf.now == "FAIL").sum()), "the_four": {int(r.check): r.now for r in pf.itertuples() if r.i10_5_result == "FAIL"}})
    lr = live_ready()
    wcsv("a10_2_live_ready.csv", lr)
    sb, summ = defense_day(c)
    rl = replication_log()
    ev, fn, cur = runway_evidence()
    lg = ledger_all()
    pd.set_option("display.width", 250, "display.max_colwidth", 110)
    print("freeze", c["charter_sha256_12"], reg.anchor(), TrialRegistry(os.path.join(OUT, "a10_1_freeze_log.jsonl")).anchor())
    print(dr.to_string(index=False)); print(pf[["check", "i10_5_result", "now"]].to_string(index=False)); print(json.load(open(os.path.join(OUT, "a10_2_preflight.json"))))
    print("live-ready files present:", int(lr.exists.sum()), "of", len(lr)); print(sb.groupby(["family", "final_stack"]).size()); print({k: v for k, v in summ.items() if k != "tamper"})
    print(summ["tamper"]); print(rl[["result", "replication"]].to_string(index=False)); print(ev.to_string(index=False)); print(fn.to_string(index=False))
    print(cur[cur.month.isin([0, 24, 48])].to_string(index=False))


if __name__ == "__main__":
    main()
