"""A8.5 demo: the ten-line pre-open checklist as code. GREEN / AMBER / RED, and a non-zero exit code on RED.

Run:  python3 course_lab/demos/a8_5_preopen_check.py ; echo "exit code $?"     (numpy + pandas, about 10 s, deterministic; fixed clock 2026-11-04)
It runs the SIMULATED desk (course_lab/desk/, read-only) for a week of paper trading with some duplicate and reordered fills, then runs the ten checks on the morning after:
  1 calendar   2 clock skew   3 broker snapshot present   4 reconciliation clean (desk.reconcile)   5 kill switch released and last drill recent   6 gross within band of target
  7 registry chain intact and N matches the anchor   8 retire-by dates   9 yesterday's telemetry inside its band   10 open items from yesterday's review
Run it twice: once clean, once after we plant a 17-share break in OUR book (the A1.4 'fill applied twice' bug). RED stops the day.
Limits (kill-switch drill age 30 days, gross band 10%, retire-by warning 14 days) are ILLUSTRATIVE house values. Simulated data. Not investment advice.
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import pandas as pd  # noqa: E402
from a1_chaos_week import MON, run, world  # noqa: E402
from desk import US, FaultPlan, KillSwitch, SkewMonitor, reconcile  # noqa: E402
from factory import TrialRegistry  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L3")
TODAY = date(2026, 11, 4)
RETIRE_BY = {"i86_winners_book": date(2027, 1, 26), "mom_120_5_sleeve": date(2027, 1, 26), "a1_live_candidate": date(2027, 2, 1)}   # old_reversal_5d was retired on 2026-11-04 (A5.4)
LAST_DRILL = date(2026, 10, 21)


def checks(r, plant_break=False):
    out = []
    oms, snap = r.oms, r.broker.snapshot()
    if plant_break:
        sym = sorted(snap.positions)[0]
        oms.positions[sym] = oms.positions.get(sym, 0) + 17
    out.append(("1 calendar", "GREEN" if US.is_session(TODAY) else "RED", f"{TODAY:%a %d %b}: US session {'open' if US.is_session(TODAY) else 'CLOSED'}; next {US.next_session(TODAY)}"))
    sk = SkewMonitor(tolerance_s=2.0)
    now = datetime(2026, 11, 4, 13, 0, tzinfo=timezone.utc)
    for k in range(5):
        sk.observe(now + timedelta(seconds=k), now + timedelta(seconds=k, milliseconds=300))
    rd = sk.reading()
    out.append(("2 clock skew", "GREEN" if rd.ok else "RED", f"median offset {rd.offset_s:+.2f} s (tolerance 2.0)"))
    out.append(("3 broker snapshot", "GREEN" if snap.positions else "RED", f"{len(snap.positions)} positions, cash {snap.cash:,.0f}"))
    rep = reconcile(oms, snap)
    out.append(("4 reconciliation", "GREEN" if rep.clean else "RED", f"{rep.n_checked} names checked; breaks: {dict(rep.kinds()) or 'none'}"))
    ks = KillSwitch()
    age = (TODAY - LAST_DRILL).days
    out.append(("5 kill switch", "RED" if ks.engaged else ("GREEN" if age <= 30 else "AMBER"), f"released; last drill {age} days ago (limit 30)"))
    gross = sum(abs(v) for v in snap.positions.values())
    target = sum(abs(v) for v in oms.positions.values()) or 1
    dev = abs(gross - target) / target
    out.append(("6 gross vs book", "GREEN" if dev <= 0.10 else "AMBER", f"broker gross differs from our book by {100 * dev:.1f}% (band 10%)"))
    reg = TrialRegistry(os.path.join(OUT, "a8", "a8_1_exemplar_one_change.jsonl"))
    ok, msg = reg.verify(expected_n=50)
    out.append(("7 registry", "GREEN" if ok else "RED", f"{msg}; anchor {reg.anchor()}"))
    soon = {k: (v - TODAY).days for k, v in RETIRE_BY.items() if (v - TODAY).days <= 14}
    out.append(("8 retire-by dates", "RED" if any(d < 0 for d in soon.values()) else ("AMBER" if soon else "GREEN"), f"due within 14 days or past: {soon or 'none'}"))
    tel = pd.read_csv(os.path.join(OUT, "a3", "book_telemetry_daily.csv"))
    last = tel.iloc[-1]
    inb = 0.40 <= last.alpha_family_share <= 0.60
    out.append(("9 telemetry", "GREEN" if inb else "AMBER", f"last telemetry day {int(last.day)}: alpha share {100 * last.alpha_family_share:.1f}% (band 40-60%)"))
    out.append(("10 open items", "AMBER", "2 items carried from yesterday's review (owner and date on each)"))
    return out


def main():
    code = 0
    w = world()
    r = run(w, FaultPlan(p_dup_fill=0.2, p_reorder=0.2), (), tape=False)
    for label, plant in (("CLEAN MORNING", False), ("MORNING AFTER A DOUBLE-APPLIED FILL", True)):
        res = checks(r, plant)
        worst = "RED" if any(s == "RED" for _, s, _ in res) else "AMBER" if any(s == "AMBER" for _, s, _ in res) else "GREEN"
        print(f"PRE-OPEN {TODAY}  {label}")
        for n, s, d in res:
            print(f"   {s:<6} {n:<19} {d}")
        print(f"   => {worst}{'  (trade only after a human clears the RED lines)' if worst == 'RED' else ''}\n")
        code = max(code, 1 if worst == "RED" else 0)
    return code


if __name__ == "__main__":
    sys.exit(main())
