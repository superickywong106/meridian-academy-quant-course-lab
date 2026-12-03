"""A4.6 demo: every fix ends as a harness test. Reads course_lab/outputs/L3/a4/pack_summary.json (from a4_6_attribution_pack.py) and asserts the budget.
Run: python3 course_lab/demos/a4_6_fix_as_test.py   (standard library; deterministic)
"""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(here, "..", "outputs", "L3", "a4", "pack_summary.json")))
b = s["budget"]
for ver in ("live", "live_fix"):
    v = s[ver]
    ok = v["shortfall_bps_of_traded"] <= b["shortfall_bps_of_traded"] and v["not_filled_pct_of_intended"] <= b["not_filled_pct_of_intended"]
    print(f"{ver:9s} shortfall {v['shortfall_bps_of_traded']:5.1f} bps (budget {b['shortfall_bps_of_traded']:.0f})  not filled {v['not_filled_pct_of_intended']:5.1f}% (budget {b['not_filled_pct_of_intended']:.0f}%)  {'PASS' if ok else 'FAIL'}")
