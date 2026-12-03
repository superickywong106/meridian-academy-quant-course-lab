"""E10.3 demo: a linter for research notes. A note that fails does not go to the PM.

Run (Python 3.12 or 3.13, standard library only):
    python3 course_lab/demos/e10_3_note_check.py                       # checks course_lab/templates/research_note_template.md
    python3 course_lab/demos/e10_3_note_check.py reports/note.md       # checks your own note
    python3 course_lab/demos/e10_3_note_check.py --selftest            # proves the linter can fail (a check that never fails is decoration)

What it checks (FAIL means fix it; WARN means a human must look):
  1. the hypothetical-performance label is present
  2. the sections exist and come in the right order (question first, reproduce last)
  3. the WORST DRAWDOWN is mentioned before any flattering number (2.47, 56.8, $221, CAGR)
  4. "N tried / held / killed" is on the page and adds up
  5. the falsifier section has at least two bullets, and costs are shown at 2x
  6. Appendix A: every row's number matches the file and path it cites, and also appears in the body
  7. the frozen run IDs (sha256 prefixes) match the files on disk
  8. no promise language ("guarantee", "target return" ...)
  WARN: placeholders still in the note; body numbers that are not in Appendix A
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "outputs" / "L1"
DEFAULT = LAB / "templates" / "research_note_template.md"
DISCLAIMER = "Hypothetical backtest on simulated data. Not investment advice."
ORDER = ["Question, conclusion, action", "The worst first", "Returns, with every lie removed", "Costs, baselines and timing",
         "How many things were tried", "Capacity and exposures", "What would change my mind", "Limits, and what was not verified",
         "Reproduce this", "Appendix A"]
FLATTERING = ["56.8", "$221", "2.47", "CAGR", "best year"]
BANNED = ["guarantee", "target return", "risk-free profit", "can't lose", "cannot lose", "will return"]
HASH_FILES = {"market_config.json": OUT / "market_config.json", "strategy_zero.json": OUT / "strategy_zero.json",
              "uv.lock": LAB / "demos" / "e10_2_project" / "uv.lock"}


def parse_shown(text: str) -> tuple[float, int]:
    t = text.replace("−", "-").replace(",", "").replace("$", "").replace("%", "").replace("x", "").strip()
    return float(t), (len(t.split(".")[1]) if "." in t else 0)


def lookup(spec: str):
    file, path = [s.strip() for s in spec.split("::")]
    node = json.loads((OUT / file).read_text())
    for tok in path.split("."):
        node = node[int(tok)] if isinstance(node, list) else node[tok]
    return node


def check(text: str, strict: bool = False) -> list[tuple[str, str]]:
    res: list[tuple[str, str]] = []
    add = lambda level, msg: res.append((level, msg))      # noqa: E731
    body, _, appendix = text.partition("## Appendix A")
    body_nc = re.sub(r"<!--.*?-->", "", body, flags=re.S)

    add("PASS" if DISCLAIMER in text else "FAIL", "hypothetical-performance label present")

    pos = [body_nc.find(h) if h != "Appendix A" else len(body_nc) for h in ORDER]
    ok = all(p >= 0 for p in pos) and pos == sorted(pos)
    add("PASS" if ok else "FAIL", "sections present and in order" + ("" if ok else f" (missing or misplaced: {[h for h, p in zip(ORDER, pos) if p < 0] or 'order'})"))

    first_dd = body_nc.lower().find("drawdown")
    first_flat = min([body_nc.find(t) for t in FLATTERING if body_nc.find(t) >= 0] or [10**9])
    add("PASS" if 0 <= first_dd < first_flat else "FAIL", "worst drawdown comes before any flattering number")

    m = re.search(r"N tried / held / killed[^|]*\|\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", body_nc)
    if not m:
        add("FAIL", "'N tried / held / killed' row missing or not in the form a / b / c")
    else:
        tried, held, killed = map(int, m.groups())
        add("PASS" if tried == held + killed else "FAIL", f"N adds up: tried {tried} = held {held} + killed {killed}")

    sec = re.search(r"## 7\. What would change my mind.*?(?=\n## )", body_nc, flags=re.S)
    bullets = len(re.findall(r"^- ", sec.group(0), flags=re.M)) if sec else 0
    add("PASS" if bullets >= 2 else "FAIL", f"falsifier section has {bullets} bullets (need at least 2)")
    add("PASS" if re.search(r"2x", body_nc) else "FAIL", "costs are shown at 2x")

    low = text.lower()
    hits = [b for b in BANNED if b in low]
    add("PASS" if not hits else "FAIL", "no promise language" + (f": found {hits}" if hits else ""))

    # Appendix A: numbers vs files, and numbers vs body
    rows = re.findall(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*`([^|`]+?::[^|`]+?)`\s*\|\s*$", appendix, flags=re.M)
    bad, missing_in_body = [], []
    for claim, shown, spec in rows:
        try:
            val, dec = parse_shown(shown)
            src = float(lookup(spec))
            if abs(val - src) > 0.5 * 10 ** (-dec) + 1e-9:
                bad.append(f"{claim}: note says {shown}, file says {src}")
        except Exception as e:                                              # noqa: BLE001
            bad.append(f"{claim}: cannot check ({type(e).__name__}: {e})")
        if shown.replace("−", "-") not in body_nc.replace("−", "-"):
            missing_in_body.append(f"{claim} ({shown})")
    add("PASS" if rows and not bad else "FAIL", f"Appendix A: {len(rows) - len(bad)}/{len(rows)} numbers match their files" + ("".join(f"\n        - {b}" for b in bad)))
    add("PASS" if not missing_in_body else "FAIL", "every Appendix A number also appears in the body" + ("".join(f"\n        - {b}" for b in missing_in_body)))

    # frozen run IDs
    for name, path in HASH_FILES.items():
        m2 = re.search(rf"`{re.escape(name)}`[^|\n]*sha256 `([0-9a-f]{{12}})`", body_nc)
        if not m2:
            add("FAIL", f"run ID: no sha256 for {name}")
        else:
            real = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            add("PASS" if m2.group(1) == real else "FAIL", f"run ID: {name} sha256 {m2.group(1)} " + ("matches the file" if m2.group(1) == real else f"but the file is {real}"))

    ph = re.findall(r"⟨[^⟩]*⟩", body_nc)
    add(("FAIL" if strict else "WARN") if ph else "PASS", f"{len(ph)} placeholder(s) still to fill by hand" if ph else "no placeholders left")

    listed = {shown.replace("\u2212", "-").replace(",", "").lstrip("-") for _, shown, _ in rows}
    scan = "\n".join(ln for ln in body_nc.splitlines() if "[MATH" not in ln and "harter" not in ln)     # derived numbers carry [MATH]; thresholds come from the charter
    scan = re.sub(r"\d+\.\d+\.\d+|Python 3\.13", "", scan)                                              # version strings are not results
    stray = sorted({n for n in re.findall(r"(?<![\w.])-?\d+\.\d+", scan.replace("\u2212", "-")) if n.lstrip("-") not in listed})
    add("FAIL" if stray else "PASS", f"decimal numbers in the body with no source row in Appendix A: {stray}" if stray else "every decimal number in the body has a source row in Appendix A")
    return res


def selftest(text: str) -> int:
    """Break a copy of the note in five ways. The linter must catch every one."""
    mutants = {
        "change a number (0.01 -> 0.10 in the page-one box)": ("| Net Sharpe, 1x costs | 0.01 |", "| Net Sharpe, 1x costs | 0.10 |"),
        "delete the N row": ("| N tried / held / killed (this question) | 60 / 0 / 60 |", "| Trials | many |"),
        "lead with the best return": ("**Conclusion.** No. **KILL.** The honest version fell", "**Conclusion.** No. **KILL.** The AI's headline said 56.8% a year. The honest version fell"),
        "make the label disappear": (DISCLAIMER, "Simulated."),
        "break a frozen run ID": ("`51210e4bc9bf`", "`000000000000`"),
    }
    caught = 0
    for name, (old, new) in mutants.items():
        assert old in text, f"selftest mutation target missing: {old[:40]}"
        fails = [m for lvl, m in check(text.replace(old, new, 1)) if lvl == "FAIL"]
        print(f"  {'caught' if fails else 'MISSED'}  {name}")
        caught += bool(fails)
    print(f"selftest: {caught}/{len(mutants)} deliberate breaks caught")
    return 0 if caught == len(mutants) else 1


def main(argv: list[str]) -> int:
    strict = "--strict" in argv
    args = [a for a in argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else DEFAULT
    text = path.read_text(encoding="utf-8")
    if "--selftest" in argv:
        return selftest(text)
    res = check(text, strict)
    for lvl, msg in res:
        print(f"{lvl:<5} {msg}")
    n_fail = sum(l == "FAIL" for l, _ in res)
    n_warn = sum(l == "WARN" for l, _ in res)
    print(f"\n{path.name}: {sum(l == 'PASS' for l, _ in res)} pass, {n_warn} warn, {n_fail} fail" + ("   -> fix the FAILs before a human reads this." if n_fail else "   -> ready for a human reviewer."))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
