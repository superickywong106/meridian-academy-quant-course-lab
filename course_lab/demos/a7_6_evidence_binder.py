"""A7.6 demo: the evidence binder. Each operational-due-diligence question maps to a file in THIS repo; the script fails a question that has no file.

Run (standard library only; Python 3.12):
    python3 course_lab/demos/a7_6_evidence_binder.py
The questions are our synthesis from R3 section 10.3 (tagged [D]/[H]); they are NOT the AIMA due-diligence questionnaire, whose contents are UNVERIFIED in this course.
The evidence paths are the course lab's own files, standing in for a fund's repo. A path that exists is a pointer, not a proof: a reviewer still opens it.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BINDER = [
    ("Who reviews a release? How do you verify every server runs the same code?", "demos/a1_4_deploy_check.py"),
    ("Which alerts page a human before the open?", "demos/a2_1_preflight.py"),
    ("Which limits are hard blocks in code? Is every override logged?", "demos/a2_1_gate_in_40_lines.py"),
    ("Where do live parameters live? How would you detect an unreviewed change?", "demos/a2_5_inventory_preopen.py"),
    ("How often are limits breached; who can waive; for how long?", "demos/a2_2_limit_book_check.py"),
    ("What is the kill switch and who can press it?", "demos/a2_1_kill_switch_drill.py"),
    ("Is every result labelled live, paper or backtest? How many trials were run?", "factory/registry.py"),
    ("Which AI tools are in the stack and who signed off each?", "demos/a6_5_ai_register.py"),
    ("What happens if a venue or vendor is down for a day?", "experiments/a4_5_latency.py"),
    ("Can you reproduce a historical result?", "demos/e10_2_repro.py"),
    ("Who is your independent administrator, auditor and prime broker?", "(none: a fund's repo cannot hold this; it is a contract, not a file)"),
]
found = 0
for q, path in BINDER:
    ok = os.path.exists(os.path.join(ROOT, path))
    found += ok
    print(f"[{'FILE' if ok else 'GAP '}] {q}\n        -> {path}")
print(f"{found} of {len(BINDER)} questions have a file. The rest are gaps to close, not to explain away.")
