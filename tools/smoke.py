#!/usr/bin/env python3
"""Library plus Course 1 smoke check for the Meridian Academy course lab.

Run this from the lab root — the parent of course_lab/, the folder where
README.md, LESSON_MAP.md, requirements.txt, and course_lab/ (including
course_lab/gtm.py) are directly visible:

    python3 tools/smoke.py

This is not a full 180-lesson regeneration. It does not invent or call
l2_experiments.py or l3_experiments.py. It:

1. Uses this same interpreter (sys.executable) for every subprocess.
2. Runs the existing library unit-test targets with pytest.
3. Copies course_lab/ to a temporary directory and runs
   course_lab/l1_experiments.py there.
4. Byte-compares the temporary course_lab/outputs/L1/INDEX.md to the
   committed canonical INDEX.md in this tree.
5. Does not overwrite the fixtures in your working copy.

Prerequisites for this interpreter: numpy and pandas (see requirements.txt),
plus pytest, hypothesis, and PyYAML for the library tests. Tested versions
are recorded in the lab-root README.md.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LIBRARY_TARGETS = [
    "course_lab/toolkit/test_quantkit.py",
    "course_lab/factory/tests",
    "course_lab/desk/tests",
    "course_lab/evalkit/tests",
    "course_lab/riskdesk/tests",
    "course_lab/experiments/test_e6_evaluate.py",
]


def lab_root() -> Path:
    """Directory that contains README.md and course_lab/."""
    here = Path(__file__).resolve().parent
    root = here.parent
    required = [
        root / "README.md",
        root / "LESSON_MAP.md",
        root / "requirements.txt",
        root / "course_lab" / "gtm.py",
        root / "course_lab" / "l1_experiments.py",
        root / "course_lab" / "outputs" / "L1" / "INDEX.md",
    ]
    missing = [p for p in required if not p.is_file()]
    if missing:
        sys.stderr.write(
            "This script must be run from a complete lab root "
            "(parent of course_lab/). Missing:\n"
            + "\n".join(f"  {p}" for p in missing)
            + "\n"
        )
        sys.exit(2)
    return root


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), f"(cwd={cwd})")
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=False,
    )


def main() -> int:
    root = lab_root()
    python = sys.executable
    print(f"interpreter: {python}")
    print(f"python:      {sys.version.replace(chr(10), ' ')}")
    print(f"lab root:    {root}")
    print()

    print("== 1/2  library unit tests ==")
    test_cmd = [python, "-m", "pytest", *LIBRARY_TARGETS, "-q"]
    r = run(test_cmd, cwd=root)
    if r.returncode != 0:
        print("FAIL: library unit tests (pytest)")
        return r.returncode
    print("PASS: library unit tests")
    print()

    print("== 2/2  Course 1 l1_experiments.py in a temporary copy ==")
    canonical = (root / "course_lab" / "outputs" / "L1" / "INDEX.md").read_bytes()
    ignore = shutil.ignore_patterns(
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        ".hypothesis",
        ".venv",
    )
    tmp = Path(tempfile.mkdtemp(prefix="course-lab-smoke-"))
    try:
        tmp_lab_parent = tmp / "lab"
        tmp_lab_parent.mkdir()
        shutil.copytree(root / "course_lab", tmp_lab_parent / "course_lab", ignore=ignore)
        script = tmp_lab_parent / "course_lab" / "l1_experiments.py"
        r = run([python, str(script)], cwd=tmp_lab_parent)
        if r.returncode != 0:
            print("FAIL: l1_experiments.py in the temporary copy")
            return r.returncode
        produced = tmp_lab_parent / "course_lab" / "outputs" / "L1" / "INDEX.md"
        if not produced.is_file():
            print("FAIL: temporary run did not write outputs/L1/INDEX.md")
            return 1
        produced_bytes = produced.read_bytes()
        # Confirm the committed file in the real tree was not touched.
        still = (root / "course_lab" / "outputs" / "L1" / "INDEX.md").read_bytes()
        if still != canonical:
            print("FAIL: committed course_lab/outputs/L1/INDEX.md was modified; this is a smoke-script bug")
            return 1
        if produced_bytes != canonical:
            print(
                "FAIL: temporary course_lab/outputs/L1/INDEX.md is not "
                "byte-identical to the committed canonical INDEX.md."
            )
            print(f"  committed bytes: {len(canonical)}")
            print(f"  produced bytes:  {len(produced_bytes)}")
            return 1
        print("PASS: temporary L1 INDEX.md is byte-identical to the committed canonical file")
        print("PASS: committed fixtures in this tree were not overwritten")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    print("All smoke checks passed (library tests + Course 1 L1 INDEX).")
    print("This is not a regeneration of Course 2 or Course 3 fixtures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
