# Meridian Academy — Full-Stack AI Quant course lab

This is the student lab for the Meridian Academy **Full-Stack AI Quant** courses (Foundations, Research Factory, and Live Desk). Every chart number tagged **[SIM]** in the official lesson videos is meant to come from the code in this folder, so you can reproduce what you see on screen.

The **lab root** is the parent of `course_lab/`: the folder where this `README.md` and the `course_lab/` directory are both visible. Run install and `python3 course_lab/...` commands from that lab root. Do not run those commands from inside `course_lab/`.

This material is **educational only**. The numbers it prints **are** simulated and are tagged **[SIM]**. It is not a live trading system, not investment advice, and not a promise or guarantee of returns. It is provided **AS IS**, without warranty. Copyright © 2026 Argo Consulting and Corporate Services Limited. The brand name “Meridian Academy” is a course brand and is not the legal copyright owner. If you are a subscriber or enrolled student of the Meridian Academy course through meridemy.com or udemy.com, you may use this material for your own personal learning, including running the code and reading the fixtures on your own machine. Redistribution, modification for republication, and public forks are **not granted**. A personal-learning license for course subscribers is not a license to republish the lab or to treat a public copy as a grant to the general public. See [`LICENSE`](LICENSE).

## What this is (and is not)

The heart of the lab is the **Ground-Truth Market (GTM)**: a simulated equity market with exactly two planted effects. In real data nobody knows the true edge, so nobody can prove which backtest is lying. Here the truth is known by construction, which is what lets the course show which mistakes manufacture fake edges.

| Planted effect | Parameter | Behaviour |
|---|---|---|
| Slow momentum (returns from t−125 to t−5 predict the next days) | `k_mom = 0.002` | Small, persistent, fairly cheap to trade, so it survives realistic costs (net Sharpe ≈ 0.5) |
| 5-day reversal | `k_rev = 0.010` | Bigger gross effect, but fast and costly, so it dies after costs |

Anything else a backtest "finds" is an artifact by construction.

Other realism features, and the integrity notes (canonical seed, the simulator's own historical bug, calibration of `k_mom`), are in [`course_lab/README.md`](course_lab/README.md).

**Synthetic labels only.** Dates use a synthetic calendar (Y01–Y13). Stocks have numeric IDs. There are no real tickers and no real prices. The numbers this lab prints **are** simulated (**[SIM]**).

This folder is **not** the entry-exam repository ([meridian-academy-quant-entry-exam](https://github.com/superickywong106/meridian-academy-quant-entry-exam)). That exam stays a different repository and is not a substitute for this course lab.

## Get the files

You can clone the public repository, or use the dated zip from the course materials. Git is not required if you use the zip.

The public repository is [meridian-academy-quant-course-lab](https://github.com/superickywong106/meridian-academy-quant-course-lab):

```bash
git clone https://github.com/superickywong106/meridian-academy-quant-course-lab.git
cd meridian-academy-quant-course-lab
```

You are at the lab root when `README.md`, `LESSON_MAP.md`, `requirements.txt`, and `course_lab/` (including `course_lab/gtm.py`) are **directly visible**. Run install and `python3 course_lab/...` commands from that lab root.

The license is a personal-learning license for course subscribers (see [`LICENSE`](LICENSE)). A public repository does not grant redistribution, modification for republication, or public forks.

### Zip (no Git required)

When a dated zip is included in the course materials:

1. Create a **new empty folder**.
2. Extract the **whole zip** into that folder.
3. Open the extracted `meridian-academy-course-lab/` directory. You are at the lab root when `README.md`, `LESSON_MAP.md`, `requirements.txt`, and `course_lab/` (including `course_lab/gtm.py`) are **directly visible**.
4. Work in that lab root. You do **not** need Git.

The entry-exam repository named above is a different project. It is not a substitute for this lab and it is not a clone URL for these modules.

## Install

`requirements.txt` is only the core Course 1 / Ground-Truth Market stack (`l1_experiments.py`). It pins `numpy==2.5.4` and `pandas==3.0.5`. It does not cover every later lesson.

### Compatibility (only what was actually tested)

| Path | Python | Notes |
|---|---|---|
| Core Course 1 / `python3 course_lab/l1_experiments.py` and `python3 tools/smoke.py` | **3.12.15** and **3.13.5**, tested in this pack (Debian GNU/Linux 13, x86_64) with `numpy==2.5.4` and `pandas==3.0.5` | Library tests also used `pytest==9.2.0`, `hypothesis==6.170.27`, and `PyYAML==6.0.4`. Other 3.12/3.13 patch versions were not tested here. |
| E10.2 clone-and-repro demo (`course_lab/demos/e10_2_project/`) | **Requires Python >=3.13,<3.14** | Uses its own `pyproject.toml` and `uv.lock`. Do not assume the core install above covers it. |
| Later Course 1–3 lessons | Follow **that lesson's own run comment** | Many comments still say `uv run --python 3.12 ...`. Those comments were not rewritten. Do not assume 3.13, or a single venv, covers every lesson. |

From the lab root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

(Templates under `course_lab/templates/` that say “uv only / never pip” apply to a standalone project created from those templates, not to this documented lab-root install.)

### Later lessons and two DuckDB recipes

Later lessons need extra libraries. Install them when that lesson's run comment asks for them, preferably with the lesson's isolated `uv run --with ...` command or a **separate venv**.

`requirements-full.txt` is **optional and best-effort**. It is **not** a locked “one environment for Courses 1–3.” Many of its packages are unpinned, and it does not include the heaviest extras (those are in the opt-in file `requirements-extras-heavy.txt`). Installing `requirements-full.txt` and then running `python3 course_lab/...` does **not** satisfy a Course 1 run comment that asks for `duckdb==1.5.6`.

There are two DuckDB recipes. Do not silently unify them:

| Recipe | Version | Scripts |
|---|---|---|
| A — Course 1 | `duckdb==1.5.6` | `course_lab/demos/e2_2_polars_duckdb_asof.py`, `e5_2_universe_table.py`, `e5_4_event_ledger.py`, `e5_5_asof_vintages.py`, and `course_lab/experiments/e5_pit_dataset.py` |
| B — I9 and `requirements-full.txt` | `duckdb==2.0.0` | I9 demos and experiments, and the optional full requirements file |

Use a separate venv, or the lesson's isolated `uv --with`, for each recipe.

## Run the Ground-Truth Market and Course 1 figures

Always run commands from the **lab root** (the parent of `course_lab/`).

```bash
python3 course_lab/l1_experiments.py    # about 40–70 seconds; numpy + pandas only
```

Outputs go to `course_lab/outputs/L1/` as JSON (headline numbers) and CSV (chart series). The catalog of key numbers — including the script-cited E1.1–E1.4 figures — is `course_lab/outputs/L1/INDEX.md`.

The committed files under `course_lab/outputs/` are **canonical [SIM] fixtures**: the numbers the official lessons show. You can read them without re-running anything. Re-running a script **in this folder** may overwrite a fixture in your working copy. The smoke command below avoids that by running the Course 1 runner in a temporary copy.

Canonical seed: **3**. Evaluation years are Y01–Y12 (Y00 is warm-up). The synthetic crash sits in Y05.

## How the layout maps to the courses

```
README.md, LICENSE, requirements*.txt, LESSON_MAP.md, tools/smoke.py
course_lab/
  gtm.py                 Ground-Truth Market generator
  strategies.py          Strategy Zero, equal-weight, long-short, MA, TS momentum
  l1_experiments.py      Course 1 core experiments → outputs/L1/
  experiments/e*.py      Course 1 lesson experiments
  experiments/i*.py      Course 2 (Research Factory) experiments
  experiments/a*.py      Course 3 (Live Desk) experiments
  factory/               Course 2 research factory library
  evalkit/               evaluation helpers (splits, Sharpe stats, PBO, bootstrap)
  desk/                  Course 3 desk / order / broker / recon library
  riskdesk/              Course 3 risk, limits, stress, red-team library
  toolkit/quantkit.py    shared returns / drawdown toolkit (Course 1 E2.6)
  demos/                 short, lesson-sized walk-throughs (e*_ / i*_ / a*_)
  templates/             research-ops templates (for a standalone project; see the notice at the top of each file)
  outputs/L1, L2, L3     canonical [SIM] fixtures
```

There is **no** `l2_experiments.py` or `l3_experiments.py`. That is not unfinished packaging: Courses 2 and 3 were written as one experiment module (and a demo) per lesson, plus the `factory/`, `desk/`, and `riskdesk/` libraries. [`LESSON_MAP.md`](LESSON_MAP.md) lists, for each official lesson, the demo and experiment files and whether the cited fixture paths are present.

**Course 0 (E0, free Git short course)** has no lab modules in this repository. This repository (and the course-materials zip, which is a snapshot of the same lab) is the course lab, not the Git short course.

## Reproduce a lesson figure

1. Open `LESSON_MAP.md` and find your lesson (for example `E5.2` or `I4.5`).
2. To **read** the official number, open the cited file under `course_lab/outputs/` (start with any `INDEX.md` or `*_summary.json` in that lesson's folder).
3. To **re-run** it, use the `Run:` comment at the top of the cited experiment or demo, from the lab root, for example:

   ```bash
   python3 course_lab/experiments/e5_survivorship.py
   python3 course_lab/demos/i4_5_decision_day_and_cache.py
   ```

   Some later lessons use `uv run ...` and extra packages. Follow that comment. Do not assume that `pip install -r requirements-full.txt` plus `python3 course_lab/...` matches a comment that pins a different version (including DuckDB recipe A).

## Library plus Course 1 smoke check

From the lab root, after installing `requirements.txt` and the test libraries:

```bash
python -m pip install pytest==9.2.0 hypothesis==6.170.27 pyyaml==6.0.4
python3 tools/smoke.py
```

`tools/smoke.py` uses this same Python interpreter (`sys.executable`). It runs the existing library unit tests, then copies `course_lab/` to a temporary directory, runs `course_lab/l1_experiments.py` there, and byte-compares the temporary `course_lab/outputs/L1/INDEX.md` to the committed canonical file. It does not overwrite the fixtures in your copy, and it does not invent Course 2 or Course 3 runners.

This is a **library plus Course 1** smoke check, not a regeneration of all 180 lessons.

**Result in this pack (2026-12-02, Debian GNU/Linux 13, x86_64):** `python3 tools/smoke.py` **passed** on Python **3.12.15** and **3.13.5** with `numpy==2.5.4`, `pandas==3.0.5`, `pytest==9.2.0`, `hypothesis==6.170.27`, and `PyYAML==6.0.4`. In both runs: 324 library tests passed, 2 skipped; the temporary L1 `INDEX.md` was **byte-identical** to the committed canonical file; committed fixtures were not modified.

## License and disclaimer

See [`LICENSE`](LICENSE). This is not a legal opinion. Short version, matching that file: Copyright © 2026 Argo Consulting and Corporate Services Limited; the brand name “Meridian Academy” is a course brand and is not the legal copyright owner; the numbers **are** simulated (**[SIM]**); educational use; synthetic calendar and numeric IDs; not investment advice; no guaranteed returns; provided **AS IS**, without warranty; if you are a subscriber or enrolled student of the Meridian Academy course through meridemy.com or udemy.com, you may use this material for your own personal learning, including running the code and reading the fixtures on your own machine; redistribution, modification for republication, and public forks are not granted; a personal-learning license for course subscribers is not a license to republish the lab or to treat a public copy as a grant to the general public; do not present these results as real-market performance.

Brand: **Meridian Academy** (i-spelling).
