"""I9.4 experiment: what changes when the machine changes? Run the I3.6 lab candidate in six environments and compare the bits, then show the three other
sources of 'same seed, different answer' (float order, seed streams, Python's string hash) and the config mistakes a typed loader catches.

Run (about 1 minute; needs uv on the PATH, because it launches one `uv run` per environment; deterministic except where a line says otherwise):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pydantic==2.14.1 \
        python course_lab/experiments/i9_repro.py

Environments (all run course_lab/experiments/i9_repro_worker.py, which prints digests of what it produced):
  E0 reference   Python 3.12, numpy 2.5.4, pandas 3.0.5, default BLAS threads (this container: 4 vCPU)
  E1             pandas 2.2.3 instead of 3.0.5
  E2             Python 3.13 instead of 3.12
  E3 / E4 / E5   OPENBLAS_NUM_THREADS = 1 / 2 / 4
What is compared: the lab BOOK (weights, daily net returns, Sharpe to 17 digits: numpy elementwise code, no BLAS), the DATA FINGERPRINT the factory computes (Panel.version),
and three things that sit NEXT to a book on a real desk: a pandas rolling volatility, a covariance matrix (BLAS) and one long dot product (BLAS level 1).

Outputs (course_lab/outputs/L2/i9/):
  repro_envs.csv           one row per environment, with digests and bit-identical flags against E0
  repro_float_order.json   the same numbers summed in five orders
  repro_seeds.json         a shared generator vs named streams; Python's hash() across processes
  repro_config_table.csv   nine config mistakes x three loaders (a plain dict, the factory dataclass, the pydantic RunConfig)
  repro_stamp.json         the three hashes a run record needs (config, data, lockfile) plus the code version
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tomllib
import warnings
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import i9_config as K  # noqa: E402

warnings.filterwarnings("ignore")
WORKER = os.path.join(C.HERE, "i9_repro_worker.py")
ENVS = [("E0 reference", "3.12", "3.0.5", {}), ("E1 pandas 2.2.3", "3.12", "2.2.3", {}), ("E2 Python 3.13", "3.13", "3.0.5", {}),
        ("E3 1 BLAS thread", "3.12", "3.0.5", {"OPENBLAS_NUM_THREADS": "1"}), ("E4 2 BLAS threads", "3.12", "3.0.5", {"OPENBLAS_NUM_THREADS": "2"}),
        ("E5 4 BLAS threads", "3.12", "3.0.5", {"OPENBLAS_NUM_THREADS": "4"})]


def run_env(py: str, pandas_v: str, extra: dict) -> dict:
    cmd = ["uv", "run", "--no-project", "--python", py, "--with", "numpy==2.5.4", "--with", f"pandas=={pandas_v}", "python", WORKER]
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | extra
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=C.LAB)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1]
    return json.loads(line)


def part_envs() -> pd.DataFrame:
    res = [(lab, run_env(py, pv, ex)) for lab, py, pv, ex in ENVS]
    ref = res[0][1]
    rows = []
    for lab, r in res:
        if not r.get("ok"):
            rows.append({"environment": lab, "ran": False, "error": r.get("error", "")})
            continue
        same = lambda k: r[k] == ref[k]  # noqa: E731
        rows.append({"environment": lab, "python": r["versions"]["python"], "pandas": r["versions"]["pandas"], "blas_threads_env": r["threads"]["OPENBLAS_NUM_THREADS"] or "default",
                     "book_weights_sha256": r["weights_sha256"][:12], "book_net_returns_sha256": r["net_sha256"][:12], "book_bit_identical_to_E0": same("weights_sha256") and same("net_sha256"),
                     "net_sharpe_17_digits": r["net_sharpe_full"], "max_abs_diff_net_returns": float(np.max(np.abs(np.array(r["net"]) - np.array(ref["net"])))),
                     "data_version": r["data_version"], "data_version_same_as_E0": same("data_version"), "rolling_std_same_as_E0": same("rolling_std60_sha256"),
                     "covariance_sha256": r["cov_sha256"][:12], "covariance_same_as_E0": same("cov_sha256"), "dot_product": r["dot_repr"], "dot_same_as_E0": same("dot_repr"),
                     "top_eigenvalue_same_as_E0": same("eig_top_repr")})
    return pd.DataFrame(rows)


def part_float_order() -> dict:
    from factory import FactoryConfig, GTMData, GTMExecution
    from i3_lab_ship import make_strategy, pipeline_weights
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    net = GTMExecution().run(panel, pipeline_weights(make_strategy(21, True, True), panel, cfg), cfg).net[C.START:]
    rng = np.random.default_rng(9)
    orders = {"as the days happened": net, "reversed": net[::-1], "sorted ascending": np.sort(net), "seeded shuffle": rng.permutation(net)}
    out = {k: {"sum": repr(float(np.sum(v))), "python_loop_sum": repr(float(sum(v.tolist())))} for k, v in orders.items()}
    exact = math.fsum(net.tolist())
    out["math.fsum (exactly rounded)"] = {"sum": repr(exact)}
    sums = [float(np.sum(v)) for v in orders.values()]
    mean_all = [float(np.sum(v)) / len(v) for v in orders.values()]
    sd = float(np.std(net, ddof=1))
    out["_summary"] = {"days": int(len(net)), "distinct_numpy_sums": len(set(sums)), "largest_gap_between_orders": float(max(sums) - min(sums)),
                       "largest_gap_vs_fsum": float(max(abs(s - exact) for s in sums)), "sharpe_changes_in_digit": "the 14th or later" if abs(max(mean_all) - min(mean_all)) / sd * math.sqrt(252) < 1e-12 else "earlier",
                       "sharpe_spread_from_order": float((max(mean_all) - min(mean_all)) / sd * math.sqrt(252)), "all_orders_equal_to_9_digits": bool(max(sums) - min(sums) < 1e-9)}
    big = np.random.default_rng(0).normal(0.0, 0.01, 4_000_000)          # a panel-sized array: 4 million daily-return-like cells
    bigsums = {"as generated": float(big.sum()), "reversed": float(big[::-1].sum()), "sorted ascending": float(np.sort(big).sum()), "seeded shuffle": float(rng.permutation(big).sum())}
    out["_panel_4M_cells"] = {"sums": {k: repr(v) for k, v in bigsums.items()}, "math.fsum": repr(math.fsum(big.tolist())),
                              "largest_gap_between_orders": float(max(bigsums.values()) - min(bigsums.values())), "distinct_sums": len(set(bigsums.values()))}
    return out


def part_seeds() -> dict:
    out: dict = {}
    def consumer(rng):               # a 'random baseline': the mean of 1,000 draws
        return float(rng.normal(size=1000).mean())
    shared = np.random.default_rng(7)
    shared.normal(size=1000)          # component A: a bootstrap draws 1,000 numbers
    b_before = consumer(shared)
    shared = np.random.default_rng(7)
    shared.normal(size=1000)
    shared.normal(size=10)            # someone adds component C upstream: 10 draws
    b_after = consumer(shared)
    stream = lambda name: np.random.default_rng([7, zlib.crc32(name.encode())])   # noqa: E731  (a stable hash: NOT Python's hash())
    sa = consumer(stream("baseline"))
    stream("new_component").normal(size=10)
    sb = consumer(stream("baseline"))
    out["shared_generator"] = {"baseline_before_C": b_before, "baseline_after_C": b_after, "moved": b_before != b_after}
    out["named_streams"] = {"baseline_before_C": sa, "baseline_after_C": sb, "moved": sa != sb}
    code = "print(hash('momentum')); print(list({'AAA','BBB','CCC','DDD','EEE','FFF'}))"
    runs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "random"}).stdout for _ in range(3)]
    fixed = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"}).stdout for _ in range(2)]
    out["python_hash_across_processes"] = {"three_default_runs_all_differ": len(set(runs)) == 3, "two_runs_with_PYTHONHASHSEED_0_identical": fixed[0] == fixed[1]}
    return out


def plain_dict_loader(d: dict) -> str:
    """What a quick script does: read keys with defaults, ignore the rest."""
    cm = d.get("costs", {}).get("cost_mult", d.get("cost_mult", 0.0))
    return f"accepted (cost_mult = {cm!r})"


def factory_loader(d: dict) -> str:
    from factory import FactoryConfig
    try:
        FactoryConfig(**d)
        return "accepted"
    except Exception as e:  # noqa: BLE001
        return f"caught: {type(e).__name__}: {str(e)[:70]}"


def pydantic_loader(d: dict) -> str:
    try:
        K.load(d)
        return "accepted"
    except K.ValidationError as e:
        er = e.errors()[0]
        return f"caught: {er['type']} at {'.'.join(map(str, er['loc']))}"


def part_config() -> pd.DataFrame:
    good_factory = {"cost_mult": 1.0, "universe": "pit", "execution": "t+1_open", "gross_cap": 2.0}
    cases = [
        ("1 key typo: cost_mulit", {**K.GOOD, "costs": {"cost_mulit": 1.0}}, {"cost_mulit": 1.0}),
        ("2 a number written as text: \"1.0\"", {**K.GOOD, "costs": {"cost_mult": "1.0"}}, {**good_factory, "cost_mult": "1.0"}),
        ("3 negative cost multiple", {**K.GOOD, "costs": {"cost_mult": -1.0}}, {**good_factory, "cost_mult": -1.0}),
        ("4 universe \"pit \" (trailing space)", {**K.GOOD, "universe": "pit "}, {**good_factory, "universe": "pit "}),
        ("5 execution same_bar without allow_bug", {**K.GOOD, "execution": {"rule": "same_bar"}}, {**good_factory, "execution": "same_bar"}),
        ("6 gross cap 20 (an extra zero)", {**K.GOOD, "book": {"gross_cap": 20.0, "capital_usd": 5e6}}, {**good_factory, "gross_cap": 20.0}),
        ("7 capital 50,000,000 against a 10,000,000 mandate", {**K.GOOD, "book": {"gross_cap": 2.0, "capital_usd": 5e7}}, None),
        ("8 an unknown section [risk] (a setting nothing reads)", {**K.GOOD, "risk": {"max_dd": 0.1}}, {**good_factory, "risk": {"max_dd": 0.1}}),
        ("9 seed 3.5", {**K.GOOD, "seeds": {"seed": 3.5}}, {**good_factory, "seed": 3.5}),
    ]
    rows = []
    for label, pyd, fac in cases:
        rows.append({"mistake": label, "plain dict with .get()": plain_dict_loader(pyd),
                     "factory FactoryConfig": factory_loader(fac) if fac is not None else "no such field: not checked",
                     "pydantic RunConfig (strict)": pydantic_loader(pyd)})
    return pd.DataFrame(rows)


def part_stamp() -> dict:
    from factory import GTMData, code_version
    cfg = K.load(K.GOOD)
    panel = GTMData().load(cfg.to_factory())
    lock = os.path.join(C.LAB, "demos", "e10_2_project", "uv.lock")
    return {"config_hash": cfg.hash(), "data_version": panel.version, "lock_sha256_12": C.sha256_file(lock)[:12], "lock_file": "course_lab/demos/e10_2_project/uv.lock",
            "code_version": code_version(), "versions": C.versions(), "cpu_count": os.cpu_count(),
            "numpy_bundled_blas": {k: v for k, v in np.show_config(mode="dicts")["Build Dependencies"]["blas"].items() if k in ("name", "version", "openblas configuration")},
            "stamp_line": f"STAMP config={cfg.hash()} data={panel.version} lock={C.sha256_file(lock)[:12]} code={code_version()}",
            "note": "data_version is computed from the dates' integer view, which is microseconds in pandas 3 and nanoseconds in pandas 2: the same data gets another fingerprint"}


def main():
    envs = part_envs()
    C.save_csv("repro_envs", envs)
    fo = part_float_order()
    C.save_json("repro_float_order", fo)
    sd = part_seeds()
    C.save_json("repro_seeds", sd)
    cfg = part_config()
    C.save_csv("repro_config_table", cfg)
    st = part_stamp()
    C.save_json("repro_stamp", st)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(envs.to_string(index=False))
    print(json.dumps(fo["_summary"], indent=1))
    print(json.dumps(fo["_panel_4M_cells"], indent=1))
    print(json.dumps(sd, indent=1))
    print(cfg.to_string(index=False))
    print(st["stamp_line"])


if __name__ == "__main__":
    main()
