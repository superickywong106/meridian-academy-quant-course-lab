"""I9.4 demo: read back the registry the Hydra sweep wrote. Run after i9_4_hydra_sweep.py (numpy + pandas only)."""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit")]
from factory import TrialRegistry  # noqa: E402

reg = TrialRegistry(str(LAB / "outputs" / "L2" / "i9" / "hydra_trials.jsonl"), clock=lambda: "2026-10-26T00:00:00Z")
rows = reg.rows()
print(f"registry: {reg.n} rows | distinct configurations {reg.n_distinct_configs()} | verify: {reg.verify(expected_n=4)}")
print(f"anchor to print in every report: N={reg.anchor()[0]}, head hash {reg.anchor()[1]}")
for r in rows:
    print(f"  trial {r['trial']}: {r['strategy']:<16} config {r['config_hash']} data {r['data_version']} code {r['code_version']} at {r['utc_time']} net Sharpe {r['net_sharpe']}")
print("the config hash here is the FACTORY's hash of the harness settings; the strategy parameters are in the strategy name (momentum_<window>_<skip>).")
