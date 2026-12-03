"""I9.4 demo: a run configuration in TOML, validated once at the boundary by pydantic, hashed, turned into a factory config, and stamped with three hashes.

Run (Python 3.12, pydantic 2.14.1, numpy 2.5.4, pandas 3.0.5; about 12 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pydantic==2.14.1 python course_lab/demos/i9_4_config_validation.py

Hypothetical backtest on simulated data. Not investment advice. The mandate limit (US$10m) and the sanity ranges are illustrative, set in course_lab/experiments/i9_config.py.
"""
import sys
import tempfile
import tomllib
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import i9_common as C  # noqa: E402
import i9_config as K  # noqa: E402
from factory import FeatureCache, TrialRegistry, code_version, evaluate, momentum  # noqa: E402
from factory.data import GTMData  # noqa: E402

GOOD = """
schema_version = "run-config/1"
universe = "pit"
[strategy]
name = "momentum"
window = 120
skip = 5
[costs]
cost_mult = 1.0
[execution]
rule = "t+1_open"
[book]
gross_cap = 2.0
capital_usd = 5_000_000.0
[seeds]
seed = 0
market_seed = 3
"""
cfg = K.RunConfig.model_validate(tomllib.loads(GOOD))
print("GOOD CONFIG loads. canonical JSON:", cfg.canonical()[:96], "...")
print("config hash:", cfg.hash(), "(changes if and only if some setting changes)\n")

BAD = {
    "key typo [costs] cost_mulit": GOOD.replace("cost_mult = 1.0", "cost_mulit = 1.0"),
    "gross_cap 20.0 (an extra zero)": GOOD.replace("gross_cap = 2.0", "gross_cap = 20.0"),
    "capital 50,000,000 against a 10,000,000 mandate": GOOD.replace("5_000_000.0", "50_000_000.0"),
    "cost_mult as text": GOOD.replace("cost_mult = 1.0", 'cost_mult = "1.0"'),
    "same_bar without allow_bug": GOOD.replace('rule = "t+1_open"', 'rule = "same_bar"'),
}
for label, text in BAD.items():
    try:
        K.RunConfig.model_validate(tomllib.loads(text))
        print(f"  ACCEPTED  {label}")
    except K.ValidationError as e:
        print(f"  REFUSED   {label:<50} {len(e.errors())} error(s): {'; '.join(x['type'] + ' at ' + '.'.join(map(str, x['loc'])) for x in e.errors())}")

print("\nVALIDATED -> factory config -> one run -> the three hashes in the stamp")
fc = cfg.to_factory()
panel = GTMData().load(fc)
reg = TrialRegistry(tempfile.mkdtemp() + "/trials.jsonl", clock=lambda: "2026-10-26T00:00:00Z")
ts = evaluate(momentum(cfg.strategy.window, cfg.strategy.skip), fc, registry=reg, cache=FeatureCache())
lock = C.sha256_file(str(LAB / "demos" / "e10_2_project" / "uv.lock"))[:12]
print("  " + ts.headline())
print(f"  STAMP config={cfg.hash()} data={panel.version} lock={lock} code={code_version()}")
print("  run record in the registry:", {k: v for k, v in reg.rows()[0].items() if k in ("trial", "strategy", "config_hash", "data_version", "code_version", "utc_time")})
print("  note: the factory's config_hash covers the HARNESS settings; window and skip live in the strategy name. The RunConfig hash covers both: put THAT in the record.")
