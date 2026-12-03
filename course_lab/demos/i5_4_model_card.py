"""I5.4 demo: no model card, no deploy. A model card, a deploy gate, a reproducibility hash, and drift read as an EFFECT SIZE, not a p-value.

Run (Python 3.12; about 40 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm --with scipy python course_lab/demos/i5_4_model_card.py
The model is I5.4's: LightGBM, 7 leaves, 100 trees, features mom/rev/vol/size/noise1/noise2, 20-day demeaned label, rolling 756-day window, refit at day 1260.
Part A  the card and the gate.  Part B  refit twice: same card, same weights?  Then restate one return in the data and see the gate refuse.
Part C  drift on raw volatility: a calm 40-day window and the crash window against the training window. Simulated data. Not investment advice.
"""
import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, spearmanr

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import lightgbm as lgb  # noqa: E402
from factory import code_version  # noqa: E402
from factory.data import panel_from_gtm  # noqa: E402
from i5_common import SEED, load_world, world_for  # noqa: E402
from i5_retrain import FEATS, H, PARAMS, ROUNDS, WINDOW  # noqa: E402

W, panel = load_world()
X, y, rt = W.X(FEATS), W.label(f"dm{H}"), W.rt
R = 1260


def train(refit_day):
    tr = (rt + H + 5 <= refit_day) & (rt > refit_day - WINDOW) & np.isfinite(y)
    return lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), num_boost_round=ROUNDS), tr


def card_for(refit_day, data_version):
    mdl, tr = train(refit_day)
    mdl_v, _ = train(refit_day - 252)                                          # the SAME recipe, one year earlier, judged on the year that followed
    va = (rt >= refit_day - 252) & (rt < refit_day - 25) & np.isfinite(y)
    ic = W.ic(np.where(va, np.nan_to_num(mdl_v.predict(X)), np.nan), y, va)
    return {"model_id": hashlib.sha256(mdl.model_to_string().encode()).hexdigest()[:12], "recipe": {"features": list(FEATS), "label": f"dm{H}", "rounds": ROUNDS, "params": {k: PARAMS[k] for k in ("num_leaves", "min_child_samples", "learning_rate", "reg_lambda")}, "seed": SEED},
            "training_window_days": [int(rt[tr].min()), int(rt[tr].max())], "training_rows": int(tr.sum()), "data_version": data_version, "code_version": code_version(),
            "validation": {"recipe_fit_day": refit_day - 252, "weekly_rank_ic": round(float(np.nanmean(ic)), 4), "weeks": int(np.isfinite(ic).sum())},
            "owner": "research lead", "approved_by": None, "retire_when": "validation IC below zero for 26 weeks, or data_version changes"}, mdl


REQUIRED = ["model_id", "recipe", "training_window_days", "training_rows", "data_version", "code_version", "validation", "owner", "approved_by", "retire_when"]


def deploy_gate(card, live_data_version):
    problems = [f"missing {k}" for k in REQUIRED if card.get(k) in (None, "", [], {})]
    if card.get("data_version") != live_data_version:
        problems.append(f"data under the model changed: card {card.get('data_version')} vs live {live_data_version}")
    return problems


print("PART A  the card and the gate")
card, mdl = card_for(R, panel.version)
print("  " + "\n  ".join(f"{k}: {v}" for k, v in card.items() if k in ("model_id", "training_window_days", "training_rows", "data_version", "validation", "owner", "approved_by")))
print("  gate, no approver  ->", deploy_gate(card, panel.version) or "ALLOW")
card["approved_by"] = "risk officer (2026-10-26)"
print("  gate, approved     ->", deploy_gate(card, panel.version) or "ALLOW")

print("\nPART B  can we rebuild yesterday's weights?")
h1 = hashlib.sha256(np.ascontiguousarray(mdl.predict(X)).tobytes()).hexdigest()[:12]
mdl2, _ = train(R)
h2 = hashlib.sha256(np.ascontiguousarray(mdl2.predict(X)).tobytes()).hexdigest()[:12]
print(f"  refit from the card: prediction hash {h1} then {h2}  ->  {'IDENTICAL' if h1 == h2 else 'DIFFERENT'}")
g2 = dataclasses.replace(panel.g, r=np.where(np.arange(panel.g.r.shape[0])[:, None] == 2000, panel.g.r * 1.01, panel.g.r))      # a vendor 'restates' one day
panel2 = panel_from_gtm(g2)
print(f"  one day restated: data_version {panel.version} -> {panel2.version}")
print("  gate on the restated data ->", deploy_gate(card, panel2.version))

print("\nPART C  drift: p-value or effect size? (raw features, the rule and thresholds of the I5.4 experiment, against the model's first training window)")
from i5_retrain import DRIFT_FEATS, OOS0, drift_series  # noqa: E402
raw, null_max, thr = drift_series(W)
train_rows = (rt > OOS0 - WINDOW) & (rt <= OOS0 - 25)
crash0 = int(W.g.cfg.crash_start_year * W.g.cfg.days_per_year)
print("  thresholds on D (1.5 x the largest D between 40-day windows inside the training window): " + "  ".join(f"{k} {thr[k]}" for k in DRIFT_FEATS))
for name, lo in (("a calm 40-day window (days 1000-1040)", 1000), (f"the crash window (days {crash0 + 5}-{crash0 + 45})", crash0 + 5)):
    live = (rt > lo) & (rt <= lo + 40)
    res = {k: ks_2samp(raw[k][live], raw[k][train_rows]) for k in DRIFT_FEATS}
    over = sum(res[k].statistic > thr[k] for k in DRIFT_FEATS)
    print(f"  {name:<40} " + "  ".join(f"{k}: D {res[k].statistic:.2f} p {res[k].pvalue:.0e}" for k in DRIFT_FEATS))
    print(f"  {'':<40} p < 0.01 on {sum(res[k].pvalue < 0.01 for k in DRIFT_FEATS)} of 4 features | features over their D threshold: {over} of 4  ->  {'FIRE (2 or more)' if over >= 2 else 'quiet'}")
