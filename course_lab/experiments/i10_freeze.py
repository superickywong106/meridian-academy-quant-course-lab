"""I10.1 experiment: freeze the universe (point-in-time gates) and the capital assumptions, and write a dated freeze file.

Run (about 30 s, deterministic; numpy + pandas only):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/experiments/i10_freeze.py

Reads the rules the author FROZE before this run: course_lab/demos/i10_1_freeze_rules.yaml (dated 2026-10-27). Then:
  1  builds the point-in-time universe from the rules and audits it against the market's own listing / delisting ledger (listing, delisting day, seasoning, truncation)
  2  shows the trailing-versus-centred liquidity window: a gate that looks 30 days ahead fails the truncation test (an optional gate, NOT in the book)
  3  hashes the universe (which stock sat in which slot on which day) and runs a swap guard against the frozen hash, with the momentum 120/5 sleeve under each variant
  4  collects the capital band, the cost scenarios and the delisting-salvage scenarios from the I8.6 / I4.1 files
  5  writes the freeze file and a hash-chained freeze log (fixed clock 2026-10-27T00:00:00Z)
Outputs (course_lab/outputs/L2/i10/): freeze_2026-10-27.json, freeze_log.jsonl, freeze_gate_funnel.csv, freeze_pit_audit.csv, freeze_liquidity_truncation.csv,
  freeze_universe_variants.csv, freeze_scenarios.csv, freeze_summary.json
Simulated data. Not investment advice.
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i10_common as C  # noqa: E402
import gtm  # noqa: E402
import i2_common as I2  # noqa: E402
from factory import FactoryConfig  # noqa: E402
from factory.data import GTMData  # noqa: E402

START = C.START


def universe_mask(sid, age, seasoning=1, adv=None, adv_min=None, window=60, alignment="trailing"):
    """The frozen gates as one function of arrays, so it can be run on a prefix of the data (the truncation test)."""
    m = (sid >= 0) & (age >= seasoning)
    if adv_min is not None:
        df = pd.DataFrame(adv)
        if alignment == "trailing":
            liq = df.rolling(window, min_periods=window).mean()                       # window ends at t
        else:
            liq = df.rolling(window, min_periods=window, center=True).mean()          # BUG on purpose: 30 days of the future
        m = m & (liq.to_numpy() >= adv_min)
    return m


def uhash(mask, sid):
    """Which stock sat in which slot on which evaluation day: the universe, not just its shape."""
    cells = np.where(mask, sid, -1)[START:].astype("int32")
    return hashlib.sha256(cells.tobytes() + str(cells.shape).encode()).hexdigest()


def momentum_net_sharpe(g, mask):
    w = I2.momentum_weights(g, mask, 120, 5)
    return float(I2.sharpe(gtm.pnl_from_weights(g, w, "t+1_open", 1.0)["net"], START))


def main():
    R = C.parse_flat_yaml(C.FREEZE_RULES)
    assert R["freeze"] == "capstone-freeze-v1" and R["frozen_on"] == "2026-10-27"
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    sid, age = g.sid, g.age
    T, N = sid.shape
    ipo_day = g.events[g.events.event == "ipo"].set_index("stock_id").day
    delist = g.events[g.events.event.str.startswith("delist")]
    ever = int(ipo_day.shape[0])

    pit = universe_mask(sid, age, R["universe"]["seasoning_days_min"])
    assert np.array_equal(pit, panel.pit), "frozen rules must rebuild the factory's own point-in-time mask"
    surv = panel.survivors & pit

    # ---- 1. gate funnel and PIT audit
    funnel = []
    ev = slice(START, None)
    allcells = sid[ev] >= 0
    for name, m in (("slot has a listed stock (sid >= 0)", sid >= 0), ("+ seasoning >= 1 day (the book's universe)", pit), ("survivors only (forbidden)", surv)):
        funnel.append({"gate": name, "cells_in_window": int(m[ev].sum()), "names_in_window": int(len(np.unique(sid[ev][m[ev]])))})
    funnel_df = pd.DataFrame(funnel)
    names_traded = int(len(np.unique(sid[ev][allcells])))

    audit = []
    cell_age_ok = bool((age == (np.arange(T)[:, None] - ipo_day.reindex(sid.ravel()).to_numpy().reshape(sid.shape))).all())
    audit.append({"test": "age equals t minus the IPO day for every cell (listing date respected)", "result": "pass" if cell_age_ok else "FAIL", "detail": f"{T * N:,} cells"})
    still_in_after = 0
    last_day_in = 0
    for _, r in delist.iterrows():
        d, s = int(r.day), int(r.stock_id)
        after = (sid[d + 1:] == s) if d + 1 < T else np.zeros((0, N), bool)
        still_in_after += int(after.any())
        last_day_in += int((pit[d] & (sid[d] == s)).any())
    audit.append({"test": "no delisted name is a member after its last trade day", "result": "pass" if still_in_after == 0 else "FAIL", "detail": f"{len(delist)} delistings, {still_in_after} stayed"})
    audit.append({"test": "every delisted name IS a member on its last trade day (no early purge)", "result": "pass" if last_day_in == len(delist) else "FAIL", "detail": f"{last_day_in} of {len(delist)}"})
    bad = 0
    for t in (300, 1000, 2500):
        cut = universe_mask(sid[: t + 1], age[: t + 1], 1)
        bad += int((cut[t] != pit[t]).sum())
    audit.append({"test": "truncation: the mask for day t is identical with the data after t deleted (days 300, 1000, 2500)", "result": "pass" if bad == 0 else "FAIL", "detail": f"{bad} cells differ"})
    surv_names = int(len(np.unique(sid[-1])))
    audit.append({"test": "census: names in the universe versus names that traded in the window", "result": "pass", "detail": f"{funnel[1]['names_in_window']} of {names_traded}; survivors would keep {funnel[2]['names_in_window']}"})
    audit_df = pd.DataFrame(audit)

    # ---- 2. liquidity window: trailing passes the truncation test, centred fails it
    adv_min = 2.0
    liq_rows = []
    for align in ("trailing", "centred"):
        full = universe_mask(sid, age, 1, g.adv_musd, adv_min, R["universe"]["liquidity_window_days_if_a_gate_is_ever_added"], align)
        for t in (300, 1000, 2500):
            cut = universe_mask(sid[: t + 1], age[: t + 1], 1, g.adv_musd[: t + 1], adv_min, 60, align)
            liq_rows.append({"window": align, "cut_day": t, "cells_that_differ": int((cut[t] != full[t]).sum()), "result": "pass" if (cut[t] == full[t]).all() else "FAIL"})
    liq_df = pd.DataFrame(liq_rows)

    # ---- 3. universe hash, variants, swap guard
    frozen_hash = uhash(pit, sid)
    variants = [("frozen: pit, seasoning 1", pit), ("survivors projected backwards", surv), ("pit, seasoning 21 days (a harmless-looking tweak)", universe_mask(sid, age, 21)),
                ("pit + trailing 60-day ADV >= US$2m", universe_mask(sid, age, 1, g.adv_musd, adv_min, 60, "trailing")),
                ("pit + centred 60-day ADV >= US$2m (looks ahead)", universe_mask(sid, age, 1, g.adv_musd, adv_min, 60, "centred"))]
    vrows = []
    for name, m in variants:
        h = uhash(m, sid)
        vrows.append({"universe": name, "sha256_12": h[:12], "guard": "pass" if h == frozen_hash else "TRIPS", "cells_in_window": int(m[ev].sum()),
                      "names_in_window": int(len(np.unique(sid[ev][m[ev]]))), "momentum_net_sharpe": round(momentum_net_sharpe(g, m), 2)})
    var_df = pd.DataFrame(vrows)
    assert var_df.guard.tolist() == ["pass", "TRIPS", "TRIPS", "TRIPS", "TRIPS"]
    assert abs(var_df.momentum_net_sharpe[0] - 0.54) < 0.006

    # ---- 4. capital, cost and delisting scenarios (read from the I8.6 / I4.1 files)
    bs = C.load_json(os.path.join(C.L2, "i8", "book_summary.json"))
    cap = pd.read_csv(os.path.join(C.L2, "i8", "book_capacity.csv"))
    dl = C.load_json(os.path.join(C.L2, "i4", "mom_delist_attribution.json"))
    sc = [{"scenario": f"capacity {r.scenario}, participation Y={r.y}", "kind": "capital", "value": f"break-even US${r.break_even_aum_musd:.3f}m"} for r in cap.itertuples()]
    sc += [{"scenario": "net Sharpe at 1x costs", "kind": "cost", "value": round(bs["book"]["net_sharpe"], 2)}, {"scenario": "net Sharpe at 2x costs", "kind": "cost", "value": round(bs["book"]["net_sharpe_2x"], 2)}]
    for k, lab in (("scenario_delisting_return_minus50pct_as_simulated", "momentum sleeve, delisting return -50% (as simulated)"), ("scenario_delisting_return_minus30pct", "momentum sleeve, delisting return -30%"), ("scenario_delisting_return_0pct", "momentum sleeve, delisting return 0%")):
        sc.append({"scenario": lab, "kind": "delisting", "value": dl[k]["net_sharpe"]})
    sc_df = pd.DataFrame(sc)

    # ---- 5. the freeze file and its log
    led = C.n_ledger()
    assert led["n_book"] == 314
    lock = os.path.join(C.LAB, "demos", "e10_2_project", "uv.lock")
    freeze = {"freeze_id": R["freeze"], "frozen_on": R["frozen_on"], "rules": R, "rules_sha256_12": C.sha256_file(C.FREEZE_RULES)[:12],
              "universe": {"id": R["universe"]["id"], "sha256": frozen_hash, "sha256_12": frozen_hash[:12], "cells_in_window": funnel[1]["cells_in_window"], "names_in_window": funnel[1]["names_in_window"],
                           "names_that_traded_in_window": names_traded, "names_ever_listed": ever, "survivors_on_last_day": surv_names},
              "data_version": panel.version, "factory_config_hash_1x": cfg.hash(), "policy_v1_sha256_12": C.sha256_file(C.POLICY_V1)[:12], "lockfile_sha256_12": C.sha256_file(lock)[:12],
              "n_at_freeze": led["n_book"], "n_parts": led["parts"], "registry_heads": led["i8_heads"], "environment_pins": C.PINS,
              "capital_band_musd": [R["capital"]["band_low_musd"], R["capital"]["band_high_musd"]], "review_date": R["capital"]["review_date"],
              "tell_number_check_musd": round(bs["capacity"]["tell_the_allocator_musd"], 3), "amendment_rule": R["amendment"]["rule"]}
    assert abs(freeze["tell_number_check_musd"] - 1.305) < 0.001
    body = C.json.dumps(freeze, sort_keys=True, default=C._default)
    freeze["freeze_sha256_12"] = hashlib.sha256(body.encode()).hexdigest()[:12]
    reg = C.fresh_registry("freeze_log.jsonl")
    reg.append(strategy="capstone-freeze-v1", family="freeze", kind="freeze", status="ok", universe_sha256_12=frozen_hash[:12], rules_sha256_12=freeze["rules_sha256_12"], n_at_freeze=led["n_book"],
               freeze_sha256_12=freeze["freeze_sha256_12"])
    ok, msg = reg.verify()
    C.save_json("freeze_2026-10-27", freeze)
    C.save_csv("freeze_gate_funnel", funnel_df)
    C.save_csv("freeze_pit_audit", audit_df)
    C.save_csv("freeze_liquidity_truncation", liq_df)
    C.save_csv("freeze_universe_variants", var_df)
    C.save_csv("freeze_scenarios", sc_df)
    i9 = C.load_json(os.path.join(C.L2, "i9", "obs_diff.json"))
    C.save_json("freeze_summary", {"freeze_sha256_12": freeze["freeze_sha256_12"], "universe_sha256_12": frozen_hash[:12], "data_version": panel.version, "log": msg,
                                   "i9_recap": {"net_sharpe_pit": 0.53, "net_sharpe_survivors": -0.13, "decisions_pit": 17437, "decisions_survivors": 13153}, "i9_obs_diff_keys": list(i9.keys())})
    pd.set_option("display.width", 240, "display.max_colwidth", 90)
    print(funnel_df.to_string(index=False)); print(audit_df.to_string(index=False)); print(liq_df.to_string(index=False)); print(var_df.to_string(index=False)); print(sc_df.to_string(index=False))
    print("ever listed", ever, "| traded in window", names_traded, "| survivors", surv_names, "| data_version", panel.version, "| universe", frozen_hash[:12], "| freeze", freeze["freeze_sha256_12"], "|", msg, "| N", led["n_book"])


if __name__ == "__main__":
    main()
