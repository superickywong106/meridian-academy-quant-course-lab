# Lesson map — Meridian Academy course lab

This map tells you which lab modules go with each official Full-Stack AI Quant lesson.
It lists files in **this repository only**. It does not copy official lesson scripts.

## Coverage

- **184** official lesson IDs are listed below (4 in Course 0, then 60 + 60 + 60 in Courses 1–3).
- **180** Course 1–3 lessons have at least one `course_lab/` path citation in the official scripts; those cited paths are present in this repository, except as noted for A8.3.
- **Four E0 lessons** (the free Git short course) have **no lab modules** in this repository. This zip is the course lab, not the Git short course. If E0 media is later available, use that separately. Do not expect Git lessons to be inside this folder, and do not read “start from the zip” as “the zip contains the Git short course.”
- **Two A8.3 paths are absent on purpose** (`course_lab/outputs/L3/a5/retire.md` and `course_lab/outputs/L3/a8/missing_file.md`). They are planted broken links for the wiki-audit exercise. Working copies live under `course_lab/demos/a8_3_wiki/`. Do not treat those two absences as a packaging gap, and do not add the files.

## How to read this map

- **Cited outputs / modules** are paths the official lesson script points at (for [SIM] figures and demos).
- **Same-lesson demos / experiments** are files whose names match the lesson id (for example I4.5 → `demos/i4_5_*.py`).
- Course 1 figures that come from the Ground-Truth Market itself are produced by `course_lab/l1_experiments.py` and live in `course_lab/outputs/L1/`. Later Course 1 lessons also have their own `experiments/e*.py` and `demos/e*.py`.
- There is no `l2_experiments.py` or `l3_experiments.py`. Course 2 uses `experiments/i*.py` + `factory/` + `outputs/L2/`. Course 3 uses `experiments/a*.py` + `desk/` + `riskdesk/` + `outputs/L3/`.

Run commands from the **lab root**: the parent of `course_lab/`, the folder where this file, `README.md`, `requirements.txt`, and `course_lab/` (including `course_lab/gtm.py`) are directly visible. Do not run `python3 course_lab/...` from inside `course_lab/`.

## Course 0 — Free Git short course (E0)

No `course_lab` modules ship for E0.1–E0.4 in this pack. This folder is not a substitute for the Git short course. If you are new to Git, you can still use this lab from the dated zip without Git.

- `E0.1` — no lab files in this repository
- `E0.2` — no lab files in this repository
- `E0.3` — no lab files in this repository
- `E0.4` — no lab files in this repository


## Course 1 — Foundations (E1–E10)

| Lesson | Same-lesson demos | Experiments (family) | Cited paths exist? |
|---|---|---|---|
| `E1.1` | — | — | 4 cited, all present |
| `E1.2` | — | — | 6 cited, all present |
| `E1.3` | — | — | 2 cited, all present |
| `E1.4` | — | — | 4 cited, all present |
| `E1.5` | — | — | 1 cited, all present |
| `E1.6` | `e1_6_guard_hook_check.py`, `e1_6_rules_vs_tests.py` | — | 9 cited, all present |
| `E2.1` | `e2_1_numbers_that_lie.py`, `e2_1_toy_panel.py` | — | 6 cited, all present |
| `E2.2` | `e2_2_asof_direction.py`, `e2_2_checked_asof.py`, `e2_2_missing_and_alignment.py`, `e2_2_polars_duckdb_asof.py`, `e2_2_resample_trap.py`, `e2_2_tz_misalignment.py` | — | 6 cited, all present |
| `E2.3` | `e2_3_run_manifest.py` | — | 2 cited, all present |
| `E2.4` | `e2_4_break_it_on_purpose.py`, `e2_4_silent_bug.py` | — | 6 cited, all present |
| `E2.5` | `e2_5_speed.py` | — | 3 cited, all present |
| `E2.6` | `e2_6_toolkit_tour.py` | — | 6 cited, all present |
| `E3.1` | `e3_1_cross_venue_clock.py` | `e3_microstructure.py` | 4 cited, all present |
| `E3.2` | `e3_2_adverse_selection.py`, `e3_2_spread_cost.py` | `e3_microstructure.py` | 6 cited, all present |
| `E3.3` | `e3_3_ticks_vs_bars.py` | `e3_microstructure.py` | 1 cited, all present |
| `E3.4` | `e3_4_adv_truncation_test.py`, `e3_4_vol_features.py` | `e3_microstructure.py` | 9 cited, all present |
| `E3.5` | `e3_5_call_auction.py`, `e3_5_session_columns.py` | `e3_microstructure.py` | 7 cited, all present |
| `E3.6` | `e3_6_cost_table.py` | `e3_microstructure.py` | 11 cited, all present |
| `E4.1` | `e4_1_tail_count.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 11 cited, all present |
| `E4.2` | `e4_2_trial_counter.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 11 cited, all present |
| `E4.3` | `e4_3_sharpe_side_by_side.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 11 cited, all present |
| `E4.4` | `e4_4_drawdown_mc.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 11 cited, all present |
| `E4.5` | `e4_5_filtered_vs_smoothed.py`, `e4_5_null_first.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 14 cited, all present |
| `E4.6` | `e4_6_luck_check.py` | `e4_drawdowns.py`, `e4_regimes.py`, `e4_regimes_markov.py`, `e4_sharpe_games.py`, `e4_tails.py`, `e4_trials.py` (+1) | 11 cited, all present |
| `E5.1` | `e5_1_data_source_card.py` | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 4 cited, all present |
| `E5.2` | `e5_2_universe_table.py` | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 11 cited, all present |
| `E5.3` | `e5_3_pandera_contract.py`, `e5_3_test_ingest_dq.py` | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 8 cited, all present |
| `E5.4` | `e5_4_event_ledger.py` | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 3 cited, all present |
| `E5.5` | `e5_5_asof_vintages.py` | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 6 cited, all present |
| `E5.6` | — | `e5_dq_gates.py`, `e5_pit_dataset.py`, `e5_pit_fundamentals.py`, `e5_survivorship.py` | 2 cited, all present |
| `E6.1` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 8 cited, all present |
| `E6.2` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 9 cited, all present |
| `E6.3` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 9 cited, all present |
| `E6.4` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 9 cited, all present |
| `E6.5` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 14 cited, all present |
| `E6.6` | — | `e6_baselines.py`, `e6_common.py`, `e6_evaluate.py`, `e6_ranking.py`, `e6_reversion.py`, `e6_sensitivity.py` (+1) | 11 cited, all present |
| `E7.1` | `e7_1_vectorized_vs_event.py` | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 4 cited, all present |
| `E7.2` | `e7_2_lag_harness.py` | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 8 cited, all present |
| `E7.3` | — | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 8 cited, all present |
| `E7.4` | `e7_4_sklearn_splitters.py` | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 5 cited, all present |
| `E7.5` | — | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 5 cited, all present |
| `E7.6` | `e7_6_protocol_gates.py` | `e7_costs.py`, `e7_false_edges.py`, `e7_split_leak.py`, `e7_walkforward.py` | 12 cited, all present |
| `E8.1` | `e8_1_vol_target.py` | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 8 cited, all present |
| `E8.2` | `e8_2_one_bet.py` | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 9 cited, all present |
| `E8.3` | `e8_3_var_limits.py` | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 6 cited, all present |
| `E8.4` | `e8_4_kill_policy.py` | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 7 cited, all present |
| `E8.5` | — | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 7 cited, all present |
| `E8.6` | `e8_6_book_tear_sheet.py` | `e8_allocation.py`, `e8_correlation.py`, `e8_killswitch.py`, `e8_sizing_series.py`, `e8_var_series.py` | 11 cited, all present |
| `E9.1` | — | `e9_ml.py` | 4 cited, all present |
| `E9.2` | — | `e9_ml.py` | 6 cited, all present |
| `E9.3` | — | `e9_ml.py` | 5 cited, all present |
| `E9.4` | — | `e9_ml.py` | 5 cited, all present |
| `E9.5` | — | `e9_ml.py` | 7 cited, all present |
| `E9.6` | `e9_6_cutoff_audit.py` | `e9_ml.py` | 4 cited, all present |
| `E10.1` | — | `e10_autopsy.py`, `e10_trial_counter.py` | 7 cited, all present |
| `E10.2` | `e10_2_Makefile`, `e10_2_github_actions_sketch.yml`, `e10_2_project`, `e10_2_repro.py` | `e10_autopsy.py`, `e10_trial_counter.py` | 12 cited, all present |
| `E10.3` | `e10_3_note_check.py` | `e10_autopsy.py`, `e10_trial_counter.py` | 12 cited, all present |
| `E10.4` | `e10_4_seeded_bugs.py` | `e10_autopsy.py`, `e10_trial_counter.py` | 7 cited, all present |
| `E10.5` | — | `e10_autopsy.py`, `e10_trial_counter.py` | 19 cited, all present |
| `E10.6` | — | `e10_autopsy.py`, `e10_trial_counter.py` | 4 cited, all present |

## Course 2 — Research Factory (I1–I10)

| Lesson | Same-lesson demos | Experiments (family) | Cited paths exist? |
|---|---|---|---|
| `I1.1` | `i1_1_contract_conformance.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 15 cited, all present |
| `I1.2` | `i1_2_trial_registry.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 12 cited, all present |
| `I1.3` | `i1_3_dataset_manifest_calendar.py`, `i1_3_registry_drift_query.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 6 cited, all present |
| `I1.4` | `i1_4_stacked_shift.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 10 cited, all present |
| `I1.5` | `i1_5_annualisation_trap.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 14 cited, all present |
| `I1.6` | `i1_6_guard_factory_paths.py`, `i1_6_test_hook.py` | `i1_annualisation.py`, `i1_baselines.py`, `i1_common.py`, `i1_data_drift.py`, `i1_feature_pitfalls.py`, `i1_harness_parity.py` (+3) | 20 cited, all present |
| `I2.1` | `i2_1_purge_mechanics.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 13 cited, all present |
| `I2.2` | `i2_2_cpcv_paths.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 14 cited, all present |
| `I2.3` | `i2_3_dsr_by_hand.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 15 cited, all present |
| `I2.4` | `i2_4_cscv_toy.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 13 cited, all present |
| `I2.5` | `i2_5_block_bootstrap.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 14 cited, all present |
| `I2.6` | `i2_6_policy_gate.py`, `i2_6_policy_guard_check.py`, `i2_6_policy_v1.yaml`, `i2_6_seed_shopping.py` | `i2_bootstrap.py`, `i2_common.py`, `i2_cpcv.py`, `i2_deflated_sharpe.py`, `i2_pbo.py`, `i2_purged_cv.py` (+1) | 12 cited, all present |
| `I3.1` | `i3_1_ic_by_lag.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 7 cited, all present |
| `I3.2` | `i3_2_pit_zscore.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 9 cited, all present |
| `I3.3` | `i3_3_train_only_pca.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 12 cited, all present |
| `I3.4` | `i3_4_scores_to_weights.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 6 cited, all present |
| `I3.5` | `i3_5_exposure_report.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 7 cited, all present |
| `I3.6` | `i3_6_pipeline_truncation.py` | `i3_common.py`, `i3_construction.py`, `i3_exposures.py`, `i3_horizons.py`, `i3_lab_ship.py`, `i3_neutralize.py` (+2) | 16 cited, all present |
| `I4.1` | `i4_1_ai_momentum_audit.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 21 cited, all present |
| `I4.2` | `i4_2_known_at_join.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 12 cited, all present |
| `I4.3` | `i4_3_pairs_false_positives.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 13 cited, all present |
| `I4.4` | `i4_4_garch_forecast_lag.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 12 cited, all present |
| `I4.5` | `i4_5_decision_day_and_cache.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 11 cited, all present |
| `I4.6` | `i4_6_retirement_memo.py` | `i4_bakeoff.py`, `i4_common.py`, `i4_events.py`, `i4_momentum.py`, `i4_stat_arb.py`, `i4_value_carry.py` (+1) | 20 cited, all present |
| `I5.1` | `i5_1_barrier_labels.py`, `i5_1_meta_negative_control.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 14 cited, all present |
| `I5.2` | `i5_2_noise_probe.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 11 cited, all present |
| `I5.3` | `i5_3_search_budget.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 14 cited, all present |
| `I5.4` | `i5_4_model_card.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 13 cited, all present |
| `I5.5` | `i5_5_hysteresis_band.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 10 cited, all present |
| `I5.6` | `i5_6_kill_memo.py` | `i5_common.py`, `i5_lab.py`, `i5_labels.py`, `i5_meta.py`, `i5_retrain.py`, `i5_search.py` (+2) | 16 cited, all present |
| `I6.1` | `i6_1_known_at_join.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 8 cited, all present |
| `I6.2` | `i6_2_paraphrase_cost.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 9 cited, all present |
| `I6.3` | `i6_3_mask_test.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 10 cited, all present |
| `I6.4` | `i6_4_agent_guard.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 15 cited, all present |
| `I6.5` | `i6_5_naive_first.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 6 cited, all present |
| `I6.6` | `i6_6_model_card.py` | `i6_agent_mining.py`, `i6_common.py`, `i6_llm_lookahead.py`, `i6_llm_sentiment.py`, `i6_llm_signal_lab.py`, `i6_text_pit.py` (+1) | 16 cited, all present |
| `I7.1` | `i7_1_fill_policy.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 9 cited, all present |
| `I7.2` | `i7_2_cost_model.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 10 cited, all present |
| `I7.3` | `i7_3_sqrt_impact.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 9 cited, all present |
| `I7.4` | `i7_4_fee_table.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 7 cited, all present |
| `I7.5` | `i7_5_buffer_rule.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 10 cited, all present |
| `I7.6` | `i7_6_capacity_sheet.py` | `i7_capacity.py`, `i7_capacity_report.py`, `i7_common.py`, `i7_execution.py`, `i7_fees.py`, `i7_slippage.py` (+1) | 12 cited, all present |
| `I8.1` | `i8_1_shrink_means.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 14 cited, all present |
| `I8.2` | `i8_2_hrp.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 19 cited, all present |
| `I8.3` | `i8_3_shadow_prices.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 11 cited, all present |
| `I8.4` | `i8_4_effective_bets.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 15 cited, all present |
| `I8.5` | `i8_5_playbook_check.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 15 cited, all present |
| `I8.6` | `i8_6_book_summary.py` | `i8_allocation.py`, `i8_book.py`, `i8_common.py`, `i8_constraints.py`, `i8_mean_variance.py`, `i8_overlays.py` (+2) | 22 cited, all present |
| `I9.1` | `i9_1_dq_monitors.py`, `i9_1_idempotent_ingest.py` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 12 cited, all present |
| `I9.2` | `i9_2_arcticdb_versions.py`, `i9_2_asof_and_bitemporal.py` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 11 cited, all present |
| `I9.3` | `i9_3_data_contract.py`, `i9_3_parity_replay.py` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 13 cited, all present |
| `I9.4` | `i9_4_Dockerfile_sketch`, `i9_4_conf`, `i9_4_config_validation.py`, `i9_4_hydra_summary.py`, `i9_4_hydra_sweep.py` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 18 cited, all present |
| `I9.5` | `i9_5_canary_demo.py`, `i9_5_github_actions_sketch.yml`, `i9_5_noxfile_sketch.py`, `i9_5_project` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 15 cited, all present |
| `I9.6` | `i9_6_decision_log.py` | `i9_ci_canary.py`, `i9_common.py`, `i9_config.py`, `i9_ingest.py`, `i9_ingest_lib.py`, `i9_obs_lib.py` (+6) | 12 cited, all present |
| `I10.1` | `i10_1_freeze_rules.yaml` | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 16 cited, all present |
| `I10.2` | `i10_2_gate.py`, `i10_2_policy_v1_1.yaml` | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 14 cited, all present |
| `I10.3` | `i10_3_new_hire_test.py` | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 8 cited, all present |
| `I10.4` | `i10_4_redteam.py` | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 13 cited, all present |
| `I10.5` | `i10_5_preflight.py` | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 11 cited, all present |
| `I10.6` | — | `i10_common.py`, `i10_freeze.py`, `i10_gate.py`, `i10_redteam.py` | 6 cited, all present |

## Course 3 — Live Desk (A1–A10)

| Lesson | Same-lesson demos | Experiments (family) | Cited paths exist? |
|---|---|---|---|
| `A1.1` | `a1_1_kill_path.py` | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 14 cited, all present |
| `A1.2` | `a1_2_client_ids.py`, `a1_2_settlement_cash.py` | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 11 cited, all present |
| `A1.3` | `a1_3_promotion_gates.py` | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 11 cited, all present |
| `A1.4` | `a1_4_adapter_and_tape.py`, `a1_4_deploy_check.py`, `a1_4_three_way.py` | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 9 cited, all present |
| `A1.5` | `a1_5_what_day.py` | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 9 cited, all present |
| `A1.6` | — | `a1_calendar_replay.py`, `a1_chaos_week.py`, `a1_common.py`, `a1_ladder_gap.py`, `a1_locate_stress.py`, `a1_state_machine_property.py` | 8 cited, all present |
| `A2.1` | `a2_1_gate_in_40_lines.py`, `a2_1_kill_switch_drill.py`, `a2_1_preflight.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 18 cited, all present |
| `A2.2` | `a2_2_limit_book_check.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 10 cited, all present |
| `A2.3` | `a2_3_stress_no_news.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 9 cited, all present |
| `A2.4` | `a2_4_exit_time_table.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 12 cited, all present |
| `A2.5` | `a2_5_inventory_preopen.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 11 cited, all present |
| `A2.6` | `a2_6_red_team_log.py` | `a2_1_retry_audit.py`, `a2_1_runaway.py`, `a2_2_limits.py`, `a2_3_stress.py`, `a2_4_liquidity.py`, `a2_5_model_risk.py` (+2) | 13 cited, all present |
| `A3.1` | `a3_1_effective_bets.py`, `a3_1_stacking_leak.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 15 cited, all present |
| `A3.2` | `a3_2_ic_weights.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 12 cited, all present |
| `A3.3` | `a3_3_budget_table.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 13 cited, all present |
| `A3.4` | `a3_4_guard_rules.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 10 cited, all present |
| `A3.5` | `a3_5_shadow_pair.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 13 cited, all present |
| `A3.6` | `a3_6_telemetry_check.py` | `a3_1_ensemble_bets.py`, `a3_2_combine.py`, `a3_3_budgets.py`, `a3_4_guards.py`, `a3_5_overlays.py`, `a3_6_ensemble_book.py` (+1) | 13 cited, all present |
| `A4.1` | `a4_1_shortfall_in_30_lines.py` | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 12 cited, all present |
| `A4.2` | — | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 8 cited, all present |
| `A4.3` | `a4_3_rule_registry.py` | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 7 cited, all present |
| `A4.4` | `a4_4_gap_budget_check.py` | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 13 cited, all present |
| `A4.5` | `a4_5_latency_budget.py` | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 7 cited, all present |
| `A4.6` | `a4_6_fix_as_test.py` | `a4_1_tca_attribution.py`, `a4_1b_ensemble_week.py`, `a4_2_scheduling.py`, `a4_3_venues.py`, `a4_4_gap_report.py`, `a4_4b_stale_sweep.py` (+4) | 9 cited, all present |
| `A5.1` | `a5_1_haircut_monitor.py` | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 13 cited, all present |
| `A5.2` | `a5_2_degross_trigger.py` | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 13 cited, all present |
| `A5.3` | `a5_3_memo_diff.py` | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 10 cited, all present |
| `A5.4` | `a5_4_lifecycle_states.py` | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 10 cited, all present |
| `A5.5` | `a5_5_postmortem_tests.py` | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 8 cited, all present |
| `A5.6` | — | `a5_1_decay_detect.py`, `a5_2_crowding.py`, `a5_3_capacity_refit.py`, `a5_6_lab.py`, `a5_common.py` | 13 cited, all present |
| `A6.1` | `a6_1_rung_gate.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 11 cited, all present |
| `A6.2` | `a6_2_window_audit.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 9 cited, all present |
| `A6.3` | `a6_3_retrain_gate.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 12 cited, all present |
| `A6.4` | `a6_4_ops_ledger.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 10 cited, all present |
| `A6.5` | `a6_5_ai_register.py`, `a6_5_injection_drill.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 4 cited, all present |
| `A6.6` | `a6_6_kill_path.py` | `a6_1_representations.py`, `a6_2_sequences.py`, `a6_3_drift_gates.py`, `a6_4_agent_ops.py`, `a6_6_lab.py`, `a6_common.py` | 14 cited, all present |
| `A7.1` | `a7_1_decompose_ir.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 15 cited, all present |
| `A7.2` | `a7_2_impact_units.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 13 cited, all present |
| `A7.3` | `a7_3_dd_touch.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 12 cited, all present |
| `A7.4` | `a7_4_pred_vs_realised.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 10 cited, all present |
| `A7.5` | `a7_5_vendor_card.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 6 cited, all present |
| `A7.6` | `a7_6_evidence_binder.py` | `a7_1_fundamental_law.py`, `a7_2_impact_scale.py`, `a7_3_drawdown_mc.py`, `a7_4_risk_models.py`, `a7_5_altdata_panel.py`, `a7_6_track_record.py` (+1) | 9 cited, all present |
| `A8.1` | `a8_1_one_change_rule.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 14 cited, all present |
| `A8.2` | `a8_2_committee_vote.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 13 cited, all present |
| `A8.3` | `a8_3_wiki`, `a8_3_wiki_audit.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 14 cited, 2 planted-missing (see notes) |
| `A8.4` | `a8_4_team_hygiene.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 5 cited, all present |
| `A8.5` | `a8_5_preopen_check.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 12 cited, all present |
| `A8.6` | `a8_6_sprint_tests.py` | `a8_1_sprint_hygiene.py`, `a8_2_committee.py`, `a8_5_cadence.py`, `a8_6_lab.py`, `a8_common.py` | 19 cited, all present |
| `A9.1` | `a9_1_fee_waterfall.py` | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 12 cited, all present |
| `A9.2` | `a9_2_counsel_questions.py` | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 6 cited, all present |
| `A9.3` | — | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 11 cited, all present |
| `A9.4` | `a9_4_alert_router.py` | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 14 cited, all present |
| `A9.5` | `a9_5_report_guard.py` | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 13 cited, all present |
| `A9.6` | `a9_6_process_scorecard.py` | `a9_1_waterfall.py`, `a9_2_mandate_drift.py`, `a9_3_drawdown_psychology.py`, `a9_4_incident_clock.py`, `a9_5_track_record.py`, `a9_6_nasty_month.py` (+1) | 14 cited, all present |
| `A10.1` | `a10_1_freeze_check.py` | `a10_capstone.py` | 11 cited, all present |
| `A10.2` | `a10_2_preflight.py` | `a10_capstone.py` | 14 cited, all present |
| `A10.3` | `a10_3_defense_day.py` | `a10_capstone.py` | 13 cited, all present |
| `A10.4` | `a10_4_public_check.py` | `a10_capstone.py` | 10 cited, all present |
| `A10.5` | — | `a10_capstone.py` | 6 cited, all present |
| `A10.6` | `a10_6_plan_lint.py` | `a10_capstone.py` | 13 cited, all present |

## Notes

- **A8.3** official scripts cite `course_lab/outputs/L3/a5/retire.md` and `course_lab/outputs/L3/a8/missing_file.md`. Those files are **intentionally absent** (two planted-missing citations, already counted in Coverage). They are planted broken links for the knowledge-management / wiki-audit exercise (the working copies live under `course_lab/demos/a8_3_wiki/`). Do not treat them as a packaging gap.
- Early Course 1 lessons (E1.1–E1.4 especially) draw [SIM] headline numbers from `course_lab/outputs/L1/INDEX.md` and the JSON/CSV files produced by `l1_experiments.py`.
- This map was generated from official script path citations on 2026-12-02 (Asia/Tokyo) and reordered numerically in the p02 pack. Official script text is not included in this repository.

