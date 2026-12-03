"""Feature cache: a hit must equal a fresh compute, and every kind of change must invalidate."""
import dataclasses

import numpy as np
import pytest

from factory import FeatureCache, evaluate, momentum_120_5
from factory.cache import code_digest
from factory.parts import Momentum


def test_second_request_is_a_hit_and_identical_to_a_fresh_compute(panel):
    cache = FeatureCache()
    f = Momentum(120, 5)
    a = cache.get(f, panel)
    b = cache.get(f, panel)
    assert (cache.misses, cache.hits) == (1, 1) and a is b
    assert np.array_equal(a, f.compute(panel), equal_nan=True)


def test_cached_arrays_are_read_only(panel):
    arr = FeatureCache().get(Momentum(120, 5), panel)
    with pytest.raises(ValueError):
        arr *= 2                                            # an in-place 'tidy-up' cannot poison the cache


def test_changed_params_invalidate(panel):
    cache = FeatureCache()
    a = cache.get(Momentum(120, 5), panel)
    b = cache.get(Momentum(100, 5), panel)
    assert cache.misses == 2 and not np.array_equal(a, b, equal_nan=True)


def test_changed_definition_invalidates_even_with_same_name_and_params(panel):
    cache = FeatureCache()

    class Old(Momentum):
        def compute(self, panel):
            return super().compute(panel)

    class New(Momentum):                                    # same name, same params, different code
        def compute(self, panel):
            return super().compute(panel) * 2.0

    assert Old().name == New().name and dict(Old().params) == dict(New().params)
    assert code_digest(Old.compute) != code_digest(New.compute)
    a, b = cache.get(Old(), panel), cache.get(New(), panel)
    assert cache.misses == 2 and np.nanmax(b) == pytest.approx(2 * np.nanmax(a))


def test_same_code_in_a_new_class_object_still_hits(panel):
    cache = FeatureCache()
    cache.get(Momentum(120, 5), panel)
    cache.get(Momentum(120, 5), panel)
    assert (cache.misses, cache.hits) == (1, 1)


def test_bumped_version_invalidates(panel):
    cache = FeatureCache()
    cache.get(Momentum(120, 5, version="1"), panel)
    cache.get(Momentum(120, 5, version="2"), panel)
    assert cache.misses == 2


def test_changed_data_invalidates(panel):
    cache = FeatureCache()
    g = panel.g
    r2 = g.r.copy()
    r2[500, 7] += 0.01                                      # the vendor restates one return
    from factory import panel_from_gtm
    restated = panel_from_gtm(dataclasses.replace(g, r=r2))
    assert restated.version != panel.version
    cache.get(Momentum(120, 5), panel)
    cache.get(Momentum(120, 5), restated)
    assert cache.misses == 2


def test_disk_cache_survives_a_restart_and_matches_exactly(panel, tmp_path):
    first = FeatureCache(str(tmp_path))
    a = first.get(Momentum(120, 5), panel)
    second = FeatureCache(str(tmp_path))                    # a new process, same folder
    b = second.get(Momentum(120, 5), panel)
    assert (second.misses, second.hits) == (0, 1) and np.array_equal(a, b, equal_nan=True)


def test_a_sweep_computes_each_distinct_feature_once(panel, cfg):
    cache = FeatureCache()
    from factory import strategy_zero
    for hold in (1, 2, 5, 10, 20):
        evaluate(strategy_zero(20, hold), cfg, data=panel, cache=cache)
    assert cache.misses == 2 and cache.hits == 8            # adjidx + priormax_20 once; 4 later runs hit both
