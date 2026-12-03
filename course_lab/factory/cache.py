"""FeatureCache: compute a feature once, reuse it safely, and never serve a stale one.

Key = (feature name, feature version, hash of the compute() bytecode, params, data version).
Change any one of them and the key changes, so the old entry is simply never asked for again:
    params change      -> new key        (mom 120/5 vs 100/5)
    data change        -> new key        (a vendor restated a return)
    definition change  -> new key        (someone edited compute(), even by one character)
    helper change      -> bump `version` (the bytecode hash cannot see the helpers compute() calls)

Cached arrays are read-only. An in-place edit (`x *= 2`) on a cached feature raises instead of quietly poisoning
every later run. Optional on-disk copies (.npy) survive restarts; the key is in the file name.
"""
from __future__ import annotations

import hashlib
import os
import tempfile

import numpy as np

from .config import canonical_json, sha12
from .contracts import ContractError, Feature, Panel


def code_digest(fn) -> str:
    """Hash of a function's bytecode, names and constants (recursing into nested code). Line numbers are not included."""
    code = getattr(fn, "__code__", None)
    if code is None:
        raise TypeError(f"{fn!r} has no code object")
    h = hashlib.sha256()

    def walk(c):
        h.update(c.co_code)
        h.update(repr(c.co_names).encode())
        h.update(repr(c.co_varnames).encode())
        for k in c.co_consts:
            if hasattr(k, "co_code"):
                walk(k)
            elif isinstance(k, frozenset):
                h.update(repr(sorted(map(repr, k))).encode())
            else:
                h.update(repr(k).encode())

    walk(code)
    return h.hexdigest()[:12]


class FeatureCache:
    def __init__(self, directory: str | None = None):
        self.directory = directory
        self._mem: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        if directory:
            os.makedirs(directory, exist_ok=True)

    def key(self, feature: Feature, panel: Panel) -> str:
        parts = {"name": feature.name, "version": feature.version, "code": code_digest(type(feature).compute),
                 "params": dict(feature.params), "data": panel.version}
        return sha12(canonical_json(parts))

    def get(self, feature: Feature, panel: Panel) -> np.ndarray:
        k = self.key(feature, panel)
        if k in self._mem:
            self.hits += 1
            return self._mem[k]
        path = os.path.join(self.directory, f"{k}.npy") if self.directory else None
        if path and os.path.exists(path):
            arr = np.load(path)
            self.hits += 1
        else:
            arr = np.asarray(feature.compute(panel))
            if arr.shape != panel.shape or not np.issubdtype(arr.dtype, np.floating):
                raise ContractError(f"feature {feature.name}: expected a float array of shape {panel.shape}, got {arr.dtype} {arr.shape}")
            arr = arr.copy()
            self.misses += 1
            if path:
                fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
                with os.fdopen(fd, "wb") as f:
                    np.save(f, arr)
                os.replace(tmp, path)
        arr.setflags(write=False)
        self._mem[k] = arr
        return arr
