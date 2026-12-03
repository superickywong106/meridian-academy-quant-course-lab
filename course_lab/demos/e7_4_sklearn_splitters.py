"""E7.4 demo: draw the split before you code it, and see what scikit-learn's defaults do.

Run (needs scikit-learn; about 5 seconds once installed):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn python course_lab/demos/e7_4_sklearn_splitters.py

Part 1  draw_split(): a text timeline of any scikit-learn splitter ('=' train, 'T' test, '.' not used, e.g. a gap).
        Draw it BEFORE you trust a score.
Part 2  what the defaults do: train_test_split shuffles; KFold (what cross_val_score uses for a regressor when you pass cv=5)
        does not; TimeSeriesSplit is forward-only and has a `gap`.
Part 3  the same model, the same Ground-Truth Market rows as outputs/L1/e7/split_leak.json, scored through scikit-learn objects:
        a shuffled 5-fold versus TimeSeriesSplit(n_splits=5, gap=20). Zero predictability is built in, so only the second number is honest.
Versions are printed on the first line; results shown in the lesson were produced with the versions printed there.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import KFold, TimeSeriesSplit, check_cv, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402


def draw_split(splitter, n, title):
    """One line per fold: '=' trained on, 'T' tested on, '.' not used (a gap, or data a forward-only scheme never tests)."""
    print(f"\n{title}   (n = {n} rows, left = oldest)")
    for i, (train, test) in enumerate(splitter.split(np.arange(n))):
        line = np.full(n, ".")
        line[train] = "="
        line[test] = "T"
        print(f"  fold {i + 1}  {''.join(line)}")


print(f"scikit-learn {sklearn.__version__} | numpy {np.__version__} | pandas {pd.__version__} | python {sys.version.split()[0]}")

# ---- Part 1: the timeline ------------------------------------------------------------------------------------------
n_toy = 60
draw_split(KFold(n_splits=5, shuffle=True, random_state=0), n_toy, "KFold(5, shuffle=True): every test row has training rows on both sides, a day away")
draw_split(KFold(n_splits=5), n_toy, "KFold(5): contiguous blocks, but the model trains on the FUTURE of each block")
draw_split(TimeSeriesSplit(n_splits=5), n_toy, "TimeSeriesSplit(5): forward-only")
draw_split(TimeSeriesSplit(n_splits=5, gap=3), n_toy, "TimeSeriesSplit(5, gap=3): forward-only, with a gap = the label horizon")

# ---- Part 2: the defaults ------------------------------------------------------------------------------------------
print("\nDEFAULTS (printed by scikit-learn itself)")
a, b = train_test_split(np.arange(10), test_size=0.3, random_state=0)
print(f"  train_test_split(np.arange(10), test_size=0.3, random_state=0) -> train {a.tolist()} | test {b.tolist()}   (shuffled by default)")
print(f"  check_cv(5) for a regressor -> {check_cv(5)!r}   (what cross_val_score(model, X, y, cv=5) uses)")
print(f"  TimeSeriesSplit() -> {TimeSeriesSplit()!r}")

# ---- Part 3: the same rows as outputs/L1/e7/split_leak.json ---------------------------------------------------------------
g = gtm.generate()
m = pd.Series(g.mkt)
feat = pd.DataFrame({"vol20": m.rolling(20).std(), "mom60": m.rolling(60).sum(), "ret5": m.rolling(5).sum()})
label = m[::-1].rolling(20).sum()[::-1].shift(-1)
d = pd.concat([feat, label.rename("y")], axis=1).dropna()
X, y, n = d[["vol20", "mom60", "ret5"]].to_numpy(), d["y"].to_numpy(), len(d)
model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10))   # the scaler is fitted on the training rows only


def score(folds):
    pred = np.full(n, np.nan)
    for tr, te in folds:
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    ok = ~np.isnan(pred)
    return np.corrcoef(pred[ok], y[ok])[0, 1], 1 - ((pred[ok] - y[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum(), int(ok.sum())


rows = np.arange(n)
shuffled = [(np.setdiff1d(rows, f), f) for f in np.array_split(np.random.default_rng(3).permutation(n), 5)]
forward = list(TimeSeriesSplit(n_splits=5, gap=20).split(rows))
print("\nSAME MODEL, SAME ROWS, A MARKET WITH ZERO PREDICTABILITY BUILT IN")
for name, folds in [("shuffled 5-fold", shuffled), ("TimeSeriesSplit(n_splits=5, gap=20)", forward)]:
    c, r2, k = score(folds)
    print(f"  {name:38s} correlation {c:6.3f}   R-squared {100 * r2:6.1f}%   ({k} rows scored)")
