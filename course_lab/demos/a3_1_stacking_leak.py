"""A3.1 demo (AI CODING ASSISTANT segment): 'stack my models' on a time series.

    uv run --no-project --python 3.12 --with numpy --with scikit-learn python course_lab/demos/a3_1_stacking_leak.py

Three base models (ridge on lags 1-5, ridge on lags 1-20, ridge on lags 1-60) predict the next return of a series that is PURE NOISE (seeded). A stacker on top should find
nothing. Four ways to build it (on pure noise every score is near zero, so this demo shows the PROCEDURE, not a leak):
  1. StackingRegressor with its default cv=5 (each fold's base models are fitted on the OTHER folds, future included)
  2. the same with shuffled folds
  3. cv=TimeSeriesSplit(5): scikit-learn refuses, because the splits are not a partition
  4. the honest way: expanding-window out-of-fold predictions made by hand, then the stacker is scored on later data only
Also printed: the correlation of the three base models' predictions (the cosplay).
Simulated data (seeded noise). Not investment advice.
"""
import numpy as np
import sklearn
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold, TimeSeriesSplit

rng = np.random.default_rng(5)
n = 3000
r = rng.standard_t(4, n) * 0.01                      # no predictability by construction


def lags(r, k):
    X = np.column_stack([np.roll(r, i) for i in range(1, k + 1)])
    return X


Xs = {k: lags(r, k) for k in (5, 20, 60)}
y = r
valid = np.arange(60, n)
X_all = np.column_stack([Xs[60]])                  # the 60 lags contain the 5 and 20 lag sets as column prefixes


def make(cols):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    return make_pipeline(ColumnTransformer([("c", "passthrough", list(range(cols)))]), Ridge(alpha=1.0))


base = [("r5", make(5)), ("r20", make(20)), ("r60", make(60))]
X, yv = X_all[valid], y[valid]
split = 2000
Xtr, ytr, Xte, yte = X[:split], yv[:split], X[split:], yv[split:]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}")
for name, cv in (("1 default cv=5 (in-order folds)", 5), ("2 shuffled folds", KFold(5, shuffle=True, random_state=0))):
    st = StackingRegressor(base, final_estimator=LinearRegression(), cv=cv).fit(Xtr, ytr)
    print(f"  {name:36s} correlation with the NEXT return: in-sample {corr(st.predict(Xtr), ytr):+.3f}   later data {corr(st.predict(Xte), yte):+.3f}")
try:
    StackingRegressor(base, final_estimator=LinearRegression(), cv=TimeSeriesSplit(5)).fit(Xtr, ytr)
    print("  3 TimeSeriesSplit: accepted")
except Exception as e:
    print(f"  3 TimeSeriesSplit(5): {type(e).__name__}: {str(e)[:95]}")

# 4 by hand: expanding-window out-of-fold predictions, blocks of 400
oof = np.full((split, 3), np.nan)
for start in range(400, split, 400):
    for j, (_, m) in enumerate(base):
        mm = make([5, 20, 60][j])
        mm.fit(Xtr[:start], ytr[:start])
        oof[start:start + 400, j] = mm.predict(Xtr[start:start + 400])
ok = ~np.isnan(oof).any(axis=1)
final = LinearRegression().fit(oof[ok], ytr[ok])
test_base = np.column_stack([make([5, 20, 60][j]).fit(Xtr, ytr).predict(Xte) for j in range(3)])
print(f"  4 expanding-window out-of-fold, by hand: later data {corr(final.predict(test_base), yte):+.3f}")
print(f"  base-model prediction correlations on later data: r5-r20 {corr(test_base[:,0], test_base[:,1]):.2f}, r20-r60 {corr(test_base[:,1], test_base[:,2]):.2f}, r5-r60 {corr(test_base[:,0], test_base[:,2]):.2f}")
