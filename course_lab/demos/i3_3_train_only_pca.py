"""I3.3 demo: fit on the training rows only, freeze, then transform. And the one 'fit on everything' habit that really leaks.

Run (Python 3.12 with scikit-learn; about 20 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn \
        python course_lab/demos/i3_3_train_only_pca.py

Everything is seeded noise (nothing real): 40 feature columns and a label that none of them can predict.
Part A  a Pipeline(StandardScaler, PCA) fitted on train: the fitted numbers are frozen; the test rows never touch them
Part B  fitting the PCA on train + test changes the components a little, and the out-of-sample correlation not at all (it never sees a label)
Part C  selecting the 8 'best' features by correlation with the label: honest (train rows) versus on all rows, 40 seeds
Simulated data. Not investment advice.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_TRAIN, N_TEST, P, K = 3000, 3000, 40, 8


def oos_corr(pred, y):
    return float(np.corrcoef(pred, y)[0, 1])


def top_k(X, y, k=K):
    Xc, yc = X - X.mean(0), y - y.mean()
    c = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum()))
    return np.argsort(-np.abs(c))[:k]


rng = np.random.default_rng(3)
common = rng.standard_normal((N_TRAIN + N_TEST, 5)) @ rng.standard_normal((5, P))            # five hidden drivers shared by the columns
X = common + rng.standard_normal((N_TRAIN + N_TEST, P))
y = rng.standard_normal(N_TRAIN + N_TEST)
Xtr, Xte, ytr, yte = X[:N_TRAIN], X[N_TRAIN:], y[:N_TRAIN], y[N_TRAIN:]

pipe = make_pipeline(StandardScaler(), PCA(n_components=K, svd_solver="full"), Ridge(alpha=1000.0))
pipe.fit(Xtr, ytr)                                                                              # <- every fitted number comes from the training rows
pca = pipe.named_steps["pca"]
print("Part A. fitted on", N_TRAIN, "training rows; the scaler holds", pipe.named_steps["standardscaler"].mean_.size, "means and", pipe.named_steps["standardscaler"].scale_.size,
      "stds; the PCA holds", pca.components_.size, "loadings")
before = pca.components_.copy()
_ = pipe.predict(Xte)                                                                            # predicting on test rows changes nothing that was fitted
print("   components unchanged after predict():", bool((before == pca.components_).all()))

pca_all = make_pipeline(StandardScaler(), PCA(n_components=K, svd_solver="full")).fit(X)         # the habit: 'just for dimensionality reduction'
cos = [abs(float(pca.components_[k] @ pca_all.named_steps["pca"].components_[k])) for k in range(K)]
ridge_a = Ridge(alpha=1000.0).fit(pipe[:-1].transform(Xtr), ytr)
ridge_b = Ridge(alpha=1000.0).fit(pca_all.transform(Xtr), ytr)
print("\nPart B. train-only PCA vs PCA fitted on train + test")
print("   |cosine| between the two sets of loadings:", np.round(cos, 3).tolist())
print("   out-of-sample correlation, train-only:", round(oos_corr(ridge_a.predict(pipe[:-1].transform(Xte)), yte), 4),
      "| full-sample:", round(oos_corr(ridge_b.predict(pca_all.transform(Xte)), yte), 4))

honest, leaky = [], []
for s in range(40):
    r = np.random.default_rng(100 + s)
    Xn, yn = r.standard_normal((N_TRAIN + N_TEST, P)), r.standard_normal(N_TRAIN + N_TEST)
    for rows, store in ((slice(0, N_TRAIN), honest), (slice(0, None), leaky)):
        cols = top_k(Xn[rows], yn[rows])
        m = Ridge(alpha=1000.0).fit(Xn[:N_TRAIN][:, cols], yn[:N_TRAIN])
        store.append(oos_corr(m.predict(Xn[N_TRAIN:][:, cols]), yn[N_TRAIN:]))
print("\nPart C. 40 seeds of pure noise: select 8 features by |correlation with the label|, fit on train, score on test")
print(f"   selected on the training rows : mean out-of-sample correlation {np.mean(honest):+.4f}")
print(f"   selected on ALL rows          : mean out-of-sample correlation {np.mean(leaky):+.4f}  (positive in {sum(v > 0 for v in leaky)} of 40 seeds)")
