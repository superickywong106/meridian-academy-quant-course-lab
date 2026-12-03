"""A7.4 demo: an optimiser reports the risk its own covariance matrix predicts; the true risk is higher. Then the monthly predicted-vs-realised log.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/a7_4_pred_vs_realised.py
Part 1 [ILLUSTRATIVE simulation, R3 section 6.4 A]: true world one-factor (betas U(0.6, 1.4), market vol 16%, specific vol U(10%, 25%)); sample covariance from T
i.i.d. normal observations; fully invested minimum-variance weights; realised vol / predicted vol under the TRUE covariance, averaged over 100 trials (seed 3).
Part 2: the log. predicted vs realised monthly vol, ratio, flag when the ratio exceeds 1.25 (a DESIGN threshold, not a standard).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # small matrices: one thread is faster and deterministic
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

rng = np.random.default_rng(3)


def ratio(n, t, trials=100):
    beta, spec = rng.uniform(0.6, 1.4, n), rng.uniform(0.10, 0.25, n)
    C = np.outer(beta, beta) * 0.16 ** 2 + np.diag(spec ** 2)
    L = np.linalg.cholesky(C)
    out = []
    for _ in range(trials):
        x = rng.standard_normal((t, n)) @ L.T
        S = np.cov(x.T)
        w = np.linalg.solve(S, np.ones(n))
        w /= w.sum()
        out.append(np.sqrt(w @ C @ w) / np.sqrt(w @ S @ w))
    return float(np.mean(out))


print("Part 1  minimum-variance on a sample covariance: realised / predicted volatility")
for n, t in ((30, 60), (30, 250), (100, 120), (100, 500)):
    print(f"  {n:>3} assets, {t:>3} observations (N/T = {n / t:4.2f}):  {ratio(n, t):4.2f}")


def log_row(month, predicted_vol, realised_vol, flag=1.25):
    r = realised_vol / predicted_vol
    return f"  {month}  predicted {predicted_vol:5.2%}  realised {realised_vol:5.2%}  ratio {r:4.2f}  {'REVIEW' if r > flag else 'ok'}"


print("Part 2  the log (ILLUSTRATIVE numbers)")
for row in (("2026-07", 0.060, 0.058), ("2026-08", 0.060, 0.071), ("2026-09", 0.058, 0.084)):
    print(log_row(*row))
