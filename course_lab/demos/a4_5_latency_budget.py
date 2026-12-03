"""A4.5 demo: a latency budget sheet. Times four stages of a toy daily job with perf_counter and prints each as a bucket, not a number,
because timings differ on every machine and every run. Run: python3 course_lab/demos/a4_5_latency_budget.py   (numpy)
Budget logic: the budget is a fraction of the signal's decay time. Momentum keeps its edge for days; reversal halves in about one day (a4_5_latency.py).
"""
import time, numpy as np
rng = np.random.default_rng(3)
def bucket(s):
    for lim, name in ((1e-3, "< 1 ms"), (1e-2, "< 10 ms"), (1e-1, "< 100 ms"), (1.0, "< 1 s"), (60.0, "< 1 min")):
        if s < lim: return name
    return ">= 1 min"
def timed(f, n=20):
    t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t))
px = rng.normal(size=(500, 130))
stages = {"signal (rank 500 names)": lambda: np.argsort(np.argsort(px[:, -1] - px[:, 0])),
          "orders (diff targets vs positions)": lambda: np.rint(rng.normal(size=500) * 100) - np.rint(rng.normal(size=500) * 100),
          "risk checks (500 limit tests)": lambda: [abs(q) < 5000 for q in rng.normal(size=500) * 1000],
          "serialise 500 orders": lambda: ",".join(f"S{i:05d}:{i % 7 - 3}" for i in range(500))}
budget = {"signal (rank 500 names)": 60.0, "orders (diff targets vs positions)": 1.0, "risk checks (500 limit tests)": 1.0, "serialise 500 orders": 1.0}   # seconds, for a daily book
print(f"{'stage':38s} {'budget':>10s}  measured")
for k, f in stages.items():
    m = timed(f)
    print(f"{k:38s} {bucket(budget[k]):>10s}  {bucket(m)}   {'within' if m < budget[k] else 'OVER'}")
