"""A6.3 desk trick: a retrain needs a ticket. Registry of model versions, shadow comparison, approval, promotion and rollback, in 70 lines.

Run (numpy only; Python 3.12; deterministic):
    python3 course_lab/demos/a6_3_retrain_gate.py
ILLUSTRATIVE toy: one score, weekly IC series drawn with a fixed seed. The candidate is deliberately worse than the live model after promotion so that the rollback fires.
Also prints the PSI function used by course_lab/experiments/a6_3_drift_gates.py on a toy shift.
"""
import numpy as np

rng = np.random.default_rng(3)


def psi(ref, cur, bins=10):
    e = np.quantile(ref, np.linspace(0, 1, bins + 1))
    e[0], e[-1] = min(ref.min(), cur.min()) - 1e-9, max(ref.max(), cur.max()) + 1e-9
    a = np.clip(np.histogram(ref, e)[0] / len(ref), 1e-4, None)
    b = np.clip(np.histogram(cur, e)[0] / len(cur), 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


ref = rng.standard_normal(5000)
print("PSI same distribution :", round(psi(ref, rng.standard_normal(1000)), 3))
print("PSI volatility x1.8    :", round(psi(ref, 1.8 * rng.standard_normal(1000)), 3))
print("PSI mean shifted 0.5   :", round(psi(ref, rng.standard_normal(1000) + 0.5), 3), "\n")


class ModelRegistry:
    def __init__(self):
        self.versions, self.live, self.log = {}, None, []

    def register(self, vid, card):
        missing = [k for k in ("training_window", "data_hash", "validation", "owner") if not card.get(k)]
        if missing:
            raise ValueError(f"no card, no deploy: missing {missing}")
        self.versions[vid] = card
        self.log.append(("REGISTER", vid))

    def promote(self, vid, ticket, approver, requester):
        if not ticket:
            raise PermissionError("a retrain needs a ticket")
        if approver in (None, "", requester):
            raise PermissionError("a second, different named person must approve")
        self.log.append(("PROMOTE", vid, ticket, approver, "previous=" + str(self.live)))
        self.prev, self.live = self.live, vid

    def rollback(self, reason):
        self.log.append(("ROLLBACK", self.prev, reason))
        self.live, self.prev = self.prev, None


reg = ModelRegistry()
card = lambda: dict(training_window=(130, 756), data_hash="d-toy", validation="IC 0.010", owner="research lead")
reg.register("v1", card()); reg.live = "v1"
reg.register("v2", card())
for kwargs in (dict(ticket=None, approver="risk officer", requester="research lead"), dict(ticket="T-41", approver="research lead", requester="research lead")):
    try:
        reg.promote("v2", **kwargs)
    except PermissionError as e:
        print("refused:", e)
reg.promote("v2", ticket="T-41", approver="risk officer", requester="research lead")
print("live:", reg.live, "\n")
live_ic = rng.normal(0.010, 0.06, 26)             # the old model's weekly IC over the 26 weeks after the change (shadow-scored)
new_ic = rng.normal(-0.010, 0.06, 26)
diff = new_ic - live_ic
t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
print(f"26 weeks after promotion: v2 minus v1 mean weekly IC {diff.mean():+.4f}, paired t {t:+.2f}")
if t < -1.0:                                      # the rollback rule, written before the promotion
    reg.rollback(f"paired t {t:+.2f} < -1.0 over 26 finished weeks")
print("live:", reg.live)
for row in reg.log:
    print(" ", row)
