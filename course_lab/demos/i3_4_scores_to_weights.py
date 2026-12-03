"""I3.4 demo: what turns a +1.3 into a position size. Three score-to-weight maps, a sector tilt, and a name cap that has to be applied in a loop.

Run (numpy only, under 1 s):
    python3 course_lab/demos/i3_4_scores_to_weights.py

One date, 200 names in 4 sectors, seeded scores (nothing real). Gross exposure 2.0 in every map: 1.0 long, 1.0 short.
Part A  decile | rank | z-score maps: names held, net sector bets, the weight of a name whose score is +1.3
Part B  the same scores with a sector tilt (sector 0 scores +0.5 higher): neutralise the scores first, then map
Part C  a 1.5% name cap done once (clip, rescale) versus in a loop: the single pass can break the cap again
Simulated data. Not investment advice.
"""
import numpy as np

rng = np.random.default_rng(3)
N, S = 200, 4
sector = rng.integers(0, S, N)
score = rng.standard_normal(N)
score[sector == 0] += 0.5                                         # a sector tilt hiding inside the scores


def decile(s, frac=0.1):
    k = int(len(s) * frac)
    o = np.argsort(s)
    w = np.zeros(len(s))
    w[o[-k:]], w[o[:k]] = 1.0 / k, -1.0 / k
    return w


def rank_w(s):
    r = np.argsort(np.argsort(s)) + 1.0
    w = r - r.mean()
    return 2.0 * w / np.abs(w).sum()


def z_w(s, clip=3.0):
    z = np.clip((s - s.mean()) / s.std(), -clip, clip)
    z = z - z.mean()
    return 2.0 * z / np.abs(z).sum()


def report(label, w, ref_score):
    net = np.array([w[sector == k].sum() for k in range(S)])
    j = np.argmin(np.abs(ref_score - 1.3))                        # the name whose score is closest to +1.3
    print(f"{label:<26} names held {int((np.abs(w) > 1e-12).sum()):>4} | gross {np.abs(w).sum():.2f} net {w.sum():+.2f} | largest sector bet {100 * np.abs(net).max():5.1f}% "
          f"| weight of the +1.3 name {100 * w[j]:+.2f}%")


print("Part A. one score vector, three maps (scores as built, with the sector tilt)")
for lab, w in (("decile (10% / 10%)", decile(score)), ("rank weights", rank_w(score)), ("z-score weights", z_w(score))):
    report(lab, w, (score - score.mean()) / score.std())

print("\nPart B. neutralise the scores first (subtract each sector's mean score), then map")
neutral = score.copy()
for k in range(S):
    neutral[sector == k] -= neutral[sector == k].mean()
for lab, w in (("decile, neutralised", decile(neutral)), ("rank weights, neutralised", rank_w(neutral)), ("z-score, neutralised", z_w(neutral))):
    report(lab, w, (neutral - neutral.mean()) / neutral.std())
w_after = decile(score)
for k in range(S):
    w_after[sector == k] -= w_after[sector == k].mean()          # patch the weights AFTER sizing
w_after *= 2.0 / np.abs(w_after).sum()
report("decile, patched afterwards", w_after, (score - score.mean()) / score.std())


def cap_once(w, cap):
    w = np.clip(w, -cap, cap)
    return w * 2.0 / np.abs(w).sum()                              # rescale back to gross 2.0 ... which can push a name over the cap again


def cap_loop(w, cap, gross=2.0, it=50):
    for _ in range(it):
        w = np.clip(w, -cap, cap)
        if np.abs(w).sum() >= gross - 1e-9:
            break
        free = np.abs(w) < cap - 1e-12                            # scale only the names still under the cap
        w[free] *= 1 + (gross - np.abs(w).sum()) / np.abs(w[free]).sum()
    return w


cap = 0.015
w0 = z_w(neutral, clip=3.0) * 1.0
print(f"\nPart C. name cap {100 * cap:.1f}% of capital")
for lab, w in (("uncapped", w0), ("clip once, rescale", cap_once(w0, cap)), ("clip in a loop", cap_loop(w0, cap))):
    print(f"{lab:<20} largest |weight| {100 * np.abs(w).max():.2f}% | gross {np.abs(w).sum():.2f}")
