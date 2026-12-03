"""E4.1 demo: the tail-count test. Count the days beyond k sigma, then compare a bell curve with a fat-tailed model.

Run (numpy + pandas + SciPy; about 4 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy \
        python course_lab/demos/e4_1_tail_count.py

Input: the Ground-Truth Market's daily return (g.mkt), seed 3, evaluation years Y01-Y12 = 3,024 days.
Tested with Python 3.12.3, numpy 2.5.4, pandas 3.0.5, scipy 1.18.1. The synthetic market has PLANTED fat tails
(Student-t shocks with 4 degrees of freedom, volatility clustering, one crash); this is not a statement about real markets.
"""
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


# ---------------------------------------------------------------- the code on screen
def tail_table(r, ks=(2, 3, 4, 5)):
    """Days that fell more than k sigma: what happened, what a bell curve expects, what a Student-t expects."""
    sd = r.std()                                            # one volatility number
    df, loc, scale = stats.t.fit(r)                         # a fat-tailed model fitted to the same days
    print(f"fitted Student-t degrees of freedom: {df:.2f}   (a normal has infinity; below ~6 is very fat)")
    print(" k   actual   normal   student-t")
    for k in ks:
        actual = int((r < -k * sd).sum())                   # count the days
        normal = len(r) * stats.norm.sf(k)                  # bell-curve expectation
        fat = len(r) * stats.t.cdf(-k * sd, df, loc, scale)
        print(f"{k:>2}   {actual:>6}   {normal:>6.3f}   {fat:>9.2f}")
    return sd, (df, loc, scale)


def risk_header(r, sd):
    """The one-line habit: never print a volatility without the worst day beside it."""
    return (f"vol {sd * np.sqrt(252):.1%} | worst day {r.min():.2%} = {r.min() / sd:.1f} sigma"
            f" | days < -4 sigma: {int((r < -4 * sd).sum())} (normal expects {len(r) * stats.norm.sf(4):.2f})")
# ---------------------------------------------------------------- end of the code on screen


def main():
    import gtm
    r = gtm.generate().mkt[252:]
    sd, (df, loc, scale) = tail_table(r)
    print(risk_header(r, sd))
    z = r.min() / sd
    p_normal = stats.norm.cdf(z)
    p_fat = stats.t.cdf(r.min(), df, loc, scale)
    print(f"\nthe worst day, {z:.1f} sigma:")
    print(f"  bell curve: probability per day {p_normal:.1e} -> one such day every {1 / p_normal / 252:.1e} years")
    print(f"  Student-t : probability per day {p_fat:.1e} -> one such day every {1 / p_fat / 252:.0f} years  (we saw one in 12)")
    print(f"excess kurtosis of the daily returns: {stats.kurtosis(r):.1f} (a normal is 0)")


if __name__ == "__main__":
    main()
