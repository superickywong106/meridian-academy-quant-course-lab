"""A9.1 demo: the fee and expense waterfall in 40 lines, and what a high-water mark does to a down-then-up path.

Run (numpy only; under a second):
    python3 course_lab/demos/a9_1_fee_waterfall.py

Everything here is [ILLUSTRATIVE] or [MATH]. The fee rates, the hurdle and the fixed expense are teaching inputs, NOT real fee data: replace them with the terms
in your own documents. Not legal, tax or regulatory advice. The toy path is four invented annual returns, not simulated market data.
The same function is imported by course_lab/experiments/a9_1_waterfall.py, which runs it on the desk's simulated returns.
"""


# ---------------------------------------------------------------- the code on screen
def investor_net(returns, ppy, aum0, mgmt=0.0, perf=0.0, hurdle=0.0, hwm=True, fixed_exp=0.0):
    """Gross -> net. `returns` are periodic returns after trading costs. Fees accrue each period; the performance fee is paid once a year."""
    nav, peak, year_start = aum0, aum0, aum0
    t = {"gross_profit": 0.0, "expenses": 0.0, "mgmt_fee": 0.0, "perf_fee": 0.0}
    for i, r in enumerate(returns, 1):
        t["mgmt_fee"] += (m := mgmt / ppy * nav)                      # management fee: on the NAV at the start of the period
        t["expenses"] += (e := fixed_exp / ppy)                        # fixed fund expenses: admin, audit, legal (dollars, not a rate)
        t["gross_profit"] += (g := nav * r)
        nav += g - m - e
        if i % ppy == 0:                                               # year end: crystallise the performance fee
            bar = max(peak, year_start * (1 + hurdle)) if hwm else year_start * (1 + hurdle)   # ◀ the high-water mark and the hurdle
            fee = perf * max(0.0, nav - bar)
            nav -= fee
            t["perf_fee"] += fee
            peak, year_start = max(peak, nav), nav
    t["end_nav"] = nav
    t["investor_profit"] = nav - aum0
    return t
# ---------------------------------------------------------------- end of the code on screen


def main():
    path = [0.20, -0.15, 0.10, 0.15]                                   # [ILLUSTRATIVE] four annual returns: up, down, up, up
    print("toy path (annual, after trading costs):", path, "| start 100 | performance fee 20% | no management fee")
    print(f"{'rule':<26}{'perf fees paid':>15}{'investor end NAV':>18}")
    for name, kw in [("no high-water mark", dict(hwm=False)), ("high-water mark", dict(hwm=True)),
                     ("high-water mark + 3% hurdle", dict(hwm=True, hurdle=0.03))]:
        r = investor_net(path, 1, 100.0, perf=0.20, **kw)
        print(f"{name:<26}{r['perf_fee']:>15.2f}{r['end_nav']:>18.2f}")
    r = investor_net(path, 1, 100.0)
    print(f"{'no fees at all':<26}{0.0:>15.2f}{r['end_nav']:>18.2f}")


if __name__ == "__main__":
    main()
