"""A7.2 demo: three unit mistakes that make a square-root impact model wrong by 3x to 16x, and the guard that catches them; then the quote.

Run (Python 3.12, standard library only):
    python3 course_lab/demos/a7_2_impact_units.py
Impact of one order = Y x sigma_daily x sqrt(order / ADV)   (Toth et al. 2011; R3 section 2.1). ILLUSTRATIVE inputs: sigma_daily 2%, order 10% of ADV, Y 0.5.
The validity window of the law is about 0.1% to 10% of daily volume (Bucci et al. 2019; R3 2.1 #3).
Part 2: 'quote the smallest of three capacities' with the live-book numbers recorded in course_lab/outputs/L3/a7/imp_capacities.csv (base, Y = 0.5).
"""
import csv
import os

Y, SIGMA_D, Q = 0.5, 0.02, 0.10


def impact_bps(y, sigma_daily, q_fraction):
    if not (0 < sigma_daily < 0.2):
        raise ValueError(f"sigma_daily {sigma_daily} looks annual or in percent")
    if not (0 < q_fraction <= 1):
        raise ValueError(f"order/ADV {q_fraction} looks like a percent, not a fraction")
    window = "" if 0.001 <= q_fraction <= 0.10 else "  (OUTSIDE the 0.1%-10% window: an extrapolation)"
    return y * sigma_daily * q_fraction ** 0.5 * 1e4, window


print("Part 1  one order, three ways")
ok, w = impact_bps(Y, SIGMA_D, Q)
print(f"  correct (daily sigma 2%, q = 0.10)           : {ok:7.1f} bps{w}")
print(f"  sigma annual 32% used by mistake             : {Y * 0.32 * Q ** 0.5 * 1e4:7.1f} bps   ({0.32 / SIGMA_D:.0f}x too high)")
print(f"  q = 10 (percent) used as a fraction          : {Y * SIGMA_D * 10 ** 0.5 * 1e4:7.1f} bps   ({(10 / Q) ** 0.5:.1f}x too high)")
print(f"  q = 0.20, outside the window                 : {impact_bps(Y, SIGMA_D, 0.20)[0]:7.1f} bps{impact_bps(Y, SIGMA_D, 0.20)[1]}")
for bad in ((Y, 0.32, Q), (Y, SIGMA_D, 10)):
    try:
        impact_bps(*bad)
    except ValueError as e:
        print(f"  guard raises: {e}")

print("Part 2  quote the smallest of three capacities (live candidate, synthetic US$ m, Y = 0.5, base)")
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a7", "imp_capacities.csv")
with open(path) as fh:
    for row in csv.DictReader(fh):
        if row["book"].startswith("live") and row["y"] == "0.5" and row["scenario"] == "base":
            be, dm, we = float(row["break_even_musd"]), float(row["dollar_max_musd"]), float(row["window_edge_musd"])
            print(f"  break-even {be:7.1f}   dollar-max {dm:7.1f}   window edge {we:6.1f}   -> quote {min(be, dm, we):.1f}")
