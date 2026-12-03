"""A5.1 demo: plot-free version of the desk trick. Rolling 504-day net Sharpe of the live candidate against the two haircut lines.

Run:  python3 course_lab/demos/a5_1_haircut_monitor.py     (python3, numpy + pandas; <1 s; needs a5_1_decay_detect.py outputs)
The lines are the McLean-Pontiff haircuts [FACT-TBC] applied as ARITHMETIC (R3 4.3): baseline * 0.74 and baseline * 0.42. They are a prior, not a test.
Scenario columns are the SIMULATED EXTENSION of A5.1 (planted decay after day 1764); the monitor does not know which one it is in.
"""
import os
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a5")
p = pd.read_csv(os.path.join(OUT, "decay_path_seed3.csv"))
h = pd.read_csv(os.path.join(OUT, "decay_haircut_lines.csv")).set_index("factor").sharpe
hi, lo = h[0.74], h[0.42]
print(f"baseline {h[1.0]:.2f} | line 0.74 -> {hi:.2f} | line 0.42 -> {lo:.2f}   (day 1764 = illustrative publication date)")
print(f"{'year':>4} {'null':>7} {'halve':>7} {'dies':>7}   band (null / halve / dies)")
for yr in range(5, 13):
    r = p[(p.day >= yr * 252 + 231) & (p.day <= yr * 252 + 251)].iloc[-1]
    band = lambda x: "above 0.74" if x >= hi else ("0.74..0.42" if x >= lo else "below 0.42")  # noqa: E731
    vals = [r.roll_sharpe504_null, r.roll_sharpe504_halve, r.roll_sharpe504_dies]
    print(f"Y{yr:02d} {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f}   {band(vals[0])} / {band(vals[1])} / {band(vals[2])}")
