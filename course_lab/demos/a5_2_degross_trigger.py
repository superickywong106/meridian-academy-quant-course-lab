"""A5.2 demo: the de-gross trigger written in advance, on a crowding proxy (not on P&L).

Run:  python3 course_lab/demos/a5_2_degross_trigger.py     (python3, numpy + pandas; <1 s; needs a5_2_crowding.py outputs)
Proxy: participation multiple = (own AUM + crowd AUM) / own AUM, i.e. how many times bigger the flow in our names is than our own flow (co-impact, R3 2.1 #7).
Rule (ILLUSTRATIVE house numbers, written BEFORE looking): if break-even own AUM < 3x our AUM -> cut gross to 50% the next morning.
The crowd AUM is an INPUT here: in real life you estimate it from short interest, 13F-type data and comomentum, and you will be wrong.
"""
import os
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a5")
t = pd.read_csv(os.path.join(OUT, "crowd_coimpact.csv"))
RULE_MULT = 3.0
print("TRIGGER  cut gross to 50% if break-even own AUM < 3.0 x own AUM        (own AUM US$50m, synthetic)")
print(f"{'crowd $m':>8} {'part. x':>8} {'net Sharpe':>10} {'break-even own $m':>18}  action")
for _, r in t.iterrows():
    act = "CUT GROSS TO 50%" if r.break_even_own_aum_musd < RULE_MULT * r.own_aum_musd else "hold"
    print(f"{r.crowd_aum_musd:8.0f} {r.participation_multiple:8.1f} {r.net_sharpe:10.2f} {r.break_even_own_aum_musd:18.1f}  {act}")
