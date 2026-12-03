"""A4.1 demo: implementation shortfall and a P&L attribution that ties to the broker, on three made-up fills.
Run: python3 course_lab/demos/a4_1_shortfall_in_30_lines.py   (standard library only; deterministic; ILLUSTRATIVE inputs, not market data)
Identity: broker P&L = PAPER - not_filled - (delay + timing + spread);  PAPER = P&L if every share we meant to trade had traded at the decision price.
"""
# name: (start shares, intended, filled, decision px D (prev close), open O, mid at fill M, fill px, close C1)
book = {"AAA": (1000, 500, 500, 50.00, 50.20, 50.30, 50.38, 50.90),     # buy 500, filled in full
        "BBB": (-800, -300, -200, 20.00, 19.90, 19.85, 19.83, 19.60),    # sell 300, only 200 filled
        "CCC": (0, 400, 400, 80.00, 80.00, 80.10, 80.18, 80.40)}         # buy 400, filled
paper = broker = nf = delay = timing = spread = 0.0
for s, (p0, intended, filled, D, O, M, px, C1) in book.items():
    sgn = 1 if filled > 0 else -1
    paper += (p0 + intended) * (C1 - D)                      # the book we meant, close to close
    broker += p0 * (C1 - D) + filled * (C1 - px)             # what the broker's statement shows
    nf += (intended - filled) * (C1 - D)                     # the move on shares we did not trade
    delay += filled * (O - D); timing += filled * (M - O); spread += filled * (px - M)
print(f"paper P&L        {paper:10.2f}")
print(f"not filled       {-nf:10.2f}")
print(f"delay            {-delay:10.2f}   (decision close -> open)")
print(f"timing           {-timing:10.2f}   (open -> fill)")
print(f"spread           {-spread:10.2f}   (mid -> fill price)")
resid = broker - (paper - nf - delay - timing - spread)
print(f"broker P&L       {broker:10.2f}")
print(f"residual         {resid:10.2f}   <- a residual that is not zero is a bug until proven otherwise")
assert abs(resid) < 1e-9
