"""A8.4 demo: the bus-factor map, the seven-day fire drill, the leaver check and a personal-trading pre-clearance check. NOT LEGAL ADVICE.

Run:  python3 course_lab/demos/a8_4_team_hygiene.py        (python3 standard library; instant; deterministic; fixed clock 2026-11-04)
Everything here is ILLUSTRATIVE house design with synthetic people (roles, not names) and synthetic symbols. The limits in POLICY (one trading day of validity,
a 30-day minimum hold, a 3-day blackout after desk orders) are placeholders: your counsel and your regulator set the real ones. No firm is named.
Part A  who can run each duty (bus factor) and what breaks if the founder is away for 7 days
Part B  joiner / mover / leaver: the leaver check lists every grant to revoke and every shared secret to rotate
Part C  personal trading: pre-clearance requests checked against the restricted list, the validity window, the holding period and the blackout
"""
from datetime import date, timedelta

TODAY = date(2026, 11, 4)
ABSENT = (date(2026, 11, 5), date(2026, 11, 11))
# duty, cadence, next due, people who can run it today (trained AND with access)
DUTIES = [("pre-open checklist", "daily", None, ["founder", "ops_contractor"]), ("end-of-day reconciliation", "daily", None, ["founder"]),
          ("arm / disarm kill switch", "daily", None, ["founder"]), ("weekly review", "weekly", date(2026, 11, 9), ["founder", "analyst"]),
          ("broker API key rotation", "quarterly", date(2026, 11, 9), ["founder"]), ("data-vendor renewal", "annual", date(2026, 11, 10), ["founder"]),
          ("restart production after a crash", "on demand", None, ["founder"]), ("registry anchor print and verify", "weekly", date(2026, 11, 9), ["founder", "analyst"]),
          ("monthly promotion committee", "monthly", date(2026, 11, 30), ["founder", "analyst"])]


def due_in_window(cadence, nxt):
    days = [ABSENT[0] + timedelta(d) for d in range((ABSENT[1] - ABSENT[0]).days + 1)]
    if cadence == "daily":
        return [d for d in days if d.weekday() < 5]
    if cadence == "on demand":
        return ["any day"]
    return [nxt] if nxt and ABSENT[0] <= nxt <= ABSENT[1] else []


def part_a():
    print("PART A  bus-factor map (people who can run the duty today) and a 7-day fire drill: the founder is unavailable 5-11 Nov 2026")
    fails = 0
    for duty, cad, nxt, who in DUTIES:
        due = due_in_window(cad, nxt)
        cover = [w for w in who if w != "founder"]
        status = "-" if not due else ("covered by " + cover[0] if cover else "FAILS: nobody else can run it")
        fails += bool(due and not cover)
        print(f"   {duty:<34} {cad:<10} bus factor {len(who)}{'  <-- 1' if len(who) < 2 else '    '}  due in window: {len(due) or 'no':<3} {status}")
    print(f"   {fails} duties would fail inside the window; {sum(len(w) < 2 for *_, w in DUTIES)} of {len(DUTIES)} have a bus factor of 1")


def part_b():
    print("\nPART B  leaver check: the analyst leaves on 6 Nov 2026")
    grants = {"repo write": "personal", "registry write": "personal", "data vendor login": "personal", "broker read-only API key": "SHARED", "ops dashboard": "personal", "cloud console": "personal"}
    revoked = {"repo write", "ops dashboard"}
    for g, kind in grants.items():
        todo = []
        if g not in revoked:
            todo.append("revoke")
        if kind == "SHARED":
            todo.append("ROTATE the secret (the leaver knew it)")
        print(f"   {g:<28} {kind:<9} {'ok' if not todo else ' + '.join(todo)}")
    open_items = [g for g in grants if g not in revoked or grants[g] == "SHARED"]
    print(f"   leaver status: {'NOT CLOSED' if open_items else 'closed'}; {len(open_items)} grants still open: {', '.join(open_items)}")


POLICY = {"preclear_valid_trading_days": 1, "min_hold_days": 30, "blackout_days_after_desk_order": 3}
RESTRICTED = {"S0101", "S0207"}                 # names the desk holds or has in its pipeline (synthetic ids)
DESK_ORDERS = {"S0333": date(2026, 11, 2)}      # symbol -> last desk order date


def trading_days_between(a, b):
    n, d = 0, a
    while d < b:
        d += timedelta(1)
        n += d.weekday() < 5
    return n


def check(req):
    why = []
    if req["symbol"] in RESTRICTED:
        why.append("on the restricted list")
    last = DESK_ORDERS.get(req["symbol"])
    if last and (req["trade_date"] - last).days <= POLICY["blackout_days_after_desk_order"]:
        why.append(f"desk traded it {(req['trade_date'] - last).days} days ago (blackout {POLICY['blackout_days_after_desk_order']})")
    if req.get("cleared_on") is None:
        why.append("no pre-clearance")
    elif trading_days_between(req["cleared_on"], req["trade_date"]) > POLICY["preclear_valid_trading_days"]:
        why.append("pre-clearance expired")
    if req["side"] == "sell" and req.get("bought_on") and (req["trade_date"] - req["bought_on"]).days < POLICY["min_hold_days"]:
        why.append(f"held {(req['trade_date'] - req['bought_on']).days} days (minimum {POLICY['min_hold_days']})")
    return why


def part_c():
    print("\nPART C  personal-trading pre-clearance (placeholder limits, not legal advice)")
    reqs = [dict(who="analyst", symbol="S0555", side="buy", trade_date=date(2026, 11, 5), cleared_on=date(2026, 11, 4)),
            dict(who="founder", symbol="S0101", side="buy", trade_date=date(2026, 11, 5), cleared_on=date(2026, 11, 4)),
            dict(who="analyst", symbol="S0333", side="buy", trade_date=date(2026, 11, 5), cleared_on=date(2026, 11, 4)),
            dict(who="analyst", symbol="S0444", side="buy", trade_date=date(2026, 11, 9), cleared_on=date(2026, 11, 4)),
            dict(who="ops_contractor", symbol="S0666", side="sell", trade_date=date(2026, 11, 5), cleared_on=date(2026, 11, 4), bought_on=date(2026, 10, 20)),
            dict(who="founder", symbol="S0777", side="buy", trade_date=date(2026, 11, 5), cleared_on=None)]
    for r in reqs:
        why = check(r)
        print(f"   {r['who']:<15} {r['side']:<4} {r['symbol']}  {'APPROVED' if not why else 'DENIED: ' + '; '.join(why)}")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
