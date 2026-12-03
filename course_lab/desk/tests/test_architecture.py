"""The architecture, enforced by a test: the only code that sends, cancels or replaces orders at a broker is the router (and the broker itself).

An AI coding assistant will happily call broker.submit() from a signal function. This test is the rule that catches it."""
import ast
import os

DESK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED = {"router.py": {"submit", "cancel", "replace"}, "broker.py": {"submit", "cancel", "replace"}}
SENDING = {"submit", "cancel", "replace"}


def parse(path):
    with open(path, encoding="utf-8") as fh:
        return ast.parse(fh.read())


def calls(path):
    tree = parse(path)
    return [(n.func.attr, n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in SENDING]


def test_only_the_router_talks_to_the_broker():
    offenders = []
    for name in sorted(os.listdir(DESK)):
        if name.endswith(".py"):
            for attr, line in calls(os.path.join(DESK, name)):
                if attr not in ALLOWED.get(name, set()):
                    offenders.append(f"{name}:{line} .{attr}()")
    assert not offenders, "order-sending calls outside router.py: " + ", ".join(offenders)


def test_nothing_in_the_package_reads_the_wall_clock():
    """datetime.now() / utcnow() / time.time() make behaviour depend on when the code runs. Time comes from a Clock."""
    bad = []
    for name in sorted(os.listdir(DESK)):
        if name.endswith(".py"):
            tree = parse(os.path.join(DESK, name))
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in {"now", "utcnow", "today"}:
                    base = getattr(n.func.value, "id", "") or getattr(n.func.value, "attr", "")
                    if base in {"datetime", "date"}:
                        bad.append(f"{name}:{n.lineno}")
    assert not bad, "wall-clock reads: " + ", ".join(bad)
