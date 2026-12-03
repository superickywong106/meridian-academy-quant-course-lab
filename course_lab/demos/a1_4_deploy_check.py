"""A1.4: the deploy check that exits non-zero. One of eight hosts runs the old release.

Run:   python3 course_lab/demos/a1_4_deploy_check.py ; echo "exit code $?"        (python 3.12, standard library only; instant)

Illustrative: the 'release' is a string and the hosts are a dictionary. In real life the digest comes from each host's deployed files, collected
by a script that is not the deploy script. The point is the shape: compare every host to the release, print who differs, exit 1 so a pipeline stops.
(Knight Capital, SEC order 34-70694: one of eight servers did not get the new code, no second person reviewed the deployment, no written procedure required one.)
"""
import hashlib
import sys


def digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def main() -> int:
    release = digest("order_router v2: no Power Peg")
    hosts = {f"server-{i}": release for i in range(1, 9)}
    hosts["server-8"] = digest("order_router v1: Power Peg still here")          # one of eight missed the copy
    bad = sorted(h for h, d in hosts.items() if d != release)
    print(f"{len(hosts) - len(bad)} of {len(hosts)} hosts run release {release}; mismatched: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
