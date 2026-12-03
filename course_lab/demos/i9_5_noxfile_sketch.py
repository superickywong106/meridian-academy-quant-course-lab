# SKETCH. NOT RUN: nox is not installed in the course container (R1 section 1: nox/tox are optional test-matrix runners; pytest + uv is enough for a small desk).
# This is what the two-leg pandas matrix of i9_5_canary_demo.py Part 3 looks like as a noxfile. Check the current nox documentation before you rely on the API.
import nox


@nox.session(python="3.12")
@nox.parametrize("pandas", ["2.2.3", "3.0.5"])
def gates(session, pandas):
    session.install("numpy==<PIN-THE-NUMPY-OF-THAT-ERA>", f"pandas=={pandas}", "pytest")
    session.run("pytest", "-q", "-W", "error", "tests/")
