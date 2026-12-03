"""E2.2 desk trick: put receipts on every as-of join. Keep the right-hand timestamp and assert on it.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_2_checked_asof.py

Same synthetic earnings table as e2_2_asof_direction.py. The helper fails loudly if the join
(1) changed the number of rows, (2) attached anything not yet public at the decision time, or (3) attached data older than max_age.
"""
import pandas as pd

NY = "America/New_York"
decisions = pd.DataFrame({"decision_time": pd.bdate_range("2024-02-13", "2024-02-20", tz=NY) + pd.Timedelta(hours=16)})
eps = pd.DataFrame({
    "known_at": pd.to_datetime(["2023-11-02 16:30", "2024-02-15 16:30", "2024-05-02 16:30"]).tz_localize(NY),
    "eps": [0.90, 1.20, 0.80],
})


def checked_asof(left, right, direction="backward", max_age="120D"):
    out = pd.merge_asof(left, right, left_on="decision_time", right_on="known_at", direction=direction)
    unmatched = out["known_at"].isna()
    not_future = unmatched | (out["known_at"] <= out["decision_time"])                             # receipt 1
    fresh = unmatched | (out["decision_time"] - out["known_at"] <= pd.Timedelta(max_age))          # receipt 2
    assert len(out) == len(left), f"rows changed: {len(left)} -> {len(out)}"                        # receipt 3
    assert not_future.all(), f"{int((~not_future).sum())} of {len(out)} rows saw the future"
    assert fresh.all(), f"{int((~fresh).sum())} rows are older than {max_age}"
    return out


print("backward:", checked_asof(decisions, eps)["eps"].tolist())
for kwargs in [{"direction": "forward"}, {"max_age": "100D"}]:
    try:
        checked_asof(decisions, eps, **kwargs)
    except AssertionError as e:
        print(f"{kwargs}: AssertionError: {e}")
