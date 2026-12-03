"""Module I5: record the library versions the experiments ran with (the E9 module did the same in e9_meta.json).

Run:  uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm --with scipy \
          --with shap --with optuna python course_lab/experiments/i5_meta.py
Writes course_lab/outputs/L2/i5/i5_meta.json. LightGBM runs with deterministic=True, so the models do not depend on the thread count (I5_JOBS) that was used.
"""
import platform

import lightgbm, numpy, optuna, pandas, scipy, shap, sklearn  # noqa: E401

from i5_common import SEED, save_json

save_json("i5_meta", {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
                      "lightgbm": lightgbm.__version__, "shap": shap.__version__, "optuna": optuna.__version__, "seed": SEED, "market_seed": 3,
                      "clock": "2026-10-26T00:00:00Z", "note": "I5_JOBS (LightGBM threads) was 4 for labels, selection, trades and the lab, and 2 for search and retrain; deterministic=True makes the models thread-independent"})
print(open(__import__("os").path.join(__import__("i5_common").OUT, "i5_meta.json")).read())
