"""evalkit: robust-evaluation tools for the Full-Stack AI Quant factory (Course 2, module I2).

    from evalkit import purged_kfold, CPCV, expected_max_sharpe, deflated_sharpe, pbo_cscv, sharpe_ci

Run the tests from the repo root:
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with pytest \\
        python -m pytest course_lab/evalkit -q -p no:cacheprovider
"""
from .bootstrap import bootstrap_sharpes, default_block_len, reality_check, sharpe_ci, stationary_bootstrap_indices
from .pbo import PBOResult, pbo_cscv
from .sharpe_stats import (EULER_GAMMA, deflated_sharpe, deflated_sharpe_report, effective_n, expected_max_sharpe,
                           moments, null_sharpe_std, probabilistic_sharpe, sharpe_for_t, sharpe_ratio)
from .splits import CPCV, CPCVSplit, Split, label_windows, naive_kfold, purged_kfold, train_mask_for_test_groups

__all__ = ["Split", "CPCVSplit", "CPCV", "naive_kfold", "purged_kfold", "label_windows", "train_mask_for_test_groups",
           "EULER_GAMMA", "sharpe_ratio", "moments", "null_sharpe_std", "expected_max_sharpe", "probabilistic_sharpe",
           "deflated_sharpe", "deflated_sharpe_report", "sharpe_for_t", "effective_n",
           "PBOResult", "pbo_cscv",
           "stationary_bootstrap_indices", "bootstrap_sharpes", "sharpe_ci", "reality_check", "default_block_len"]
__version__ = "0.1.0"
