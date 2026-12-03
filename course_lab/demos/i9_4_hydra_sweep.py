"""I9.4 demo: a Hydra multirun sweep where every job is validated by pydantic and appends one row to the trial registry.

Run (Python 3.12, hydra-core 1.3.7, pydantic 2.14.1, numpy 2.5.4, pandas 3.0.5; about 25 s for four jobs):
    rm -f course_lab/outputs/L2/i9/hydra_trials.jsonl
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pydantic==2.14.1 --with hydra-core==1.3.7 \
        python course_lab/demos/i9_4_hydra_sweep.py -m strategy.window=100,120 strategy.skip=0,5
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/demos/i9_4_hydra_summary.py
A bad override stops the job BEFORE any computation:   ... python course_lab/demos/i9_4_hydra_sweep.py strategy.window=1000     (pydantic: less_than_equal)

Every job is a trial. The registry (fixed clock, hash-chained) is how a sweep of 4 becomes N += 4. Hypothetical backtest on simulated data. Not investment advice.
Hydra 1.3.7 is the latest stable at the time of writing; 1.4.0rc1 is a pre-release (R1 section 8). Hydra moved to github.com/hydra-ecosystem/hydra: check the canonical URL.
"""
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import i9_config as K  # noqa: E402
from factory import FeatureCache, TrialRegistry, evaluate, momentum  # noqa: E402

REGISTRY = LAB / "outputs" / "L2" / "i9" / "hydra_trials.jsonl"
CACHE = FeatureCache()


@hydra.main(version_base="1.3", config_path="i9_4_conf", config_name="config")
def main(cfg: DictConfig) -> None:
    rc = K.RunConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))      # validate at the boundary: unknown key, wrong type or out-of-range value stops here
    reg = TrialRegistry(str(REGISTRY), clock=lambda: "2026-10-26T00:00:00Z")
    ts = evaluate(momentum(rc.strategy.window, rc.strategy.skip), rc.to_factory(), registry=reg, cache=CACHE)
    print(f"job {hydra.core.hydra_config.HydraConfig.get().job.num}: window={rc.strategy.window:>3} skip={rc.strategy.skip}  run_config {rc.hash()}  "
          f"net Sharpe {ts.net['sharpe']:>5.2f}  gross {ts.gross['sharpe']:>5.2f}  N={ts.n_trials}")


if __name__ == "__main__":
    main()
