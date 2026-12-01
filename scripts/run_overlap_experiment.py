"""Reconstruction error by dataset difficulty (identifiability regime A/B/C) at fixed N.

``max_overlap_frac`` is only used to generate datasets that span the regimes; each run is then
grouped by the regime its data scored (``classify_regime`` on ``I_min``), not by the fraction.

Run from the repository root:  ``python -m scripts.run_overlap_experiment [--trials 10]``
"""

import argparse
import copy
import logging
from pathlib import Path

import pandas as pd

from scripts.run_experiments import run_experiment_pipeline
from src.config import ExperimentConfig, load_experiment_config
from src.figures.fig_overlap import plot_overlap_boxplots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

N_PARTICLES = 5  # N=2 is almost always Regime A, so too easy to populate B and C
# Fraction of the observation window two trajectories may stay within ``min_separation``. All
# particles start at the same x0, so overlap is always > 0 and 0.0 can never be sampled; the
# smallest feasible fraction (0.05, i.e. the first few samples after t=0) stands in for it.
# Large fractions are needed to reach regimes B and C; 1.0 disables the rejection entirely.
OVERLAP_FRACS = [0.05, 0.2, 0.4, 0.6, 0.8, 1.0]


def generate_configs(base_config_path: Path, root: Path, trials: int, n_particles: int = N_PARTICLES) -> list[ExperimentConfig]:
    base_cfg = load_experiment_config(base_config_path)
    configs = []
    for frac in OVERLAP_FRACS:
        for seed in range(1, trials + 1):
            cfg = copy.deepcopy(base_cfg)
            cfg.seed = seed
            cfg.sim_n_gaussians = cfg.reco_n_gaussians = n_particles
            cfg.physics.max_overlap_frac = frac
            # One directory per fraction: simulate.py names its folders without it (and, unlike the
            # SNR sweep, formats the SNR as written in the YAML, so don't coerce it to float)
            cfg.output.directory = root / f"overlap{frac}"
            cfg.exp_dir = cfg.output.directory / (
                f"snr{cfg.snr_db}_N{n_particles}_nproj{cfg.physics.n_projections}_seed{seed}"
            )
            configs.append(cfg)
    return configs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--n-particles", type=int, default=N_PARTICLES)
    p.add_argument("--root", type=Path, default=Path("data/identifiability_experiment"))
    p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = p.parse_args()

    results_path = args.root / "results.parquet"
    figures_dir = args.root / "figures"

    configs = generate_configs(args.config, args.root, args.trials, args.n_particles)
    # Resume: skip (fraction, seed) pairs already in the results file
    to_run = []
    for frac in OVERLAP_FRACS:
        sub = [c for c in configs if c.physics.max_overlap_frac == frac]
        if results_path.exists():
            df = pd.read_parquet(results_path)
            done = set(df.loc[df["max_overlap_frac"] == frac, "seed"].astype(int))
            sub = [c for c in sub if int(c.seed) not in done]
        to_run += sub
    logger.info(f"{len(to_run)} / {len(configs)} runs remaining")

    run_experiment_pipeline(
        to_run, results_path, keep_tensors=False, batch_size=5,
        extra_fields=lambda cfg: {"max_overlap_frac": float(cfg.physics.max_overlap_frac)},
    )

    df = pd.read_parquet(results_path)
    plot_overlap_boxplots(df, figures_dir / "overlap_identifiability.pdf")


if __name__ == "__main__":
    main()
