"""Figure: spatio-temporal density error by dataset difficulty (identifiability regime), as box plots."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .poster_style import PARTICLE_COLORS, save_figure, style_context
from ..utils import REGIME_A_MIN, REGIME_B_MIN

logger = logging.getLogger(__name__)

COLOR = PARTICLE_COLORS[0]
ERROR_COL = "rel_l2_density_error"  # capped at 1 (diverged)
# (prefix of the ``regime`` column, tick label); I_min thresholds are those of ``classify_regime``
REGIMES = [
    ("Regime A", f"A: fully identifiable\n$I_{{min}} > {REGIME_A_MIN:g}$"),
    ("Regime B", f"B: partially identifiable\n${REGIME_B_MIN:g} \\leq I_{{min}} \\leq {REGIME_A_MIN:g}$"),
    ("Regime C", f"C: severely unidentifiable\n$I_{{min}} < {REGIME_B_MIN:g}$"),
]


def plot_overlap_boxplots(df: pd.DataFrame, out_path: Path) -> Path:
    """Box plot of the relative L2 density error, grouped by identifiability regime.

    ``df`` has one row per run with columns ``regime`` (from ``classify_regime``), ``N`` and
    ``rel_l2_density_error``. Runs without a regime (failed before simulation finished) are left out.
    """
    labelled = df.dropna(subset=["regime"])
    if len(labelled) < len(df):
        logger.warning("Dropped %d / %d runs with no identifiability regime", len(df) - len(labelled), len(df))
    groups = [labelled.loc[labelled["regime"].str.startswith(prefix), ERROR_COL].dropna().to_numpy()
              for prefix, _ in REGIMES]

    with style_context():
        fig, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
        ax.boxplot(
            groups, positions=range(len(REGIMES)), widths=0.55, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=COLOR, alpha=0.35, edgecolor="#333333"),
            medianprops=dict(color="black", linewidth=1.4),
            whiskerprops=dict(color="#333333"), capprops=dict(color="#333333"),
        )
        ax.axhline(1.0, color="0.35", ls=":", lw=1.0, zorder=1)
        ax.set_xticks(range(len(REGIMES)), [f"{label}\n$n={len(g)}$" for (_, label), g in zip(REGIMES, groups)])
        ax.set_xlabel("Dataset difficulty")
        ax.set_ylabel(r"Relative $L_2$ density error")
        ax.set_title(f"Spatio-temporal density error by identifiability regime "
                     f"($N={int(df['N'].iloc[0])}$)")
        save_figure(fig, out_path)
        plt.close(fig)
    return Path(out_path)


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Plot density error by identifiability regime from a results parquet.")
    p.add_argument("results", type=Path, help="results.parquet written by scripts.run_overlap_experiment")
    p.add_argument("--out", type=Path, help="output file (default: figures/overlap_identifiability.pdf next to the results)")
    args = p.parse_args(argv)

    out = args.out or args.results.parent / "figures" / "overlap_identifiability.pdf"
    print(plot_overlap_boxplots(pd.read_parquet(args.results), out))


if __name__ == "__main__":
    main()
