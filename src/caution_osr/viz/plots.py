from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from caution_osr.scaling.evaluate import ScalingResult

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def plot_scaling_curves(results: list[ScalingResult], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for res in results:
        x = np.arange(len(res.n_grid))
        y = np.asarray(res.mean_acc)
        lo = np.asarray(res.ci_low)
        hi = np.asarray(res.ci_high)
        ax.plot(x, y, marker="o", markersize=3.5, linewidth=1.8, label=res.method)
        ax.fill_between(x, lo, hi, alpha=0.14)

    if results:
        ax.set_xticks(np.arange(len(results[0].n_grid)))
        ax.set_xticklabels([f"$2^{{{int(np.log2(n))}}}$" for n in results[0].n_grid])
    ax.set_xlabel("N samples per problem")
    ax.set_ylabel("Avg. Accuracy (%)")
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=7.5, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_auroc_bars(auroc_df: pd.DataFrame, out_path: Path) -> None:
    overall = auroc_df[auroc_df["scope"] == "overall"].sort_values("auroc", ascending=False)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=overall, x="detector", y="auroc", ax=ax, palette="viridis")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.0, label="Random (0.50)")
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("AUROC")
    ax.set_xlabel("Detector")
    ax.set_title("Exp 2: Reward Hacking Detection AUROC (Overall)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
