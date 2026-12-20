import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from endpoint_presentation import PRESENTATION_ORDER as ORDER, PALETTE as C, label
from figure_theme import configure, annotation_color, VALIDATION_STOPS

ROOT = Path(__file__).resolve().parents[2]
MODES = ["random_nested", "scaffold_nested", "cluster_nested"]
HEADINGS = ["Random", "Exact scaffold", "Fingerprint cluster"]
CMAP = LinearSegmentedColormap.from_list("validation", VALIDATION_STOPS)
NORM = Normalize(vmin=-.1, vmax=1)
CAPTIONS = {
    "paired": r"Standardized MAE differences between topology and nonlinear size Ridge. Negative values favour topology; whiskers show conditional 95\% bootstrap intervals, excluding model-refitting uncertainty.",
    "stress": r"Out-of-fold $R^2$ across validation schemes. Random scores average three repetitions; scaffold and fingerprint-cluster scores each represent one nested assessment.",
    "coverage": r"Empirical coverage and normalized median width of 90\% split-conformal intervals under random and scaffold validation. Dashed line marks nominal coverage; scaffold coverage is empirical, not guaranteed.",
}


def paired_data():
    frame = pd.read_csv(ROOT / "2-Validation/results/baseline_comparisons.csv")
    frame = frame[(frame.validation == "random_nested") &
                  (frame.baseline == "size_polynomial_ridge")].copy()
    if frame.property.duplicated().any() or set(frame.property) != set(ORDER):
        raise ValueError("Expected ten unique matched endpoint comparisons")
    frame = frame.set_index("property").loc[ORDER]
    scales = pd.read_csv(ROOT / "2-Validation/results/property_descriptive_statistics.csv", index_col=0)["std"]
    for source, target in [("MAE_difference_topology_minus_baseline", "difference"),
                           ("conditional_bootstrap_95_low", "low"),
                           ("conditional_bootstrap_95_high", "high")]:
        frame[target] = frame[source] / scales.loc[ORDER]
    if not np.isfinite(frame[["difference", "low", "high"]]).all().all():
        raise ValueError("Nonfinite normalized contrasts")
    return frame


def stress_data():
    frame = pd.read_csv(ROOT / "2-Validation/results/performance_summary.csv")
    frame = frame[(frame.model == "topology_selected_ridge") & frame.validation.isin(MODES)]
    if frame.duplicated(["property", "validation"]).any() or len(frame) != 30:
        raise ValueError("Expected thirty primary validation scores")
    values = frame.pivot(index="property", columns="validation", values="R2").loc[ORDER, MODES]
    if not np.isfinite(values).all().all() or not ((values >= -.1) & (values <= 1)).all().all():
        raise ValueError("Validation score outside the shared colour scale")
    return values


def save(fig, name):
    for extension in ["png", "svg"]:
        fig.savefig(ROOT / "figures" / f"{name}.{extension}", dpi=600,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=C["grid"], linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelsize=11, pad=8)
    ax.tick_params(axis="x", labelsize=10)


def paired_limits(frame):
    left = min(-.05, frame.low.min()) - .025
    right = max(.015, frame.high.max()) + .02
    return left, right


def render_paired(frame):
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    left, right = paired_limits(frame)
    for i, row in enumerate(frame.itertuples()):
        color = C["blue"] if row.difference < 0 else C["orange"]
        ax.barh(i, row.difference, height=.44, color=color, zorder=2)
        ax.plot([row.low, row.high], [i, i], color=C["ink"], linewidth=1.6, zorder=3)
        ax.plot([row.low, row.high], [i, i], linestyle="none", marker="|",
                color=C["ink"], markersize=7, zorder=3)
        ax.scatter(row.difference, i, color=color, s=40, edgecolor="white", linewidth=.9, zorder=4)
        ax.text(1.025, i, f"{row.difference:+.4f}", transform=ax.get_yaxis_transform(),
                va="center", color=color, fontsize=11)
    ax.text(1.025, 1.02, "Difference", transform=ax.transAxes, fontsize=11)
    ax.axvline(0, color=C["ink"], linestyle="--", linewidth=1)
    ax.set(xlim=(left, right), ylim=(9.6, -.6), yticks=range(10), yticklabels=[label(p) for p in ORDER],
           xlabel="[MAE(topology) - MAE(nonlinear size)] / endpoint SD")
    style(ax)
    ax.legend(handles=[Patch(facecolor=C["blue"], label="Lower MAE with topology"),
                       Patch(facecolor=C["orange"], label="Higher MAE with topology")],
              loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.28, right=.85, bottom=.19, top=.92)
    save(fig, "07_size_controlled_error_differences")


def text_color(value):
    return annotation_color(CMAP(NORM(value)))


def render_stress(values):
    fig, ax = plt.subplots(figsize=(9.8, 6.4))
    image = ax.imshow(values, cmap=CMAP, norm=NORM, aspect="auto")
    ax.set_xticks(range(3), HEADINGS, fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=10)
    ax.set_yticks(range(10), [label(p) for p in ORDER], fontsize=11)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(10):
        for j in range(3):
            value = values.iloc[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=12,
                    color=text_color(value))
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=.045, pad=.04, ticks=[-.1, 0, .2, .4, .6, .8, 1])
    colorbar.set_label("Out-of-fold $R^2$", fontsize=11)
    colorbar.outline.set_visible(False)
    fig.tight_layout(pad=1.8)
    save(fig, "05_structural_stress_tests")


def render_intervals(frame):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.2), sharey=True)
    random = frame[frame.validation == MODES[0]].set_index("property").loc[ORDER]
    scaffold = frame[frame.validation == MODES[1]].set_index("property").loc[ORDER]
    for ax, column, heading in zip(axes, ["empirical_coverage", "median_width_over_sy"],
                                   ["(a) Empirical coverage", "(b) Normalized interval width"]):
        for i in range(10):
            a, b = random.iloc[i][column], scaffold.iloc[i][column]
            ax.plot([a, b], [i, i], color="#62666C", linewidth=2, zorder=2)
            for value, color, marker, offset in [(a, C["blue"], "o", -.22),
                                                 (b, C["orange"], "s", .22)]:
                ax.scatter(value, i, color=color, marker=marker, s=56,
                           edgecolor="white", linewidth=.9, zorder=3)
                ax.text(value, i+offset, f"{value:.3f}", ha="center", va="center",
                        fontsize=9, color=color)
        style(ax)
        ax.set(ylim=(9.6, -.6), yticks=range(10))
        ax.set_title(heading, loc="left", fontsize=12, pad=15)
    axes[0].set_yticklabels([label(p) for p in ORDER])
    axes[0].set(xlim=(.78, 1.035), xticks=[.8, .85, .9, .95, 1], xlabel="Held-out coverage")
    axes[0].axvline(.9, color=C["ink"], linestyle="--", linewidth=1)
    axes[1].set(xlim=(-.2, frame.median_width_over_sy.max()*1.12), xlabel="Median width / endpoint SD")
    handles = [Line2D([], [], marker="o", linestyle="none", color=C["blue"], label="Random (3 repeats)"),
               Line2D([], [], marker="s", linestyle="none", color=C["orange"], label="Exact scaffold")]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, fontsize=11)
    fig.subplots_adjust(left=.255, right=.98, top=.91, bottom=.14, wspace=.27)
    save(fig, "06_interval_coverage")
