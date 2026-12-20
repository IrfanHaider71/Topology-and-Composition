import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from endpoint_presentation import DATABASE_ENDPOINTS, PRESENTATION_ORDER, PALETTE, label
from figure_theme import configure

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = "topology_selected_ridge"
SCHEMES = [("random_nested", "Random"), ("scaffold_nested", "Exact scaffold"),
           ("cluster_nested", "Fingerprint cluster")]
ERROR_COLORS = ["#0063B1", "#C64C00", "#007F73", "#AF2876",
                "#653AAB", "#007FAD", "#367D22", "#B22222"]
ERROR_STYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
ERROR_MARKERS = ["o", "s", "^", "D", "v", "P", "p", "X"]


def scales():
    result = pd.read_csv(ROOT / "2-Validation/results/property_descriptive_statistics.csv", index_col=0)["std"]
    if not (result > 0).all():
        raise ValueError("Positive endpoint scales are required")
    return result


def incremental_data():
    frame = pd.read_csv(ROOT / "2-Validation/results/incremental_comparisons.csv")
    frame = frame[(frame.model == "composition_plus_topology_ridge") &
                  (frame.baseline == "composition_ridge") &
                  frame.property.isin(DATABASE_ENDPOINTS)].copy()
    expected = {(p, mode) for p in DATABASE_ENDPOINTS for mode, _ in SCHEMES}
    if frame.duplicated(["property", "validation"]).any() or set(zip(frame.property, frame.validation)) != expected:
        raise ValueError("Expected exactly 24 matched Part B comparisons")
    for source, target in [("MAE_difference", "difference_over_sy"),
                           ("conditional_bootstrap_95_low", "low_over_sy"),
                           ("conditional_bootstrap_95_high", "high_over_sy")]:
        frame[target] = frame[source] / frame.property.map(scales())
    if not np.isfinite(frame[["difference_over_sy", "low_over_sy", "high_over_sy"]]).all().all():
        raise ValueError("Nonfinite incremental contrasts")
    if not ((frame.low_over_sy <= frame.difference_over_sy) &
            (frame.difference_over_sy <= frame.high_over_sy)).all():
        raise ValueError("Contrast is outside its saved percentile band")
    return frame


def interval_data():
    frame = pd.read_csv(ROOT / "3-Results/tables/uncertainty_summary.csv")
    frame = frame[frame.validation.isin([m for m, _ in SCHEMES[:2]])].copy()
    expected = {(p, mode) for p in PRESENTATION_ORDER for mode, _ in SCHEMES[:2]}
    if frame.duplicated(["property", "validation"]).any() or set(zip(frame.property, frame.validation)) != expected:
        raise ValueError("Expected 20 coverage/width records")
    frame["median_width_over_sy"] = frame.median_width / frame.property.map(scales())
    if not frame.empirical_coverage.between(0, 1).all() or not (frame.median_width_over_sy > 0).all():
        raise ValueError("Invalid coverage or width")
    return frame


def error_curves():
    predictions = pd.read_csv(ROOT / "2-Validation/predictions/oof_predictions.csv")
    predictions = predictions[(predictions.model == PRIMARY) &
                              (predictions.validation == "random_nested")]
    curves = []
    for endpoint in DATABASE_ENDPOINTS:
        rows = predictions[predictions.property == endpoint]
        expected_n = 66 * 3
        if len(rows) != expected_n or rows.duplicated(["record_id", "repeat"]).any():
            raise ValueError(f"Expected {expected_n} unique compound/repeat instances: {endpoint}")
        squared = np.sort((rows.predicted.to_numpy() - rows.observed.to_numpy()) ** 2)[::-1]
        cumulative = np.r_[0, np.cumsum(squared) / squared.sum()]
        k = int(np.ceil(.10 * len(rows)))
        share = 100 * cumulative[k]
        curves.append((endpoint, 100 * np.arange(len(rows) + 1) / len(rows), 100 * cumulative, share))
    return curves


def forest_limits(frame):
    low = .05 * np.floor(min(0, frame.low_over_sy.min()) / .05) - .01
    high = .05 * np.ceil(max(0, frame.high_over_sy.max()) / .05) + .01
    return low, high


def save(fig, name):
    for extension in ["png", "svg"]:
        fig.savefig(ROOT / "figures" / f"{name}.{extension}", dpi=600,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def axis_style(ax, axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color=PALETTE["grid"], linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)


def render_incremental(frame):
    low, high = forest_limits(frame)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.8), sharex=True, sharey=True)
    for number, (ax, (mode, title)) in enumerate(zip(axes, SCHEMES)):
        records = frame[frame.validation == mode].set_index("property").loc[DATABASE_ENDPOINTS]
        ax.axhspan(5.6, 6.4, color=PALETTE["teal"], alpha=.08)
        for i, row in enumerate(records.itertuples()):
            negative = row.difference_over_sy < 0
            color = PALETTE["blue" if negative else "orange"]
            ax.plot([row.low_over_sy, row.high_over_sy], [i, i], color=color, linewidth=1.9)
            ax.plot([row.low_over_sy, row.high_over_sy], [i, i], linestyle="none", marker="|",
                    color=color, markersize=7)
            ax.scatter(row.difference_over_sy, i, color=PALETTE["blue" if negative else "orange"],
                       marker="o" if negative else "s", s=58, edgecolor="white", linewidth=.8, zorder=3)
        axis_style(ax)
        ax.axvline(0, color=PALETTE["ink"], linestyle="--", linewidth=1.1)
        ax.set(xlim=(low, high), ylim=(7.6, -.6), yticks=range(8))
        ax.set_xticks([-.15, 0, .15])
        ax.tick_params(axis="y", labelsize=12)
        ax.set_title(f"({chr(97 + number)}) {title}", fontsize=13, fontweight="bold", pad=12)
        ax.set_yticklabels([label(p) for p in DATABASE_ENDPOINTS])
    fig.supxlabel("[MAE(CEB + topology) - MAE(composition)] / endpoint SD", fontsize=11, y=.085)
    handles = [Line2D([], [], marker="o", linestyle="none", color=PALETTE["blue"], label="Lower MAE with topology"),
               Line2D([], [], marker="s", linestyle="none", color=PALETTE["orange"], label="Higher or equal MAE with topology")]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, 1), w_pad=2)
    save(fig, "09_incremental_topology")


def render_intervals(frame):
    from comparison_figure_styles import render_intervals as render
    render(frame)


def render_errors(curves):
    fig, ax = plt.subplots(figsize=(9.2, 6.7))
    for (endpoint, xs, ys, share), color, dash, marker in zip(curves, ERROR_COLORS, ERROR_STYLES, ERROR_MARKERS):
        ax.plot(xs, ys, color=color, linestyle=dash, linewidth=2.4,
                marker=marker, markevery=[20], markersize=7,
                markeredgecolor="white", markeredgewidth=.8,
                label=label(endpoint), zorder=3)
    ax.plot([0, 100], [0, 100], color="#62676D", linestyle="--", linewidth=1.15, zorder=1)
    ax.axvline(curves[0][1][20], color="#454B52", linestyle=":", linewidth=1.15, zorder=1)
    axis_style(ax, axis="both")
    ax.set(xlim=(0, 100), ylim=(0, 101), xlabel="Prediction instances included, largest squared errors first (%)",
           ylabel="Cumulative share of squared error (%)")
    ax.tick_params(colors="#15191E", labelsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.095),
              ncols=8, frameon=False, fontsize=9,
              handlelength=2, columnspacing=1, handletextpad=.5)
    fig.subplots_adjust(left=.11, right=.98, top=.98, bottom=.16)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        for extension in ["png", "svg", "pdf"]:
            fig.savefig(ROOT / "figures" / f"S1_error_concentration.{extension}",
                        dpi=600, facecolor="white", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


