"""Publication figures from existing outputs, with consistent endpoint grouping."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from endpoint_presentation import PRESENTATION_ORDER as ORDER, PALETTE as C, label
from residual_figure import residual_points, residual_geometry
from figure_theme import configure, CORRELATION_CMAP, CORRELATION_NORM, annotation_color

SYMBOLS = [r"$M_1$", r"$M_2$", "$R$", "ABC", "GA", "$H$", "SC", "$F$", "HZ",
           "SO", r"$\mathrm{SO}_{red}$", r"$NM_1$", r"$NM_2$", "$W$", "Ha", "WW", "EC", "DD", "Gu", "$J$"]

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "1-Descriptor/code"))
PRIMARY = "topology_selected_ridge"


def read(name, **kwargs):
    return pd.read_csv(ROOT / ("2-Validation/predictions" if name.endswith("oof_predictions.csv")
                               else "2-Validation/results") / name, **kwargs)


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9, colors=C["ink"])
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=C["grid"], linewidth=.55)


def grouped_axis(ax):
    ax.set_xticks(range(10), [label(p) for p in ORDER], fontsize=9)
    ax.set_xlim(-.6, 9.6)


def correlation_figures():
    from descriptors import DEGREE, DISTANCE
    from descriptors import PROPERTIES

    for filename, columns, labels, measure in [
        ("01_endpoint_correlations", PROPERTIES, [label(p) for p in PROPERTIES], "Pearson $r$"),
        ("02_descriptor_correlations", DEGREE + DISTANCE, SYMBOLS, "Spearman $\\rho$")]:
        table = "property_pearson_correlations.csv" if len(columns) == 10 else "descriptor_spearman_correlations.csv"
        frame = read(table, index_col=0).loc[columns, columns]
        n = len(columns)
        fig, ax = plt.subplots(figsize=(9.8, 9))
        image = ax.imshow(frame, cmap=CORRELATION_CMAP, norm=CORRELATION_NORM)
        ax.set_xticks(range(n), labels, rotation=50, ha="right", fontsize=10.5)
        ax.set_yticks(range(n), labels, fontsize=10.5)
        ax.tick_params(length=0, pad=7)
        ax.set_xticks(np.arange(-.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.55)
        ax.tick_params(which="minor", length=0)
        for i in range(n):
            for j in range(n):
                value = frame.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=9.5 if n == 10 else 7.5,
                        color=annotation_color(CORRELATION_CMAP(CORRELATION_NORM(value))))
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, fraction=.045, pad=.035,
                               ticks=[-1, -.5, 0, .5, 1], shrink=.94)
        colorbar.set_label(measure, fontsize=11, labelpad=9)
        colorbar.outline.set_visible(False)
        fig.tight_layout(pad=1.2)
        save(fig, filename)


def model_comparison(summary):
    models = [(PRIMARY, "Topology (primary)", "#0066A1"),
              ("size_polynomial_ridge", "Nonlinear size", "#803D96"),
              ("composition_ridge", "CEB", "#C64F00"),
              ("composition_plus_topology_ridge", "CEB + topology", "#007F62")]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for shift, (model, name, color) in enumerate(models):
        values = summary[(summary.validation == "random_nested") & (summary.model == model)].set_index("property").reindex(ORDER).R2
        positions = np.arange(10) + (shift - 1.5) * .2
        ax.bar(positions, values, width=.18, label=name, color=color,
               edgecolor="#111111", linewidth=.65)
        for x, value in zip(positions, values):
            if value < -.18:
                # Mark the negative tail that extends beyond the displayed range.
                ax.plot([x - .10, x + .10], [-.12, -.10], color="white", linewidth=5, zorder=5)
                ax.plot([x - .10, x + .10], [-.12, -.10], color=C["ink"], linewidth=.7, zorder=6)
    style(ax)
    grouped_axis(ax)
    ax.axhline(0, color="#111111", linewidth=1.1)
    ax.set_ylim(-.18, 1.25)
    ax.set_yticks(np.arange(0, 1.21, .2))
    ax.set_ylabel("Mean repeated OOF $R^2$", fontsize=11)
    ax.legend(ncols=4, loc="center", bbox_to_anchor=(.46, .075),
              frameon=True, facecolor="white", edgecolor="none", framealpha=1,
              fontsize=8.5, columnspacing=1.2, handlelength=1.5)
    fig.tight_layout()
    save(fig, "03_model_comparison")


def residual_figure(oof):
    fig, axes = plt.subplots(5, 2, figsize=(10, 11.5))
    for panel, (ax, endpoint) in enumerate(zip(axes.flat, ORDER)):
        errors = residual_points(oof, endpoint).residual.to_numpy()
        geometry = residual_geometry(errors)
        if len(geometry["violin_x"]):
            ax.fill(geometry["violin_x"], geometry["violin_y"],
                    facecolor="#D7EEE7", edgecolor="#006B54", linewidth=1.4)
        ax.scatter(geometry["jitter"], errors,
                   c=np.where(errors < 0, C["blue"], C["orange"]),
                   s=32, edgecolors="white", linewidths=.8, zorder=3)
        box = ax.bxp([geometry["box"]], positions=[0], widths=.075,
                     showfliers=False, patch_artist=True, zorder=4)
        box["boxes"][0].set(facecolor="white", edgecolor="#111111", linewidth=1.5)
        box["medians"][0].set(color="#111111", linewidth=1.9)
        for artist in box["whiskers"] + box["caps"]:
            artist.set(color="#111111", linewidth=1.3)
        ax.axhline(0, color="#111111", linestyle="--", linewidth=1.3)
        style(ax)
        ax.set(xlim=(-.6, .6), ylim=geometry["ylim"], xticks=[],
               ylabel="Prediction minus reported")
        ax.set_title(f"({chr(97 + panel)})", loc="left", fontsize=10)
        ax.tick_params(labelsize=8.5)
    handles = [Line2D([], [], color=C["blue"], marker="o", linestyle="none", label="Underprediction"),
               Line2D([], [], color=C["orange"], marker="o", linestyle="none", label="Overprediction"),
               Line2D([], [], color=C["ink"], linestyle="--", label="Zero error")]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(h_pad=1.5, w_pad=2, rect=(0, .035, 1, 1))
    save(fig, "04_primary_parity")


def randomization_figure(nulls, observed):
    fig, axes = plt.subplots(5, 2, figsize=(10, 11.5))
    for ax, endpoint in zip(axes.flat, ORDER):
        style(ax)
        ax.hist(nulls[nulls["property"] == endpoint].OOF_R2, bins=15,
                color=C["blue"], edgecolor="#004B73", linewidth=.9)
        score = observed.loc[endpoint, "observed_OOF_R2"]
        ax.axvline(score, color="#C43D00", linewidth=2.8, linestyle="--", zorder=4)
        ax.set_title(label(endpoint), fontsize=10)
        ax.set_xlabel("Nested OOF $R^2$", fontsize=10)
        ax.set_ylabel("Null repetitions", fontsize=10)
    handles = [Patch(facecolor=C["blue"], edgecolor="#004B73", label="Shuffled-response scores"),
               Line2D([], [], color="#C43D00", linestyle="--", linewidth=2.8,
                      label="Observed score")]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, fontsize=9)
    fig.tight_layout(h_pad=1.1, w_pad=2, rect=(0, .035, 1, 1))
    save(fig, "08_randomization_tests")


def render():
    (ROOT / "figures").mkdir(exist_ok=True)
    configure()
    correlation_figures()
    summary, oof = read("performance_summary.csv"), read("oof_predictions.csv")
    model_comparison(summary)

    residual_figure(oof)

    from comparison_figure_styles import render_stress, stress_data, render_paired, paired_data
    render_stress(stress_data())

    from additional_figures import (incremental_data, interval_data,
                                    render_incremental, render_intervals)
    render_intervals(interval_data())
    import additional_figures
    from matplotlib.text import Text
    def save_incremental(fig, name):
        for artist in fig.findobj(Text):
            label_text = artist.get_text()
            artist.set_text(label_text.replace("Composition", "CEB").replace("composition", "CEB"))
        save(fig, name)
    additional_figures.save = save_incremental
    render_incremental(incremental_data())
    additional_figures.render_errors(additional_figures.error_curves())

    render_paired(paired_data())

    nulls, observed = read("permutation_null_scores.csv"), read("randomization_tests.csv").set_index("property")
    randomization_figure(nulls, observed)
    print("Rendered the statistical comparison figures from the saved results.")


if __name__ == "__main__":
    render()
