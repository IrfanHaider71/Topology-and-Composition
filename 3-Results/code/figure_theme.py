import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
import numpy as np

from endpoint_presentation import PALETTE

FONT = "DejaVu Sans"
CORRELATION_STOPS = [(0, "#A52C49"), (.25, "#F4B183"), (.5, "#F8FAFC"),
                     (.75, "#65C5BE"), (1, "#004D56")]
VALIDATION_STOPS = [(0, "#A52C49"), (1 / 11, "#F8FAFC"),
                    (.4, "#F4CD68"), (.65, "#49BBA9"), (1, "#00588A")]
CORRELATION_CMAP = LinearSegmentedColormap.from_list("paper_correlations", CORRELATION_STOPS)
CORRELATION_NORM = Normalize(vmin=-1, vmax=1)


def configure():
    plt.rcParams.update({"font.family": FONT, "font.size": 10,
                         "mathtext.fontset": "dejavusans", "axes.unicode_minus": False,
                         "text.color": PALETTE["ink"], "axes.labelcolor": PALETTE["ink"],
                         "axes.edgecolor": PALETTE["ink"], "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 9, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": .9})


def luminance(color):
    rgb = np.asarray(to_rgb(color))
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return float(linear @ np.array([.2126, .7152, .0722]))


def contrast(first, second):
    a, b = sorted([luminance(first), luminance(second)])
    return (b + .05) / (a + .05)


def annotation_color(background):
    choices = ["black", "white"]
    return max(choices, key=lambda foreground: contrast(foreground, background))


def pgf_colormap(stops):
    return ";".join(f"rgb255({position * 10:.8g}cm)=({','.join(str(round(255 * v)) for v in to_rgb(color))})"
                    for position, color in stops)
