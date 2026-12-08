"""Common look of the paper figures (colors shared by all figures)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

POISSON, CHI2, LT10, PUBLISHED = "#257de0", "#f47230", "#00b894", "#7a7a7a"
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e6e6e6", "#bdbdbd"


def setup():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
