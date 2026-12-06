"""Shared plotting style for the manuscript figures (serif fonts, colour-blind-safe palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, GREEN, GOLD = "#1f4e79", "#c55a11", "#7f7f7f", "#548235", "#bf9000"
DPI = 600


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
        "figure.dpi": 150, "savefig.dpi": DPI, "mathtext.fontset": "stix",
    })


def label_bars(ax, bars, fmt="{:.1f}", dy=0.0, size=9.5):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2 + dy), textcoords="offset points", ha="center", va="bottom", fontsize=size)


def panel_tag(ax, tag):
    ax.set_xlabel(ax.get_xlabel() or "")
    ax.text(0.5, -0.24, tag, transform=ax.transAxes, ha="center", va="top", fontsize=12)
