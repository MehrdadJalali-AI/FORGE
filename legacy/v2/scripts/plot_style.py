from pathlib import Path

import matplotlib.pyplot as plt

PALETTE = {
    "navy": "#17324D",
    "blue": "#2F6B9A",
    "teal": "#00A6A6",
    "green_teal": "#4DB6AC",
    "orange": "#F28E2B",
    "purple": "#7B61FF",
    "grey": "#6B7280",
    "light_grey": "#E5E7EB",
}


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "grid.color": PALETTE["light_grey"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def clean_axis(ax, ygrid=True):
    ax.set_facecolor("white")
    if ygrid:
        ax.grid(axis="y", color=PALETTE["light_grey"], linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax, label):
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save_figure(fig, out_base: Path):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    fig.savefig(str(out_base) + ".pdf", facecolor="white", transparent=False)
    fig.savefig(str(out_base) + ".svg", facecolor="white", transparent=False)
    fig.savefig(str(out_base) + ".png", dpi=600, facecolor="white", transparent=False)
    plt.close(fig)
