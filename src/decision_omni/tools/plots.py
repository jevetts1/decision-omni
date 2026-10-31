"""Plot style shared by every experiment: colours from the dataviz skill's reference palette (light
mode) and an axis style with a left-aligned title, a light grid and only the bottom spine."""

from pathlib import Path

PLOTS = Path("artifacts/plots")
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def style(ax, title: str, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(side == "bottom")
    ax.spines["bottom"].set_color(GRID)
