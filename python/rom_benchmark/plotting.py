"""One look for every figure."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

from rom_benchmark.results import REPO  # noqa: E402

FIGURES = REPO / "docs/figures"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Checked for colour-blind readers. Series also differ in marker shape.
SERIES = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")


def new_figure(columns, width=9.0, height=3.8):
    plt.rcParams.update({"font.size": 10, "text.color": INK})
    figure, axes = plt.subplots(1, columns, figsize=(width, height), layout="constrained")
    for ax in figure.axes:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, which="both")
    return figure, axes


def line(ax, x, y, index, label):
    ax.plot(
        x, y, color=SERIES[index], marker=MARKERS[index], linewidth=2,
        markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label,
    )  # fmt: skip


def share_y(axes):
    """Give all panels the range that shows the data of every one of them."""
    limits = [ax.get_ylim() for ax in axes]
    for ax in axes:
        ax.set_ylim(min(low for low, _ in limits), max(high for _, high in limits))


def save(figure, path):
    # Without this the file would record the matplotlib version and change with it.
    figure.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(figure)
