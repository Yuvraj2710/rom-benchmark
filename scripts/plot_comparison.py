"""Plot typical and worst error of every method on every task."""

from rom_benchmark.comparison import SURROGATES, TASKS, collect, typical, worst
from rom_benchmark.plotting import INK, MUTED, SERIES, new_figure, save
from rom_benchmark.results import REPO

METRIC = "relative_l2"

if __name__ == "__main__":
    table, _ = collect()
    order = list(max(table.values(), key=len))
    figure, axes = new_figure(4, width=11, height=3.4)
    for ax, (key, title) in zip(axes, TASKS.items()):
        for i, method in enumerate(order):
            if method not in table[key]:
                ax.text(0.5, i, "not possible", transform=ax.get_yaxis_transform(), color=MUTED,
                        ha="center", va="center", fontsize=9)  # fmt: skip
                continue
            row = table[key][method]
            low, high = typical(row, METRIC), worst(row, METRIC)
            color = SERIES[0] if method in SURROGATES else MUTED
            ax.plot([low, high], [i, i], color=color, linewidth=2)
            ax.plot(low, i, "o", color=color, markersize=8)
            ax.plot(high, i, "o", color=color, markersize=8, markerfacecolor="white", markeredgewidth=2)
        ax.set(xscale="log", xlim=(5e-7, 3), ylim=(len(order) - 0.5, -0.5))
        ax.set_xticks([1e-6, 1e-4, 1e-2, 1])
        ax.set_yticks(range(len(order)), order if ax is axes[0] else [""] * len(order), color=INK)
        ax.set_title(title, loc="left", fontsize=9.5)
    figure.supxlabel("relative L2 error: typical run (filled) to worst run (open)", fontsize=10)
    save(figure, REPO / "docs/figures/comparison.png")
