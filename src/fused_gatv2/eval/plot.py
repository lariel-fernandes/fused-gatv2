import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_INK, _INK_SECONDARY, _GRIDLINE = "#191919", "#666666", "#e7e7e7"

# Fixed style per variant, so that each one looks the same regardless of which others are in the plot
_VARIANT_STYLES = {
    "pyg": ("PyG GATv2Conv", "#f47230", "s"),
    "fused_gatv2": ("Fused GATv2", "#257de0", "o"),
    "fused_gatv2_with_lookup": ("Fused GATv2, including edge lookup", "#00b894", "^"),
}


def plot_timings(timings: pd.DataFrame, subtitle: str) -> matplotlib.figure.Figure:
    """Plot time vs graph size for each variant, with `timings` as in `PyGComparisonReport`."""
    fig, ax = _create_plot("Time per Graph Size", subtitle, y_label="Time (ms)")

    for variant, (label, color, marker) in _VARIANT_STYLES.items():
        rows = timings[timings["variant"] == variant]
        if rows.empty:
            continue
        sizes, means, stds = (rows[col].to_numpy(dtype=float) for col in ("num_nodes", "mean_ms", "std_ms"))
        ax.plot(
            sizes, means, marker=marker, markeredgecolor="white", markersize=8, linewidth=2, color=color, label=label
        )
        # A std larger than the mean can't be represented on a log scale
        ax.fill_between(sizes, np.maximum(means - stds, means * 0.1), means + stds, color=color, alpha=0.2, linewidth=0)

    return _finish_plot(fig, ax)


def plot_accuracy(accuracy: pd.DataFrame, subtitle: str) -> matplotlib.figure.Figure:
    """Plot output differences vs graph size, with `accuracy` as in `PyGComparisonReport`."""
    fig, ax = _create_plot("Output Difference from PyG", subtitle, y_label="Absolute difference")

    if not accuracy.empty:
        for column, label, color, marker in (
            ("max_abs_diff", "Maximum", "#f47230", "s"),
            ("mean_abs_diff", "Mean", "#257de0", "o"),
        ):
            ax.plot(
                accuracy["num_nodes"],
                accuracy[column],
                marker=marker,
                markeredgecolor="white",
                markersize=8,
                linewidth=2,
                color=color,
                label=label,
            )

    return _finish_plot(fig, ax)


def _create_plot(title: str, subtitle: str, y_label: str) -> tuple[matplotlib.figure.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    fig.suptitle(title, color=_INK)
    ax.set_title(subtitle, fontsize=9, color=_INK_SECONDARY)
    ax.set_xlabel("Nodes", color=_INK)
    ax.set_ylabel(y_label, color=_INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.tick_params(colors=_INK_SECONDARY, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=_GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _finish_plot(fig: matplotlib.figure.Figure, ax: plt.Axes) -> matplotlib.figure.Figure:
    if ax.has_data():
        ax.legend(frameon=False)
    fig.tight_layout()
    plt.close(fig)  # Only detaches it from pyplot; the figure can still be saved
    return fig
