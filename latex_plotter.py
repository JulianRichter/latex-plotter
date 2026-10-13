"""Single-file matplotlib helpers for LaTeX paper figures.

Copy this file into a project or install it with ``pip install``. Only numpy
and matplotlib are required; torch tensors are converted when passed in.

    from latex_plotter import Plotter, get_latex_figsize_one_column_style, saveFigure

    plotter = Plotter()
    fig, ax = plotter.figure2D(x_label="Time $t$", y_label="$f(t)$")
    plotter.plotData2D(ax[0], t, y, label="data")
    saveFigure("figures/example", fig)
"""

import os
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

__all__ = [
    "HW_RATIO",
    "LATEX_FONT_SIZE",
    "Plotter",
    "cm_to_inch",
    "get_figsize_1920_1080",
    "get_figsize_A0_one_column",
    "get_figsize_A0_two_column",
    "get_latex_figsize_one_column_style",
    "get_latex_figsize_two_column_style",
    "get_latex_fontsize",
    "px_to_inch",
    "saveFigure",
]

# Font size in pt; adjust to match the LaTeX document.
LATEX_FONT_SIZE = 6.0

# Figure height / width ratio (0.65 is close to the golden ratio).
HW_RATIO = 0.65

# Column widths of the IEEE two-column template and an A0 poster.
ONE_COLUMN_WIDTH_CM = 8.85553
TWO_COLUMN_WIDTH_CM = 18.0
A0_WIDTH_CM = 84.111

COLOR_ORDER = np.array(
    [
        [0.0000, 0.4470, 0.7410],  # blue
        [0.8500, 0.3250, 0.0980],  # red
        [0.9290, 0.6940, 0.1250],  # orange
        [0.4940, 0.1840, 0.5560],  # purple
        [0.4660, 0.6740, 0.1880],  # green
        [0.3010, 0.7450, 0.9330],  # cyan
        [0.6350, 0.0780, 0.1840],  # brown
    ]
)

ARROW_COLOR = (0.33, 0.33, 0.33)


def cm_to_inch(cm: float) -> float:
    return cm / 2.54


def px_to_inch(px: float, dpi: float = 150) -> float:
    return px / dpi


def get_latex_fontsize() -> float:
    return LATEX_FONT_SIZE


def _figsize(width_cm: float, hw_ratio: float) -> tuple[float, float]:
    width_inch = cm_to_inch(width_cm)
    return width_inch, width_inch * hw_ratio


def get_latex_figsize_one_column_style(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    """(width, height) in inches of a figure spanning one column of a two-column paper."""
    return _figsize(ONE_COLUMN_WIDTH_CM, hw_ratio)


def get_latex_figsize_two_column_style(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    """(width, height) in inches of a figure spanning both columns of a two-column paper."""
    return _figsize(TWO_COLUMN_WIDTH_CM, hw_ratio)


def get_figsize_A0_one_column(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    return _figsize(A0_WIDTH_CM, hw_ratio)


def get_figsize_A0_two_column(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    return _figsize(A0_WIDTH_CM / 2, hw_ratio)


def get_figsize_1920_1080() -> tuple[float, float]:
    return px_to_inch(1920), px_to_inch(1080)


def saveFigure(file_path: str, fig: Figure | None = None) -> None:
    """Save a figure as ``file_path``.png and ``file_path``.pdf (without extension)."""
    if fig is None:
        fig = plt.gcf()
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(f"{file_path}.{extension}", bbox_inches="tight", pad_inches=0.0)
        print(f"Exported file: {file_path}.{extension}")


class Plotter:
    """Figure factory and plotting helpers with consistent LaTeX-sized styling."""

    def __init__(self, font_size: float | None = None, linewidth: float = 1.0, grid_linewidth: float = 0.5):
        self.font_size = get_latex_fontsize() if font_size is None else float(font_size)
        self.linewidth = float(linewidth)
        self.grid_linewidth = float(grid_linewidth)
        self.default_width, self.default_height = get_latex_figsize_one_column_style()

    def set_default_properties(self) -> None:
        """Set global matplotlib rcParams for paper figures."""
        plt.rcParams["figure.dpi"] = 150
        plt.rcParams["font.size"] = self.font_size
        plt.rcParams["grid.alpha"] = 0.15
        plt.rcParams["grid.color"] = (0.15, 0.15, 0.15)
        plt.rcParams["grid.linewidth"] = self.grid_linewidth
        plt.rcParams["axes.linewidth"] = self.grid_linewidth
        plt.rcParams["lines.linewidth"] = self.linewidth
        plt.rcParams["axes.spines.top"] = False
        plt.rcParams["axes.spines.right"] = False
        # Avoid Type 3 fonts, which many paper submission systems reject.
        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42

    def figure2D(
        self,
        nb_rows: int = 1,
        nb_cols: int = 1,
        grid: bool = True,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        figsize: tuple[float, float] | None = None,
        axis: str | None = None,
    ) -> tuple[Figure, np.ndarray]:
        """Create a figure with a flat array of nb_rows * nb_cols 2D axes."""
        self.set_default_properties()
        if figsize is None:
            figsize = (nb_cols * self.default_width, nb_rows * self.default_height)

        fig, ax = plt.subplots(nb_rows, nb_cols, constrained_layout=True, figsize=figsize)
        ax = np.array(ax).reshape(nb_rows * nb_cols)
        if title is not None:
            fig.suptitle(title)
        for a in ax:
            a.grid(grid)
            if x_label is not None:
                a.set_xlabel(x_label)
            if y_label is not None:
                a.set_ylabel(y_label)
            if axis is not None:
                a.axis(axis)
        return fig, ax

    def figure3D(
        self,
        nb_rows: int = 1,
        nb_cols: int = 1,
        grid: bool = True,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        z_label: str | None = None,
        figsize: tuple[float, float] | None = None,
        axis: str = "equal",
    ) -> tuple[Figure, np.ndarray]:
        """Create a figure with a flat array of nb_rows * nb_cols 3D axes."""
        self.set_default_properties()
        if figsize is None:
            figsize = (nb_cols * self.default_width, nb_rows * self.default_width)

        fig = plt.figure(constrained_layout=True, figsize=figsize)
        ax = np.array([fig.add_subplot(nb_rows, nb_cols, idx + 1, projection="3d") for idx in range(nb_rows * nb_cols)])
        if title is not None:
            fig.suptitle(title)
        for a in ax:
            a.grid(grid)
            if x_label is not None:
                a.set_xlabel(x_label)
            if y_label is not None:
                a.set_ylabel(y_label)
            if z_label is not None:
                a.set_zlabel(z_label)
            a.axis(axis)
            # 3D axes do not keep "equal" when new data is added, so plotData3D re-applies it.
            a.axis_equal = axis == "equal"
        return fig, ax

    def prepareTensorForPlotting(self, x):
        """Convert torch tensors (or lists of them) to numpy arrays; other inputs pass through."""
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        if isinstance(x, list):
            return [xi.detach().cpu().numpy() if hasattr(xi, "detach") else xi for xi in x]
        return x

    def plotData2D(self, ax: Axes, x, y=None, style: str = "-", color=None, label: str | None = None, alpha: float = 1.0, markersize: float = 2.0, linewidth: float = 1.0) -> list:
        """Plot y over x, or x over its index if y is None."""
        x = self.prepareTensorForPlotting(x)
        y = self.prepareTensorForPlotting(y)
        data = (x,) if y is None else (x, y)
        return ax.plot(*data, style, label=label, color=color, alpha=alpha, markersize=markersize, linewidth=linewidth, markeredgewidth=linewidth)

    def plotDataWithBand2D(self, ax: Axes, x, y, y_lower, y_upper, style: str = "-", color=None, label: str | None = None, alpha_band: float = 0.15, linewidth: float = 1.0, markersize: float = 2.0) -> list:
        """Plot a center line (e.g. mean) with a shaded band (e.g. std or confidence interval)."""
        line = self.plotData2D(ax, x, y, style=style, color=color, label=label, linewidth=linewidth, markersize=markersize)
        band_color = line[0].get_color() if color is None else color
        ax.fill_between(self.prepareTensorForPlotting(x), self.prepareTensorForPlotting(y_lower), self.prepareTensorForPlotting(y_upper), color=band_color, alpha=alpha_band, linewidth=0)
        return line

    def plotViolin2D(
        self,
        ax: Axes,
        values,
        position: float = 0.0,
        color=None,
        vert: bool = False,
        width: float = 0.65,
        alpha_body: float = 0.30,
        bw_method: float = 0.15,
        show_quartiles: bool = True,
        show_median: bool = True,
        show_points: bool = False,
        point_alpha: float = 0.07,
        point_size: float = 2.0,
        seed: int = 42,
    ) -> dict:
        """Plot the distribution of values as a violin at position, with optional quartiles, median and points.

        Call once per group with increasing position to compare distributions.
        """
        values = np.asarray(self.prepareTensorForPlotting(values))

        # Draw the violin body and adopt its color when none is given.
        vp = ax.violinplot([values], positions=[position], vert=vert, widths=width, showmedians=False, showextrema=False, bw_method=bw_method)
        for body in vp["bodies"]:
            if color is not None:
                body.set_facecolor(color)
                body.set_edgecolor(color)
            body.set_alpha(alpha_body)
        color = color if color is not None else vp["bodies"][0].get_facecolor()[0]

        # Map (distribution, position) coordinates to (x, y) by orientation.
        def _xy(dist, pos):
            return (pos, dist) if vert else (dist, pos)

        q1, med, q3 = np.percentile(values, [25, 50, 75])
        if show_quartiles:
            ax.plot(*_xy([q1, q3], [position, position]), color=color, linewidth=2.5, solid_capstyle="round", zorder=3)
        if show_median:
            ax.scatter(*_xy([med], [position]), color=color, s=30, zorder=4, edgecolors="white", linewidths=0.8)
        if show_points:
            rng = np.random.default_rng(seed)
            jitter = position + rng.uniform(-0.22, 0.22, len(values))
            ax.scatter(*_xy(values, jitter), color=color, alpha=point_alpha, s=point_size, zorder=2, linewidths=0)
        return vp

    def plotData3D(self, ax: Axes, x, y, z, style: str = "-", label: str | None = None, color=None, alpha: float = 1.0, markersize: float = 2.0, linewidth: float = 1.0) -> None:
        x, y, z = (self.prepareTensorForPlotting(v) for v in (x, y, z))
        ax.plot(x, y, z, style, label=label, color=color, alpha=alpha, markersize=markersize, linewidth=linewidth)
        if getattr(ax, "axis_equal", False):
            ax.axis("equal")

    def plotLineWithColorMap2D(self, ax: Axes, x, y, cmap, linewidth: float = 1.0, idx_segment: Sequence[int] | None = None, alpha=None) -> None:
        """Plot a line whose color follows the sample index through cmap."""
        self._plotLineWithColorMap(ax, [x, y], cmap, linewidth, idx_segment, alpha)
        ax.autoscale()

    def plotLineWithColorMap3D(self, ax: Axes, x, y, z, cmap, linewidth: float = 1.0, idx_segment: Sequence[int] | None = None, alpha=None) -> None:
        """Plot a 3D line whose color follows the sample index through cmap."""
        self._plotLineWithColorMap(ax, [x, y, z], cmap, linewidth, idx_segment, alpha)
        ax.autoscale()

    def _plotLineWithColorMap(self, ax: Axes, coords: list, cmap, linewidth: float, idx_segment: Sequence[int] | None, alpha) -> None:
        coords = [np.asarray(self.prepareTensorForPlotting(c)) for c in coords]
        nb_data = coords[0].shape[0]
        if idx_segment is None:
            idx_segment = np.arange(nb_data)
        nb_data_segment = len(idx_segment)
        if alpha is None:
            alpha = np.ones(nb_data_segment)

        # Build consecutive point pairs and color them by their index in the full line.
        points = np.array([c[idx_segment] for c in coords]).T.reshape(-1, 1, len(coords))
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        collection = (LineCollection if len(coords) == 2 else Line3DCollection)(segments, cmap=cmap, norm=plt.Normalize(0, nb_data - 1))
        collection.set_array(np.linspace(idx_segment[0], idx_segment[-1], nb_data_segment))
        collection.set_linewidth(linewidth)
        collection.set_alpha(alpha)
        if len(coords) == 2:
            ax.add_collection(collection)
        else:
            ax.add_collection3d(collection)

    def drawArrowRight2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing right at its last point."""
        head_x = [x[-1] - length, x[-1], x[-1] - length]
        head_y = [y[-1] + width, y[-1], y[-1] - width]
        self.plotData2D(ax, list(x) + head_x, list(y) + head_y, style="-", color=color, linewidth=linewidth, alpha=alpha)

    def drawArrowLeft2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing left at its last point."""
        head_x = [x[-1] + length, x[-1], x[-1] + length]
        head_y = [y[-1] + width, y[-1], y[-1] - width]
        self.plotData2D(ax, list(x) + head_x, list(y) + head_y, style="-", color=color, linewidth=linewidth, alpha=alpha)

    def drawArrowUp2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing up at its last point."""
        head_x = [x[-1] - width, x[-1], x[-1] + width]
        head_y = [y[-1] - length, y[-1], y[-1] - length]
        self.plotData2D(ax, list(x) + head_x, list(y) + head_y, style="-", color=color, linewidth=linewidth, alpha=alpha)

    def drawArrowDown2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing down at its last point."""
        head_x = [x[-1] - width, x[-1], x[-1] + width]
        head_y = [y[-1] + length, y[-1], y[-1] + length]
        self.plotData2D(ax, list(x) + head_x, list(y) + head_y, style="-", color=color, linewidth=linewidth, alpha=alpha)

    def plotFrame2D(self, ax: Axes, A: np.ndarray, b: np.ndarray, color, scale: float = 1.0, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the two axes (columns of A) of a 2D coordinate frame at origin b."""
        for col in range(2):
            axis = A[:, col] / np.linalg.norm(A[:, col]) * scale
            self.plotData2D(ax, [b[0], b[0] + axis[0]], [b[1], b[1] + axis[1]], "-", color=color, linewidth=linewidth, alpha=alpha)

    def plotUnitCircle(self, ax: Axes, color=(0.3, 0.3, 0.3)) -> None:
        angle = np.linspace(0, 2 * np.pi, 100)
        self.plotData2D(ax, np.cos(angle), np.sin(angle), "-", color=color)

    def plotUnitSphere(self, ax: Axes, color=(0.3, 0.3, 0.3), alpha: float = 0.5) -> None:
        theta, phi = np.meshgrid(np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 20))
        ax.plot_wireframe(np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi), color=color, alpha=alpha, linewidth=0.5)

    def getColorOrder(self) -> np.ndarray:
        """MATLAB default color order, shape (7, 3)."""
        return COLOR_ORDER.copy()

    def set_grouped_legend(self, fig: Figure, handles: list, labels: list[str], nb_cols: int = 3, offset_vertical_padding: float = 0.04) -> None:
        """Place one shared legend centered below all subplots."""
        # Measure the legend height with a temporary legend before placing the final one.
        legend = fig.legend(handles, labels, loc="center", ncol=nb_cols)
        fig.canvas.draw()
        bbox = legend.get_window_extent().transformed(fig.transFigure.inverted())
        legend.remove()
        offset_vertical = -bbox.height - offset_vertical_padding
        fig.legend(handles, labels, loc="lower center", ncol=nb_cols, bbox_to_anchor=(0.5, offset_vertical), bbox_transform=fig.transFigure, frameon=False)

    def clear(self, ax: Axes) -> None:
        ax.clear()

    def clear_lines(self, ax: Sequence[Axes]) -> None:
        """Remove all lines from the given axes, keeping labels and limits."""
        for a in ax:
            for line in a.get_lines():
                line.remove()
