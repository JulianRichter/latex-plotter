"""Data plots (lines, bands, violins, colormapped lines) and figure/legend helpers."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .base import BasePlotter
from .style import ARROW_COLOR


class DataPlotter(BasePlotter):
    """Figure factories and plotting helpers for data (2D / 3D)."""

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

    def _drawArrowHead2D(self, ax: Axes, x, y, head_dx: tuple, head_dy: tuple, color, linewidth: float, alpha: float) -> None:
        """Draw the polyline (x, y) followed by an arrow head given as offsets from its last point."""
        head_x = [x[-1] + dx for dx in head_dx]
        head_y = [y[-1] + dy for dy in head_dy]
        self.plotData2D(ax, list(x) + head_x, list(y) + head_y, style="-", color=color, linewidth=linewidth, alpha=alpha)

    def drawArrowRight2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing right at its last point."""
        self._drawArrowHead2D(ax, x, y, (-length, 0.0, -length), (width, 0.0, -width), color, linewidth, alpha)

    def drawArrowLeft2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing left at its last point."""
        self._drawArrowHead2D(ax, x, y, (length, 0.0, length), (width, 0.0, -width), color, linewidth, alpha)

    def drawArrowUp2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing up at its last point."""
        self._drawArrowHead2D(ax, x, y, (-width, 0.0, width), (-length, 0.0, -length), color, linewidth, alpha)

    def drawArrowDown2D(self, ax: Axes, x: list[float], y: list[float], length: float, width: float, color=ARROW_COLOR, linewidth: float = 1.0, alpha: float = 1.0) -> None:
        """Draw the polyline (x, y) with an arrow head pointing down at its last point."""
        self._drawArrowHead2D(ax, x, y, (-width, 0.0, width), (length, 0.0, length), color, linewidth, alpha)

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
