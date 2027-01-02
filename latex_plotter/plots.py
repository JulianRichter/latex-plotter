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

    def style_axes(
        self,
        ax: Axes,
        *,
        grid_axis: str | None = "y",
        hide_spines: Sequence[str] = ("top", "right"),
        spine_color=None,
        spine_linewidth: float = 0.75,
        grid_color=None,
        grid_linewidth: float = 0.6,
        grid_alpha: float = 1.0,
        tick_color=None,
        tick_labelsize: float | None = None,
    ) -> None:
        """Apply consistent publication-grade spine, tick, and grid styling to a 2D axes."""
        pal = self.getDiagramPalette()
        spine_color = pal["axis"] if spine_color is None else spine_color
        grid_color = pal["grid"] if grid_color is None else grid_color
        tick_color = pal["dark"] if tick_color is None else tick_color

        for side in ("top", "right", "bottom", "left"):
            if side in hide_spines:
                ax.spines[side].set_visible(False)
            else:
                ax.spines[side].set_visible(True)
                ax.spines[side].set_color(spine_color)
                ax.spines[side].set_linewidth(spine_linewidth)

        if grid_axis is not None:
            ax.grid(True, axis=grid_axis, color=grid_color, alpha=grid_alpha, linewidth=grid_linewidth, zorder=0)
            ax.set_axisbelow(True)
        else:
            ax.grid(False)

        tick_kw: dict = {"colors": tick_color, "color": spine_color}
        if tick_labelsize is not None:
            tick_kw["labelsize"] = tick_labelsize
        ax.tick_params(axis="both", **tick_kw)

    def plotGroupedBars2D(
        self,
        ax: Axes,
        x,
        series: Sequence[dict],
        *,
        bar_width: float | None = None,
        group_width: float = 0.78,
        bar_gap: float = 0.012,
        capsize: float = 2.0,
        err_linewidth: float = 0.85,
        err_color=None,
        show_values: bool = True,
        value_fmt: str = "{:.1f}",
        value_fontsize: float | None = None,
        value_offset: float = 1.8,
        inside_threshold: float | None = None,
        inside_offset: float = 3.0,
        zorder: int = 3,
    ) -> tuple[np.ndarray, list]:
        """Plot grouped vertical bars with optional error bars and crisp value annotations.

        Each entry in ``series`` is a dict with ``values`` (array or torch tensor) and optional keys:
        ``errors``, ``label``, ``color``, ``edgecolor``, ``linewidth``, ``alpha``, ``hatch``,
        ``value_color``, and ``value_weight``.
        """
        pal = self.getDiagramPalette()
        x_arr = np.asarray(self.prepareTensorForPlotting(x), dtype=float)
        n_series = len(series)
        if n_series == 0:
            return np.array([]), []

        if bar_width is None:
            bar_width = (group_width - bar_gap * max(n_series - 1, 0)) / n_series
        offsets = (np.arange(n_series) - 0.5 * (n_series - 1)) * (bar_width + bar_gap)
        err_color = pal["dark"] if err_color is None else err_color
        val_fs = (self.font_size - 1.5) if value_fontsize is None else value_fontsize
        default_colors = self.getColorOrder()

        containers = []
        for idx, spec in enumerate(series):
            vals = np.asarray(self.prepareTensorForPlotting(spec["values"]), dtype=float)
            errs = spec.get("errors")
            if errs is not None:
                errs = np.asarray(self.prepareTensorForPlotting(errs), dtype=float)
            fc = spec.get("color", default_colors[idx % len(default_colors)])
            ec = spec.get("edgecolor", "none")
            lw = spec.get("linewidth", 0.0 if ec == "none" else 0.8)
            alpha = spec.get("alpha", 1.0)
            hatch = spec.get("hatch")
            xs = x_arr + offsets[idx]

            bars = ax.bar(
                xs,
                vals,
                width=bar_width,
                color=fc,
                edgecolor=ec,
                linewidth=lw,
                alpha=alpha,
                hatch=hatch,
                label=spec.get("label"),
                zorder=zorder,
            )
            containers.append(bars)

            if errs is not None:
                ax.errorbar(
                    xs,
                    vals,
                    yerr=errs,
                    fmt="none",
                    ecolor=err_color,
                    elinewidth=err_linewidth,
                    capsize=capsize,
                    capthick=err_linewidth,
                    zorder=zorder + 2,
                )

            if show_values:
                val_color = spec.get("value_color", pal["dark"])
                val_weight = spec.get("value_weight", "normal")
                err_iter = errs if errs is not None else np.zeros_like(vals)
                for cx, val, sd in zip(xs, vals, err_iter):
                    if inside_threshold is not None and val >= inside_threshold:
                        ax.text(
                            cx,
                            val - sd - inside_offset,
                            value_fmt.format(val),
                            ha="center",
                            va="top",
                            fontsize=val_fs,
                            fontweight="bold",
                            color="white",
                            zorder=zorder + 3,
                        )
                    else:
                        ax.text(
                            cx,
                            val + sd + value_offset,
                            value_fmt.format(val),
                            ha="center",
                            va="bottom",
                            fontsize=val_fs,
                            fontweight=val_weight,
                            color=val_color,
                            zorder=zorder + 3,
                        )
        return offsets, containers

    def plotStackedBarsH2D(
        self,
        ax: Axes,
        y,
        segments,
        colors: Sequence,
        *,
        labels: Sequence[str] | None = None,
        height: float = 0.42,
        edgecolor="white",
        linewidth: float = 0.65,
        zorder: int = 3,
    ) -> None:
        """Plot horizontal stacked bars for row-wise partition counts or proportions.

        ``segments`` has shape ``(n_rows, n_parts)`` (numpy array, list, or torch tensor).
        """
        y_arr = np.asarray(self.prepareTensorForPlotting(y), dtype=float)
        seg_arr = np.asarray(self.prepareTensorForPlotting(segments), dtype=float)
        if seg_arr.ndim != 2 or seg_arr.shape[0] != len(y_arr):
            raise ValueError(f"segments must have shape ({len(y_arr)}, n_parts), got {seg_arr.shape}")
        if len(colors) < seg_arr.shape[1]:
            raise ValueError("colors must have at least as many entries as segment columns")

        left = np.zeros(len(y_arr), dtype=float)
        for col_idx in range(seg_arr.shape[1]):
            widths = seg_arr[:, col_idx]
            mask = widths > 0
            if np.any(mask):
                ax.barh(
                    y_arr[mask],
                    widths[mask],
                    left=left[mask],
                    height=height,
                    color=colors[col_idx],
                    edgecolor=edgecolor,
                    linewidth=linewidth,
                    label=labels[col_idx] if labels is not None else None,
                    zorder=zorder,
                )
            left = left + widths

    def addComparisonBracket2D(
        self,
        ax: Axes,
        x0: float,
        x1: float,
        y_base: float,
        y_top: float,
        text: str,
        *,
        facecolor=None,
        edgecolor=None,
        text_color=None,
        fontsize: float | None = None,
        linewidth: float = 1.0,
        text_pad: float = 2.0,
        zorder: int = 5,
    ) -> None:
        """Draw a square bracket spanning [x0, x1] with a rounded callout pill above it."""
        pal = self.getDiagramPalette()
        facecolor = pal["panel"] if facecolor is None else facecolor
        edgecolor = pal["muted"] if edgecolor is None else edgecolor
        text_color = pal["dark"] if text_color is None else text_color
        fs = (self.font_size - 1.5) if fontsize is None else fontsize

        ax.plot([x0, x0, x1, x1], [y_base, y_top, y_top, y_base], color=edgecolor, linewidth=linewidth, zorder=zorder)
        ax.text(
            0.5 * (x0 + x1),
            y_top + text_pad,
            text,
            ha="center",
            va="bottom",
            fontsize=fs,
            fontweight="bold",
            linespacing=1.15,
            color=text_color,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=facecolor, edgecolor=edgecolor, linewidth=0.82),
            zorder=zorder + 1,
        )

    def set_top_legend(
        self,
        ax: Axes,
        *,
        handles: list | None = None,
        ncol: int = 3,
        y_offset: float = 1.02,
        fontsize: float | None = None,
        columnspacing: float = 1.0,
        handlelength: float = 1.25,
        handleheight: float = 0.85,
        handletextpad: float = 0.38,
    ):
        """Place a clean frameless horizontal legend centered directly above an axes."""
        pal = self.getDiagramPalette()
        fs = (self.font_size - 1.2) if fontsize is None else fontsize
        kwargs: dict = dict(
            loc="lower center",
            bbox_to_anchor=(0.5, y_offset),
            ncol=ncol,
            frameon=False,
            fontsize=fs,
            columnspacing=columnspacing,
            handlelength=handlelength,
            handleheight=handleheight,
            handletextpad=handletextpad,
            borderpad=0.0,
            labelcolor=pal["dark"],
        )
        if handles is not None:
            kwargs["handles"] = handles
        return ax.legend(**kwargs)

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
