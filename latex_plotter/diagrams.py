"""Schematic / diagram primitives on a normalized [0, 1] x [0, 1] canvas.

All ``draw*`` methods take coordinates in canvas units. Colors default to the shared palette
(see ``style.get_diagram_palette``) so schematics look consistent across figures.
"""

import os

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .base import BasePlotter
from .images import crop_image_to_aspect
from .sizes import HW_RATIO, get_latex_figsize_one_column_style, get_latex_figsize_two_column_style
from .style import ARROW_COLOR

# Vertical text positions inside a box with title + subtitle, as fractions of its height.
_TITLE_Y = 0.67
_SUBTITLE_Y = 0.31


def axes_hw_ratio(ax: Axes) -> float:
    """Physical height / width ratio of an axes, used to keep embedded images undistorted."""
    box = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    return (box.height * fig_h) / (box.width * fig_w)


class DiagramPlotter(BasePlotter):
    """Boxes, arrows, image cards and canvases for schematic figures."""

    def figureCanvas(
        self,
        hw_ratio: float = HW_RATIO,
        two_column: bool = False,
        figsize: tuple[float, float] | None = None,
    ) -> tuple[Figure, Axes]:
        """Create a [0, 1] x [0, 1] schematic canvas filling the whole figure, axes turned off."""
        self.set_default_properties()
        if figsize is None:
            size_fn = get_latex_figsize_two_column_style if two_column else get_latex_figsize_one_column_style
            figsize = size_fn(hw_ratio)
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        return fig, ax

    def drawBox(
        self,
        ax: Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str | None = None,
        subtitle: str | None = None,
        fc=None,
        ec=None,
        lw: float = 0.85,
        pad: float = 0.006,
        rounding_size: float = 0.015,
        ls: str = "-",
        zorder: int = 2,
        title_fontsize: float | None = None,
        sub_fontsize: float | None = None,
        title_color=None,
        sub_color=None,
        align: str = "center",
        linespacing: float = 1.2,
    ) -> FancyBboxPatch:
        """Draw a rounded rectangle with an optional bold title and a lighter subtitle below it."""
        pal = self.getDiagramPalette()
        fc = pal["white"] if fc is None else fc
        ec = pal["border"] if ec is None else ec
        title_color = pal["dark"] if title_color is None else title_color
        sub_color = pal["muted"] if sub_color is None else sub_color

        patch = FancyBboxPatch(
            (x + pad, y + pad),
            w - 2 * pad,
            h - 2 * pad,
            boxstyle=f"round,pad={pad},rounding_size={rounding_size}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
        ax.add_patch(patch)

        title_fs = self.font_size if title_fontsize is None else title_fontsize
        sub_fs = (self.font_size - 0.7) if sub_fontsize is None else sub_fontsize
        if align == "center":
            text_x, ha = x + 0.5 * w, "center"
        else:
            text_x, ha = x + 2.2 * pad + 0.008, "left"
        text_style = dict(ha=ha, va="center", linespacing=linespacing, zorder=zorder + 1)

        if title is not None:
            title_y = y + (_TITLE_Y if subtitle is not None else 0.5) * h
            ax.text(text_x, title_y, title, fontsize=title_fs, fontweight="bold", color=title_color, **text_style)
        if title is not None and subtitle is not None:
            ax.text(text_x, y + _SUBTITLE_Y * h, subtitle, fontsize=sub_fs, color=sub_color, **text_style)
        return patch

    def drawHeaderBox(
        self,
        ax: Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        header: str,
        header_h: float = 0.052,
        fc=None,
        header_fc=None,
        ec=None,
        lw: float = 0.9,
        pad: float = 0.006,
        rounding_size: float = 0.015,
        zorder: int = 2,
        header_fontsize: float | None = None,
        header_color=None,
    ) -> tuple[FancyBboxPatch, FancyBboxPatch]:
        """Draw a card with a tinted header bar at its top. Returns (body, header) patches."""
        pal = self.getDiagramPalette()
        header_fc = pal["gray_bg"] if header_fc is None else header_fc
        body = self.drawBox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, pad=pad, rounding_size=rounding_size, zorder=zorder)
        hdr = self.drawBox(
            ax,
            x,
            y + h - header_h,
            w,
            header_h,
            title=header,
            fc=header_fc,
            ec=ec,
            lw=lw,
            pad=pad,
            rounding_size=rounding_size,
            zorder=zorder + 1,
            title_fontsize=header_fontsize,
            title_color=header_color,
        )
        return body, hdr

    def drawArrow(
        self,
        ax: Axes,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color=ARROW_COLOR,
        lw: float = 0.95,
        mutation_scale: float = 7.5,
        shrinkA: float = 1.0,
        shrinkB: float = 1.0,
        zorder: int = 4,
    ) -> FancyArrowPatch:
        """Draw a straight directed arrow from (x0, y0) to (x1, y1)."""
        arrow = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=f"-|>,head_length={mutation_scale * 0.35},head_width={mutation_scale * 0.24}",
            color=color,
            linewidth=lw,
            zorder=zorder,
            shrinkA=shrinkA,
            shrinkB=shrinkB,
        )
        ax.add_patch(arrow)
        return arrow

    def drawImageBox(
        self,
        ax: Axes,
        image_or_path,
        x: float,
        y: float,
        w: float,
        h: float,
        ec=None,
        lw: float = 0.85,
        zorder: int = 3,
        crop_to_box: bool = True,
        x_center: float = 0.5,
        y_center: float = 0.5,
        zoom: float = 1.0,
    ) -> Rectangle:
        """Embed an image in [x, x+w] x [y, y+h] with a border.

        With ``crop_to_box`` the image is cropped (around ``x_center``, ``y_center``; ``zoom`` <= 1
        zooms in) to the box's physical aspect ratio, so it is never stretched.
        """
        ec = self.getDiagramPalette()["muted"] if ec is None else ec
        img = plt.imread(str(image_or_path)) if isinstance(image_or_path, (str, os.PathLike)) else image_or_path
        if crop_to_box:
            box_aspect = (w / h) / axes_hw_ratio(ax)
            img = crop_image_to_aspect(img, box_aspect, x_center=x_center, y_center=y_center, zoom=zoom)
        ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=zorder, interpolation="bilinear")
        border = Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=lw, zorder=zorder + 1)
        ax.add_patch(border)
        return border

    def drawImagePanel(
        self,
        ax: Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        header: str,
        image_or_path=None,
        footer: str | None = None,
        *,
        fc=None,
        header_fc=None,
        ec=None,
        lw: float = 0.85,
        header_h: float = 0.135,
        footer_h: float = 0.115,
        margin: tuple[float, float] = (0.014, 0.022),
        pad: float = 0.005,
        rounding_size: float = 0.015,
        header_fontsize: float | None = None,
        footer_fontsize: float | None = None,
        x_center: float = 0.5,
        y_center: float = 0.5,
        zoom: float = 1.0,
        placeholder: tuple[str, str | None] = ("Image\nPlaceholder", None),
        zorder: int = 2,
    ) -> tuple[FancyBboxPatch, FancyBboxPatch]:
        """Draw a header card holding an image (or a dashed placeholder when it is missing) and a footer.

        ``margin`` is the (horizontal, vertical) inner margin around the image; the image border uses
        the card's edge color ``ec``. ``placeholder`` is a (title, subtitle) pair.
        """
        pal = self.getDiagramPalette()
        ec = pal["border"] if ec is None else ec
        header_fontsize = (self.font_size - 0.6) if header_fontsize is None else header_fontsize
        footer_fontsize = (self.font_size - 1.1) if footer_fontsize is None else footer_fontsize

        card = self.drawHeaderBox(
            ax, x, y, w, h, header, header_h=header_h, fc=pal["panel"] if fc is None else fc, header_fc=header_fc, ec=ec,
            lw=lw, pad=pad, rounding_size=rounding_size, zorder=zorder, header_fontsize=header_fontsize,
        )

        margin_x, margin_y = margin
        bottom = footer_h if footer is not None else margin_y
        ix, iy = x + margin_x, y + bottom
        iw, ih = w - 2 * margin_x, h - header_h - bottom - margin_y

        is_missing = isinstance(image_or_path, (str, os.PathLike)) and not os.path.exists(image_or_path)
        if image_or_path is None or is_missing:
            title, subtitle = placeholder
            self.drawBox(
                ax, ix, iy, iw, ih, title=title, subtitle=subtitle, ec=pal["border"], lw=lw * 0.95, pad=0.002,
                rounding_size=rounding_size * 0.8, ls="--", zorder=zorder + 1, title_fontsize=header_fontsize - 0.2,
                sub_fontsize=footer_fontsize,
            )
        else:
            self.drawImageBox(
                ax, image_or_path, ix, iy, iw, ih, ec=ec, lw=lw * 0.95, zorder=zorder + 1, x_center=x_center,
                y_center=y_center, zoom=zoom,
            )

        if footer is not None:
            ax.text(
                x + 0.5 * w, y + 0.52 * footer_h, footer, fontsize=footer_fontsize, color=pal["muted"], ha="center",
                va="center", zorder=zorder + 2,
            )
        return card

