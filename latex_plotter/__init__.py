"""LaTeX Plotter: matplotlib helpers for paper and thesis figures.

    from latex_plotter import Plotter, saveFigure

    plotter = Plotter()
    fig, ax = plotter.figure2D(x_label="Time $t$", y_label="$f(t)$")
    plotter.plotData2D(ax[0], t, y, label="data")
    saveFigure("figures/example", fig)

Modules:
    sizes     figure sizes for LaTeX columns, ``saveFigure``
    style     font size, color order, schematic palette
    images    numpy helpers for images embedded in figures
    plots     ``DataPlotter``: data plots, figure/legend helpers
    diagrams  ``DiagramPlotter``: boxes, arrows, image cards for schematics
"""

from .diagrams import DiagramPlotter, axes_hw_ratio
from .images import crop_image_to_aspect, merge_images_horizontal
from .plots import DataPlotter
from .sizes import (
    HW_RATIO,
    THESIS_WIDTH_CM,
    cm_to_inch,
    get_figsize_1920_1080,
    get_figsize_A0_one_column,
    get_figsize_A0_two_column,
    get_latex_figsize_one_column_style,
    get_latex_figsize_thesis_style,
    get_latex_figsize_two_column_style,
    px_to_inch,
    saveFigure,
)
from .style import (
    ARROW_COLOR,
    COLOR_ORDER,
    THESIS_FONT_SIZE,
    darken_color,
    get_diagram_palette,
    get_latex_fontsize,
    get_outcome_palette,
    get_thesis_pillar_palette,
    set_latex_fontsize,
    tint_color,
)


class Plotter(DataPlotter, DiagramPlotter):
    """Data plots and schematic drawing helpers with consistent LaTeX-sized styling."""


__all__ = [
    "ARROW_COLOR",
    "COLOR_ORDER",
    "HW_RATIO",
    "THESIS_FONT_SIZE",
    "THESIS_WIDTH_CM",
    "DataPlotter",
    "DiagramPlotter",
    "Plotter",
    "axes_hw_ratio",
    "cm_to_inch",
    "crop_image_to_aspect",
    "darken_color",
    "get_diagram_palette",
    "get_figsize_1920_1080",
    "get_figsize_A0_one_column",
    "get_figsize_A0_two_column",
    "get_latex_figsize_one_column_style",
    "get_latex_figsize_thesis_style",
    "get_latex_figsize_two_column_style",
    "get_latex_fontsize",
    "get_outcome_palette",
    "get_thesis_pillar_palette",
    "merge_images_horizontal",
    "px_to_inch",
    "saveFigure",
    "set_latex_fontsize",
    "tint_color",
]
