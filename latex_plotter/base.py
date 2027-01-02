"""Shared base class of the plotters: font size, rcParams and tensor conversion."""

import matplotlib.pyplot as plt

from .sizes import get_latex_figsize_one_column_style
from .style import ARROW_COLOR, COLOR_ORDER, get_diagram_palette, get_latex_fontsize, get_outcome_palette  # noqa: F401


class BasePlotter:
    """Holds the style settings shared by ``DataPlotter`` and ``DiagramPlotter``."""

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

    def prepareTensorForPlotting(self, x):
        """Convert torch tensors (or lists of them) to numpy arrays; other inputs pass through."""
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        if isinstance(x, list):
            return [xi.detach().cpu().numpy() if hasattr(xi, "detach") else xi for xi in x]
        return x

    def getColorOrder(self):
        """MATLAB default color order, shape (7, 3)."""
        return COLOR_ORDER.copy()

    def getDiagramPalette(self) -> dict[str, tuple[float, float, float]]:
        """Publication-consistent color dictionary derived from the color order."""
        return get_diagram_palette()

    def getOutcomePalette(self) -> dict[str, tuple[float, float, float]]:
        """Semantic 4-step outcome palette (success -> partial -> failure) plus neutral."""
        return get_outcome_palette()

