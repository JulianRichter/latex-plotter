"""Figure sizes for LaTeX documents and figure export."""

import os

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Figure height / width ratio (0.65 is close to the golden ratio).
HW_RATIO = 0.65

# Column widths of the IEEE two-column template, thesis textwidth (A4, 30mm margins), and A0 poster.
ONE_COLUMN_WIDTH_CM = 8.85553
TWO_COLUMN_WIDTH_CM = 18.0
THESIS_WIDTH_CM = 15.0
A0_WIDTH_CM = 84.111


def cm_to_inch(cm: float) -> float:
    return cm / 2.54


def px_to_inch(px: float, dpi: float = 150) -> float:
    return px / dpi


def _figsize(width_cm: float, hw_ratio: float) -> tuple[float, float]:
    width_inch = cm_to_inch(width_cm)
    return width_inch, width_inch * hw_ratio


def get_latex_figsize_one_column_style(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    """(width, height) in inches of a figure spanning one column of a two-column paper."""
    return _figsize(ONE_COLUMN_WIDTH_CM, hw_ratio)


def get_latex_figsize_two_column_style(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    """(width, height) in inches of a figure spanning both columns of a two-column paper."""
    return _figsize(TWO_COLUMN_WIDTH_CM, hw_ratio)


def get_latex_figsize_thesis_style(hw_ratio: float = HW_RATIO, width_fraction: float = 1.0) -> tuple[float, float]:
    """(width, height) in inches of a figure sized to ``width_fraction * THESIS_WIDTH_CM``."""
    if not (0.0 < width_fraction <= 1.0):
        raise ValueError(f"width_fraction must be in (0, 1], got {width_fraction}")
    return _figsize(THESIS_WIDTH_CM * width_fraction, hw_ratio)


def get_figsize_A0_one_column(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    return _figsize(A0_WIDTH_CM, hw_ratio)


def get_figsize_A0_two_column(hw_ratio: float = HW_RATIO) -> tuple[float, float]:
    return _figsize(A0_WIDTH_CM / 2, hw_ratio)


def get_figsize_1920_1080() -> tuple[float, float]:
    return px_to_inch(1920), px_to_inch(1080)


def saveFigure(
    file_path: str,
    fig: Figure | None = None,
    *,
    pad_inches: float = 0.0,
    dpi: int | None = None,
    facecolor: str | None = None,
) -> None:
    """Save a figure as ``file_path``.png and ``file_path``.pdf (without extension)."""
    if fig is None:
        fig = plt.gcf()
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    save_kw: dict = {"bbox_inches": "tight", "pad_inches": pad_inches}
    if dpi is not None:
        save_kw["dpi"] = dpi
    if facecolor is not None:
        save_kw["facecolor"] = facecolor
    for extension in ("png", "pdf"):
        fig.savefig(f"{file_path}.{extension}", **save_kw)
        print(f"Exported file: {file_path}.{extension}")
