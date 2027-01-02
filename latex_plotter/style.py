"""Global style: font size, color order and the schematic color palette."""

from collections.abc import Sequence

import numpy as np

# Font size in pt; adjust to match the LaTeX document (see ``set_latex_fontsize``).
LATEX_FONT_SIZE = 6.0
THESIS_FONT_SIZE = 9.0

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


def get_latex_fontsize() -> float:
    return LATEX_FONT_SIZE


def set_latex_fontsize(font_size: float) -> None:
    """Set the default font size (pt) used by every ``Plotter`` created afterwards."""
    global LATEX_FONT_SIZE
    LATEX_FONT_SIZE = float(font_size)


def tint_color(rgb: Sequence[float], white_mix: float = 0.88) -> tuple[float, float, float]:
    """Blend an RGB color in [0, 1] with white by ``white_mix`` for soft box backgrounds."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    return (
        r + (1.0 - r) * white_mix,
        g + (1.0 - g) * white_mix,
        b + (1.0 - b) * white_mix,
    )


def darken_color(rgb: Sequence[float], black_mix: float = 0.28) -> tuple[float, float, float]:
    """Blend an RGB color in [0, 1] with black by ``black_mix`` for crisp edges and accents."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    scale = 1.0 - float(black_mix)
    return (r * scale, g * scale, b * scale)


def get_diagram_palette() -> dict[str, tuple[float, float, float]]:
    """Color dictionary for schematics and data plots: COLOR_ORDER accents, ``*_bg`` tints and neutrals."""
    accents = {
        "blue": (COLOR_ORDER[0], 0.90),
        "orange": (COLOR_ORDER[1], 0.90),
        "gold": (COLOR_ORDER[2], 0.88),
        "purple": (COLOR_ORDER[3], 0.90),
        "green": (COLOR_ORDER[4], 0.89),
        "cyan": (COLOR_ORDER[5], 0.90),
        "brown": (COLOR_ORDER[6], 0.90),
    }
    palette: dict[str, tuple[float, float, float]] = {}
    for name, (rgb, white_mix) in accents.items():
        palette[name] = tuple(float(c) for c in rgb)
        palette[f"{name}_bg"] = tint_color(rgb, white_mix)
    palette.update(
        {
            "dark": (0.12, 0.16, 0.23),
            "muted": (0.30, 0.36, 0.45),
            "axis": (0.46, 0.51, 0.60),
            "grid": (0.855, 0.886, 0.922),
            "border": (0.78, 0.82, 0.87),
            "panel": (0.973, 0.980, 0.988),
            "gray_bg": (0.945, 0.960, 0.976),
            "white": (1.0, 1.0, 1.0),
        }
    )
    return palette


def get_outcome_palette() -> dict[str, tuple[float, float, float]]:
    """Ordered 4-step semantic outcome palette (success -> partial -> failure) plus neutral."""
    pal = get_diagram_palette()
    return {
        "success": pal["green"],
        "partial_high": (0.945, 0.788, 0.298),
        "partial_low": (0.882, 0.455, 0.149),
        "failure": (0.792, 0.310, 0.302),
        "neutral": pal["border"],
    }


def get_thesis_pillar_palette() -> dict[str, tuple[float, float, float]]:
    """Shared thesis pillar colors derived from ``get_diagram_palette``."""
    pal = get_diagram_palette()
    return {
        **pal,
        "recover": pal["blue"],
        "recover_bg": pal["blue_bg"],
        "enforce": pal["orange"],
        "enforce_bg": pal["orange_bg"],
        "resolve": pal["green"],
        "resolve_bg": pal["green_bg"],
    }
