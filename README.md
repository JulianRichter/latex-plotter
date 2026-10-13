# LaTeX Plotter

Single-file matplotlib helpers for paper figures sized and styled for LaTeX
documents. Depends only on numpy and matplotlib; torch tensors are converted
automatically when passed in.

## Installation

Install the package, or copy `latex_plotter.py` into a project:

```bash
pip install -e .
```

## Usage

```python
import numpy as np
from latex_plotter import Plotter, get_latex_figsize_two_column_style, saveFigure

t = np.linspace(0, 1, 100)
plotter = Plotter()
fig, ax = plotter.figure2D(1, 2, x_label="Time $t$", figsize=get_latex_figsize_two_column_style(0.3))
plotter.plotData2D(ax[0], t, np.sin(6 * t), label="sin")
plotter.plotDataWithBand2D(ax[1], t, t, t - 0.1, t + 0.1, label="mean $\\pm$ std")
saveFigure("figures/example", fig)  # writes figures/example.png and figures/example.pdf
```

`examples/simple_plots.py` covers 2D/3D figures, subplots and histograms.

## Contents

| Group | Functions |
| --- | --- |
| Sizes | `get_latex_figsize_one_column_style`, `get_latex_figsize_two_column_style`, `get_figsize_A0_one_column`, `get_figsize_A0_two_column`, `get_figsize_1920_1080`, `cm_to_inch`, `px_to_inch` |
| Style | `LATEX_FONT_SIZE`, `HW_RATIO`, `Plotter.set_default_properties`, `Plotter.getColorOrder` |
| Figures | `Plotter.figure2D`, `Plotter.figure3D`, `Plotter.set_grouped_legend`, `saveFigure` |
| Data | `plotData2D`, `plotData3D`, `plotDataWithBand2D`, `plotViolin2D`, `plotLineWithColorMap2D`, `plotLineWithColorMap3D` |
| Annotations | `drawArrowRight2D`, `drawArrowLeft2D`, `drawArrowUp2D`, `drawArrowDown2D`, `plotFrame2D`, `plotUnitCircle`, `plotUnitSphere` |

Set `latex_plotter.LATEX_FONT_SIZE` before creating a `Plotter`, or pass
`Plotter(font_size=...)`, to match the font size of your document.
