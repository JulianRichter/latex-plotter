"""Smoke and unit tests for latex_plotter (run with ``pytest``)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from latex_plotter import (
    Plotter,
    axes_hw_ratio,
    crop_image_to_aspect,
    darken_color,
    get_diagram_palette,
    get_latex_figsize_one_column_style,
    get_latex_figsize_thesis_style,
    get_outcome_palette,
    get_thesis_pillar_palette,
    merge_images_horizontal,
    saveFigure,
    set_latex_fontsize,
    tint_color,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_figsize_one_column_respects_hw_ratio():
    w, h = get_latex_figsize_one_column_style(0.5)
    assert h == pytest.approx(0.5 * w)


def test_figsize_thesis_style_respects_fraction_and_ratio():
    w_full, h_full = get_latex_figsize_thesis_style(0.5)
    w_half, h_half = get_latex_figsize_thesis_style(0.5, width_fraction=0.5)
    assert h_full == pytest.approx(0.5 * w_full)
    assert w_half == pytest.approx(0.5 * w_full)
    assert h_half == pytest.approx(0.5 * h_full)
    with pytest.raises(ValueError):
        get_latex_figsize_thesis_style(0.5, width_fraction=1.5)


def test_thesis_pillar_palette_has_semantic_keys():
    pal = get_thesis_pillar_palette()
    for pillar in ("recover", "enforce", "resolve"):
        assert pillar in pal and f"{pillar}_bg" in pal


def test_palette_has_accents_tints_and_neutrals():
    pal = get_diagram_palette()
    for name in ("blue", "orange", "green", "gold", "purple", "cyan", "brown"):
        assert name in pal and f"{name}_bg" in pal
    for name in ("dark", "muted", "border", "panel", "gray_bg", "white"):
        assert name in pal


def test_merge_images_takes_left_part_from_left_image():
    left, right = np.zeros((4, 10, 3)), np.ones((4, 10, 3))
    out = merge_images_horizontal(left, right, split=0.5)
    assert out[:, :5].max() == 0 and out[:, 5:].min() == 1
    with pytest.raises(ValueError):
        merge_images_horizontal(left, np.ones((4, 8, 3)))


@pytest.mark.parametrize("aspect", [0.5, 1.0, 2.0])
def test_crop_matches_aspect_and_stays_inside(aspect):
    img = np.zeros((100, 200, 3))
    out = crop_image_to_aspect(img, aspect, x_center=0.95, y_center=0.05, zoom=0.6)
    assert out.shape[1] / out.shape[0] == pytest.approx(aspect, rel=0.05)
    assert out.shape[0] <= 100 and out.shape[1] <= 200


def test_canvas_hw_ratio_matches_request():
    fig, ax = Plotter().figureCanvas(hw_ratio=0.4)
    assert axes_hw_ratio(ax) == pytest.approx(0.4)


def test_image_box_is_not_distorted():
    plotter = Plotter()
    fig, ax = plotter.figureCanvas(hw_ratio=0.5)
    img = np.random.rand(90, 160, 3)
    plotter.drawImageBox(ax, img, 0.1, 0.1, 0.4, 0.4)
    shown = ax.images[0].get_array()
    box_aspect = (0.4 / 0.4) / 0.5
    assert shown.shape[1] / shown.shape[0] == pytest.approx(box_aspect, rel=0.05)


def test_image_panel_falls_back_to_placeholder_for_missing_file(tmp_path):
    plotter = Plotter()
    fig, ax = plotter.figureCanvas()
    plotter.drawImagePanel(ax, 0.1, 0.1, 0.5, 0.8, "Header", tmp_path / "missing.png", footer="Footer")
    assert not ax.images


def test_boxes_and_arrows_render(tmp_path):
    plotter = Plotter()
    fig, ax = plotter.figureCanvas()
    plotter.drawBox(ax, 0.1, 0.1, 0.3, 0.3, title="Title", subtitle="Subtitle")
    plotter.drawHeaderBox(ax, 0.5, 0.1, 0.3, 0.3, header="Header")
    plotter.drawArrow(ax, 0.4, 0.2, 0.5, 0.2)
    saveFigure(str(tmp_path / "diagram"), fig)
    assert (tmp_path / "diagram.pdf").exists() and (tmp_path / "diagram.png").exists()


def test_data_plots_and_arrows_render():
    plotter = Plotter()
    fig, ax = plotter.figure2D(1, 2)
    t = np.linspace(0, 1, 20)
    plotter.plotData2D(ax[0], t, t)
    plotter.plotDataWithBand2D(ax[1], t, t, t - 0.1, t + 0.1)
    for draw in (plotter.drawArrowRight2D, plotter.drawArrowLeft2D, plotter.drawArrowUp2D, plotter.drawArrowDown2D):
        draw(ax[0], [0.0, 0.5], [0.0, 0.5], 0.05, 0.02)
    fig3, ax3 = plotter.figure3D()
    plotter.plotData3D(ax3[0], t, t, t)


def test_font_size_default_can_be_changed():
    from latex_plotter import style

    old = style.LATEX_FONT_SIZE
    try:
        set_latex_fontsize(9.0)
        assert Plotter().font_size == 9.0
    finally:
        set_latex_fontsize(old)


class _DummyTensor:
    """Minimal torch-like tensor stub to verify automatic CPU/numpy conversion."""

    def __init__(self, data):
        self._data = np.asarray(data, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._data


def test_color_helpers_and_outcome_palette():
    pal = get_diagram_palette()
    assert "axis" in pal and "grid" in pal
    lighter = tint_color(pal["green"], 0.5)
    darker = darken_color(pal["green"], 0.3)
    assert all(l > g > d for l, g, d in zip(lighter, pal["green"], darker))

    out = get_outcome_palette()
    for key in ("success", "partial_high", "partial_low", "failure", "neutral"):
        assert key in out and len(out[key]) == 3


def test_grouped_bars_stacked_bars_bracket_and_style_axes():
    plotter = Plotter()
    fig, ax = plotter.figure2D(1, 2)
    pal = plotter.getDiagramPalette()
    out = plotter.getOutcomePalette()

    offsets, containers = plotter.plotGroupedBars2D(
        ax[0],
        _DummyTensor([0, 1]),
        [
            {"label": "A", "values": _DummyTensor([70.0, 50.0]), "errors": _DummyTensor([3.0, 4.0]), "color": pal["green"]},
            {"label": "B", "values": [55.0, 88.0], "errors": [2.0, 5.0], "color": pal["orange"]},
        ],
        inside_threshold=82.0,
    )
    assert len(offsets) == 2 and len(containers) == 2
    plotter.addComparisonBracket2D(ax[0], offsets[0], offsets[1], 80.0, 83.0, "+15 pp")
    plotter.style_axes(ax[0], grid_axis="y")
    plotter.set_top_legend(ax[0], ncol=2)

    plotter.plotStackedBarsH2D(
        ax[1],
        _DummyTensor([0, 1]),
        _DummyTensor([[12, 3, 2, 3], [2, 1, 2, 15]]),
        [out["success"], out["partial_high"], out["partial_low"], out["failure"]],
        labels=["Full", "Pick", "Select", "Fail"],
    )
    plotter.style_axes(ax[1], grid_axis="x")
    assert not ax[1].spines["top"].get_visible()
    assert ax[1].spines["bottom"].get_visible()
