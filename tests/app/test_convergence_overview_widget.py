"""Tests for the parent convergence overview widget."""

from __future__ import annotations

from matplotlib.colors import to_hex
from PySide6.QtCore import QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea
import pytest

from mufinder.app import theme as theme_module
from mufinder.app.convergence_display import format_default_criteria
from mufinder.app.convergence_overview_widget import ConvergenceOverviewWidget, _PinnedPlotWidget
from mufinder.app.main_window import MainWindow

# The size of the page inside the main window at its default size on a 1280 x 864 desktop.
_DEFAULT_PAGE_SIZE = QSize(964, 677)


def test_convergence_overview_widget_shows_placeholder_and_emits_navigation(qapp) -> None:
    widget = ConvergenceOverviewWidget()

    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "Not set"),
            ("Criteria", "Not set"),
        ],
        snapshot=None,
        placeholder_message="Adopt a cutoff analysis to pin it here.",
    )
    widget.set_kpoint_panel(
        summary_rows=[
            ("Project default", "Not set"),
            ("Cutoff default", "Not set"),
            ("Criteria", "Not set"),
        ],
        snapshot=None,
        placeholder_message="Adopt a k-point analysis to pin it here.",
    )

    requested: list[str] = []
    widget.open_cutoff_requested.connect(lambda: requested.append("cutoff"))
    widget.open_kpoint_requested.connect(lambda: requested.append("kpoint"))

    assert isinstance(widget._scroll, QScrollArea)
    assert (
        widget._cutoff_card._plot._placeholder.text() == "Adopt a cutoff analysis to pin it here."
    )
    assert (
        widget._kpoint_card._plot._placeholder.text() == "Adopt a k-point analysis to pin it here."
    )
    assert "Project default:" in widget._cutoff_card._summary_labels["Project default"].text()
    assert "Not set" in widget._cutoff_card._summary_labels["Project default"].text()
    assert "Cutoff default:" in widget._kpoint_card._summary_labels["Cutoff default"].text()

    widget._cutoff_card._action_button.click()
    widget._kpoint_card._action_button.click()

    assert requested == ["cutoff", "kpoint"]
    widget.close()


def test_convergence_overview_widget_renders_pinned_snapshots(qapp) -> None:
    widget = ConvergenceOverviewWidget()

    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "550 eV"),
            ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å"),
        ],
        snapshot={
            "default_value": 550.0,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.30, 0.18, 0.05],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        },
        placeholder_message="unused",
    )
    widget.set_kpoint_panel(
        summary_rows=[
            ("Project default", "2 x 2 x 2"),
            ("Cutoff default", "550 eV"),
            ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å"),
        ],
        snapshot={
            "default_value": [2, 2, 2],
            "point_labels": {"8.0": "Grid: 2 x 2 x 2", "27.0": "Grid: 3 x 3 x 3"},
            "plot_data": {
                "cutoffs": [8.0, 27.0],
                "energies": [-10.0, -10.01],
                "forces": [0.10, 0.04],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        },
        placeholder_message="unused",
    )

    assert widget._cutoff_card._plot._placeholder.isHidden() is True
    assert widget._cutoff_card._plot._canvas.isHidden() is False
    assert len(widget._cutoff_card._plot._figure.axes) == 2

    assert widget._kpoint_card._plot._placeholder.isHidden() is True
    assert widget._kpoint_card._plot._canvas.isHidden() is False
    assert len(widget._kpoint_card._plot._figure.axes) == 2
    assert "2 x 2 x 2" in widget._kpoint_card._summary_labels["Project default"].text()
    assert "ΔE ≤" in widget._cutoff_card._summary_labels["Criteria"].text()
    widget.close()


_CUBIC_LATTICE = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]


def _kpoint_snapshot(**extra: object) -> dict[str, object]:
    return {
        "default_value": [3, 3, 3],
        "point_labels": {
            "1.0": "Grid: 1 x 1 x 1",
            "8.0": "Grid: 2 x 2 x 2",
            "27.0": "Grid: 3 x 3 x 3",
            "64.0": "Grid: 4 x 4 x 4",
        },
        "plot_data": {
            "cutoffs": [1.0, 8.0, 27.0, 64.0],
            "energies": [-10.0, -10.01, -10.011, -10.0112],
            "forces": [0.30, 0.10, 0.04, 0.03],
            "energy_threshold": 0.001,
            "force_threshold": 0.05,
            "point_spacings": {"8.0": 0.1, "27.0": 0.067, "64.0": 0.05},
        },
        **extra,
    }


def test_convergence_overview_widget_pinned_kpoint_plot_uses_the_examiner_axis(qapp) -> None:
    widget = ConvergenceOverviewWidget()
    widget.set_kpoint_panel(
        summary_rows=[("Project default", "3 x 3 x 3")],
        snapshot=_kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE),
        placeholder_message="unused",
    )

    energy_ax, force_ax, spacing_ax = widget._kpoint_card._plot._figure.axes
    # k-point count on a log axis along the bottom, without minor ticks.
    assert force_ax.get_xscale() == "log"
    assert force_ax.get_xlabel() == "Number of k-points"
    assert force_ax.xaxis.get_minorticklocs().size == 0
    # Round spacings along the top, at fixed positions.
    assert spacing_ax.get_xlabel() == "K-point spacing (Å⁻¹)"
    spacings = [float(tick.get_text()) for tick in spacing_ax.get_xticklabels()]
    assert spacings and spacings == sorted(spacings, reverse=True)
    # The adopted grid is named once; no point carries a grid label.
    texts = [text.get_text() for text in energy_ax.texts]
    assert texts.count("3×3×3") == 1
    assert not any("2 x 2 x 2" in text or "2x2x2" in text or "2×2×2" in text for text in texts)
    tick_texts = [tick.get_text() for tick in force_ax.get_xticklabels()]
    assert not any("x" in text for text in tick_texts)
    widget.close()


def test_convergence_overview_widget_pinned_kpoint_plot_without_lattice_has_no_spacing_axis(
    qapp,
) -> None:
    widget = ConvergenceOverviewWidget()
    widget.set_kpoint_panel(
        summary_rows=[("Project default", "3 x 3 x 3")],
        snapshot=_kpoint_snapshot(),
        placeholder_message="unused",
    )

    energy_ax, force_ax = widget._kpoint_card._plot._figure.axes
    assert force_ax.get_xscale() == "log"
    assert [text.get_text() for text in energy_ax.texts].count("3×3×3") == 1
    widget.close()


def test_convergence_overview_widget_redraws_a_card_only_when_its_snapshot_changes(
    restore_app_theme, monkeypatch
) -> None:
    from mufinder.app import convergence_overview_widget as overview_module

    qapp = restore_app_theme
    draws: list[str] = []
    restyles: list[bool] = []
    real_draw = overview_module.draw_convergence_plot
    real_restyle = overview_module.restyle_convergence_plot

    def counting_draw(figure, data, **kwargs):
        draws.append(kwargs["kind"])
        return real_draw(figure, data, **kwargs)

    def counting_restyle(figure, axes, **kwargs):
        restyles.append(True)
        return real_restyle(figure, axes, **kwargs)

    monkeypatch.setattr(overview_module, "draw_convergence_plot", counting_draw)
    monkeypatch.setattr(overview_module, "restyle_convergence_plot", counting_restyle)
    widget = ConvergenceOverviewWidget()
    snapshot = _kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE)

    widget.set_kpoint_panel(summary_rows=[], snapshot=snapshot, placeholder_message="unused")
    widget.set_kpoint_panel(summary_rows=[], snapshot=dict(snapshot), placeholder_message="unused")
    assert draws == ["kpoint"]

    changed = _kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE, default_value=[4, 4, 4])
    widget.set_kpoint_panel(summary_rows=[], snapshot=changed, placeholder_message="unused")
    assert draws == ["kpoint", "kpoint"]

    # A placeholder in between means the plot is drawn again when it returns.
    widget.set_kpoint_panel(summary_rows=[], snapshot=None, placeholder_message="none")
    widget.set_kpoint_panel(summary_rows=[], snapshot=changed, placeholder_message="unused")
    assert draws == ["kpoint", "kpoint", "kpoint"]

    # A theme change restyles the active plot in place once; setting the same snapshot is a no-op.
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()
    assert len(draws) == 3
    assert len(restyles) == 1
    widget.set_kpoint_panel(summary_rows=[], snapshot=changed, placeholder_message="unused")
    assert len(draws) == 3

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    qapp.processEvents()
    assert len(draws) == 3
    assert len(restyles) == 2
    widget.close()


def test_convergence_overview_widget_skips_stress_when_data_absent(qapp) -> None:
    widget = ConvergenceOverviewWidget()

    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "550 eV"),
            ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å"),
        ],
        snapshot={
            "default_value": 550.0,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.30, 0.18, 0.05],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
            },
        },
        placeholder_message="unused",
    )

    # Two axes only (energy + force) — no twinx for stress.
    assert len(widget._cutoff_card._plot._figure.axes) == 2

    widget.close()


def test_convergence_overview_widget_renders_stress_overlay_when_present(qapp) -> None:
    widget = ConvergenceOverviewWidget()

    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "550 eV"),
            ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å, ΔS ≤ 0.1 GPa"),
        ],
        snapshot={
            "default_value": 550.0,
            "stress_threshold": 0.1,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.30, 0.18, 0.05],
                "stresses": [1.50, 0.40, 0.08],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
                "stress_threshold": 0.1,
            },
        },
        placeholder_message="unused",
    )

    # Three axes: energy, force, and the twinx stress axis sharing the force subplot.
    axes = widget._cutoff_card._plot._figure.axes
    assert len(axes) == 3
    stress_ax = axes[-1]
    assert "max stress" in stress_ax.get_ylabel()
    assert stress_ax.yaxis.label.get_color() == theme_module.plot_series_colours().stress

    # The stress axis shares the force band: its threshold sits at the force threshold's
    # height, and the Criteria row names it.
    force_ax = axes[1]
    assert force_ax.transData.transform((0.0, 0.05))[1] == pytest.approx(
        stress_ax.transData.transform((0.0, 0.1))[1]
    )
    assert "ΔS ≤ 0.1 GPa" in format_default_criteria(
        method=None, energy_threshold=0.001, force_threshold=0.05, stress_threshold=0.1
    )
    widget.close()


def test_convergence_overview_widget_ignores_partial_stress_payload(qapp) -> None:
    widget = ConvergenceOverviewWidget()

    # stresses provided but stress_threshold missing → must be skipped.
    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "550 eV"),
            ("Criteria", "…"),
        ],
        snapshot={
            "default_value": 550.0,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.30, 0.18, 0.05],
                "stresses": [1.50, 0.40, 0.08],
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
                # stress_threshold intentionally omitted
            },
        },
        placeholder_message="unused",
    )
    assert len(widget._cutoff_card._plot._figure.axes) == 2

    # stresses length mismatched with cutoffs → must be skipped.
    widget.set_cutoff_panel(
        summary_rows=[
            ("Project default", "550 eV"),
            ("Criteria", "…"),
        ],
        snapshot={
            "default_value": 550.0,
            "plot_data": {
                "cutoffs": [300.0, 400.0, 550.0],
                "energies": [-10.0, -10.1, -10.15],
                "forces": [0.30, 0.18, 0.05],
                "stresses": [1.50, 0.40],  # length 2 vs 3
                "energy_threshold": 0.001,
                "force_threshold": 0.05,
                "stress_threshold": 0.1,
            },
        },
        placeholder_message="unused",
    )
    assert len(widget._cutoff_card._plot._figure.axes) == 2
    widget.close()


def test_convergence_overview_widget_plot_colors_follow_active_theme(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    try:
        palette = theme_module.current_palette()

        widget = ConvergenceOverviewWidget()
        widget.set_cutoff_panel(
            summary_rows=[
                ("Project default", "550 eV"),
                ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å"),
            ],
            snapshot={
                "default_value": 550.0,
                "plot_data": {
                    "cutoffs": [300.0, 400.0, 550.0],
                    "energies": [-10.0, -10.1, -10.15],
                    "forces": [0.30, 0.18, 0.05],
                    "energy_threshold": 0.001,
                    "force_threshold": 0.05,
                },
            },
            placeholder_message="unused",
        )

        energy_ax, force_ax = widget._cutoff_card._plot._figure.axes
        assert (
            to_hex(widget._cutoff_card._plot._figure.get_facecolor()).lower()
            == palette.bg_surface_alt.lower()
        )
        assert to_hex(energy_ax.get_facecolor()).lower() == palette.bg_surface.lower()
        assert energy_ax.yaxis.label.get_color().lower() == palette.text_primary.lower()
        assert force_ax.xaxis.label.get_color().lower() == palette.text_primary.lower()
        assert energy_ax.lines[0].get_color() == theme_module.plot_series_colours().energy
        widget.close()
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def _cutoff_snapshot(*, with_stress: bool = False) -> dict[str, object]:
    plot_data: dict[str, object] = {
        "cutoffs": [300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
        "energies": [-5620.0, -5621.5, -5621.8, -5621.85, -5621.86, -5621.86],
        "forces": [0.61, 0.21, 0.08, 0.03, 0.01, 0.01],
        "energy_threshold": 0.001,
        "force_threshold": 0.05,
    }
    if with_stress:
        plot_data["stresses"] = [1.5, 0.4, 0.2, 0.08, 0.05, 0.04]
        plot_data["stress_threshold"] = 0.1
    return {"default_value": 600.0, "plot_data": plot_data}


_FULL_SUMMARY_ROWS = [
    ("Project default", "4 x 4 x 6"),
    ("Cutoff default", "600 eV"),
    ("Functional", "PBE"),
    ("Criteria", "ΔE ≤ 0.001 eV/atom, ΔF ≤ 0.05 eV/Å"),
]


def _pin_both_plots(widget: ConvergenceOverviewWidget) -> None:
    # Each snapshot names its sweep, so each card has its ``Sweep`` row.
    widget.set_cutoff_panel(
        summary_rows=_FULL_SUMMARY_ROWS[:1] + _FULL_SUMMARY_ROWS[2:],
        snapshot={**_cutoff_snapshot(), "sweep_name": "Sweep 1"},
        placeholder_message="unused",
    )
    widget.set_kpoint_panel(
        summary_rows=_FULL_SUMMARY_ROWS,
        snapshot={
            **_kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE),
            "sweep_name": "Spin-polarised PBE sweep",
        },
        placeholder_message="unused",
    )


def _pinned_page(qapp, *, size: QSize = _DEFAULT_PAGE_SIZE) -> ConvergenceOverviewWidget:
    widget = ConvergenceOverviewWidget()
    _pin_both_plots(widget)
    widget.resize(size)
    widget.show()
    qapp.processEvents()
    return widget


def _assert_fits_without_scrolling(widget: ConvergenceOverviewWidget) -> None:
    bar = widget._scroll.verticalScrollBar()
    assert not bar.isVisible()
    assert bar.maximum() == 0
    assert widget._content.height() <= widget._scroll.viewport().height()
    for card in (widget._cutoff_card, widget._kpoint_card):
        canvas = card._plot._canvas
        assert card.geometry().bottom() < widget._content.height()
        assert canvas.height() >= card._plot.minimumHeight()
        # The x axis label of the force panel is inside the visible canvas.
        canvas.draw()
        force_ax = card._plot._figure.axes[1]
        assert force_ax.xaxis.label.get_window_extent(canvas.get_renderer()).y0 >= 0


def test_convergence_overview_keeps_one_line_subtitle_and_no_page_hint(qapp) -> None:
    widget = _pinned_page(qapp)

    subtitle = widget._header.subtitle_label
    assert subtitle.height() <= subtitle.fontMetrics().lineSpacing() + 2
    page_text = " ".join(label.text() for label in widget._content.findChildren(QLabel))
    assert "Each pinned plot" not in page_text
    widget.close()


def test_convergence_overview_fits_the_default_window_with_both_plots_pinned(qapp) -> None:
    widget = _pinned_page(qapp)

    _assert_fits_without_scrolling(widget)
    widget.close()


@pytest.mark.parametrize(
    "page_size",
    [
        # Page dimensions inside a 1160 x 776 MainWindow (with navigator and status bar),
        # and at the narrower page minimum width.
        QSize(936, 674),
        QSize(780, 580),
    ],
    ids=["minimum-window-1160x776", "minimum-page-780x580"],
)
def test_convergence_overview_keeps_ylabels_clear_of_canvas_edge_at_minimum_size(
    qapp, page_size: QSize
) -> None:
    widget = _pinned_page(qapp, size=page_size)
    try:
        for card in (widget._cutoff_card, widget._kpoint_card):
            canvas = card._plot._canvas
            canvas.draw()
            renderer = canvas.get_renderer()
            figure_box = canvas.figure.bbox
            min_margin_px = 4.0 * canvas.devicePixelRatioF()
            for axis in canvas.figure.axes[:2]:
                label_box = axis.yaxis.label.get_window_extent(renderer)
                assert label_box.x0 >= figure_box.x0 + min_margin_px, (
                    f"y-label {axis.get_ylabel()!r} too close to left edge: "
                    f"x0={label_box.x0:.1f} < {min_margin_px:.1f}"
                )
                assert label_box.y0 >= figure_box.y0 and label_box.y1 <= figure_box.y1
    finally:
        widget.close()


def test_convergence_overview_fits_the_main_window_at_its_default_size(qapp) -> None:
    window = MainWindow()
    window.show()
    page = window._convergence_overview_view
    window._main_stack.setCurrentWidget(page)
    _pin_both_plots(page)
    qapp.processEvents()

    assert page.isVisible()
    _assert_fits_without_scrolling(page)
    window.close()


def test_convergence_overview_plots_shrink_back_after_a_larger_window(qapp) -> None:
    # A canvas's size hint follows its current size; that must not hold the page tall.
    widget = _pinned_page(qapp, size=QSize(1600, 1400))
    assert widget._cutoff_card._plot._canvas.height() > 500

    widget.resize(_DEFAULT_PAGE_SIZE)
    qapp.processEvents()

    _assert_fits_without_scrolling(widget)
    assert not widget._scroll.horizontalScrollBar().isVisible()
    widget.close()


def test_convergence_overview_scrolls_only_when_the_window_is_too_short(qapp) -> None:
    widget = _pinned_page(qapp, size=QSize(964, 400))

    assert widget._scroll.verticalScrollBar().maximum() > 0
    assert widget._cutoff_card._plot._canvas.height() >= widget._cutoff_card._plot.minimumHeight()
    widget.close()


def test_convergence_overview_empty_cards_fit_the_default_window(qapp) -> None:
    widget = ConvergenceOverviewWidget()
    for setter in (widget.set_cutoff_panel, widget.set_kpoint_panel):
        setter(summary_rows=_FULL_SUMMARY_ROWS, snapshot=None, placeholder_message="Adopt one.")
    widget.resize(_DEFAULT_PAGE_SIZE)
    widget.show()
    qapp.processEvents()

    assert not widget._scroll.verticalScrollBar().isVisible()
    assert widget._cutoff_card._plot._placeholder.isVisible()
    widget.close()


def _plot_texts_under_pop_out_button(plot: _PinnedPlotWidget) -> list[str]:
    canvas, figure = plot._canvas, plot._figure
    canvas.draw()
    renderer = canvas.get_renderer()
    button = plot._canvas_frame.pop_out_button
    top_left = canvas.mapFromGlobal(button.mapToGlobal(button.rect().topLeft()))
    scale = canvas.devicePixelRatioF()
    left, right = top_left.x() * scale, (top_left.x() + button.width()) * scale
    top = figure.bbox.height - top_left.y() * scale
    bottom = top - button.height() * scale

    hidden = []
    for axes in figure.axes:
        ticks = [
            tick.label1 if tick.label1.get_visible() else tick.label2
            for axis in (axes.xaxis, axes.yaxis)
            for tick in axis.get_major_ticks()
        ]
        for text in [*axes.texts, axes.xaxis.label, axes.yaxis.label, *ticks]:
            if not text.get_text() or not text.get_visible():
                continue
            box = text.get_window_extent(renderer)
            if box.x0 < right and box.x1 > left and box.y0 < top and box.y1 > bottom:
                hidden.append(text.get_text())
    return hidden


@pytest.mark.parametrize(
    "kind, snapshot",
    [
        ("cutoff", _cutoff_snapshot()),
        ("cutoff", _cutoff_snapshot(with_stress=True)),
        # The 0.05 Å⁻¹ spacing tick falls on the densest grid, at the right of the axis.
        ("kpoint", _kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE)),
        ("kpoint", _kpoint_snapshot()),
    ],
)
def test_convergence_overview_keeps_plot_text_clear_of_the_pop_out_button(
    qapp, kind: str, snapshot: dict[str, object]
) -> None:
    widget = ConvergenceOverviewWidget()
    card = widget._cutoff_card if kind == "cutoff" else widget._kpoint_card
    setter = widget.set_cutoff_panel if kind == "cutoff" else widget.set_kpoint_panel
    setter(summary_rows=_FULL_SUMMARY_ROWS, snapshot=snapshot, placeholder_message="unused")
    widget.resize(_DEFAULT_PAGE_SIZE)
    widget.show()
    qapp.processEvents()

    assert _plot_texts_under_pop_out_button(card._plot) == []
    widget.close()


def test_overview_is_a_tab_stop_only_when_it_overflows(fresh_focus_tracker) -> None:
    widget = ConvergenceOverviewWidget()
    widget.resize(_DEFAULT_PAGE_SIZE)
    widget.show()
    widget.activateWindow()
    assert QTest.qWaitForWindowActive(widget)
    QApplication.processEvents()

    assert widget._scroll.verticalScrollBar().maximum() == 0
    for _ in range(8):
        QTest.keyClick(widget.windowHandle(), Qt.Key.Key_Tab)
        QApplication.processEvents()
        assert QApplication.focusWidget() is not widget._scroll

    widget.resize(_DEFAULT_PAGE_SIZE.width(), 300)
    QApplication.processEvents()
    assert widget._scroll.verticalScrollBar().maximum() > 0
    reached = False
    for _ in range(8):
        QTest.keyClick(widget.windowHandle(), Qt.Key.Key_Tab)
        QApplication.processEvents()
        reached = reached or QApplication.focusWidget() is widget._scroll
    assert reached

    widget.close()
    widget.deleteLater()


def _summary(card) -> list[str]:
    layout = card._summary_layout
    return [layout.itemAt(index).widget().accessibleName() for index in range(layout.count())]


@pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
def test_a_card_names_the_sweep_its_pinned_plot_was_adopted_from(qapp, kind: str) -> None:
    widget = ConvergenceOverviewWidget()
    card = widget._cutoff_card if kind == "cutoff" else widget._kpoint_card
    setter = widget.set_cutoff_panel if kind == "cutoff" else widget.set_kpoint_panel
    snapshot = _cutoff_snapshot() if kind == "cutoff" else _kpoint_snapshot()
    rows = [("Project default", "600 eV"), ("Functional", "PBE")]

    setter(
        summary_rows=rows,
        snapshot={**snapshot, "sweep_name": "Sweep 2"},
        placeholder_message="unused",
    )

    assert _summary(card) == ["Project default: 600 eV", "Sweep: Sweep 2", "Functional: PBE"]
    assert "<b>Sweep:</b> Sweep 2" in card._summary_labels["Sweep"].text()
    widget.close()


def test_a_long_sweep_name_is_cut_short_and_does_not_widen_the_page(qapp) -> None:
    long_name = "x" * 64
    widget = ConvergenceOverviewWidget()
    _pin_both_plots(widget)
    widget.set_cutoff_panel(
        summary_rows=[("Project default", "600 eV")],
        snapshot={**_cutoff_snapshot(), "sweep_name": long_name},
        placeholder_message="unused",
    )
    widget.resize(QSize(900, 677))
    widget.show()
    qapp.processEvents()

    label = widget._cutoff_card._summary_labels["Sweep"]
    assert not widget._scroll.horizontalScrollBar().isVisible()
    assert widget._scroll.horizontalScrollBar().maximum() == 0
    assert long_name not in label.text() and "…" in label.text()
    assert label.toolTip() == long_name
    assert label.accessibleName() == f"Sweep: {long_name}"
    widget.close()


@pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
def test_a_card_names_no_sweep_for_an_older_snapshot_or_none(qapp, kind: str) -> None:
    widget = ConvergenceOverviewWidget()
    card = widget._cutoff_card if kind == "cutoff" else widget._kpoint_card
    setter = widget.set_cutoff_panel if kind == "cutoff" else widget.set_kpoint_panel
    snapshot = _cutoff_snapshot() if kind == "cutoff" else _kpoint_snapshot()
    rows = [("Project default", "600 eV"), ("Functional", "PBE")]
    expected = ["Project default: 600 eV", "Functional: PBE"]

    setter(summary_rows=rows, snapshot=snapshot, placeholder_message="unused")
    assert _summary(card) == expected

    # A sweep named, then a snapshot from before snapshots named their sweep, then none.
    setter(
        summary_rows=rows, snapshot={**snapshot, "sweep_name": "Sweep 2"}, placeholder_message="-"
    )
    setter(summary_rows=rows, snapshot=snapshot, placeholder_message="unused")
    assert _summary(card) == expected
    setter(summary_rows=rows, snapshot=None, placeholder_message="unused")
    assert _summary(card) == expected
    # A named snapshot whose plot cannot be drawn shows the placeholder, and no sweep.
    setter(
        summary_rows=rows,
        snapshot={"sweep_name": "Sweep 2", "plot_data": "unreadable"},
        placeholder_message="Adopt one.",
    )
    assert card._plot._placeholder.text() == "Adopt one."
    assert _summary(card) == expected
    widget.close()


def test_convergence_overview_pinned_plots_follow_theme_switches(
    restore_app_theme, monkeypatch
) -> None:
    from matplotlib.colors import to_rgba

    from mufinder.app import convergence_overview_widget as overview_module

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()

    widget = ConvergenceOverviewWidget()
    widget.set_cutoff_panel(
        summary_rows=_FULL_SUMMARY_ROWS[:1] + _FULL_SUMMARY_ROWS[2:],
        snapshot=_cutoff_snapshot(with_stress=True),
        placeholder_message="unused",
    )
    widget.set_kpoint_panel(
        summary_rows=_FULL_SUMMARY_ROWS,
        snapshot=_kpoint_snapshot(lattice_vectors=_CUBIC_LATTICE),
        placeholder_message="unused",
    )
    widget.show()
    qapp.processEvents()

    # Pop out the cutoff plot while keeping the k-point plot docked, and record a zoomed view
    # on its navigation toolbar stack so we can verify zoom and Back history survive theme switches.
    cutoff_frame = widget._cutoff_card._plot._canvas_frame
    cutoff_frame.pop_out()
    qapp.processEvents()
    assert cutoff_frame.is_popped_out()
    popout_window = cutoff_frame.popped_out_window
    assert popout_window is not None
    toolbar = popout_window.toolbar

    cutoff_fig = widget._cutoff_card._plot._figure
    kpoint_fig = widget._kpoint_card._plot._figure
    cutoff_energy_before = cutoff_fig.axes[0]
    kpoint_energy_before = kpoint_fig.axes[0]
    pre_zoom_xlim = cutoff_energy_before.get_xlim()
    pre_zoom_ylim = cutoff_energy_before.get_ylim()
    toolbar.push_current()
    cutoff_energy_before.set_xlim(350.0, 650.0)
    cutoff_energy_before.set_ylim(-25.0, 120.0)
    toolbar.push_current()

    draws: list[str] = []
    restyles: list[object] = []
    real_draw = overview_module.draw_convergence_plot
    real_restyle = overview_module.restyle_convergence_plot

    def counting_draw(figure, data, **kwargs):
        draws.append(kwargs["kind"])
        return real_draw(figure, data, **kwargs)

    def counting_restyle(figure, axes, **kwargs):
        restyles.append(figure)
        return real_restyle(figure, axes, **kwargs)

    monkeypatch.setattr(overview_module, "draw_convergence_plot", counting_draw)
    monkeypatch.setattr(overview_module, "restyle_convergence_plot", counting_restyle)

    try:
        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            draws.clear()
            restyles.clear()
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()

            palette = theme_module.current_palette()
            series = theme_module.plot_series_colours()
            band_style = theme_module.plot_threshold_band()

            # Each theme switch restyles each pinned plot in place once without rebuilding axes.
            assert draws == []
            assert set(restyles) == {cutoff_fig, kpoint_fig}
            assert len(restyles) == 2
            assert cutoff_frame.is_popped_out()
            assert cutoff_fig.axes[0] is cutoff_energy_before
            assert kpoint_fig.axes[0] is kpoint_energy_before
            assert cutoff_energy_before.get_xlim() == pytest.approx((350.0, 650.0))
            assert cutoff_energy_before.get_ylim() == pytest.approx((-25.0, 120.0))

            cutoff_energy_ax, cutoff_force_ax, cutoff_stress_ax = cutoff_fig.axes
            assert to_hex(cutoff_fig.get_facecolor()) == palette.bg_surface_alt.lower()
            assert to_hex(cutoff_energy_ax.get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(cutoff_force_ax.get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(cutoff_energy_ax.yaxis.label.get_color()) == palette.text_primary.lower()
            assert to_hex(cutoff_force_ax.xaxis.label.get_color()) == palette.text_primary.lower()
            assert to_hex(cutoff_energy_ax.lines[0].get_color()) == series.energy.lower()
            assert to_hex(cutoff_force_ax.lines[0].get_color()) == series.force.lower()
            assert to_hex(cutoff_stress_ax.yaxis.label.get_color()) == series.stress.lower()
            assert to_hex(cutoff_stress_ax.spines["right"].get_edgecolor()) == series.stress.lower()
            assert cutoff_force_ax.patches[0].get_facecolor() == pytest.approx(
                to_rgba(band_style.edge, band_style.fill_alpha)
            )

            kpoint_energy_ax, kpoint_force_ax, spacing_ax = kpoint_fig.axes
            assert to_hex(kpoint_fig.get_facecolor()) == palette.bg_surface_alt.lower()
            assert to_hex(kpoint_energy_ax.get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(kpoint_force_ax.get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(kpoint_energy_ax.yaxis.label.get_color()) == palette.text_primary.lower()
            assert to_hex(kpoint_force_ax.xaxis.label.get_color()) == palette.text_primary.lower()
            assert to_hex(spacing_ax.xaxis.label.get_color()) == palette.text_primary.lower()
            assert to_hex(kpoint_energy_ax.lines[0].get_color()) == series.energy.lower()
            assert to_hex(kpoint_force_ax.lines[0].get_color()) == series.force.lower()
            badge = kpoint_energy_ax.texts[0]
            assert to_hex(badge.get_color()) == palette.text_primary.lower()
            badge_patch = badge.get_bbox_patch()
            assert badge_patch is not None
            assert to_hex(badge_patch.get_facecolor()) == palette.bg_surface.lower()
            assert to_hex(badge_patch.get_edgecolor()) == palette.border.lower()

        # Navigation Back history is still intact after round-trip theme switches.
        toolbar.back()
        assert cutoff_energy_before.get_xlim() == pytest.approx(pre_zoom_xlim)
        assert cutoff_energy_before.get_ylim() == pytest.approx(pre_zoom_ylim)
    finally:
        cutoff_frame.show_here()
        widget.close()


def test_convergence_overview_placeholder_figure_follows_theme_switches(restore_app_theme) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()

    widget = ConvergenceOverviewWidget()
    widget.set_cutoff_panel(
        summary_rows=[("Project default", "Not set")],
        snapshot=None,
        placeholder_message="Adopt a cutoff analysis to pin it here.",
    )
    try:
        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()
            palette = theme_module.current_palette()
            plot = widget._cutoff_card._plot
            assert plot._placeholder.isHidden() is False
            assert plot._figure.axes == []
            assert to_hex(plot._figure.get_facecolor()) == palette.bg_surface_alt.lower()
    finally:
        widget.close()


def test_convergence_overview_mixed_key_snapshot_redraws_once_per_theme_switch(
    restore_app_theme, monkeypatch
) -> None:
    from mufinder.app import convergence_overview_widget as overview_module

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()

    widget = ConvergenceOverviewWidget()
    mixed_snapshot: dict[object, object] = {**_cutoff_snapshot(), 1: "mixed-key"}
    widget.set_cutoff_panel(
        summary_rows=[("Project default", "600 eV")],
        snapshot=mixed_snapshot,
        placeholder_message="unused",
    )

    draws: list[str] = []
    restyles: list[object] = []
    real_draw = overview_module.draw_convergence_plot
    real_restyle = overview_module.restyle_convergence_plot

    def counting_draw(figure, data, **kwargs):
        draws.append(kwargs["kind"])
        return real_draw(figure, data, **kwargs)

    def counting_restyle(figure, axes, **kwargs):
        restyles.append(figure)
        return real_restyle(figure, axes, **kwargs)

    monkeypatch.setattr(overview_module, "draw_convergence_plot", counting_draw)
    monkeypatch.setattr(overview_module, "restyle_convergence_plot", counting_restyle)
    try:
        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            draws.clear()
            restyles.clear()
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()
            palette = theme_module.current_palette()
            assert draws == []
            assert restyles == [widget._cutoff_card._plot._figure]
            assert (
                to_hex(widget._cutoff_card._plot._figure.get_facecolor())
                == palette.bg_surface_alt.lower()
            )
    finally:
        widget.close()


def test_convergence_overview_in_place_snapshot_mutation_still_redraws_after_theme_switch(
    restore_app_theme, monkeypatch
) -> None:
    from mufinder.app import convergence_overview_widget as overview_module

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    qapp.processEvents()

    draws: list[str] = []
    real_draw = overview_module.draw_convergence_plot

    def counting_draw(figure, data, **kwargs):
        draws.append(kwargs["kind"])
        return real_draw(figure, data, **kwargs)

    monkeypatch.setattr(overview_module, "draw_convergence_plot", counting_draw)

    widget = ConvergenceOverviewWidget()
    snapshot = _cutoff_snapshot()
    try:
        widget.set_cutoff_panel(
            summary_rows=[("Project default", "600 eV")],
            snapshot=snapshot,
            placeholder_message="unused",
        )
        assert draws == ["cutoff"]
        energy_ax = widget._cutoff_card._plot._figure.axes[0]
        assert energy_ax.lines[-1].get_xdata()[0] == pytest.approx(600.0)

        # Mutate the caller's snapshot in place, then switch theme before re-setting the panel.
        snapshot["default_value"] = 700.0
        theme_module.apply_theme(qapp, theme_module.THEME_DARK)
        qapp.processEvents()
        assert draws == ["cutoff"]

        widget.set_cutoff_panel(
            summary_rows=[("Project default", "700 eV")],
            snapshot=snapshot,
            placeholder_message="unused",
        )
        assert draws == ["cutoff", "cutoff"]
        energy_ax = widget._cutoff_card._plot._figure.axes[0]
        assert energy_ax.lines[-1].get_xdata()[0] == pytest.approx(700.0)

        # An unchanged snapshot after a subsequent theme switch still does not redraw.
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        qapp.processEvents()
        widget.set_cutoff_panel(
            summary_rows=[("Project default", "700 eV")],
            snapshot=snapshot,
            placeholder_message="unused",
        )
        assert draws == ["cutoff", "cutoff"]
    finally:
        widget.close()
