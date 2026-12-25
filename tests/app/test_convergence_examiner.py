"""Tests for cutoff convergence examiner dialog."""

from __future__ import annotations

import itertools
import json
import math

from matplotlib.backend_bases import MouseEvent
from matplotlib.colors import to_hex
from matplotlib.transforms import Bbox
import pytest
from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QScrollArea, QWidget

import mufinder.app.convergence_examiner as convergence_examiner_module
from mufinder.app import screen_utils
from mufinder.app import theme as theme_module
from mufinder.app.convergence_examiner import ConvergenceExaminerDialog
from mufinder.app.convergence_types import SweepPointRunState
from mufinder.app.plot_canvas import HOVER_NOTE_OFFSET
from mufinder.persistence.codec import to_jsonable
from tests.support.plots import box_inside, distance_to_box, hover_note_box, panel_positions


def _completed_state(energy: float, force: float) -> SweepPointRunState:
    return SweepPointRunState(status="completed", total_energy=energy, max_force=force)


def _move_mouse(dialog: ConvergenceExaminerDialog, axis, x: float) -> MouseEvent:
    """Move the mouse over the middle of ``axis``'s panel at its data x ``x``."""

    dialog._canvas.draw()
    pixel_x = axis.transData.transform((x, 0.0))[0]
    pixel_y = axis.bbox.y0 + axis.bbox.height / 2
    event = MouseEvent("motion_notify_event", dialog._canvas, pixel_x, pixel_y)
    dialog._canvas.callbacks.process("motion_notify_event", event)
    return event


def _settle(qapp, passes: int = 4) -> None:
    for _ in range(passes):
        qapp.processEvents()


def _set_device_pixel_ratio(dialog: ConvergenceExaminerDialog, ratio: float) -> None:
    """Update the canvas DPR and queue a redraw when the ratio changes."""

    if dialog._canvas._set_device_pixel_ratio(ratio):
        dialog._canvas.draw_idle()


def _resize_and_settle(
    dialog: ConvergenceExaminerDialog,
    qapp,
    size: tuple[int, int],
    *,
    passes: int = 2,
) -> None:
    """Resize ``dialog`` to ``size``, resolve its layout, and settle pending Qt events."""

    if (dialog.width(), dialog.height()) != size:
        dialog.resize(*size)
    if dialog.layout() is not None:
        dialog.layout().activate()
    _settle(qapp, passes=passes)


def _ensure_drawn(dialog: ConvergenceExaminerDialog) -> None:
    """Draw the canvas only if a redraw is pending or the rendered size/DPI is stale."""

    canvas = dialog._canvas
    w, h = canvas.figure.bbox.size
    key = (w, h, canvas.figure.dpi)
    if getattr(canvas, "_draw_pending", False) or getattr(canvas, "_lastKey", None) != key:
        canvas._draw_pending = False
        canvas.draw()


def _analysed_dialog(qapp, size: tuple[int, int]) -> ConvergenceExaminerDialog:
    dialog = ConvergenceExaminerDialog(
        {
            300.0: _completed_state(-10.0, 0.30),
            400.0: _completed_state(-10.01, 0.20),
            500.0: _completed_state(-10.0105, 0.19),
        },
        num_atoms=2,
    )
    dialog.show()
    dialog._run_button.click()
    _resize_and_settle(dialog, qapp, size, passes=4)
    return dialog


def _kpoint_dialog() -> ConvergenceExaminerDialog:
    return ConvergenceExaminerDialog(
        {
            4.0: _completed_state(-10.0, 0.30),
            32.0: _completed_state(-10.01, 0.20),
            108.0: _completed_state(-10.0105, 0.19),
        },
        num_atoms=2,
        sweep_kind="kpoint",
        point_grids={4.0: (1, 1, 4), 32.0: (2, 2, 8), 108.0: (3, 3, 12)},
    )


def _bounds_in_dialog(dialog: ConvergenceExaminerDialog, widget: QWidget) -> QRect:
    return QRect(widget.mapTo(dialog, QPoint(0, 0)), widget.size())


def _action_buttons(dialog: ConvergenceExaminerDialog) -> list[QRect]:
    return [
        _bounds_in_dialog(dialog, button)
        for button in (dialog._run_button, dialog._adopt_button, dialog._close_button)
    ]


# The CoF2 docs example (two formula units): energies above the finest point's, max forces.
_COF2_ENERGY_EV = -5621.8743
_COF2_CUTOFF_SWEEP = {
    300.0: (1.84, 0.62),
    400.0: (0.37, 0.21),
    500.0: (0.061, 0.083),
    600.0: (0.0049, 0.034),
    700.0: (0.0007, 0.013),
    800.0: (0.0, 0.011),
}
_COF2_KPOINT_SWEEP = {
    (2, 2, 3): (0.214, 0.046),
    (3, 3, 4): (0.0112, 0.012),
    (4, 4, 6): (0.0006, 0.004),
    (5, 5, 7): (0.0001, 0.003),
    (6, 6, 8): (0.0, 0.003),
}
_COF2_LATTICE = ((4.6956, 0.0, 0.0), (0.0, 4.6956, 0.0), (0.0, 0.0, 3.1817))
_COF2_STRESSES = (2.1, 0.9, 0.35, 0.12, 0.07, 0.05)


def _cof2_examiner(
    kind: str, *, stress: bool = False, differing: tuple[str, ...] = ()
) -> ConvergenceExaminerDialog:
    if kind == "cutoff":
        points = {
            cutoff: SweepPointRunState(
                status="completed",
                total_energy=_COF2_ENERGY_EV + energy,
                max_force=force,
                max_stress=_COF2_STRESSES[index] if stress else None,
            )
            for index, (cutoff, (energy, force)) in enumerate(_COF2_CUTOFF_SWEEP.items())
        }
        return ConvergenceExaminerDialog(points, num_atoms=6, differing_parameters=differing)
    grids = {float(math.prod(grid)): grid for grid in _COF2_KPOINT_SWEEP}
    points = {
        float(math.prod(grid)): _completed_state(_COF2_ENERGY_EV + energy, force)
        for grid, (energy, force) in _COF2_KPOINT_SWEEP.items()
    }
    return ConvergenceExaminerDialog(
        points,
        num_atoms=6,
        sweep_kind="kpoint",
        point_grids=grids,
        lattice_vectors=_COF2_LATTICE,
        differing_parameters=differing,
    )


def _plotted_points(axes) -> list[tuple[float, float]]:
    """Every data marker of ``axes`` in display coordinates."""

    points: list[tuple[float, float]] = []
    for line in axes.get_lines():
        if line.get_marker() in (None, "None", "", " "):
            continue
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True):
            if math.isfinite(x) and math.isfinite(y):
                points.append(tuple(axes.transData.transform((x, y))))
    return points


def _assert_legends_clear(dialog: ConvergenceExaminerDialog) -> None:
    """No legend covers a data point, a label or the canvas edge, and no label is cut off."""

    _ensure_drawn(dialog)
    figure = dialog._figure
    renderer = dialog._canvas.get_renderer()
    legends = [axes.get_legend() for axes in figure.axes if axes.get_legend() is not None]
    assert len(legends) == 2
    canvas = figure.bbox
    for legend in legends:
        box = legend.get_tightbbox(renderer)
        assert box.x0 >= canvas.x0 - 1 and box.x1 <= canvas.x1 + 1
        assert box.y0 >= canvas.y0 - 1 and box.y1 <= canvas.y1 + 1
        for axes in figure.axes:
            for x, y in _plotted_points(axes):
                assert not box.contains(x, y), (legend, x, y)
            for label in [*axes.get_yticklabels(), *axes.get_xticklabels()]:
                if label.get_text():
                    assert not box.overlaps(label.get_window_extent(renderer)), label
            for text in (axes.yaxis.label, axes.xaxis.label, axes.title):
                if text.get_text():
                    assert not box.overlaps(text.get_window_extent(renderer)), text
    for axes in figure.axes:
        tight = axes.get_tightbbox(renderer)
        assert tight.x0 >= canvas.x0 - 1 and tight.x1 <= canvas.x1 + 1
        assert tight.y0 >= canvas.y0 - 1 and tight.y1 <= canvas.y1 + 1
        assert axes.yaxis.get_offset_text().get_text() == ""
        assert axes.xaxis.get_offset_text().get_text() == ""


def _relative_axes(dialog: ConvergenceExaminerDialog) -> list:
    return [axes for axes in (dialog._energy_ax, dialog._force_ax, dialog._stress_ax) if axes]


def _threshold_of(axes) -> float:
    return axes.yaxis.get_transform().linthresh


def _plotted_offsets(axes) -> list[float]:
    values: list[float] = []
    for line in axes.get_lines():
        if line.get_marker() in (None, "None", "", " "):
            continue
        values += [float(y) for y in line.get_ydata() if math.isfinite(y)]
    return values


def _assert_tick_rule(dialog: ConvergenceExaminerDialog) -> None:
    """The tick rule of every relative axis, in its priority order.

    (a) no two y tick labels overlap; (b) 0 and the positive threshold are
    labelled; (c) each side the data passes the band on has a labelled tick at
    or beyond the decade of its outermost value.
    """

    _ensure_drawn(dialog)
    renderer = dialog._canvas.get_renderer()
    for axes in _relative_axes(dialog):
        if axes.get_yscale() != "symlog":
            continue
        low, high = sorted(axes.get_ylim())
        labels = [
            label
            for label in axes.get_yticklabels()
            if label.get_text() and low <= label.get_position()[1] <= high
        ]
        boxes = [label.get_window_extent(renderer) for label in labels]
        for first, second in itertools.combinations(boxes, 2):
            assert not first.overlaps(second), (axes.get_ylabel(), [t.get_text() for t in labels])
        values = [label.get_position()[1] for label in labels]
        threshold = _threshold_of(axes)
        assert 0.0 in values, axes.get_ylabel()
        assert any(math.isclose(value, threshold) for value in values), axes.get_ylabel()
        offsets = _plotted_offsets(axes)
        for sign in (1.0, -1.0):
            extent = max((sign * value for value in offsets), default=0.0)
            if extent <= threshold * 1.0001:
                continue
            decade = 10.0 ** math.floor(math.log10(extent))
            assert any(sign * value >= decade * (1 - 1e-9) for value in values), (
                axes.get_ylabel(),
                sign,
                extent,
                [t.get_text() for t in labels],
            )


def _run_examiner(dialog, qapp, size, ratio, **thresholds) -> None:
    dialog.show()
    if "energy" in thresholds:
        dialog._energy_threshold.setValue(thresholds["energy"])
    if "force" in thresholds:
        dialog._force_threshold.setValue(thresholds["force"])
    if thresholds.get("stress"):
        dialog._include_stress.setChecked(True)
    dialog._run_button.click()
    _set_device_pixel_ratio(dialog, ratio)
    _resize_and_settle(dialog, qapp, size, passes=4)


def _marker_boxes(axes) -> list:
    """A box round every data marker and ring of ``axes``, in display coordinates."""

    boxes = []
    dpi = axes.figure.dpi
    for line in axes.get_lines():
        if line.get_marker() in (None, "None", "", " "):
            continue
        radius = line.get_markersize() * dpi / 72.0 / 2.0
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True):
            if math.isfinite(x) and math.isfinite(y):
                cx, cy = axes.transData.transform((x, y))
                boxes.append(Bbox([[cx - radius, cy - radius], [cx + radius, cy + radius]]))
    return boxes


def _pop_out_examiner(kind: str, state: str) -> ConvergenceExaminerDialog:
    finished = {
        4.0: (-10.0, 0.30, 0.9),
        32.0: (-10.01, 0.20, 0.5),
        108.0: (-10.0105, 0.19, 0.45),
    }
    if state == "no points":
        points = {4.0: SweepPointRunState(status="failed")}
    elif state == "one point":
        points = {4.0: _completed_state(-10.0, 0.30)}
    else:
        points = {
            value: SweepPointRunState(
                status="completed", total_energy=energy, max_force=force, max_stress=stress
            )
            for value, (energy, force, stress) in finished.items()
        }
    options: dict[str, object] = {}
    if kind == "kpoint":
        options = {
            "sweep_kind": "kpoint",
            "point_grids": {4.0: (1, 1, 4), 32.0: (2, 2, 8), 108.0: (3, 3, 12)},
            "lattice_vectors": ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
        }
    return ConvergenceExaminerDialog(points, num_atoms=2, **options)


def _assert_plot_clear_of_pop_out_button(dialog: ConvergenceExaminerDialog) -> None:
    _ensure_drawn(dialog)
    button = dialog._canvas.parentWidget().pop_out_button
    corner = _bounds_in_dialog(dialog, button).translated(
        -_bounds_in_dialog(dialog, dialog._canvas).topLeft()
    )
    ratio = dialog._canvas.device_pixel_ratio
    height = dialog._canvas.height()
    renderer = dialog._canvas.get_renderer()
    artists = []
    for axes in dialog._figure.axes:
        artists += [axes, axes.title, axes.xaxis.label, axes.yaxis.label]
        if axes.get_legend() is not None:
            artists.append(axes.get_legend())
    for artist in artists:
        extent = artist.get_window_extent(renderer)
        if not extent.width or not extent.height:
            continue
        drawn = QRectF(
            extent.x0 / ratio,
            height - extent.y1 / ratio,
            extent.width / ratio,
            extent.height / ratio,
        )
        assert not drawn.intersects(QRectF(corner)), artist


def _completed_state_with_stress(
    energy: float, force: float, stress: float | None
) -> SweepPointRunState:
    return SweepPointRunState(
        status="completed", total_energy=energy, max_force=force, max_stress=stress
    )


def _six_grid_kpoint_sweep() -> ConvergenceExaminerDialog:
    counts = [1.0, 8.0, 27.0, 64.0, 125.0, 216.0]
    return ConvergenceExaminerDialog(
        {
            count: _completed_state(-10.0 - 0.01 * (1.0 - 1.0 / count), 0.3 / count)
            for count in counts
        },
        num_atoms=2,
        sweep_kind="kpoint",
        point_grids={count: (round(count ** (1.0 / 3.0)),) * 3 for count in counts},
    )


def _hover_point(
    dialog: ConvergenceExaminerDialog, axes, x: float, y: float, *, draw: bool = True
) -> None:
    """Move the mouse onto the data point ``(x, y)`` of ``axes``, as a real mouse move does."""

    if draw:
        dialog._canvas.draw()
    pixel_x, pixel_y = axes.transData.transform((x, y))
    MouseEvent("motion_notify_event", dialog._canvas, pixel_x, pixel_y)._process()


def _series_points(axes) -> list[tuple[object, int, int, float, float]]:
    """The line, index, point count and data point of every marked series point of ``axes``."""

    points = []
    for line in axes.get_lines():
        if line.get_marker() in (None, "None", "", " ") or len(line.get_xdata()) < 2:
            continue
        xs, ys = line.get_xdata(), line.get_ydata()
        points += [
            (line, index, len(xs), float(xs[index]), float(ys[index])) for index in range(len(xs))
        ]
    return points


def _assert_hover_notes_whole_beside_their_points(dialog: ConvergenceExaminerDialog) -> int:
    """Hover the first, middle and last point of every panel; check each note. Returns the count."""

    figure = dialog._figure
    _ensure_drawn(dialog)
    renderer = dialog._canvas.get_renderer()
    checked = 0
    for axes in (dialog._energy_ax, dialog._force_ax, dialog._stress_ax):
        if axes is None:
            continue
        for line, index, count, x, y in _series_points(axes):
            if index not in {0, count // 2, count - 1}:
                continue
            _hover_point(dialog, axes, x, y, draw=False)
            note = dialog._hover_annotation
            assert note is not None and note.get_visible(), (axes, index)
            # _HoverNote has in_layout=False and runs _place(renderer) in draw(renderer),
            # so drawing it directly checks placement without re-running full figure layout.
            note.draw(renderer)
            box = hover_note_box(note, renderer)
            point = note.axes.transData.transform(note.xy)
            # Whole inside the figure, drawn above everything (legends included).
            assert box_inside(box, figure.bbox), (note.get_text(), box, figure.bbox)
            assert note in figure.artists and not note.get_in_layout()
            assert note.get_zorder() > max(child.get_zorder() for child in figure.axes)
            # Clear of its own marker, and beside it.
            radius = line.get_markersize() * figure.dpi / 72 / 2
            assert distance_to_box(box, *point) > radius, (note.get_text(), box, point)
            assert distance_to_box(box, *point) <= math.hypot(*HOVER_NOTE_OFFSET) * figure.dpi / 72
            checked += 1
    return checked


# Twelve keywords, more than fit on one line at the dialog's minimum width.
_MANY_KEYWORDS = (
    "BASIS_PRECISION",
    "CALCULATE_STRESS",
    "CHARGE",
    "ELEC_ENERGY_TOL",
    "FINE_CUT_OFF_ENERGY",
    "MAX_SCF_CYCLES",
    "NEXTRA_BANDS",
    "NONSCF_EIGENVALUE_TOL",
    "SMEARING_WIDTH",
    "SPIN_POLARIZED",
    "SYMMETRY_GENERATE",
    "XC_FUNCTIONAL",
)


# Twenty keywords: more than two lines hold at the dialog's minimum width.
_TOO_MANY_KEYWORDS = (
    *_MANY_KEYWORDS,
    "GEOM_DISP_TOL",
    "GEOM_ENERGY_TOL",
    "GEOM_FORCE_TOL",
    "GEOM_MAX_ITER",
    "GEOM_STRESS_TOL",
    "IPRINT",
    "NUM_FARMS",
    "SYMMETRY_TOL",
)


def _wrapped_height(dialog: ConvergenceExaminerDialog, text: str, width: int) -> int:
    """The height of ``text`` wrapped at ``width`` in a label styled as the line is."""

    probe = QLabel(text, dialog)
    probe.setObjectName(dialog._differences.objectName())
    probe.setWordWrap(True)
    probe.ensurePolished()
    try:
        return probe.heightForWidth(width)
    finally:
        probe.deleteLater()


class TestConvergenceExaminerTickRules:
    @pytest.mark.slow
    @pytest.mark.parametrize("stress", [False, True], ids=["no-stress", "stress"])
    @pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
    def test_convergence_examiner_tick_rule_holds_at_every_size(
        self, qapp, kind, stress, subtests
    ) -> None:
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            if stress:
                dialog._include_stress.setChecked(True)
            for energy_threshold in (1e-6, 1e-3, 1.0):
                dialog._energy_threshold.setValue(energy_threshold)
                dialog._run_button.click()
                for ratio in (1.0, 2.0):
                    _set_device_pixel_ratio(dialog, ratio)
                    # Minimum, default, and intermediate resize height all preserve the tick rule.
                    for size in ((880, 646), (1080, 900), (980, 760)):
                        with subtests.test(
                            energy_threshold=energy_threshold, ratio=ratio, size=size
                        ):
                            _resize_and_settle(dialog, qapp, size)
                            _assert_tick_rule(dialog)
        finally:
            dialog.close()

    def test_convergence_examiner_tick_rule_on_the_kpoint_force_panel_at_a_tight_threshold(
        self,
        qapp,
    ) -> None:
        # The checker's case: max force 0.043 eV/Å against a 0.02 threshold.
        dialog = _cof2_examiner("kpoint")
        try:
            _run_examiner(dialog, qapp, (1080, 900), 1.0, force=0.02)
            _assert_tick_rule(dialog)
            labels = [label.get_text() for label in dialog._force_ax.get_yticklabels()]
            # The largest force is bracketed by the threshold and a round value above it.
            assert "0.05" in labels
        finally:
            dialog.close()

    def test_convergence_examiner_tick_rule_below_the_band(self, qapp, subtests) -> None:
        # Energies that rise towards the densest grid: every offset is negative.
        grids = {float(math.prod(grid)): grid for grid in _COF2_KPOINT_SWEEP}
        points = {
            float(math.prod(grid)): _completed_state(_COF2_ENERGY_EV - energy, force)
            for grid, (energy, force) in _COF2_KPOINT_SWEEP.items()
        }
        dialog = ConvergenceExaminerDialog(
            points,
            num_atoms=6,
            sweep_kind="kpoint",
            point_grids=grids,
            lattice_vectors=_COF2_LATTICE,
        )
        try:
            _run_examiner(dialog, qapp, (880, 646), 1.0)
            for size in ((880, 646), (1080, 900)):
                with subtests.test(size=size):
                    _resize_and_settle(dialog, qapp, size)
                    _assert_tick_rule(dialog)
        finally:
            dialog.close()


class TestConvergenceExaminerLegendsAndLayout:
    def test_convergence_examiner_shows_the_whole_plot_without_scrolling(
        self, qapp, designed_text_scale, subtests
    ) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            for size in ((1080, 900), (880, 646)):
                with subtests.test(size=size):
                    if (dialog.width(), dialog.height()) != size:
                        dialog.resize(*size)
                        _settle(qapp)
                    assert (dialog.minimumWidth(), dialog.minimumHeight()) == (880, 646)
                    assert (dialog.width(), dialog.height()) == size
                    assert not dialog.findChildren(QScrollArea)
                    for widget in (
                        dialog._energy_threshold,
                        dialog._force_threshold,
                        dialog._stress_threshold,
                        dialog._run_button,
                        dialog._adopt_button,
                        dialog._close_button,
                        dialog._results,
                        dialog._canvas,
                    ):
                        assert dialog.rect().contains(_bounds_in_dialog(dialog, widget)), widget

                    # Everything under the results is the plot, down to the dialog's margin.
                    results = _bounds_in_dialog(dialog, dialog._results)
                    canvas = _bounds_in_dialog(dialog, dialog._canvas)
                    assert canvas.top() > results.bottom()
                    assert canvas.bottom() >= dialog.rect().bottom() - 16
                    assert canvas.height() > results.height()

                    # The force panel's axis and legend are on the canvas.
                    force_bounds = dialog._force_ax.get_tightbbox(dialog._canvas.get_renderer())
                    assert force_bounds.y0 >= 0
                    assert force_bounds.y1 <= dialog._figure.bbox.height
                    assert dialog._force_ax.get_legend() is not None
                    # No axis label is taller than its panel.
                    for axes in (dialog._energy_ax, dialog._force_ax):
                        label = axes.yaxis.label.get_window_extent(dialog._canvas.get_renderer())
                        assert label.height <= axes.get_window_extent().height
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        ("kind", "stress", "narrow"),
        [
            ("cutoff", False, False),
            ("kpoint", False, False),
            ("cutoff", True, False),
            # Sub-unit thresholds give the widest tick labels (0.0005).
            ("cutoff", True, True),
            ("kpoint", False, True),
        ],
        ids=["cutoff", "kpoint", "cutoff-stress", "cutoff-stress-narrow", "kpoint-narrow"],
    )
    def test_convergence_examiner_legends_cover_no_point_or_label(
        self, qapp, kind, stress, narrow, subtests
    ) -> None:
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            if narrow:
                dialog._energy_threshold.setValue(0.0005)
                dialog._force_threshold.setValue(0.0005)
            if stress:
                dialog._include_stress.setChecked(True)
                dialog._stress_threshold.setValue(0.0005 if narrow else 0.1)
            dialog._run_button.click()
            for ratio in (1.0, 2.0):
                _set_device_pixel_ratio(dialog, ratio)
                for size in ((1080, 900), (880, 646)):
                    with subtests.test(ratio=ratio, size=size):
                        _resize_and_settle(dialog, qapp, size)
                        _assert_legends_clear(dialog)
        finally:
            dialog.close()

    @pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
    def test_convergence_examiner_tick_rule_with_two_points(self, qapp, kind, subtests) -> None:
        options: dict[str, object] = {}
        values = (300.0, 800.0)
        if kind == "kpoint":
            values = (12.0, 288.0)
            options = {
                "sweep_kind": "kpoint",
                "point_grids": {12.0: (2, 2, 3), 288.0: (6, 6, 8)},
                "lattice_vectors": _COF2_LATTICE,
            }
        points = {
            values[0]: SweepPointRunState(
                status="completed",
                total_energy=_COF2_ENERGY_EV + 1.84,
                max_force=0.62,
                max_stress=2.1,
            ),
            values[1]: SweepPointRunState(
                status="completed", total_energy=_COF2_ENERGY_EV, max_force=0.011, max_stress=0.05
            ),
        }
        dialog = ConvergenceExaminerDialog(points, num_atoms=6, **options)
        try:
            _run_examiner(dialog, qapp, (880, 646), 1.0, stress=True)
            for size in ((880, 646), (1080, 900)):
                with subtests.test(size=size):
                    _resize_and_settle(dialog, qapp, size)
                    _assert_tick_rule(dialog)
        finally:
            dialog.close()

    def test_convergence_examiner_drops_only_the_negative_threshold_label_when_crowded(
        self, qapp
    ) -> None:
        dialog = _cof2_examiner("kpoint")
        try:
            _run_examiner(dialog, qapp, (880, 646), 2.0, energy=1e-6)
            _ensure_drawn(dialog)
            axes = dialog._energy_ax
            ticks = list(axes.get_yticks())
            labels = {
                round(label.get_position()[1], 12): label.get_text()
                for label in axes.get_yticklabels()
            }
            threshold = _threshold_of(axes)
            # The negative threshold keeps its tick (and the band's edge line) either way.
            assert any(math.isclose(tick, -threshold) for tick in ticks)
            assert labels[0.0] == "0"
            assert labels[round(threshold, 12)] == "0.001"
            _assert_tick_rule(dialog)
        finally:
            dialog.close()

    def test_convergence_examiner_limit_label_covers_nothing(self, qapp, subtests) -> None:
        dialog = _cof2_examiner("cutoff")
        try:
            dialog.show()
            for energy_threshold in (1.0, 0.002, 0.001):
                dialog._energy_threshold.setValue(energy_threshold)
                dialog._run_button.click()
                for size in ((880, 646), (980, 760), (1080, 900)):
                    with subtests.test(energy_threshold=energy_threshold, size=size):
                        _resize_and_settle(dialog, qapp, size)
                        _ensure_drawn(dialog)
                        renderer = dialog._canvas.get_renderer()
                        (label,) = [
                            text for text in dialog._energy_ax.texts if text.get_text() == "E∞"
                        ]
                        if not label.get_visible():
                            continue
                        box = label.get_window_extent(renderer)
                        for axes in dialog._figure.axes:
                            for marker in _marker_boxes(axes):
                                assert not box.overlaps(marker), (size, marker)
                            for tick in [*axes.get_yticklabels(), *axes.get_xticklabels()]:
                                if tick.get_text():
                                    assert not box.overlaps(tick.get_window_extent(renderer)), tick
                            legend = axes.get_legend()
                            if legend is not None:
                                assert not box.overlaps(legend.get_window_extent(renderer))
                        assert dialog._energy_ax.bbox.contains(
                            *box.p0
                        ) and dialog._energy_ax.bbox.contains(*box.p1)
        finally:
            dialog.close()

    def test_convergence_examiner_force_legend_sits_right_of_the_stress_axis(self, qapp) -> None:
        dialog = _cof2_examiner("cutoff", stress=True)
        try:
            dialog.show()
            dialog._include_stress.setChecked(True)
            dialog._run_button.click()
            _resize_and_settle(dialog, qapp, (880, 646), passes=4)
            _ensure_drawn(dialog)
            renderer = dialog._canvas.get_renderer()

            legend = dialog._force_ax.get_legend()
            stress_axis = dialog._stress_ax.yaxis.get_tightbbox(renderer)
            assert legend.get_window_extent(renderer).x0 > stress_axis.x1
            labels = [text.get_text() for text in legend.get_texts()]
            assert labels == [
                "Thresholds ±0.05 eV/Å,\n±0.1 GPa, log scale beyond",
                "Max force",
                "Force converged at 600 eV",
                "Max stress",
                "Stress converged at 600 eV",
            ]
        finally:
            dialog.close()

    @pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
    @pytest.mark.parametrize("state", ["no points", "one point", "series"])
    def test_convergence_examiner_keeps_the_plot_clear_of_the_pop_out_button(
        self, qapp, kind, state, subtests
    ) -> None:
        # A full series steps through open -> analysed -> stress on one dialog, checking both sizes.
        initial_state = "open" if state == "series" else state
        dialog = _pop_out_examiner(kind, initial_state)
        try:
            dialog.show()
            phases = ("open", "analysed", "stress") if state == "series" else (state,)
            for phase in phases:
                if phase == "stress":
                    dialog._include_stress.setChecked(True)
                if phase in {"analysed", "stress"}:
                    dialog._run_button.click()
                for size in ((1080, 900), (880, 646)):
                    with subtests.test(phase=phase, size=size):
                        _resize_and_settle(dialog, qapp, size)
                        _assert_plot_clear_of_pop_out_button(dialog)
        finally:
            dialog.close()

    def test_convergence_examiner_gives_extra_height_to_the_plot_alone(self, qapp) -> None:
        dialog = _analysed_dialog(qapp, (880, 646))
        try:
            results_height = dialog._results.height()
            canvas_height = dialog._canvas.height()
            dialog.resize(dialog.width(), dialog.height() + 200)
            _settle(qapp)
            assert dialog._results.height() == results_height
            assert dialog._canvas.height() == canvas_height + 200
        finally:
            dialog.close()

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "light_theme_at_text_scale", [1.0, 1.5], ids=["designed-text", "large-text"], indirect=True
    )
    def test_convergence_examiner_at_its_minimum_size_keeps_usable_panels(
        self, qapp, light_theme_at_text_scale
    ) -> None:
        # With the app's theme, the docked plot at the dialog's minimum size gets at least the
        # height at which the layout settles; each redraw (a pointer move) leaves the panels be.
        # A layout that settles does so within about six redraws, and one that does not drifts
        # by far more than the tolerance between the last six of fifteen.
        dialog = _cof2_examiner("cutoff", stress=True)
        try:
            dialog.show()
            dialog.resize(100, 100)
            _settle(qapp, passes=2)
            dialog._include_stress.setChecked(True)
            dialog._run_button.click()
            _settle(qapp, passes=2)
            canvas = dialog._canvas
            assert canvas.height() >= 366
            # The whole canvas is inside the dialog: nothing below the cutoff axis is cut off.
            assert canvas.mapTo(dialog, canvas.rect().bottomLeft()).y() < dialog.height()
            panels = (dialog._energy_ax, dialog._force_ax)
            heights = []
            for _ in range(15):
                canvas.draw()
                heights.append([axes.bbox.height for axes in panels])

            assert min(heights[-1]) >= 60
            for later in heights[-6:]:
                assert later == pytest.approx(heights[-1], abs=0.01)
            # The cutoff axis label stays on the canvas.
            label = dialog._force_ax.xaxis.label.get_window_extent(canvas.get_renderer())
            assert label.y0 >= 0
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        "light_theme_at_text_scale",
        [1.0, 1.25, 1.5, 2.0],
        ids=["x1", "x1.25", "x1.5", "x2"],
        indirect=True,
    )
    def test_convergence_examiner_opened_wide_and_shrunk_shows_the_whole_plot_and_buttons(
        self, qapp, monkeypatch, light_theme_at_text_scale
    ) -> None:
        # On a desktop-sized screen the dialog opens at 1080 wide with the actions beside the
        # thresholds; shrunk to its minimum, the actions wrap under them. Nothing is clipped.
        monkeypatch.setattr(
            screen_utils, "_available_geometry", lambda widget: QRect(0, 0, 1920, 1080)
        )
        dialog = _cof2_examiner("cutoff", stress=True)
        try:
            dialog.show()
            _settle(qapp)
            assert dialog.width() == 1080
            dialog.resize(100, 100)
            _settle(qapp)
            _ensure_drawn(dialog)

            canvas = dialog._canvas
            assert canvas.height() >= 366
            assert canvas.mapTo(dialog, canvas.rect().bottomLeft()).y() < dialog.height()
            label = dialog._force_ax.xaxis.label.get_window_extent(canvas.get_renderer())
            assert label.y0 >= 0
            for button in (dialog._run_button, dialog._adopt_button, dialog._close_button):
                assert button.height() >= button.sizeHint().height(), button.text()
                assert (
                    _bounds_in_dialog(dialog, button).bottom() < canvas.mapTo(dialog, QPoint()).y()
                )
        finally:
            dialog.close()


class TestConvergenceExaminerHoverAndPopOut:
    def test_convergence_examiner_hover_routes_twin_axes_to_logical_subplot(self, qapp) -> None:
        # Regression: with a spacing twiny on the energy subplot and a stress
        # twinx on the force subplot, hovering on either subplot used to dispatch
        # to whichever twin captured the event (e.g. stress would always fire on
        # the force region). Twin-axis hovers should now route to the underlying
        # subplot and show the matching tooltip.
        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        sweep_data = {
            1.0: SweepPointRunState(
                status="completed", total_energy=-10.0, max_force=0.30, max_stress=2.0
            ),
            8.0: SweepPointRunState(
                status="completed", total_energy=-10.02, max_force=0.18, max_stress=0.50
            ),
            27.0: SweepPointRunState(
                status="completed", total_energy=-10.025, max_force=0.17, max_stress=0.05
            ),
        }
        dialog = ConvergenceExaminerDialog(
            sweep_data,
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={1.0: (1, 1, 1), 8.0: (2, 2, 2), 27.0: (3, 3, 3)},
            lattice_vectors=lattice,
        )
        dialog._include_stress.setChecked(True)
        dialog._run_analysis()

        assert dialog._spacing_ax is not None
        assert dialog._stress_ax is not None

        # Hover on the spacing twin (top of the energy subplot) — should still
        # report an energy-subplot tooltip anchored on the energy axis.
        event = _move_mouse(dialog, dialog._energy_ax, 8.0)
        assert event.inaxes is dialog._spacing_ax
        assert dialog._hover_annotation is not None
        assert "Grid: 2×2×2" in dialog._hover_annotation.get_text()
        assert dialog._hover_annotation.axes is dialog._energy_ax

        # Hover on the stress twin (top of the force subplot) — should still
        # report a force-subplot tooltip anchored on the force axis (kpoint
        # mode shows just the grid label).
        event = _move_mouse(dialog, dialog._force_ax, 27.0)
        assert event.inaxes is dialog._stress_ax
        assert "Grid: 3×3×3" in dialog._hover_annotation.get_text()
        assert dialog._hover_annotation.axes is dialog._force_ax

    def test_convergence_examiner_hover_combines_force_and_stress_in_cutoff_mode(
        self, qapp
    ) -> None:
        # When the cursor is over the stress twin axis in cutoff mode, the
        # annotation should be anchored on the stress axis (so the arrow points
        # at the stress data point, not the force line) and show both metrics.
        sweep_data = {
            300.0: SweepPointRunState(
                status="completed", total_energy=-10.0, max_force=0.30, max_stress=1.5
            ),
            400.0: SweepPointRunState(
                status="completed", total_energy=-10.01, max_force=0.20, max_stress=0.4
            ),
            500.0: SweepPointRunState(
                status="completed", total_energy=-10.011, max_force=0.05, max_stress=0.08
            ),
        }
        dialog = ConvergenceExaminerDialog(sweep_data, num_atoms=2, sweep_kind="cutoff")
        dialog._include_stress.setChecked(True)
        dialog._run_analysis()

        assert dialog._stress_ax is not None
        event = _move_mouse(dialog, dialog._force_ax, 400.0)
        assert event.inaxes is dialog._stress_ax
        text = dialog._hover_annotation.get_text()
        assert "Cutoff: 400" in text
        assert "Max force" in text
        assert "Max stress" in text
        # Anchored on stress axis so the arrow points at the stress data point.
        assert dialog._hover_annotation.axes is dialog._stress_ax

    def test_convergence_examiner_hover_tooltip_and_leave(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={300.0: (3, 10, 10)},
        )
        dialog._run_analysis()

        energy_ax, force_ax = dialog._figure.axes
        _move_mouse(dialog, energy_ax, 300.0)
        assert dialog._hover_annotation is not None
        assert "Grid:" in dialog._hover_annotation.get_text()
        assert "Energy:" not in dialog._hover_annotation.get_text()

        _move_mouse(dialog, force_ax, 300.0)
        assert "Grid:" in dialog._hover_annotation.get_text()
        assert "Max force" not in dialog._hover_annotation.get_text()

        # Halfway between the 300 and 400 points on the log axis is far from both.
        _move_mouse(dialog, force_ax, (300.0 * 400.0) ** 0.5)
        assert dialog._hover_annotation.get_visible() is False

    def test_hover_note_keeps_its_proportion_to_the_axis_labels_when_the_text_size_changes(
        self, designed_text_scale
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )
        dialog._run_analysis()

        def proportion() -> float:
            axes = dialog._figure.axes[0]
            dialog._hover_annotation = None
            _move_mouse(dialog, axes, 300.0)
            return dialog._hover_annotation.get_fontsize() / axes.yaxis.label.get_fontsize()

        before = proportion()
        # Undone at once: the fixture restores the real function before ``monkeypatch`` would.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(theme_module, "text_scale", lambda: 1.5)
            theme_module.apply_theme(designed_text_scale, theme_module.THEME_DARK)
            designed_text_scale.processEvents()

        assert proportion() == pytest.approx(before)
        dialog.close()

    def test_convergence_examiner_plot_colors_follow_active_theme(self, qapp) -> None:
        theme_module.apply_theme(qapp, theme_module.THEME_DARK)
        try:
            palette = theme_module.current_palette()

            dialog = ConvergenceExaminerDialog(
                {
                    300.0: _completed_state(-10.0, 0.30),
                    400.0: _completed_state(-10.01, 0.20),
                    500.0: _completed_state(-10.0105, 0.19),
                },
                num_atoms=2,
            )
            dialog._run_analysis()

            energy_ax, force_ax = dialog._figure.axes
            assert to_hex(dialog._figure.get_facecolor()).lower() == palette.bg_surface.lower()
            assert to_hex(energy_ax.get_facecolor()).lower() == palette.bg_surface_alt.lower()
            assert energy_ax.yaxis.label.get_color().lower() == palette.text_primary.lower()
            assert force_ax.xaxis.label.get_color().lower() == palette.text_primary.lower()

            energy_legend = energy_ax.get_legend()
            assert energy_legend is not None
            assert energy_legend.get_texts()[0].get_color().lower() == palette.text_primary.lower()
        finally:
            theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    def test_convergence_examiner_hover_measures_the_log_kpoint_axis_on_screen(self, qapp) -> None:
        """The note names the point nearest the cursor on screen, at either end of a log axis."""

        dialog = _six_grid_kpoint_sweep()
        dialog.resize(900, 700)
        dialog.show()
        dialog._run_analysis()
        qapp.processEvents()
        _ensure_drawn(dialog)
        axis = dialog._energy_ax
        assert axis.get_xscale() == "log"
        ratio = dialog._canvas.device_pixel_ratio

        def pixel(count: float) -> float:
            """Return the widget's x pixel of the k-point count ``count``."""

            return float(axis.transData.transform((count, 0.0))[0]) / ratio

        def hover_at(x: float) -> str | None:
            """Move the mouse over the middle of the energy panel at widget pixel ``x``."""

            y = dialog._canvas.height() - axis.bbox.y0 / ratio - axis.bbox.height / ratio / 2
            QTest.mouseMove(dialog._canvas, QPoint(round(x), round(y)))
            qapp.processEvents()
            note = dialog._hover_annotation
            return note.get_text() if note is not None and note.get_visible() else None

        # Halfway between 1 and 8 on screen is 3 k-points from 1: far from both on
        # screen, so no point is named.
        halfway = (pixel(1.0) + pixel(8.0)) / 2
        assert halfway - pixel(1.0) > 50
        assert hover_at(halfway + 5) is None
        # Ten pixels from a point names it at either end of the axis, although 10 px
        # left of the 216 point is about 10 k-points from it.
        assert hover_at(pixel(1.0) + 10) == "Grid: 1×1×1"
        assert hover_at(pixel(8.0) - 10) == "Grid: 2×2×2"
        assert hover_at(pixel(216.0) - 10) == "Grid: 6×6×6"
        assert hover_at(pixel(125.0) + 10) == "Grid: 5×5×5"

    def test_convergence_examiner_hover_note_keeps_its_place_beside_the_point(self, qapp) -> None:
        """A note with room sits 10 points up and right; near the legend it flips left."""

        dialog = _six_grid_kpoint_sweep()
        try:
            dialog.show()
            dialog._run_analysis()
            plotted = dialog._plotted["energy"]
            legend = dialog._energy_ax.get_legend()

            _move_mouse(dialog, dialog._energy_ax, 1.0)
            dialog._canvas.draw()
            note = dialog._hover_annotation
            assert note.get_visible()
            assert note.axes is dialog._energy_ax
            assert note.xy == (1.0, plotted[1.0])
            assert note.get_anncoords() == "offset points"
            assert tuple(note.get_position()) == HOVER_NOTE_OFFSET == (10, 10)
            assert note.get_horizontalalignment() == "left"

            _move_mouse(dialog, dialog._energy_ax, 216.0)
            dialog._canvas.draw()
            renderer = dialog._canvas.get_renderer()
            note = dialog._hover_annotation
            note_box = hover_note_box(note, renderer)
            legend_box = legend.get_window_extent(renderer)
            point_x, _point_y = dialog._energy_ax.transData.transform((216.0, plotted[216.0]))
            assert note.get_visible()
            assert note.xy == (216.0, plotted[216.0])
            assert note_box.x1 < point_x
            assert note_box.x1 < legend_box.x0
            assert not note_box.overlaps(legend_box)
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        ("kind", "stress"),
        [("cutoff", False), ("cutoff", True), ("kpoint", False)],
        ids=["cutoff", "cutoff-stress", "kpoint"],
    )
    def test_convergence_examiner_hover_note_stays_whole_beside_its_point(
        self, qapp, kind, stress, subtests
    ) -> None:
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            dialog._include_stress.setChecked(stress)
            dialog._run_button.click()
            for size in ((1080, 900), (880, 646)):
                with subtests.test(size=size):
                    _resize_and_settle(dialog, qapp, size)
                    assert _assert_hover_notes_whole_beside_their_points(dialog) == (
                        9 if stress else 6
                    )
        finally:
            dialog.close()

    def test_convergence_examiner_hover_note_stays_whole_in_the_pop_out(
        self, qapp, subtests
    ) -> None:
        dialog = _cof2_examiner("cutoff", stress=True)
        try:
            dialog.show()
            dialog._include_stress.setChecked(True)
            dialog._run_button.click()
            frame = dialog._canvas.parentWidget()
            frame.pop_out()
            for window_size in ((960, 680), (100, 100)):
                with subtests.test(window_size=window_size):
                    frame.popped_out_window.resize(*window_size)
                    _settle(qapp, passes=2)
                    assert _assert_hover_notes_whole_beside_their_points(dialog) == 9
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        ("kind", "stress"),
        [("cutoff", True), ("cutoff", False), ("kpoint", False)],
        ids=["cutoff-stress", "cutoff", "kpoint"],
    )
    @pytest.mark.slow
    def test_convergence_examiner_pop_out_at_its_smallest_keeps_usable_panels(
        self, qapp, kind, stress
    ) -> None:
        # Below the smallest pop-out, the energy legend's overhang leaves no settled
        # layout and each redraw (a pointer move) shrinks the panels away.
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            dialog.resize(880, 646)
            _settle(qapp, passes=2)
            if stress:
                dialog._include_stress.setChecked(True)
            dialog._run_button.click()
            _settle(qapp, passes=2)
            canvas = dialog._canvas
            frame = canvas.parentWidget()
            frame.pop_out()
            frame.popped_out_window.resize(100, 100)
            _settle(qapp, passes=2)

            # The pop-out cannot be made shorter than its minimum.
            assert canvas.width() >= 480
            assert canvas.height() >= 366
            panels = (dialog._energy_ax, dialog._force_ax)
            heights = []
            # A settling layout settles within ~6 redraws; an unstable one drifts continuously.
            for _ in range(16):
                canvas.draw()
                heights.append([axes.bbox.height for axes in panels])

            assert min(heights[-1]) >= 60
            for later in heights[-6:]:
                assert later == pytest.approx(heights[-1], abs=0.01)
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        ("kind", "stress"),
        [("cutoff", False), ("cutoff", True), ("kpoint", False)],
        ids=["cutoff", "cutoff-stress", "kpoint"],
    )
    def test_convergence_examiner_rightmost_hover_note_clears_the_legend(
        self, designed_text_scale, kind, stress
    ) -> None:
        """Hovering the rightmost point flips the tooltip left so it never overlaps the legend."""

        qapp = designed_text_scale
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            dialog._include_stress.setChecked(stress)
            dialog._run_button.click()
            _resize_and_settle(dialog, qapp, (880, 646), passes=4)
            _ensure_drawn(dialog)
            renderer = dialog._canvas.get_renderer()
            for axes, legend_axes in (
                (dialog._energy_ax, dialog._energy_ax),
                (dialog._force_ax, dialog._force_ax),
                *(
                    ((dialog._stress_ax, dialog._force_ax),)
                    if dialog._stress_ax is not None
                    else ()
                ),
            ):
                _line, _index, _count, x, y = _series_points(axes)[-1]
                _hover_point(dialog, axes, x, y, draw=False)
                note = dialog._hover_annotation
                legend = legend_axes.get_legend()
                note.draw(renderer)
                note_box = hover_note_box(note, renderer)
                legend_box = legend.get_window_extent(renderer)
                assert box_inside(note_box, dialog._figure.bbox)
                assert note_box.x1 < legend_box.x0
                assert not note_box.overlaps(legend_box)
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        ("kind", "stress"),
        [("cutoff", False), ("cutoff", True), ("kpoint", False)],
        ids=["cutoff", "cutoff-stress", "kpoint"],
    )
    def test_convergence_examiner_hover_note_moves_no_panel(self, qapp, kind, stress) -> None:
        dialog = _cof2_examiner(kind, stress=stress)
        try:
            dialog.show()
            dialog._include_stress.setChecked(stress)
            dialog._run_button.click()
            _resize_and_settle(dialog, qapp, (1080, 900), passes=4)
            figure = dialog._figure
            for axes in (dialog._energy_ax, dialog._force_ax):
                _line, _index, _count, x, y = _series_points(axes)[-1]
                dialog._canvas.draw()
                before = panel_positions(figure)
                _hover_point(dialog, axes, x, y, draw=False)
                dialog._canvas.draw()

                assert dialog._hover_annotation.get_visible()
                assert panel_positions(figure) == pytest.approx(before, abs=1e-12)
                dialog._on_plot_leave(None)
        finally:
            dialog.close()

    def test_convergence_examiner_hover_survives_reanalysis(self, qapp) -> None:
        """Re-analysing clears the figure; the next hover must not touch the old annotation.

        ``Figure.clear`` detaches the cached hover annotation, and removing a
        detached artist raises ``NotImplementedError`` on every mouse move.
        """

        from matplotlib.backend_bases import MouseEvent

        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )

        def hover() -> None:
            dialog._canvas.draw()
            # The force panel plots each force's distance from the finest point's.
            x, y = dialog._force_ax.transData.transform((400.0, 0.20 - 0.19))
            dialog._on_plot_hover(MouseEvent("motion_notify_event", dialog._canvas, x, y))

        dialog._run_analysis()
        hover()
        dialog._run_analysis()
        hover()

        annotation = dialog._hover_annotation
        assert annotation is not None
        assert annotation.axes is dialog._force_ax
        assert annotation.get_visible() is True

    def test_convergence_examiner_hover_points_at_the_plotted_distance(self, qapp) -> None:
        from matplotlib.backend_bases import MouseEvent

        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )
        dialog._run_analysis()
        dialog._canvas.draw()

        x, y = dialog._energy_ax.transData.transform((400.0, 0.25))
        dialog._on_plot_hover(MouseEvent("motion_notify_event", dialog._canvas, x, y))

        annotation = dialog._hover_annotation
        assert annotation is not None and annotation.get_visible()
        assert annotation.xy == pytest.approx((400.0, 0.25))
        assert "Energy: -10.01 eV" in annotation.get_text()


class TestConvergenceExaminerAnalysisAndDifferences:
    def test_convergence_examiner_disables_run_with_insufficient_points(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.3),
            },
            num_atoms=2,
        )

        assert dialog._run_button.isEnabled() is False
        assert "Need at least two" in dialog._results.toPlainText()

    def test_convergence_examiner_results_are_a_short_block_led_by_the_answer(self, qapp) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            assert dialog._results.height() == 120
            assert dialog._results.toPlainText().lstrip().startswith("Recommended cutoff\n")
        finally:
            dialog.close()

    def test_convergence_examiner_shows_a_restored_recommendation_first(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {300.0: _completed_state(-10.0, 0.30), 400.0: _completed_state(-10.01, 0.20)},
            num_atoms=2,
        )
        state = dialog.state_snapshot()
        state["results_rows"] = [
            [["Thresholds", ["energy 0.001 eV/atom"]]],
            [["Recommended cutoff", ["400 eV"]]],
        ]
        restored = ConvergenceExaminerDialog(
            {300.0: _completed_state(-10.0, 0.30), 400.0: _completed_state(-10.01, 0.20)},
            num_atoms=2,
            initial_state=state,
        )
        assert restored._results.toPlainText().lstrip().startswith("Recommended cutoff\n400 eV")

    def test_convergence_examiner_thresholds_share_one_compact_row(self, qapp) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            fields = (dialog._energy_threshold, dialog._force_threshold, dialog._stress_threshold)
            centres = {_bounds_in_dialog(dialog, field).center().y() for field in fields}
            assert len(centres) == 1
            stress_centre = _bounds_in_dialog(dialog, dialog._include_stress).center().y()
            assert abs(stress_centre - centres.pop()) <= 1
            for field in fields:
                assert field.width() <= 120
                assert field.fontMetrics().horizontalAdvance("0.001") < field.width() - 16
            assert dialog._energy_threshold.accessibleName() == "Energy threshold (eV/atom)"
            assert dialog._force_threshold.accessibleName() == "Force threshold (eV/Å)"
            assert dialog._stress_threshold.accessibleName() == "Stress threshold (GPa)"
            assert dialog._include_stress.accessibleName() == "Use a stress threshold"
        finally:
            dialog.close()

    def test_convergence_examiner_actions_sit_beside_the_thresholds_when_they_fit(
        self, qapp, designed_text_scale
    ) -> None:
        dialog = _kpoint_dialog()
        try:
            dialog.show()
            dialog.resize(1600, 900)
            _settle(qapp)
            dialog._run_button.click()
            _settle(qapp)
            fields = _bounds_in_dialog(dialog, dialog._stress_threshold)
            buttons = _action_buttons(dialog)
            assert all(button.left() > fields.right() for button in buttons)
            assert all(button.top() <= fields.bottom() for button in buttons)

            # At the minimum the value-bearing adopt text does not fit: the actions
            # wrap under the thresholds, still side by side and nothing clipped.
            dialog.resize(880, 646)
            _settle(qapp)
            fields = _bounds_in_dialog(dialog, dialog._stress_threshold)
            buttons = _action_buttons(dialog)
            assert all(button.top() > fields.bottom() for button in buttons)
            assert buttons[0].right() < buttons[1].left() < buttons[1].right() < buttons[2].left()
            assert all(dialog.rect().contains(button) for button in buttons)
        finally:
            dialog.close()

    def test_convergence_examiner_wraps_the_actions_when_the_adopt_text_grows(self, qapp) -> None:
        dialog = _kpoint_dialog()
        try:
            dialog.show()
            _settle(qapp)
            # Exactly wide enough for the actions while the adopt text is neutral.
            dialog.resize(dialog._header_width_needed(), 900)
            _settle(qapp)
            fields = _bounds_in_dialog(dialog, dialog._stress_threshold)
            assert all(button.left() > fields.right() for button in _action_buttons(dialog))

            dialog._run_button.click()
            _settle(qapp)
            assert dialog._adopt_button.text() == "Set 2×2×8 as project default k-point grid"
            fields = _bounds_in_dialog(dialog, dialog._stress_threshold)
            assert all(button.top() > fields.bottom() for button in _action_buttons(dialog))
        finally:
            dialog.close()

    def test_convergence_examiner_close_button_sits_beside_adopt_and_closes(self, qapp) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            assert dialog._close_button.text() == "Close"
            assert dialog._adopt_button.text() == "Set 400 eV as project default cutoff"
            adopt = _bounds_in_dialog(dialog, dialog._adopt_button)
            close = _bounds_in_dialog(dialog, dialog._close_button)
            assert close.left() > adopt.right()
            assert close.center().y() == adopt.center().y()

            dialog._close_button.click()
            _settle(qapp)
            assert dialog.isVisible() is False
        finally:
            dialog.close()

    def test_convergence_examiner_return_analyses_in_a_field_and_closes_on_close(
        self, qapp
    ) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            dialog._results.clear()
            QTest.keyClick(dialog._energy_threshold, Qt.Key.Key_Return)
            _settle(qapp)
            assert dialog.isVisible() is True
            assert "Recommended cutoff" in dialog._results.toPlainText()

            dialog._close_button.setFocus()
            _settle(qapp)
            QTest.keyClick(dialog._close_button, Qt.Key.Key_Return)
            _settle(qapp)
            assert dialog.isVisible() is False
        finally:
            dialog.close()

    def test_convergence_examiner_shows_a_long_threshold_from_its_start(self, qapp) -> None:
        points = {300.0: _completed_state(-10.0, 0.30), 400.0: _completed_state(-10.01, 0.20)}
        state = ConvergenceExaminerDialog(points, num_atoms=2).state_snapshot()
        state["energy_threshold"] = 0.000001234567
        dialog = ConvergenceExaminerDialog(points, num_atoms=2, initial_state=state)
        assert dialog._energy_threshold.text() == "0.000001234567"
        assert dialog._energy_threshold.cursorPosition() == 0

        dialog._energy_threshold.setCursorPosition(14)
        dialog._energy_threshold.editingFinished.emit()
        assert dialog._energy_threshold.cursorPosition() == 0

    def test_convergence_examiner_leads_with_the_recommendation_and_its_caveats(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            notes=("A grid was left out.",),
        )
        dialog._run_analysis()
        labels = [group[0][0] for group in dialog._result_groups]
        assert labels[:3] == ["Recommended cutoff", "Sweep length", "Notes"]
        assert labels[3] == "Thresholds"

    def test_convergence_examiner_tab_order_follows_the_layout(self, qapp) -> None:
        dialog = _analysed_dialog(qapp, (1080, 900))
        try:
            order = [
                dialog._energy_threshold,
                dialog._force_threshold,
                dialog._include_stress,
                dialog._stress_threshold,
                dialog._run_button,
                dialog._adopt_button,
                dialog._close_button,
                dialog._results,
            ]
            for before, after in itertools.pairwise(order):
                assert before.nextInFocusChain() is after, (before, after)
        finally:
            dialog.close()

    def test_convergence_examiner_has_no_method_picker(self, qapp) -> None:
        for kind in ("cutoff", "kpoint"):
            dialog = ConvergenceExaminerDialog(
                {
                    8.0: _completed_state(-10.0, 0.3),
                    27.0: _completed_state(-10.01, 0.2),
                },
                num_atoms=2,
                sweep_kind=kind,
            )

            assert dialog.findChildren(QComboBox) == []
            assert "Info" not in [button.text() for button in dialog.findChildren(QPushButton)]

    def test_convergence_examiner_runs_analysis_and_enables_adopt(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )

        dialog._run_analysis()

        assert "Recommended cutoff" in dialog._results.toPlainText()
        assert dialog._adopt_button.isEnabled() is True

    def test_convergence_examiner_adopts_the_recommended_cutoff(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )
        dialog._run_analysis()

        adopted: list[tuple[float, str, float, float, object]] = []
        dialog.default_adopted.connect(
            lambda value, method, energy_threshold, force_threshold, stress_threshold: (
                adopted.append((value, method, energy_threshold, force_threshold, stress_threshold))
            )
        )

        dialog._adopt_button.click()

        assert adopted
        # 400 eV is within 0.00025 eV/atom and 0.01 eV/Å of 500 eV.
        assert adopted[-1][0] == pytest.approx(400.0)
        assert adopted[-1][1] == "converged"
        assert adopted[-1][2] == pytest.approx(0.001)
        assert adopted[-1][3] == pytest.approx(0.05)
        assert adopted[-1][4] is None

    def test_convergence_examiner_restores_persisted_results_and_plot(self, qapp) -> None:
        first = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )
        first._run_analysis()
        snapshot = to_jsonable(first.state_snapshot())

        second = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            initial_state=snapshot,
        )

        assert second._results.toPlainText() == first._results.toPlainText()
        assert "Recommended cutoff\n400 eV" in second._results.toPlainText()
        assert second._adopt_button.isEnabled() is True
        assert second._recommended_value == pytest.approx(first._recommended_value)

    def test_convergence_examiner_discards_an_analysis_saved_by_an_earlier_version(
        self, qapp
    ) -> None:
        states: list[dict[str, object]] = []
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            initial_state={
                "energy_threshold": 0.002,
                "force_threshold": 0.07,
                "method": "asymptotic",
                "selected_method_for_recommendation": "asymptotic",
                "results_text": "Energy method: asymptotic\n\nRecommended cutoff: 500 eV",
                "recommended_value": 500.0,
                "energy_result": {
                    "converged": True,
                    "method": "asymptotic",
                    "converged_value": 500.0,
                },
                "force_result": {"converged": True, "method": "force-delta-threshold"},
                "plot_data": {
                    "cutoffs": [300.0, 400.0, 500.0],
                    "energies": [-10.0, -10.01, -10.0105],
                    "forces": [0.30, 0.20, 0.19],
                    "energy_threshold": 0.002,
                    "force_threshold": 0.07,
                },
            },
        )
        dialog.state_changed.connect(states.append)

        text = dialog._results.toPlainText()
        assert "asymptotic" not in text
        assert "Completed points\n3" in text
        assert (
            "Earlier analysis\nset aside: it used an energy method this version no longer offers"
            "\n\nclick Analyse convergence to judge the sweep again"
        ) in text
        assert dialog._recommended_value is None
        assert dialog._energy_result is None
        assert dialog._adopt_button.isEnabled() is False
        # The thresholds and the plotted points are kept.
        assert dialog._energy_threshold.value() == pytest.approx(0.002)
        assert dialog._force_threshold.value() == pytest.approx(0.07)
        assert dialog._last_plot_data["cutoffs"] == [300.0, 400.0, 500.0]

        dialog._run_analysis()

        assert "method" not in states[-1]
        assert "results_text" not in states[-1]
        assert "Earlier analysis" not in dialog._results.toPlainText()
        assert "selected_method_for_recommendation" not in states[-1]

    def test_convergence_examiner_emits_state_changed_after_analysis(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )

        states: list[dict[str, object]] = []
        dialog.state_changed.connect(lambda payload: states.append(payload))

        dialog._run_analysis()

        assert states
        assert states[-1].get("recommended_cutoff") == pytest.approx(400.0)

    def test_convergence_examiner_kpoint_mode_emits_default(self, qapp) -> None:
        sweep = {
            1.0: _completed_state(-10.0, 0.30),
            100.0: _completed_state(-10.01, 0.20),
            125.0: _completed_state(-10.0105, 0.19),
        }
        grids = {1.0: (1, 1, 1), 100.0: (5, 4, 5), 125.0: (5, 5, 5)}
        lattice = [[5.43, 0, 0], [0, 5.43005, 0], [0, 0, 5.43]]
        dialog = ConvergenceExaminerDialog(
            sweep, num_atoms=2, sweep_kind="kpoint", point_grids=grids, lattice_vectors=lattice
        )

        dialog._run_analysis()
        # All three results must retain enough digits to copy the spacing
        # for this narrow interval into a cell file. CASTEP 26.11 dry runs
        # gave 5×4×5 and 50 reduced points with both suggestions.
        text = dialog._results.toPlainText()
        assert "Recommended k-point grid\n5×4×5" in text
        labels = [fragment.split()[0] for fragment in text.split("(spacing ")[1:]]
        assert len(labels) == 3 and len(set(labels)) == 1
        assert 1 / (4 * 5.43005) < float(labels[0]) <= 1 / (4 * 5.43)

        # Reopen the same analysis with its saved, rounded four-digit labels.
        saved = json.dumps(to_jsonable(dialog.state_snapshot())).replace(labels[0], "0.04604")
        snapshot = json.loads(saved)
        without_spacing = text.replace(f" (spacing {labels[0]} Å⁻¹)", "")
        for cell, points, expected in (
            (lattice, grids, text),
            ([[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]], grids, without_spacing),
            (lattice, {}, without_spacing),
        ):
            restored = ConvergenceExaminerDialog(
                sweep,
                num_atoms=2,
                sweep_kind="kpoint",
                point_grids=points,
                lattice_vectors=cell,
                initial_state=snapshot,
            )
            assert restored._results.toPlainText() == expected
            assert restored._recommended_value == 100.0
            assert restored.state_snapshot()["results_rows"] == snapshot["results_rows"]
            assert json.dumps(snapshot) == saved
            restored.close()

        adopted: list[tuple[object, str, float, float, object]] = []
        dialog.default_adopted.connect(
            lambda key, method, energy_threshold, force_threshold, stress_threshold: adopted.append(
                (key, method, float(energy_threshold), float(force_threshold), stress_threshold)
            )
        )
        dialog._adopt_button.click()

        # The dialog emits the recommended point's grid, not its k-point count.
        assert adopted == [
            ((5, 4, 5), "converged", pytest.approx(0.001), pytest.approx(0.05), None)
        ]

    def test_convergence_examiner_kpoint_adopt_needs_the_recommended_grid(self, qapp) -> None:
        sweep_data = {
            8.0: _completed_state(-10.0, 0.30),
            27.0: _completed_state(-10.01, 0.20),
            64.0: _completed_state(-10.0105, 0.19),
        }
        first = ConvergenceExaminerDialog(
            sweep_data,
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={8.0: (2, 2, 2), 27.0: (3, 3, 3), 64.0: (4, 4, 4)},
        )
        first._run_analysis()
        saved_state = first.state_snapshot()

        # Reopened on points whose recommended count (27) has no grid: there is
        # nothing to set, so the button stays disabled and nothing is emitted.
        dialog = ConvergenceExaminerDialog(
            sweep_data,
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={8.0: (2, 2, 2), 64.0: (4, 4, 4)},
            initial_state=saved_state,
        )
        adopted: list[tuple] = []
        dialog.default_adopted.connect(lambda *args: adopted.append(args))

        assert dialog._recommended_value == pytest.approx(27.0)
        assert dialog._adopt_button.isEnabled() is False
        assert dialog._adopt_button.text() == "Set 27 k-points as project default k-point grid"
        assert "Run the analysis again" in dialog._adopt_button.toolTip()
        dialog._emit_adopted_default()
        assert adopted == []

    def test_convergence_examiner_kpoint_results_name_the_densest_grid_as_reference(
        self, qapp
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                8.0: _completed_state(-10.0, 0.30),
                27.0: _completed_state(-10.01, 0.20),
                64.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={8.0: (2, 2, 2), 27.0: (3, 3, 3), 64.0: (4, 4, 4)},
        )

        dialog._run_analysis()

        text = dialog._results.toPlainText()
        assert (
            "Reference\n4×4×4, the densest grid in the sweep\n\n"
            "a sweep should extend beyond the grid it is meant to certify"
        ) in text
        assert "Energy\nconverged at 3×3×3\n" in text
        assert "within 0.00025 eV/atom of 4×4×4, as is every denser grid" in text
        assert "Recommended k-point grid\n3×3×3" in text
        assert "Sweep length" not in text
        assert "Grid:" not in text
        assert "Delta" not in text

    def test_convergence_examiner_warns_when_the_cutoff_sweep_is_too_short(self, qapp) -> None:
        # Per-atom distance from the limit decays as Ecut**-1.5, 3 meV/atom at 600 eV.
        def energy(cutoff: float) -> float:
            return -1000.0 + 0.003 * 6 * (cutoff / 600.0) ** -1.5

        dialog = ConvergenceExaminerDialog(
            {
                cutoff: _completed_state(energy(cutoff), 0.01)
                for cutoff in (300.0, 400.0, 500.0, 600.0)
            },
            num_atoms=6,
        )

        dialog._run_analysis()

        text = dialog._results.toPlainText()
        assert (
            "Sweep length\ntoo short\n\n600 eV is 0.003 eV/atom from the fitted limit; "
            "extend the sweep to 1300 eV and analyse again"
        ) in text
        assert "Recommended cutoff\n500 eV" in text
        # The warning does not block adoption.
        assert dialog._adopt_button.isEnabled() is True
        assert theme_module.current_palette().warning.lower() in dialog._results.toHtml().lower()
        assert dialog._force_ax.get_title() == "Max force relative to 600 eV"
        legend = [text.get_text() for text in dialog._energy_ax.get_legend().get_texts()]
        assert "Power-law fit" in legend
        assert "Fitted limit, 3 meV/atom\nbelow the fitted curve at 600 eV" in legend

    def test_convergence_examiner_reports_when_the_limit_cannot_be_estimated(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )

        dialog._run_analysis()

        assert (
            "Sweep length\nlimit not estimated\n\nthe fit needs at least four cutoffs"
            in dialog._results.toPlainText()
        )

    def test_convergence_examiner_kpoint_mode_adds_spacing_axis_when_lattice_provided(
        self, qapp
    ) -> None:
        from mufinder.science.kpoint_grids import spacing_from_grid

        lattice = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        grids = [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
        counts = [float(grid[0] * grid[1] * grid[2]) for grid in grids]
        sweep_data = {
            counts[0]: _completed_state(-10.0, 0.30),
            counts[1]: _completed_state(-10.02, 0.18),
            counts[2]: _completed_state(-10.025, 0.17),
        }

        dialog = ConvergenceExaminerDialog(
            sweep_data,
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids=dict(zip(counts, grids, strict=True)),
            lattice_vectors=lattice,
        )

        assert dialog._point_grids == {counts[i]: grids[i] for i in range(3)}
        for count, grid in zip(counts, grids, strict=True):
            if grid == (1, 1, 1):
                # Gamma-only grids are excluded from _point_spacings because their
                # spacing is a meaningless boundary value, not a unique mapping.
                assert count not in dialog._point_spacings
                continue
            expected = spacing_from_grid(lattice, grid, compact=True)
            assert dialog._point_spacings[count] == pytest.approx(expected)

        dialog._run_analysis()

        spacing_axes = [
            ax for ax in dialog._figure.axes if ax.get_xlabel() == "K-point spacing (Å⁻¹)"
        ]
        assert len(spacing_axes) == 1
        spacing_ax = spacing_axes[0]

        # Ticks are no longer pinned to data points; they sit at "nice" spacing
        # values (e.g. 0.1, 0.07, 0.05) placed via continuous interpolation of
        # CASTEP's spacing -> grid formula. Verify the axis exists with sensible
        # ticks within the data range and that the implied spacings decrease
        # monotonically as n_kpoints grows.
        tick_positions = list(spacing_ax.get_xticks())
        tick_labels = [tick.get_text() for tick in spacing_ax.get_xticklabels()]
        assert tick_positions, "expected at least one spacing tick"
        assert all(label for label in tick_labels), "expected non-empty tick labels"
        x_min, x_max = spacing_ax.get_xlim()
        for position in tick_positions:
            assert x_min <= position <= x_max
        # Tick positions read left-to-right; spacings read large-to-small.
        parsed = [float(label) for label in tick_labels]
        assert parsed == sorted(parsed, reverse=True)

        # The bottom n_kpoints axis and the spacing twin both use log scale so
        # small grids stop collapsing into the leftmost sliver of the plot.
        energy_ax = next(ax for ax in dialog._figure.axes if ax.get_ylabel() == "ΔE (meV/atom)")
        assert energy_ax.get_xscale() == "log"
        assert spacing_ax.get_xscale() == "log"

    def test_convergence_examiner_kpoint_mode_omits_spacing_axis_without_lattice(
        self, qapp
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                8.0: _completed_state(-10.0, 0.30),
                27.0: _completed_state(-10.01, 0.20),
                64.0: _completed_state(-10.011, 0.19),
            },
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={8.0: (2, 2, 2), 27.0: (3, 3, 3), 64.0: (4, 4, 4)},
        )
        assert dialog._point_spacings == {}

        dialog._run_analysis()

        spacing_axes = [
            ax for ax in dialog._figure.axes if ax.get_xlabel() == "K-point spacing (Å⁻¹)"
        ]
        assert spacing_axes == []
        # Log scale applies even without lattice vectors — it's the n_kpoints
        # crowding fix, independent of whether spacing labels are drawn.
        energy_ax = next(ax for ax in dialog._figure.axes if ax.get_ylabel() == "ΔE (meV/atom)")
        assert energy_ax.get_xscale() == "log"

    def test_convergence_examiner_cutoff_mode_has_no_spacing_axis(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.011, 0.19),
            },
            num_atoms=2,
            sweep_kind="cutoff",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        )

        dialog._run_analysis()

        spacing_axes = [
            ax for ax in dialog._figure.axes if ax.get_xlabel() == "K-point spacing (Å⁻¹)"
        ]
        assert spacing_axes == []
        assert dialog._point_spacings == {}
        # Cutoff sweeps keep the historical linear x-axis.
        energy_ax = next(ax for ax in dialog._figure.axes if ax.get_ylabel() == "ΔE (meV/atom)")
        assert energy_ax.get_xscale() == "linear"

    def test_convergence_examiner_rejects_invalid_sweep_kind(self, qapp) -> None:
        with pytest.raises(ValueError, match="sweep_kind"):
            ConvergenceExaminerDialog({}, num_atoms=1, sweep_kind="invalid")

    def test_convergence_examiner_handles_invalid_restore_payloads(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
            },
            num_atoms=2,
            initial_state={
                "energy_threshold": "bad",
                "force_threshold": object(),
                "recommended_value": "bad",
                "energy_result": {
                    "converged": True,
                    "method": "delta-threshold",
                    "details": "ok",
                    "deltas": "bad",
                },
                "force_result": {
                    "converged": True,
                    "method": "delta-threshold",
                    "details": "ok",
                    "fitted_curve": "bad",
                },
                "plot_data": {"cutoffs": [300.0], "energies": [1.0, 2.0], "forces": [0.1]},
            },
        )

        assert dialog._recommended_value is None
        assert dialog._adopt_button.isEnabled() is False

    def test_convergence_examiner_analysis_warns_when_backend_raises(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
            },
            num_atoms=2,
        )

        warnings: list[str] = []
        monkeypatch.setattr(
            convergence_examiner_module,
            "analyze_convergence",
            lambda **_kwargs: (_ for _ in ()).throw(ValueError("boom")),
        )
        monkeypatch.setattr(
            convergence_examiner_module.QMessageBox,
            "warning",
            lambda _parent, title, _message: warnings.append(title),
        )

        dialog._run_analysis()

        assert warnings == ["Convergence analysis failed"]

    def test_convergence_examiner_requires_matching_energy_and_force_rows(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: convergence_examiner_module.SweepPointRunState(
                    status="completed", total_energy=-10.0, max_force=None
                ),
                400.0: convergence_examiner_module.SweepPointRunState(
                    status="completed", total_energy=-10.02, max_force=None
                ),
                500.0: convergence_examiner_module.SweepPointRunState(
                    status="completed", total_energy=None, max_force=0.20
                ),
                600.0: convergence_examiner_module.SweepPointRunState(
                    status="completed", total_energy=None, max_force=0.18
                ),
            },
            num_atoms=2,
        )

        dialog._run_analysis()

        assert "Need at least two matching completed rows" in dialog._results.toPlainText()
        assert dialog._adopt_button.isEnabled() is False

    def test_convergence_examiner_emit_adopted_uses_current_thresholds_when_not_cached(
        self, qapp
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
            },
            num_atoms=2,
        )
        dialog._recommended_value = 400.0
        dialog._energy_threshold_for_recommendation = None
        dialog._force_threshold_for_recommendation = None
        dialog._energy_threshold.setValue(0.002)
        dialog._force_threshold.setValue(0.07)

        defaults: list[tuple] = []
        dialog.default_adopted.connect(
            lambda value, method, et, ft, st: defaults.append((value, method, et, ft, st))
        )

        dialog._offer_adoption()
        dialog._adopt_button.click()

        # One signal carries the adoption.
        assert defaults == [(400.0, "converged", pytest.approx(0.002), pytest.approx(0.07), None)]

    def test_convergence_examiner_stress_tickbox_disabled_when_any_row_lacks_stress(
        self, qapp
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state_with_stress(-10.0, 0.30, 1.5),
                400.0: _completed_state_with_stress(-10.01, 0.20, None),
                500.0: _completed_state_with_stress(-10.0105, 0.19, 0.4),
            },
            num_atoms=2,
        )

        assert dialog._include_stress.isEnabled() is False
        assert dialog._stress_threshold.isEnabled() is False
        assert "CALCULATE_STRESS" in dialog._include_stress.toolTip()

    def test_convergence_examiner_stress_tickbox_enables_when_all_rows_have_stress(
        self, qapp
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state_with_stress(-10.0, 0.30, 1.5),
                400.0: _completed_state_with_stress(-10.01, 0.20, 0.5),
                500.0: _completed_state_with_stress(-10.0105, 0.19, 0.42),
            },
            num_atoms=2,
        )

        assert dialog._include_stress.isEnabled() is True
        assert dialog._stress_threshold.isEnabled() is False  # off until ticked
        dialog._include_stress.setChecked(True)
        assert dialog._stress_threshold.isEnabled() is True

    def test_convergence_examiner_runs_stress_and_passes_through_signal(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state_with_stress(-10.0, 0.30, 1.5),
                400.0: _completed_state_with_stress(-10.01, 0.20, 0.5),
                500.0: _completed_state_with_stress(-10.0105, 0.19, 0.42),
            },
            num_atoms=2,
        )
        dialog._include_stress.setChecked(True)
        dialog._stress_threshold.setValue(0.1)

        dialog._run_analysis()

        assert dialog._stress_result is not None
        assert "Stress\nconverged at 400 eV" in dialog._results.toPlainText()
        assert "stress 0.1 GPa" in dialog._results.toPlainText()
        assert dialog._force_ax.get_title() == "Max force and stress relative to 500 eV"

        adopted: list[tuple] = []
        dialog.default_adopted.connect(lambda *args: adopted.append(args))
        dialog._adopt_button.click()

        assert adopted
        assert adopted[-1][-1] == pytest.approx(0.1)

    def test_convergence_examiner_withholds_recommendation_when_force_has_not_converged(
        self, qapp
    ) -> None:
        """A converged energy alone must not be offered for adoption."""

        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.90),
                400.0: _completed_state(-10.0001, 0.60),
                500.0: _completed_state(-10.0002, 0.30),
            },
            num_atoms=2,
        )

        dialog._run_analysis()

        text = dialog._results.toPlainText()
        assert "Force\nnot converged within the sweep" in text
        assert (
            "Recommended cutoff\nnone\n\nthe force criterion did not converge within the sweep"
        ) in text
        assert dialog._adopt_button.isEnabled() is False

    def test_convergence_examiner_kpoint_adopt_label_names_the_grid_once(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                8.0: _completed_state(-10.0, 0.30),
                27.0: _completed_state(-10.01, 0.20),
                64.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
            sweep_kind="kpoint",
            point_grids={8.0: (2, 2, 2), 27.0: (3, 3, 3), 64.0: (4, 4, 4)},
            notes=("2 x 4 x 1 left out: same k-point count (8) as 2 x 2 x 2.",),
        )

        assert "Notes\n2 x 4 x 1 left out" in dialog._results.toPlainText()
        dialog._run_analysis()

        text = dialog._adopt_button.text()
        assert text.startswith("Set ") and text.endswith(" as project default k-point grid")
        assert "Grid:" not in text
        results = dialog._results.toPlainText()
        assert "Grid:" not in results
        assert "2 x 4 x 1 left out" in results

    def test_convergence_examiner_accepts_tight_thresholds_as_typed(self, qapp) -> None:
        """Thresholds only need to be positive; there is no arbitrary floor."""

        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
                500.0: _completed_state(-10.0105, 0.15),
            },
            num_atoms=2,
        )
        dialog._energy_threshold.setText("0.00001")
        dialog._force_threshold.setText("0.0001")

        dialog._run_analysis()

        assert dialog._energy_threshold.text() == "0.00001"
        assert dialog._force_threshold.text() == "0.0001"
        text = dialog._results.toPlainText()
        assert "Thresholds\nenergy 0.00001 eV/atom, force 0.0001 eV/Å" in text

    def test_convergence_examiner_floors_force_and_stress_at_castep_printed_precision(
        self, qapp
    ) -> None:
        """CASTEP prints forces to 1e-5 eV/Å and stresses to 1e-6 GPa.

        A finer threshold could only be met by values that print identically, so the
        fields stop at that precision and show the value the analysis used.
        """

        dialog = ConvergenceExaminerDialog(
            {
                300.0: SweepPointRunState(
                    status="completed", total_energy=-10.0, max_force=0.30, max_stress=1.0
                ),
                400.0: SweepPointRunState(
                    status="completed", total_energy=-10.01, max_force=0.20, max_stress=0.6
                ),
                500.0: SweepPointRunState(
                    status="completed", total_energy=-10.0105, max_force=0.15, max_stress=0.4
                ),
            },
            num_atoms=2,
        )
        dialog._include_stress.setChecked(True)
        dialog._force_threshold.setText("0.000001")
        dialog._stress_threshold.setText("0.0000001")

        dialog._run_analysis()

        assert dialog._force_threshold.text() == "0.00001"
        assert dialog._stress_threshold.text() == "0.000001"
        text = dialog._results.toPlainText()
        assert "force 0.00001 eV/Å, stress 0.000001 GPa" in text
        assert "0.00001 eV/Å" in dialog._force_threshold.toolTip()

    def test_convergence_examiner_raises_a_non_positive_threshold_to_the_smallest_positive_value(
        self,
        qapp,
    ) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: _completed_state(-10.01, 0.20),
            },
            num_atoms=2,
        )
        dialog._energy_threshold.setText("0")
        dialog._force_threshold.setText("0")

        dialog._run_analysis()

        assert dialog._energy_threshold.value() > 0.0
        assert dialog._force_threshold.text() == "0.00001"

    def test_convergence_examiner_initial_plot_keeps_points_missing_a_force(self, qapp) -> None:
        dialog = ConvergenceExaminerDialog(
            {
                300.0: _completed_state(-10.0, 0.30),
                400.0: SweepPointRunState(status="completed", total_energy=-10.01, max_force=None),
                500.0: _completed_state(-10.0105, 0.19),
            },
            num_atoms=2,
        )

        energy_line = dialog._energy_ax.lines[0]
        force_line = dialog._force_ax.lines[0]
        assert list(energy_line.get_xdata()) == [300.0, 400.0, 500.0]
        # Per atom from the finest point, in meV/atom.
        assert list(energy_line.get_ydata()) == pytest.approx([5.25, 0.25, 0.0])
        assert math.isnan(force_line.get_ydata()[1])

    def test_convergence_examiner_saves_the_atom_count_and_restores_a_plot_without_it(
        self, qapp
    ) -> None:
        points = {
            300.0: _completed_state(-10.0, 0.30),
            400.0: _completed_state(-10.01, 0.20),
            500.0: _completed_state(-10.0105, 0.19),
        }
        first = ConvergenceExaminerDialog(points, num_atoms=2)
        first._run_analysis()
        state = first.state_snapshot()
        assert state["plot_data"]["num_atoms"] == 2

        # A plot saved without the count is drawn per atom with the dialog's own count.
        del state["plot_data"]["num_atoms"]
        restored = ConvergenceExaminerDialog(points, num_atoms=2, initial_state=state)

        assert restored._energy_ax.get_ylabel() == "ΔE (meV/atom)"
        energy = next(line for line in restored._energy_ax.lines if line.get_label() == "Energy")
        assert list(energy.get_ydata()) == pytest.approx([5.25, 0.25, 0.0])
        assert restored.state_snapshot()["plot_data"]["num_atoms"] == 2

    @pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
    def test_the_examiner_lists_the_parameters_its_rows_differ_in_under_the_results(
        self, qapp, designed_text_scale, kind: str
    ) -> None:
        dialog = _cof2_examiner(kind, differing=("MAX_SCF_CYCLES", "NEXTRA_BANDS"))
        try:
            dialog.show()
            _settle(qapp)
            line = dialog._differences

            assert line.isVisible()
            assert line.text() == "Rows differ in MAX_SCF_CYCLES, NEXTRA_BANDS"
            assert line.accessibleName() == line.text()
            results = _bounds_in_dialog(dialog, dialog._results)
            canvas = _bounds_in_dialog(dialog, dialog._canvas)
            assert results.bottom() < _bounds_in_dialog(dialog, line).top()
            assert _bounds_in_dialog(dialog, line).bottom() < canvas.top()
            # Analysing leaves the line as it is: it is information only.
            dialog._run_button.click()
            _settle(qapp)
            assert line.isVisible()
            assert dialog._recommended_value is not None
        finally:
            dialog.close()

    @pytest.mark.parametrize("kind", ["cutoff", "kpoint"])
    def test_the_examiner_shows_no_difference_line_when_its_rows_agree(
        self, qapp, designed_text_scale, kind: str
    ) -> None:
        dialog = _cof2_examiner(kind)
        try:
            dialog.show()
            _settle(qapp)

            assert not dialog._differences.isVisible()
            assert (dialog.minimumWidth(), dialog.minimumHeight()) == (880, 646)
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        "light_theme_at_text_scale", [1.0, 1.5], ids=["designed-text", "large-text"], indirect=True
    )
    @pytest.mark.parametrize("count", [2, 12])
    def test_a_long_list_of_differing_parameters_wraps_without_widening_or_clipping(
        self, qapp, light_theme_at_text_scale, count: int
    ) -> None:
        agreeing = _cof2_examiner("cutoff")
        minimum_width = agreeing.minimumWidth()
        agreeing.close()
        dialog = _cof2_examiner("cutoff", differing=_MANY_KEYWORDS[:count])
        try:
            assert dialog.minimumWidth() == minimum_width
            dialog.show()
            for size in ((100, 100), (1600, 1000)):
                dialog._run_button.click()
                _resize_and_settle(dialog, qapp, size, passes=4)
                line = dialog._differences
                bounds = _bounds_in_dialog(dialog, line)
                canvas = _bounds_in_dialog(dialog, dialog._canvas)

                # Every wrapped line shows, between the results and the plot.
                assert line.height() >= line.heightForWidth(line.width())
                assert bounds.top() > _bounds_in_dialog(dialog, dialog._results).bottom()
                assert bounds.bottom() < canvas.top()
                assert dialog.rect().contains(bounds)
                # The plot keeps its minimum and stays inside the dialog.
                assert dialog._canvas.height() >= 366
                assert dialog.rect().contains(canvas)
            # At the minimum width twelve keywords wrap; at a large width two lines would be too many.
            dialog.resize(100, 100)
            _settle(qapp)
            lines = round(line.height() / line.fontMetrics().lineSpacing())
            assert lines >= (2 if count == 12 else 1)
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        "light_theme_at_text_scale", [1.0, 2.0], ids=["designed-text", "x2"], indirect=True
    )
    def test_a_list_longer_than_two_lines_is_cut_short_and_named_in_full_elsewhere(
        self, qapp, light_theme_at_text_scale
    ) -> None:
        agreeing = _cof2_examiner("cutoff")
        agreeing_height = agreeing.minimumHeight()
        agreeing.close()
        dialog = _cof2_examiner("cutoff", differing=_TOO_MANY_KEYWORDS)
        try:
            line = dialog._differences
            spacing = line.fontMetrics().lineSpacing()
            full = "Rows differ in " + ", ".join(_TOO_MANY_KEYWORDS)
            # The line adds at most two lines, and the layout's spacing, to the minimum height.
            assert dialog.minimumHeight() <= agreeing_height + 2 * spacing + 12 + 2
            dialog.show()
            dialog.resize(100, 100)
            _settle(qapp)

            assert line.height() <= 2 * spacing + 2
            assert line.height() >= line.heightForWidth(line.width())
            shown = line.text()
            assert shown.startswith("Rows differ in BASIS_PRECISION, ")
            assert shown.endswith(" more")
            hidden = int(shown.rsplit(" and ", 1)[1].split()[0])
            assert shown.count(", ") + 1 + hidden == len(_TOO_MANY_KEYWORDS)
            assert line.toolTip() == f"{full}."
            assert line.accessibleName() == full
            assert dialog._canvas.height() >= 366
            assert dialog.rect().contains(_bounds_in_dialog(dialog, dialog._canvas))
        finally:
            dialog.close()

    @pytest.mark.parametrize(
        "light_theme_at_text_scale", [1.0, 1.5, 2.0], ids=["x1", "x1.5", "x2"], indirect=True
    )
    def test_a_long_list_names_as_many_keywords_as_two_lines_hold_at_every_text_scale(
        self, qapp, light_theme_at_text_scale
    ) -> None:
        dialog = _cof2_examiner("cutoff", differing=_TOO_MANY_KEYWORDS)
        try:
            dialog.show()
            two_lines = _wrapped_height(dialog, "M\nM", 1000)
            for size in ((100, 100), (1600, 1000)):
                dialog.resize(*size)
                _settle(qapp)
                line = dialog._differences
                shown = line.text()
                named = shown.count(", ") + 1
                assert _wrapped_height(dialog, shown, line.width()) <= two_lines, size
                if named < len(_TOO_MANY_KEYWORDS):
                    # One more keyword would not fit on the two lines.
                    longer = dialog._differences_text(named + 1)
                    assert _wrapped_height(dialog, longer, line.width()) > two_lines, size
        finally:
            dialog.close()
