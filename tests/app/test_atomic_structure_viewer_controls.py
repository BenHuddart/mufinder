"""The structure viewer's controls must fit narrow panes without clipping.

The viewer sits in a splitter pane beside a plot in several analysis dialogs.
Its controls used to sit on one fixed row with a 610 px minimum width, so the
neighbouring plot only got what was left (about 260 px at the dialogs' minimum
width) and the viewer's own buttons were clipped whenever a pane was narrower.
"""

from __future__ import annotations

from uuid import uuid4

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QVBoxLayout, QWidget
import pytest

from mufinder.app import photo_mode_dialog
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.relaxation_clustering_dialog import RelaxationClusteringDialog
from mufinder.app.theme import SPACING
from mufinder.app.workflow_table_utils import table_natural_width
from mufinder.domain.models import Structure
from mufinder.domain.photos import AtomKey, PhotoAtom
from mufinder.science.photo_surfaces import surface_arrays
from mufinder.science.relaxation_analysis import RelaxedMuonSite
from tests.support.structures import host_structure

# Narrowest viewer the analysis dialogs should be able to give it.
_NARROW_VIEWER_WIDTH = 300


def _shown_viewer(qapp, width: int) -> AtomicStructureViewer:
    viewer = AtomicStructureViewer()
    viewer.set_structure(host_structure(lattice=4.0, species=("Fe", "O")))
    viewer.show()
    viewer.resize(width, 480)
    for _ in range(3):
        qapp.processEvents()
    return viewer


def _right_edge_in(widget: QWidget, ancestor: QWidget) -> int:
    return widget.mapTo(ancestor, QPoint(widget.width(), 0)).x()


def _top_in(widget: QWidget, ancestor: QWidget) -> int:
    return widget.mapTo(ancestor, QPoint(0, 0)).y()


def test_viewer_can_shrink_to_a_narrow_pane(qapp) -> None:
    viewer = AtomicStructureViewer()

    assert viewer.minimumSizeHint().width() <= _NARROW_VIEWER_WIDTH
    viewer.close()


def test_view_direction_buttons_are_compact(qapp) -> None:
    viewer = AtomicStructureViewer()

    for button in (viewer._view_x_button, viewer._view_y_button, viewer._view_z_button):
        assert button.width() < 60
        assert button.minimumWidth() == button.maximumWidth()
    viewer.close()


def test_view_direction_buttons_are_named_after_their_axis(qapp) -> None:
    viewer = AtomicStructureViewer()

    names = [
        button.accessibleName()
        for button in (viewer._view_x_button, viewer._view_y_button, viewer._view_z_button)
    ]

    assert names == ["Look Along a", "Look Along b", "Look Along c"]
    viewer.close()


def test_controls_share_one_line_when_wide(qapp) -> None:
    viewer = _shown_viewer(qapp, 720)
    host_control = QCheckBox("Clip")
    viewer.add_control_widget(host_control)
    qapp.processEvents()

    # The toggles, the orientation buttons, a page's own control, then the help icon,
    # with the camera in the row's corner.
    line = (
        viewer._show_cell,
        viewer._reset_view_button,
        host_control,
        viewer._mouse_help_button,
        viewer._photo_button,
    )
    middles = [_top_in(control, viewer) + control.height() / 2 for control in line]
    assert max(middles) - min(middles) <= 4
    lefts = [control.mapTo(viewer, QPoint(0, 0)).x() for control in line]
    assert lefts == sorted(lefts)
    assert _right_edge_in(viewer._photo_button, viewer) == viewer.width()
    assert viewer._mouse_help_button.accessibleName() == "About the mouse controls"
    assert "Right-drag to rotate" in viewer._mouse_help_button.help_text()
    viewer.close()


@pytest.mark.parametrize("light_theme_at_text_scale", [1.0, 2.0], indirect=True)
def test_the_toggles_grow_with_the_text_like_their_neighbours(light_theme_at_text_scale) -> None:
    viewer = AtomicStructureViewer()
    viewer.resize(900, 480)
    viewer.show()
    QApplication.processEvents()

    toggles = (viewer._show_cell, viewer._show_bonds, viewer._show_spins)
    assert {toggle.height() for toggle in toggles} == {viewer._reset_view_button.height()}
    for toggle in toggles:
        # The text inside the 1 px border and the padding.
        assert (
            toggle.height() - 2 * SPACING.xs - 2
            >= toggle.fontMetrics().tightBoundingRect(toggle.text()).height()
        )
        assert toggle.width() - 2 * SPACING.sm - 2 >= toggle.fontMetrics().horizontalAdvance(
            toggle.text()
        )
    viewer.close()


def test_controls_wrap_onto_a_second_line_instead_of_clipping_when_narrow(qapp) -> None:
    viewer = _shown_viewer(qapp, _NARROW_VIEWER_WIDTH)

    for control in viewer.findChildren(QAbstractButton):
        if control.isVisibleTo(viewer):
            assert _right_edge_in(control, viewer) <= viewer.width(), (
                f"{control.text()!r} is clipped"
            )
    assert _top_in(viewer._reset_view_button, viewer) > _top_in(viewer._show_cell, viewer) + 10
    # The second control line pushes the 3D canvas down rather than overlapping it.
    assert (
        _top_in(viewer._canvas, viewer)
        >= _top_in(viewer._reset_view_button, viewer) + viewer._reset_view_button.height()
    )
    viewer.close()


def test_long_selection_text_elides_instead_of_widening_the_viewer(qapp) -> None:
    viewer = _shown_viewer(qapp, _NARROW_VIEWER_WIDTH)
    minimum_before = viewer.minimumSizeHint().width()

    viewer.select_atom(1)
    assert viewer._selection_label.toolTip() == viewer._selection_label.text()

    # A multi-atom summary on a large structure is far wider than a narrow pane.
    long_text = "Selected atoms: 12 | " + ", ".join(f"#{index} Fe" for index in range(1, 40))
    viewer._selection_label.setText(long_text)
    for _ in range(2):
        qapp.processEvents()

    assert viewer._selection_label.fontMetrics().horizontalAdvance(long_text) > viewer.width()
    assert viewer._selection_label.text() == long_text
    assert viewer.minimumSizeHint().width() == minimum_before
    assert viewer.width() == _NARROW_VIEWER_WIDTH
    viewer.close()


def test_compact_chrome_hides_the_status_line_only(qapp) -> None:
    viewer = AtomicStructureViewer()
    viewer.set_compact_chrome(True)
    viewer.set_structure(host_structure(lattice=4.0, species=("Fe", "O")))
    viewer.show()
    viewer.resize(_NARROW_VIEWER_WIDTH, 480)
    for _ in range(3):
        qapp.processEvents()

    assert viewer._selection_label.isHidden()
    for control in (
        viewer._show_cell,
        viewer._show_bonds,
        viewer._show_spins,
        viewer._view_x_button,
        viewer._reset_view_button,
        viewer._mouse_help_button,
    ):
        assert control.isVisible()
    # Selecting still works and resizing still lays the viewer out; the line stays hidden.
    viewer.select_atom(1)
    assert viewer.selected_atom_indices() == (1,)
    viewer.resize(720, 480)
    qapp.processEvents()
    assert viewer._selection_label.isHidden()

    viewer.set_compact_chrome(False)
    qapp.processEvents()
    assert viewer._selection_label.isVisible()
    assert "#2 O" in viewer._selection_label.text()
    viewer.close()


def test_the_status_line_invites_a_selection_then_describes_it(qapp) -> None:
    viewer = AtomicStructureViewer()
    viewer.show()
    qapp.processEvents()
    label = viewer._selection_label
    height = label.height()

    # Nothing to click yet; the line keeps its room, so the view never jumps.
    assert label.isVisible()
    assert label.text() == ""

    viewer.set_structure(host_structure(lattice=4.0, species=("Fe", "O")))
    assert (label.text(), label.toolTip()) == ("Click an atom to select it", "")
    assert label.objectName() == "hintText"

    viewer.select_atom(1)
    assert "#2 O" in label.text()
    assert label.objectName() != "hintText"

    viewer.select_atom(None)
    assert label.objectName() == "hintText"

    viewer.set_structure(None)
    assert label.text() == ""
    assert label.height() == height
    viewer.close()


def _relaxation_clustering_dialog() -> RelaxationClusteringDialog:
    host = Structure(
        id=uuid4(),
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    fractions = [(0.10, 0.10, 0.10), (0.12, 0.10, 0.10), (0.30, 0.30, 0.30), (0.60, 0.20, 0.40)]
    sites = [
        RelaxedMuonSite(
            job_id=uuid4(),
            job_label="Site A",
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=fraction,
            cartesian_position_ang=tuple(5.0 * value for value in fraction),
            total_energy_ev=-10.0 + 0.1 * index,
        )
        for index, fraction in enumerate(fractions)
    ]
    dialog = RelaxationClusteringDialog(
        workspace={"name": "Workspace"}, host_structure=host, sites=sites
    )
    dialog._method_combo.setCurrentIndex(2)
    return dialog


def _resize_and_settle(qapp, dialog, width: int, height: int) -> None:
    dialog.resize(width, height)
    for _ in range(5):
        qapp.processEvents()


def test_relaxation_clustering_split_keeps_the_summary_table_whole_on_small_windows(qapp) -> None:
    dialog = _relaxation_clustering_dialog()
    try:
        dialog.show()
        _resize_and_settle(qapp, dialog, 900, 620)
        plot_pane, summary_pane = dialog._main_splitter.sizes()

        assert summary_pane >= table_natural_width(dialog._summary_table)
        assert plot_pane >= dialog._main_splitter.widget(0).minimumSizeHint().width()
        # Freed from the viewer's old 610 px minimum, the plot gets more than the ~260 px it had.
        assert plot_pane > 300

        _resize_and_settle(qapp, dialog, 1400, 820)
        plot_pane, summary_pane = dialog._main_splitter.sizes()
        assert abs(plot_pane - summary_pane) <= 2
    finally:
        dialog.close()


def test_relaxation_clustering_split_stops_rebalancing_once_the_user_drags_it(qapp) -> None:
    dialog = _relaxation_clustering_dialog()
    try:
        dialog.show()
        _resize_and_settle(qapp, dialog, 1240, 760)
        dialog._main_splitter.splitterMoved.emit(400, 1)
        dialog._main_splitter.setSizes([400, 800])
        _resize_and_settle(qapp, dialog, 1400, 820)

        plot_pane, summary_pane = dialog._main_splitter.sizes()
        assert plot_pane < summary_pane
    finally:
        dialog.close()


def test_photo_mode_gets_the_spins_and_the_surfaces_that_have_a_name(qapp) -> None:
    viewer = AtomicStructureViewer()
    structure = host_structure(lattice=4.0, species=("Fe", "O"))
    structure.properties["atomic_spins"] = [-2.0, 0.0]
    viewer.set_structure(structure)
    square = {"vertices": [[0, 0, 1], [4, 0, 1], [4, 4, 1]], "faces": [[0, 1, 2]], "alpha": 0.3}
    viewer.set_isosurfaces([{**square, "color": "#ff0000", "name": "Isosurface 1"}, square])

    scene = viewer.photo_scene()

    assert [atom.spin for atom in scene.atoms] == [(0.0, 0.0, -2.0), None]
    assert scene.show_spins
    (surface,) = scene.surfaces
    assert (surface.name, surface.color, surface.opacity) == ("Isosurface 1", (1.0, 0.0, 0.0), 0.3)
    assert surface_arrays(surface)[0].tolist() == square["vertices"]
    viewer._show_spins.setChecked(False)
    assert not viewer.photo_scene().show_spins

    structure.properties["atomic_spins"] = [float("nan"), 1.0]
    viewer.set_structure(structure)
    assert [atom.spin for atom in viewer.photo_scene().atoms] == [None, (0.0, 0.0, 1.0)]
    viewer.close()


def test_the_camera_button_opens_photo_mode_on_what_the_viewer_shows(qapp, monkeypatch) -> None:
    opened = []

    class _Dialog:
        def __init__(self, scene, camera, parent) -> None:
            opened.append((scene, camera, parent))

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(photo_mode_dialog, "PhotoModeDialog", _Dialog)
    window = QWidget()
    layout = QVBoxLayout(window)
    viewer = AtomicStructureViewer()
    layout.addWidget(viewer)
    assert not viewer._photo_button.isEnabled()

    structure = host_structure(lattice=4.0, species=("Fe", "H:mu"))
    structure.properties["atom_colors"] = [None, "#00ff00"]
    viewer.set_structure(structure)
    viewer.set_point_overlays(
        [
            {"positions": [[1.0, 2.0, 3.0]], "colors": "#ff0000", "radii": 0.3},
            {
                "positions": [[0.0, 0.0, 1.0]],
                "colors": "#0000ff",
                "alpha": 0.26,
                "shape": "diamond",
                "on_top": True,
            },
        ]
    )
    viewer._show_bonds.setChecked(True)
    viewer._view_z_button.click()
    viewer._photo_button.click()

    ((scene, camera, parent),) = opened
    assert parent is window
    assert [atom.symbol for atom in scene.atoms] == ["Fe", "X", "", ""]
    assert scene.atoms[1].color == (0.0, 1.0, 0.0)
    assert scene.atoms[2] == PhotoAtom(
        "", (1.0, 2.0, 3.0), (1.0, 0.0, 0.0), 0.3, key=AtomKey("#1 Marker 1"), group="Marker 1"
    )
    assert [str(atom.key) for atom in scene.atoms] == [
        "#1 Fe",
        "#2 Muon",
        "#1 Marker 1",
        "#2 Marker 2",
    ]
    diamond = scene.atoms[3]
    assert (diamond.opacity, diamond.shape, diamond.on_top) == (0.26, "diamond", True)
    assert scene.cell == ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
    assert (scene.show_cell, scene.show_bonds) == (True, True)
    assert camera.direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    viewer.set_structure(None)
    assert not viewer._photo_button.isEnabled()
    window.close()
