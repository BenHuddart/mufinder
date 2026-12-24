"""The structure viewer: rendering, selection, camera, theme and shutdown.

The viewer draws each caller change with one render. Every ``add_mesh`` in a
render pass passes ``render=False`` (a real PyVista plotter otherwise re-renders
the scene once per mesh), the cell outline is one actor, and ``batch_update()``
folds several viewer changes into one render. The plotter here is the test fake
from ``tests/conftest.py``; a counting stub on its ``render`` stands in for
VTK's ``Render``.

Meshes, bonds, spins and the in-place overlay updates are tested in
``test_atomic_structure_viewer_scene.py``; the controls' layout in narrow panes
in ``test_atomic_structure_viewer_controls.py``.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from mufinder.app import theme as theme_module
from mufinder.app.atomic_structure_viewer import (
    AtomicStructureViewer,
    _AxisTriad,
    _blend_hex_colors,
    _camera_state_from_vectors,
    _camera_vectors_from_state,
    _CameraState,
    _configure_transparent_pyvista_background,
    _PyVistaCanvas,
    _shutdown_pyvista_widget,
    _viewer_background_color,
    _viewer_style,
    _viewer_style_signature,
    _WrappingHintLabel,
)
from mufinder.app.host_structure_widget import HostStructureWidget
from mufinder.app.supercell_dialog import SupercellEditorDialog
from mufinder.app.theme import current_palette
from mufinder.domain.models import Structure
from mufinder.science.lattice import fractional_to_cartesian
from mufinder.science.supercell import build_supercell_structure
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_field_sites import feo_host_structure
from tests.support.pyvista_fakes import (
    FakePlotter,
    FakeRenderTimer,
    count_created_interactors,
    count_scene_renders,
    install_fake_picker,
)
from tests.support.symmetry_hosts import cof2_host
from tests.support.structures import (
    hexagonal_magnesium_oxide_host,
    host_structure,
    magnetic_silicon_oxide_host,
)

_magnetic_host = partial(
    host_structure,
    lattice=4.0,
    species=("Fe", "O"),
    properties={"pbc": [True, True, True], "atomic_spins": [1.0, -1.0]},
)


class _RenderCounter:
    """Count ``render`` calls on a viewer's plotter.

    The plotter exists only once the viewer is first shown, so the count is
    taken on the fake plotter class and attributed by the canvas that owns it.
    """

    def __init__(self, viewer: AtomicStructureViewer, monkeypatch: pytest.MonkeyPatch) -> None:
        self.main = 0
        self.add_mesh_render_flags: list[object] = []
        counter = self
        original_add_mesh = FakePlotter.add_mesh

        def counting_render(plotter: FakePlotter) -> None:
            if plotter.parent() is viewer._canvas:
                counter.main += 1

        def recording_add_mesh(plotter: FakePlotter, mesh, **kwargs):
            if plotter.parent() is viewer._canvas:
                counter.add_mesh_render_flags.append(kwargs.get("render", True))
            return original_add_mesh(plotter, mesh, **kwargs)

        monkeypatch.setattr(FakePlotter, "render", counting_render)
        monkeypatch.setattr(FakePlotter, "add_mesh", recording_add_mesh)

    def reset(self) -> None:
        self.main = 0
        self.add_mesh_render_flags = []


@pytest.fixture
def viewer(qapp):
    viewer = AtomicStructureViewer()
    viewer.show()
    yield viewer
    viewer.close()


def _point_overlay() -> list[dict[str, object]]:
    return [{"positions": [[1.0, 1.0, 1.0]], "colors": "#e11d48", "radii": [0.3]}]


def _line_overlay() -> list[dict[str, object]]:
    return [{"start": [0.0, 0.0, 0.0], "end": [1.0, 1.0, 1.0], "arrow": True}]


def _camera(viewer: AtomicStructureViewer) -> tuple[float, ...]:
    camera = viewer._canvas.plotter.camera
    return (*camera.position, *camera.focal_point, float(camera.parallel_scale))


class TestViewerRenderBatching:
    def test_set_structure_with_spins_in_a_batch_renders_once(self, viewer, monkeypatch) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        with viewer.batch_update():
            viewer.set_structure(_magnetic_host())
            viewer.set_spins([2.0, -2.0])
            assert counter.main == 0

        assert counter.main == 1
        assert viewer._show_spins.isChecked()
        assert viewer._pyvista_spin_actors

    def test_a_batched_new_structure_fits_the_camera_to_the_new_cell(self, qapp) -> None:
        batched = AtomicStructureViewer()
        batched.show()
        batched.set_structure(_magnetic_host(lattice=4.0))
        direct = AtomicStructureViewer()
        direct.show()

        with batched.batch_update():
            batched.set_structure(_magnetic_host(lattice=12.0))
            batched.set_spins([1.0, -1.0])
            batched.select_atoms([0])
        direct.set_structure(_magnetic_host(lattice=12.0))

        assert _camera(batched) == pytest.approx(_camera(direct))
        batched.close()
        direct.close()

    def test_selection_signals_fire_after_the_highlight_is_drawn(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())
        seen: list[object] = []
        viewer.atom_selected.connect(lambda _index: seen.append(viewer._pyvista_selection_actor))

        viewer._set_selected_atoms([1], emit_signal=True)

        assert len(seen) == 1
        assert seen[0] is not None
        assert viewer._batch_depth == 0

    def test_a_render_pass_adds_every_mesh_without_rendering(self, viewer, monkeypatch) -> None:
        counter = _RenderCounter(viewer, monkeypatch)
        viewer._show_bonds.setChecked(True)
        counter.reset()

        with viewer.batch_update():
            viewer.set_structure(_magnetic_host())
            viewer.set_point_overlays(_point_overlay())
            viewer.set_line_overlays(_line_overlay())
            viewer.select_atoms([0])

        assert counter.add_mesh_render_flags
        assert all(flag is False for flag in counter.add_mesh_render_flags)
        assert counter.main == 1

    def test_unit_cell_outline_is_one_actor(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())

        outlines = [
            actor
            for actor in viewer._canvas.plotter._actors
            if getattr(actor, "kwargs", {}).get("name") == "unit-cell-outline"
        ]

        assert len(outlines) == 1
        outline = outlines[0]
        assert outline.kwargs["render"] is False
        assert outline.mesh.n_points == 8
        assert outline.mesh.n_lines == 12
        assert np.allclose(outline.mesh.bounds, (0.0, 4.0, 0.0, 4.0, 0.0, 4.0))

    def test_hiding_the_cell_removes_the_outline(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())

        viewer._show_cell.setChecked(False)

        assert not any(
            getattr(actor, "kwargs", {}).get("name") == "unit-cell-outline"
            for actor in viewer._canvas.plotter._actors
        )

    def test_each_setter_on_its_own_renders_once(self, viewer, monkeypatch) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        viewer.set_structure(_magnetic_host())
        assert counter.main == 1

        counter.reset()
        viewer.set_spins([0.5, -0.5])
        assert counter.main == 1

        counter.reset()
        viewer._show_cell.setChecked(False)
        assert counter.main == 1

    def test_set_structure_preserving_view_renders_once(self, viewer, monkeypatch) -> None:
        viewer.set_structure(_magnetic_host())
        counter = _RenderCounter(viewer, monkeypatch)

        viewer.set_structure_preserving_view(_magnetic_host(lattice=4.5))

        assert counter.main == 1

    def test_batched_in_place_overlay_updates_draw_once(self, viewer, monkeypatch) -> None:
        viewer.set_structure(_magnetic_host())
        counter = _RenderCounter(viewer, monkeypatch)

        with viewer.batch_update():
            viewer.set_point_overlays(_point_overlay())
            viewer.set_line_overlays(_line_overlay())
            viewer.select_atoms([1])

        assert counter.main == 1
        assert len(viewer._pyvista_point_overlay_actors) == 1
        assert len(viewer._pyvista_line_overlay_actors) == 2
        assert viewer._pyvista_selection_actor is not None

    def test_nested_batches_render_once_when_the_outer_batch_ends(
        self, viewer, monkeypatch
    ) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        with viewer.batch_update():
            with viewer.batch_update():
                viewer.set_structure(_magnetic_host())
            assert counter.main == 0
            viewer.set_spins([1.0, 1.0])

        assert counter.main == 1

    def test_a_batch_that_changes_nothing_does_not_render(self, viewer, monkeypatch) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        with viewer.batch_update():
            pass

        assert counter.main == 0

    def test_a_batch_left_by_an_exception_still_renders_and_unwinds(
        self, viewer, monkeypatch
    ) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        with pytest.raises(RuntimeError, match="caller failed"):
            with viewer.batch_update():
                viewer.set_structure(_magnetic_host())
                raise RuntimeError("caller failed")

        assert counter.main == 1
        counter.reset()
        viewer.set_spins([1.0, 1.0])
        assert counter.main == 1

    def test_a_batch_on_a_shut_down_viewer_does_not_render(self, viewer, monkeypatch) -> None:
        counter = _RenderCounter(viewer, monkeypatch)

        with viewer.batch_update():
            viewer.set_structure(_magnetic_host())
            viewer.shutdown()

        assert counter.main == 0

    def test_host_widget_loads_a_magnetic_host_with_one_render(self, qapp, monkeypatch) -> None:
        widget = HostStructureWidget()
        widget.show()
        counter = _RenderCounter(widget._viewer, monkeypatch)

        widget.set_structure(_magnetic_host())

        assert counter.main == 1
        assert widget._viewer._show_spins.isChecked()
        assert widget._viewer._spins is not None
        widget.close()

    def test_supercell_editor_preview_shows_structure_and_spins_with_one_render(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        service = ProjectService()
        doc = service.create_project(tmp_path / "preview.mufinder", "Preview")
        host = _magnetic_host()
        service.add_structure(doc, host)
        assert service.structure_atomic_spins(host) == [1.0, -1.0]
        dialog = SupercellEditorDialog(
            document=doc,
            project_service=service,
            source_structure=host,
            initial_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        dialog.show()
        counter = _RenderCounter(dialog._viewer, monkeypatch)

        dialog._generate_preview()

        assert counter.main == 1
        assert len(dialog._viewer._atoms) == 4
        assert dialog._viewer._spins is not None
        dialog.close()


@pytest.fixture
def hidden_viewer(qapp):
    viewer = AtomicStructureViewer()
    yield viewer
    viewer.close()


def _shown_viewer_camera(structure) -> tuple[float, ...]:
    direct = AtomicStructureViewer()
    direct.show()
    direct.set_structure(structure)
    camera = _camera(direct)
    direct.close()
    return camera


class TestViewerDeferredRendering:
    def test_a_hidden_viewer_does_not_render_and_renders_once_when_shown(
        self, hidden_viewer, monkeypatch
    ) -> None:
        counter = _RenderCounter(hidden_viewer, monkeypatch)

        hidden_viewer.set_structure(_magnetic_host())
        hidden_viewer.set_spins([2.0, -2.0])
        hidden_viewer.select_atoms([0])
        assert counter.main == 0

        hidden_viewer.show()
        assert counter.main == 1
        assert hidden_viewer._pyvista_atom_actor is not None
        assert hidden_viewer._pyvista_spin_actors
        assert hidden_viewer._pyvista_selection_actor is not None

        counter.reset()
        hidden_viewer.hide()
        hidden_viewer.show()
        assert counter.main == 0

    def test_a_change_while_hidden_draws_once_when_shown_again(self, viewer, monkeypatch) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.hide()
        counter = _RenderCounter(viewer, monkeypatch)

        viewer.set_point_overlays(_point_overlay())
        viewer.set_line_overlays(_line_overlay())
        viewer.set_structure_preserving_view(_magnetic_host(lattice=4.5))
        assert counter.main == 0

        viewer.show()
        assert counter.main == 1
        assert len(viewer._atoms) == 2
        assert viewer._atoms.cell[0][0] == pytest.approx(4.5)

    def test_a_hidden_viewer_refreshes_its_theme_once_when_shown(
        self, hidden_viewer, monkeypatch
    ) -> None:
        hidden_viewer.set_structure(_magnetic_host(lattice=7.0))
        hidden_viewer._style_signature = ("stale",)
        counter = _RenderCounter(hidden_viewer, monkeypatch)

        hidden_viewer.refresh_theme()
        assert counter.main == 0
        assert hidden_viewer._style_signature == ("stale",)

        hidden_viewer.show()
        assert counter.main == 1
        assert hidden_viewer._style_signature != ("stale",)
        # The new structure is fitted, not drawn with the never-shown plotter's camera.
        assert _camera(hidden_viewer) == pytest.approx(
            _shown_viewer_camera(_magnetic_host(lattice=7.0))
        )

    def test_a_viewer_shown_inside_a_batch_draws_and_refreshes_its_theme_when_the_batch_ends(
        self, hidden_viewer, monkeypatch
    ) -> None:
        hidden_viewer._style_signature = ("stale",)
        counter = _RenderCounter(hidden_viewer, monkeypatch)

        with hidden_viewer.batch_update():
            hidden_viewer.set_structure(_magnetic_host(lattice=7.0))
            hidden_viewer.show()
            assert counter.main == 0

        assert counter.main == 1
        assert hidden_viewer._style_signature != ("stale",)
        assert _camera(hidden_viewer) == pytest.approx(
            _shown_viewer_camera(_magnetic_host(lattice=7.0))
        )

    def test_a_viewer_creates_its_render_windows_on_first_show(self, qapp, monkeypatch) -> None:
        interactors = count_created_interactors(monkeypatch)
        viewer = AtomicStructureViewer()
        try:
            viewer.set_structure(_magnetic_host())
            viewer.set_spins([2.0, -2.0])
            viewer.set_point_overlays(_point_overlay())
            assert interactors == []
            assert viewer._canvas.plotter is None

            renders = count_scene_renders(monkeypatch)
            viewer.show()

            # One interactor, which draws the axis triad too, and one scene render.
            assert interactors == [viewer._canvas.plotter]
            assert viewer._canvas.plotter.isVisible()
            assert renders == {viewer: 1}
            assert viewer._pyvista_atom_actor is not None
            assert viewer._pyvista_spin_actors
            assert viewer._pyvista_point_overlay_actors

            viewer.hide()
            viewer.show()
            assert len(interactors) == 1
        finally:
            viewer.close()

    def test_a_viewer_closed_before_it_is_shown_creates_no_render_window(
        self, qapp, monkeypatch
    ) -> None:
        interactors = count_created_interactors(monkeypatch)
        viewer = AtomicStructureViewer()
        viewer.set_structure(_magnetic_host())
        viewer.close()
        viewer.show()

        assert viewer._canvas.ensure_plotter() is None
        assert interactors == []


# --- Same-topology updates move the drawn atoms -------------------------------

# Two bonded Si atoms 2.0 Å apart along x in a 5 Å cube.
_bonded_pair = partial(host_structure, positions=((0.1, 0.2, 0.3), (0.5, 0.2, 0.3)))


def _block_centres(mesh, count: int) -> np.ndarray:
    """The centre of each of ``count`` equal point blocks of a glyph mesh."""

    return np.asarray(mesh.points).reshape(count, -1, 3).mean(axis=1)


def _rgb(colour) -> np.ndarray:
    return np.asarray(np.clip(colour, 0.0, 1.0) * 255.0, dtype=np.uint8)


def _assert_bond_drawn(viewer: AtomicStructureViewer, first: int, second: int) -> None:
    """Assert that the one bond mesh draws the bond from atom ``first`` to atom ``second``.

    The tube runs between the two atom surfaces, and each half up to the bond's
    midpoint is in its own atom's colour.
    """

    (actor,) = viewer._pyvista_bond_actors
    mesh = actor.mesh
    positions = viewer._pyvista_all_atom_positions
    radii = viewer._pyvista_all_atom_radii
    colours = viewer._pyvista_all_atom_colors
    start, end = positions[first], positions[second]
    length = float(np.linalg.norm(end - start))
    axis = (end - start) / length
    tube_radius = float(np.clip(0.18 * min(radii[first], radii[second]), 0.06, 0.16))

    def on_bond(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        along = (points - start) @ axis
        across = np.linalg.norm(points - start - np.outer(along, axis), axis=1)
        inside = (across <= tube_radius + 1e-6) & (along >= -1e-6) & (along <= length + 1e-6)
        return along, inside

    along, inside = on_bond(np.asarray(mesh.points))
    assert along[inside].min() == pytest.approx(min(0.94 * radii[first], 0.45 * length), abs=1e-5)
    assert along[inside].max() == pytest.approx(
        length - min(0.94 * radii[second], 0.45 * length), abs=1e-5
    )
    rgb = np.asarray(mesh.point_data["rgb"])
    # The colour changes over a step of 2e-3 Å at the midpoint.
    first_half = inside & (along < 0.5 * length - 1e-6)
    second_half = inside & (along > 0.5 * length + 1e-6)
    assert first_half.any() and second_half.any()
    assert (rgb[first_half] == _rgb(colours[first])).all()
    assert (rgb[second_half] == _rgb(colours[second])).all()


def _scene_actors(viewer: AtomicStructureViewer) -> tuple[object, ...]:
    return (
        viewer._pyvista_atom_actor,
        viewer._pyvista_pick_actor,
        viewer._pyvista_selection_actor,
        *viewer._pyvista_bond_actors,
    )


@pytest.fixture
def bonded_viewer(viewer):
    viewer._show_bonds.setChecked(True)
    viewer.set_structure(_bonded_pair())
    viewer.select_atoms([1])
    return viewer


class TestViewerGeometryUpdates:
    @pytest.mark.parametrize(
        "update",
        [
            AtomicStructureViewer.set_structure_preserving_view,
            AtomicStructureViewer.update_structure_geometry_preserving_view,
        ],
    )
    def test_a_same_topology_update_moves_the_drawn_atoms_without_new_meshes(
        self, bonded_viewer, monkeypatch, update
    ) -> None:
        viewer = bonded_viewer
        actors = _scene_actors(viewer)
        assert len(viewer._pyvista_bond_actors) == 1
        renders = count_scene_renders(monkeypatch)
        counter = _RenderCounter(viewer, monkeypatch)
        moved = _bonded_pair(positions=((0.12, 0.2, 0.3), (0.54, 0.25, 0.3)))

        update(viewer, moved)

        assert counter.add_mesh_render_flags == []
        assert renders[viewer] == 0
        assert counter.main == 1
        assert _scene_actors(viewer) == actors
        expected = np.asarray(moved.fractional_positions) * 5.0
        assert np.allclose(_block_centres(viewer._pyvista_atom_actor.mesh, 2), expected)
        assert np.allclose(viewer._pyvista_pick_actor.mesh.points, expected)
        assert np.allclose(_block_centres(viewer._pyvista_selection_actor.mesh, 1), expected[1])
        # The one bond mesh takes the new geometry, its halves meeting at the new midpoint.
        assert np.allclose(viewer._pyvista_all_atom_positions, expected)
        _assert_bond_drawn(viewer, 0, 1)
        assert viewer.selected_atom_indices() == (1,)

    def test_moving_atoms_keeps_the_camera(self, bonded_viewer) -> None:
        viewer = bonded_viewer
        viewer._set_named_view("a")
        camera = _camera(viewer)

        viewer.set_structure_preserving_view(
            _bonded_pair(positions=((0.1, 0.2, 0.3), (0.45, 0.2, 0.3)))
        )

        assert _camera(viewer) == camera

    def test_a_bond_that_breaks_redraws_only_the_bonds(self, bonded_viewer, monkeypatch) -> None:
        viewer = bonded_viewer
        atom_actor = viewer._pyvista_atom_actor
        renders = count_scene_renders(monkeypatch)

        viewer.set_structure_preserving_view(
            _bonded_pair(positions=((0.1, 0.2, 0.3), (0.9, 0.2, 0.3)))
        )

        assert renders[viewer] == 0
        assert viewer._pyvista_atom_actor is atom_actor
        assert viewer._pyvista_bond_actors == []

    @pytest.mark.parametrize(
        "changed",
        [
            _bonded_pair(species=("Si", "O")),
            _bonded_pair(lattice=5.5),
            host_structure(
                species=("Si", "Si", "Si"), positions=((0, 0, 0), (0.4, 0, 0), (0, 0.4, 0))
            ),
        ],
        ids=["species", "cell", "atom-count"],
    )
    def test_a_topology_change_rebuilds_the_scene(
        self, bonded_viewer, monkeypatch, changed
    ) -> None:
        viewer = bonded_viewer
        renders = count_scene_renders(monkeypatch)

        viewer.set_structure_preserving_view(changed)

        assert renders[viewer] == 1
        assert len(viewer._atoms) == len(changed.species)
        assert list(viewer._atoms.get_chemical_symbols()) == list(changed.species)

    def test_preserving_the_view_still_clears_overlays_when_atoms_could_move(
        self, bonded_viewer, monkeypatch
    ) -> None:
        viewer = bonded_viewer
        viewer.set_point_overlays(_point_overlay())
        renders = count_scene_renders(monkeypatch)

        viewer.set_structure_preserving_view(
            _bonded_pair(positions=((0.1, 0.2, 0.3), (0.45, 0.2, 0.3)))
        )

        assert renders[viewer] == 1
        assert viewer._pyvista_point_overlay_actors == []

    def test_a_move_while_hidden_draws_once_when_shown(self, bonded_viewer, monkeypatch) -> None:
        viewer = bonded_viewer
        viewer.hide()
        counter = _RenderCounter(viewer, monkeypatch)
        moved = _bonded_pair(positions=((0.1, 0.2, 0.3), (0.45, 0.2, 0.3)))

        viewer.set_structure_preserving_view(moved)
        assert counter.main == 0

        viewer.show()
        assert counter.main == 1
        assert counter.add_mesh_render_flags == []
        assert np.allclose(viewer._pyvista_pick_actor.mesh.points[1], [2.25, 1.0, 1.5])

    def test_swapping_two_bonded_atoms_keeps_each_half_in_its_atoms_colour(
        self, viewer, monkeypatch
    ) -> None:
        viewer._show_bonds.setChecked(True)
        viewer.set_structure(_bonded_pair(species=("Si", "O")))
        actor = viewer._pyvista_bond_actors[0]
        counter = _RenderCounter(viewer, monkeypatch)
        swapped = _bonded_pair(species=("Si", "O"), positions=((0.5, 0.2, 0.3), (0.1, 0.2, 0.3)))

        viewer.set_structure_preserving_view(swapped)

        assert counter.add_mesh_render_flags == []
        assert viewer._pyvista_bond_actors == [actor]
        assert np.allclose(
            viewer._pyvista_all_atom_positions, np.asarray(swapped.fractional_positions) * 5.0
        )
        _assert_bond_drawn(viewer, 0, 1)

    def test_two_atoms_moved_onto_one_point_draw_no_bond(self, bonded_viewer) -> None:
        viewer = bonded_viewer

        viewer.set_structure_preserving_view(
            _bonded_pair(positions=((0.3, 0.2, 0.3), (0.3, 0.2, 0.3)))
        )

        assert viewer._pyvista_bond_actors == []


# --- Atom spheres get coarser as the cell grows --------------------------------


def _cof2_supercell(size: int) -> Structure:
    """A ``size`` x ``size`` x ``size`` CoF2 supercell: 6, 48, ..., 3,072 atoms."""

    supercell, _spins = build_supercell_structure(
        cof2_host(), [[size, 0, 0], [0, size, 0], [0, 0, size]]
    )
    return supercell


def _points_per_sphere(mesh, count: int) -> int:
    assert mesh.n_points % count == 0
    return mesh.n_points // count


class TestViewerAtomAndBondMeshes:
    def test_a_large_cell_draws_each_atom_as_a_coarse_sphere(self, viewer) -> None:
        viewer.set_structure(_cof2_supercell(8))

        assert len(viewer._pyvista_atom_positions) == 3072
        # 16-segment spheres, 226 points each: about 0.7 million points, where 40-segment
        # spheres drew 4.7 million.
        assert viewer._pyvista_atom_actor.mesh.n_points <= 3072 * 226

    @pytest.mark.parametrize(("size", "resolution"), [(1, 60), (8, 16)], ids=["fine", "coarse"])
    def test_moving_atoms_keeps_their_spheres_and_selection(self, viewer, size, resolution) -> None:
        cell = _cof2_supercell(size)
        count = len(cell.species)
        viewer.set_structure(cell)
        viewer.select_atoms([1])
        atom_actor = viewer._pyvista_atom_actor
        selection_actor = viewer._pyvista_selection_actor
        per_atom = _points_per_sphere(atom_actor.mesh, count)
        assert per_atom == resolution * (resolution - 2) + 2
        # The selected atom's highlight is as fine as the atom it wraps.
        assert selection_actor.mesh.n_points == per_atom
        moved = Structure(
            label=cell.label,
            lattice_vectors=cell.lattice_vectors,
            species=list(cell.species),
            fractional_positions=[[x + 0.002, y, z] for x, y, z in cell.fractional_positions],
        )

        viewer.set_structure_preserving_view(moved)

        assert viewer._pyvista_atom_actor is atom_actor
        assert viewer._pyvista_selection_actor is selection_actor
        expected = fractional_to_cartesian(moved.fractional_positions, moved.lattice_vectors)
        assert np.allclose(_block_centres(atom_actor.mesh, count), expected)
        assert np.allclose(_block_centres(selection_actor.mesh, 1), expected[1])

    def test_point_overlays_are_as_fine_as_the_atoms_unless_they_have_more_points(
        self, viewer
    ) -> None:
        viewer.set_structure(cof2_host())
        atom_sphere = _points_per_sphere(viewer._pyvista_atom_actor.mesh, 6)

        viewer.set_point_overlays(_point_overlay())

        (single,) = viewer._pyvista_point_overlay_actors
        assert single.mesh.n_points == atom_sphere

        # 512 markers, one overlay each as the cell survey draws them, are counted together:
        # they take the spheres of a 512-atom cell, 20 segments.
        grid = np.stack(np.meshgrid(*[np.linspace(0.5, 3.0, 8)] * 3), axis=-1).reshape(-1, 3)
        viewer.set_point_overlays(
            [{"positions": [point], "colors": "#0f766e", "radii": [0.1]} for point in grid.tolist()]
        )

        assert len(viewer._pyvista_point_overlay_actors) == len(grid)
        for actor in viewer._pyvista_point_overlay_actors:
            assert actor.mesh.n_points == 20 * 18 + 2 < atom_sphere

    def test_every_bond_of_a_small_cell_is_drawn_by_one_actor_in_its_atoms_colours(
        self, viewer
    ) -> None:
        viewer._show_bonds.setChecked(True)
        viewer.set_structure(cof2_host())

        # The five Co-F bonds inside the 6-atom cell (2.01 and 2.06 Å), all in one actor.
        assert len(viewer._pyvista_bond_actors) == 1
        for first, second in ((0, 2), (1, 2), (1, 3), (1, 4), (1, 5)):
            _assert_bond_drawn(viewer, first, second)
        (actor,) = viewer._pyvista_bond_actors
        # One open tube per bond, four rings of 18 points: its ends and the colour step.
        assert actor.mesh.n_points == 5 * 4 * 18
        assert actor.kwargs["render"] is False

    def test_toggling_bonds_adds_and_removes_the_one_bond_actor_without_a_rebuild(
        self, viewer, monkeypatch
    ) -> None:
        viewer.set_structure(_bonded_pair(species=("Si", "O")))
        assert viewer._pyvista_bond_actors == []
        renders = count_scene_renders(monkeypatch)

        viewer._show_bonds.setChecked(True)
        assert len(viewer._pyvista_bond_actors) == 1
        _assert_bond_drawn(viewer, 0, 1)
        actor = viewer._pyvista_bond_actors[0]
        assert actor in viewer._canvas.plotter._actors

        viewer._show_bonds.setChecked(False)
        assert viewer._pyvista_bond_actors == []
        assert actor not in viewer._canvas.plotter._actors
        assert renders[viewer] == 0

    def test_bonds_are_more_translucent_while_spins_are_shown(self, viewer) -> None:
        viewer._show_bonds.setChecked(True)
        viewer.set_structure(_bonded_pair(properties={"atomic_spins": [1.0, -1.0]}))
        assert viewer._show_spins.isChecked()
        assert viewer._pyvista_bond_actors[0].kwargs["opacity"] == pytest.approx(0.42)

        (bond_actor,) = viewer._pyvista_bond_actors

        # Hiding the spins makes the same bond actor opaquer.
        viewer._show_spins.setChecked(False)
        (actor,) = viewer._pyvista_bond_actors
        assert actor is bond_actor
        assert actor.GetProperty().opacity == pytest.approx(0.8)

        # An in-place move keeps the opacity the spins call for.
        viewer._show_spins.setChecked(True)
        viewer.set_structure_preserving_view(
            _bonded_pair(
                positions=((0.12, 0.2, 0.3), (0.5, 0.2, 0.3)),
                properties={"atomic_spins": [1.0, -1.0]},
            )
        )
        (actor,) = viewer._pyvista_bond_actors
        assert actor.GetProperty().opacity == pytest.approx(0.42)


# Three Fe atoms in a 5 Å cube; the last carries no spin, so two arrows are drawn.
def _spin_trio(
    *,
    positions=((0.1, 0.2, 0.3), (0.5, 0.2, 0.3), (0.3, 0.6, 0.7)),
    spins=(1.5, -2.0, 0.0),
):
    return host_structure(
        species=("Fe", "Fe", "Fe"),
        positions=positions,
        properties={"atomic_spins": list(spins)},
    )


class TestViewerSpinArrows:
    def test_every_spin_arrow_is_drawn_by_one_actor(self, viewer) -> None:
        viewer.set_structure(_spin_trio())

        assert viewer._show_spins.isChecked()
        assert len(viewer._pyvista_spin_actors) == 1
        mesh = viewer._pyvista_spin_actors[0].mesh
        # One block of shaft and head points per arrow; the atom without a spin has none.
        pv = pytest.importorskip("pyvista")
        arrow_points = pv.Cylinder(resolution=18).n_points + pv.Cone(resolution=18).n_points
        assert mesh.n_points == 2 * arrow_points
        assert viewer._pyvista_spin_rows.tolist() == [0, 1]

    @pytest.mark.parametrize(
        "update",
        [
            AtomicStructureViewer.set_structure_preserving_view,
            AtomicStructureViewer.update_structure_geometry_preserving_view,
        ],
    )
    def test_a_same_topology_update_moves_the_spin_arrows_in_place(
        self, viewer, monkeypatch, update
    ) -> None:
        viewer.set_structure(_spin_trio())
        spin_actor = viewer._pyvista_spin_actors[0]
        before = np.asarray(spin_actor.mesh.points, dtype=float).copy()
        counter = _RenderCounter(viewer, monkeypatch)
        renders = count_scene_renders(monkeypatch)
        moved_positions = ((0.12, 0.2, 0.3), (0.5, 0.26, 0.31), (0.3, 0.6, 0.7))

        update(viewer, _spin_trio(positions=moved_positions))

        assert counter.add_mesh_render_flags == []
        assert renders[viewer] == 0
        assert viewer._pyvista_spin_actors == [spin_actor]
        offsets = (
            np.asarray(moved_positions) - np.asarray(_spin_trio().fractional_positions)
        ) * 5.0
        expected = before.reshape(2, -1, 3) + offsets[:2, None, :]
        assert np.allclose(spin_actor.mesh.points, expected.reshape(-1, 3))

    def test_a_same_topology_update_with_new_spins_draws_the_arrows_again(self, viewer) -> None:
        viewer.set_structure(_spin_trio())
        atom_actor = viewer._pyvista_atom_actor
        spin_actor = viewer._pyvista_spin_actors[0]

        viewer.set_structure_preserving_view(_spin_trio(spins=(0.0, -2.0, 1.0)))

        assert viewer._pyvista_atom_actor is atom_actor
        assert len(viewer._pyvista_spin_actors) == 1
        assert viewer._pyvista_spin_actors[0] is not spin_actor
        assert spin_actor not in viewer._canvas.plotter._actors
        assert viewer._pyvista_spin_rows.tolist() == [1, 2]


def _drawn_spin_scene(viewer: AtomicStructureViewer, spins=(1.5, -2.0, 0.0)):
    """Draw the spin trio with bonds; return its atom actor and bond actors."""

    viewer._show_bonds.setChecked(True)
    viewer.set_structure(_spin_trio(spins=spins))
    assert viewer._pyvista_bond_actors
    return viewer._pyvista_atom_actor, list(viewer._pyvista_bond_actors)


class TestViewerSpinUpdates:
    @pytest.mark.parametrize(
        ("setter", "values", "rows"),
        [
            (AtomicStructureViewer.set_spins, [0.0, 2.5, -1.0], [1, 2]),
            (
                AtomicStructureViewer.set_moment_vectors,
                [[0.0, 0.0, 1.5], [0.0, 0.0, 0.0], [1.0, -1.0, 0.0]],
                [0, 2],
            ),
        ],
        ids=["scalar", "vector"],
    )
    def test_a_spin_value_change_redraws_only_the_spin_arrows(
        self, viewer, monkeypatch, setter, values, rows
    ) -> None:
        atom_actor, bond_actors = _drawn_spin_scene(viewer)
        (spin_actor,) = viewer._pyvista_spin_actors
        counter = _RenderCounter(viewer, monkeypatch)
        renders = count_scene_renders(monkeypatch)

        setter(viewer, values)

        assert renders[viewer] == 0
        assert counter.main == 1
        assert counter.add_mesh_render_flags == [False]
        assert viewer._pyvista_atom_actor is atom_actor
        assert viewer._pyvista_bond_actors == bond_actors
        assert atom_actor.GetProperty().opacity == pytest.approx(0.5)
        assert bond_actors[0].GetProperty().opacity == pytest.approx(0.42)
        (new_spin_actor,) = viewer._pyvista_spin_actors
        assert new_spin_actor is not spin_actor
        assert spin_actor not in viewer._canvas.plotter._actors
        assert viewer._pyvista_spin_rows.tolist() == rows
        assert np.array_equal(viewer._pyvista_drawn_spins, values)

    def test_the_first_non_zero_spin_ticks_spins_and_draws_once_in_place(
        self, viewer, monkeypatch
    ) -> None:
        atom_actor, bond_actors = _drawn_spin_scene(viewer, spins=(0.0, 0.0, 0.0))
        assert not viewer._show_spins.isChecked()
        assert viewer._pyvista_spin_actors == []
        assert atom_actor.GetProperty().opacity == pytest.approx(1.0)
        counter = _RenderCounter(viewer, monkeypatch)
        renders = count_scene_renders(monkeypatch)
        view_changes: list[None] = []
        viewer.view_state_changed.connect(lambda: view_changes.append(None))

        viewer.set_spins([1.0, 0.0, -1.0])

        assert viewer._show_spins.isChecked()
        assert view_changes
        assert renders[viewer] == 0
        assert counter.main == 1
        assert viewer._pyvista_atom_actor is atom_actor
        assert viewer._pyvista_bond_actors == bond_actors
        assert atom_actor.GetProperty().opacity == pytest.approx(0.5)
        assert bond_actors[0].GetProperty().opacity == pytest.approx(0.42)
        assert len(viewer._pyvista_spin_actors) == 1
        assert viewer._pyvista_spin_rows.tolist() == [0, 2]

    def test_all_zero_spins_remove_the_arrows_in_place(self, viewer, monkeypatch) -> None:
        atom_actor, bond_actors = _drawn_spin_scene(viewer)
        (spin_actor,) = viewer._pyvista_spin_actors
        renders = count_scene_renders(monkeypatch)

        viewer.set_spins([0.0, 0.0, 0.0])

        assert renders[viewer] == 0
        # Spins stays ticked, so the atoms stay translucent, as a rebuild would draw them.
        assert viewer._show_spins.isChecked()
        assert viewer._pyvista_spin_actors == []
        assert spin_actor not in viewer._canvas.plotter._actors
        assert viewer._pyvista_atom_actor is atom_actor
        assert viewer._pyvista_bond_actors == bond_actors
        assert atom_actor.GetProperty().opacity == pytest.approx(0.5)

    def test_spins_change_in_place_while_spins_are_unticked(self, viewer, monkeypatch) -> None:
        atom_actor, _bond_actors = _drawn_spin_scene(viewer)
        viewer._show_spins.setChecked(False)
        assert viewer._pyvista_spin_actors == []
        renders = count_scene_renders(monkeypatch)

        viewer.set_spins([0.0, 0.0, 0.0])

        assert renders[viewer] == 0
        assert not viewer._show_spins.isChecked()
        assert viewer._pyvista_spin_actors == []
        assert viewer._pyvista_atom_actor is atom_actor
        assert atom_actor.GetProperty().opacity == pytest.approx(1.0)

    def test_spins_of_the_wrong_shape_clear_the_arrows_in_place(self, viewer, monkeypatch) -> None:
        atom_actor, bond_actors = _drawn_spin_scene(viewer)
        renders = count_scene_renders(monkeypatch)

        viewer.set_spins([1.0, -1.0])

        assert viewer._spins is None
        assert renders[viewer] == 0
        assert viewer._pyvista_spin_actors == []
        assert viewer._pyvista_atom_actor is atom_actor
        assert atom_actor.GetProperty().opacity == pytest.approx(1.0)
        assert bond_actors[0].GetProperty().opacity == pytest.approx(0.8)


class _PropList:
    """A VTK prop collection over the fake plotter's actor list, in draw order."""

    def __init__(self, items: list[object]) -> None:
        self.items = items

    def __iter__(self):
        return iter(list(self.items))

    def AddItem(self, actor) -> None:  # noqa: N802 - VTK API naming.
        self.items.append(actor)

    def RemoveItem(self, actor) -> None:  # noqa: N802 - VTK API naming.
        if actor in self.items:
            self.items.remove(actor)

    def IsItemPresent(self, actor) -> int:  # noqa: N802 - VTK API naming.
        return self.items.index(actor) + 1 if actor in self.items else 0

    def InsertItem(self, index: int, actor) -> None:  # noqa: N802 - VTK API naming.
        # After the item at ``index``; first when ``index`` is negative.
        self.items.insert(max(index + 1, 0), actor)


class TestViewerSpinRenderingOrder:
    @pytest.mark.parametrize("ticked", [True, False], ids=["value-change", "tick"])
    def test_new_spin_arrows_draw_before_the_cell_and_overlays_as_a_rebuild_does(
        self, viewer, ticked
    ) -> None:
        _drawn_spin_scene(viewer, spins=(1.5, -2.0, 0.0) if ticked else (0.0, 0.0, 0.0))
        viewer.select_atoms([0])
        plotter = viewer._canvas.plotter
        cell_actor = next(
            actor for actor in plotter._actors if actor.kwargs.get("name") == "unit-cell-outline"
        )
        # Translucent actors draw in the order the renderer holds them.
        plotter.renderer = SimpleNamespace(GetViewProps=lambda: _PropList(plotter._actors))
        plotter.actors = {"unit-cell-outline": cell_actor}
        untouched = [actor for actor in plotter._actors if actor not in viewer._pyvista_spin_actors]

        viewer.set_spins([0.0, 2.5, -1.0])

        (spin_actor,) = viewer._pyvista_spin_actors
        order = plotter._actors
        assert order.index(viewer._pyvista_atom_actor) < order.index(spin_actor)
        assert order.index(viewer._pyvista_bond_actors[0]) < order.index(spin_actor)
        assert order.index(spin_actor) < order.index(cell_actor)
        assert order.index(cell_actor) < order.index(viewer._pyvista_selection_actor)
        # The other actors keep their relative order and stay attached.
        assert [actor for actor in order if actor is not spin_actor] == untouched

    def test_new_spin_arrows_draw_after_bonds_turned_on_after_the_scene(self, viewer) -> None:
        viewer.set_structure(_spin_trio())
        plotter = viewer._canvas.plotter
        plotter.renderer = SimpleNamespace(GetViewProps=lambda: _PropList(plotter._actors))
        cell_actor = next(
            actor for actor in plotter._actors if actor.kwargs.get("name") == "unit-cell-outline"
        )
        plotter.actors = {"unit-cell-outline": cell_actor}
        # The bond toggle adds its actor last, after the cell outline.
        viewer._show_bonds.setChecked(True)
        (bond_actor,) = viewer._pyvista_bond_actors

        viewer.set_spins([0.0, 2.5, -1.0])

        (spin_actor,) = viewer._pyvista_spin_actors
        order = plotter._actors
        assert order.index(bond_actor) < order.index(spin_actor) < order.index(cell_actor)

    @pytest.mark.parametrize(
        "spins", [(0.0, 0.0, 0.0), (1.5, -2.0, 0.0)], ids=["unticked", "ticked"]
    )
    def test_spins_set_with_a_new_structure_in_a_batch_rebuild_once(
        self, viewer, monkeypatch, spins
    ) -> None:
        _drawn_spin_scene(viewer)
        counter = _RenderCounter(viewer, monkeypatch)
        renders = count_scene_renders(monkeypatch)
        in_place = {"count": 0}
        original = viewer._try_update_pyvista_spin_overlay

        def counting() -> bool:
            in_place["count"] += 1
            return original()

        monkeypatch.setattr(viewer, "_try_update_pyvista_spin_overlay", counting)

        with viewer.batch_update():
            viewer.set_structure(_spin_trio(spins=spins))
            viewer.set_spins([0.0, 2.5, -1.0])

        assert renders[viewer] == 1
        assert counter.main == 1
        assert in_place["count"] == 0
        assert viewer._show_spins.isChecked()
        assert viewer._pyvista_spin_rows.tolist() == [1, 2]

    def test_spin_changes_while_hidden_draw_once_when_shown(self, viewer, monkeypatch) -> None:
        _drawn_spin_scene(viewer)
        viewer.hide()
        counter = _RenderCounter(viewer, monkeypatch)
        renders = count_scene_renders(monkeypatch)

        arrows_built = {"count": 0}
        original = viewer._draw_pyvista_spins

        def counting(*args, **kwargs):
            arrows_built["count"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(viewer, "_draw_pyvista_spins", counting)

        viewer.set_spins([0.0, 1.0, -1.0])
        viewer.set_spins([0.0, 2.5, -1.0])
        assert counter.main == 0
        assert renders[viewer] == 0
        assert arrows_built["count"] == 0

        viewer.show()

        # Once, for the last spins set.
        assert renders[viewer] == 1
        assert counter.main == 1
        assert arrows_built["count"] == 1
        assert viewer._pyvista_spin_rows.tolist() == [1, 2]
        assert np.array_equal(viewer._pyvista_drawn_spins, [0.0, 2.5, -1.0])

    def test_spins_rebuild_the_scene_when_the_drawn_atoms_are_not_the_shown_ones(
        self, viewer, monkeypatch
    ) -> None:
        _drawn_spin_scene(viewer)
        # As though slice planes now hide an atom the scene still draws.
        viewer._pyvista_atom_lookup_indices = np.array([0, 1])
        renders = count_scene_renders(monkeypatch)

        viewer.set_spins([0.0, 2.5, -1.0])

        assert renders[viewer] == 1
        assert viewer._pyvista_atom_lookup_indices.tolist() == [0, 1, 2]
        assert viewer._pyvista_spin_rows.tolist() == [1, 2]


class TestViewerCanvasLifecycle:
    def test_atomic_structure_viewer_named_views_follow_lattice_vectors_for_hexagonal_cell(
        self,
        qapp,
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(hexagonal_magnesium_oxide_host())

        viewer = widget._viewer
        lattice = np.asarray(viewer._atoms.cell, dtype=float)

        viewer._set_named_view("b")
        position_b, _focal_b, _up_b = _camera_vectors_from_state(viewer._camera_state)
        direction_b = np.asarray(position_b, dtype=float) / np.linalg.norm(position_b)
        assert direction_b == pytest.approx(lattice[1] / np.linalg.norm(lattice[1]))
        assert not np.allclose(direction_b, np.array([0.0, 1.0, 0.0], dtype=float))

        viewer._set_named_view("c")
        position_c, _focal_c, _up_c = _camera_vectors_from_state(viewer._camera_state)
        direction_c = np.asarray(position_c, dtype=float) / np.linalg.norm(position_c)
        assert direction_c == pytest.approx(lattice[2] / np.linalg.norm(lattice[2]))

        widget.close()

    def test_atomic_structure_viewer_controls_default_states_and_reset_button_width(
        self, qapp
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())

        viewer = widget._viewer
        assert not viewer._show_bonds.isChecked()
        assert viewer._show_spins.isChecked()
        assert (
            viewer._reset_view_button.minimumWidth() >= viewer._reset_view_button.sizeHint().width()
        )
        assert viewer.backend_name == "pyvista"

        viewer._show_bonds.setChecked(True)
        assert viewer._show_bonds.isChecked()

        viewer._show_spins.setChecked(False)
        viewer._show_spins.setChecked(True)

        widget.close()

    def test_pyvista_canvas_disables_pyvistaqt_auto_update_render_timer(
        self, qapp, monkeypatch
    ) -> None:
        """The canvas must build its interactor with ``auto_update=False`` (CPU regression).

        pyvistaqt's ``QtInteractor`` defaults to ``auto_update=5.0``, which starts a
        timer that calls ``render()`` ~5x/sec forever regardless of visibility and
        pegged the CPU even on tabs without the view. We render explicitly, so the
        periodic timer must be disabled at construction.
        """

        import mufinder.app.atomic_structure_viewer as module

        captured: dict[str, object] = {}

        class _RecordingInteractor(module.QWidget):
            def __init__(self, parent=None, **kwargs) -> None:
                super().__init__(parent)
                captured.update(kwargs)

            def set_background(self, *_args, **_kwargs) -> None:
                return

            def enable_parallel_projection(self) -> None:
                return

            def enable_anti_aliasing(self, *_args, **_kwargs) -> None:
                return

        monkeypatch.setattr(module, "_pyvista_modules", lambda: (object(), _RecordingInteractor))

        # _PyVistaCanvas was imported before the autouse fake patched the module
        # attribute, so this constructs the real production canvas.
        canvas = _PyVistaCanvas()
        try:
            canvas.ensure_plotter()
            assert captured.get("auto_update") is False
        finally:
            canvas.deleteLater()

    def test_a_show_event_sent_while_an_interactor_is_built_does_not_build_another(
        self, qapp, monkeypatch
    ) -> None:
        """An interactor built from inside another's construction crashed the app.

        A ``QOpenGLWidget`` constructor can send the viewer a show event, and
        pyvistaqt patches ``BasePlotter.__init__`` for the whole process while it
        builds one, so a second interactor started then has no renderers. The
        viewer finishes such a show once the construction returns.
        """

        from PySide6.QtGui import QShowEvent

        viewers: list[AtomicStructureViewer] = []

        def show_the_viewer(_parent) -> None:
            for viewer in viewers:
                QCoreApplication.sendEvent(viewer, QShowEvent())

        interactors = count_created_interactors(monkeypatch, while_constructing=show_the_viewer)
        viewer = AtomicStructureViewer()
        viewers.append(viewer)
        viewer.set_structure(_magnetic_host())
        viewer.resize(600, 500)
        viewer.show()
        qapp.processEvents()

        assert interactors == [viewer._canvas.plotter]
        assert viewer._pyvista_camera_timer.isActive()
        viewer.close()

    @pytest.mark.parametrize("finish", ["close", "reject"])
    def test_a_closed_window_releases_its_viewers_render_windows_and_reopening_rebinds_them(
        self, qapp, monkeypatch, finish
    ) -> None:
        """Closing a window destroys its native windows; its render windows let go of them.

        A VTK OpenGL context left on a destroyed native window crashed the next
        render anywhere in the app. Each render window is finalized as Qt drops its
        native window, renders nothing until it has a new one, and draws into that
        one when the window shows again.
        """

        from PySide6.QtWidgets import QDialog, QVBoxLayout

        interactors = count_created_interactors(monkeypatch, native_windows=True)
        dialog = QDialog()
        layout = QVBoxLayout(dialog)
        viewer = AtomicStructureViewer(dialog)
        layout.addWidget(viewer)
        viewer.set_structure(_magnetic_host())
        dialog.resize(600, 500)
        dialog.show()
        qapp.processEvents()
        assert len(interactors) == 1
        assert all(plotter.render_window.finalize_calls == 0 for plotter in interactors)

        getattr(dialog, finish)()
        qapp.processEvents()

        assert all(plotter.internalWinId() == 0 for plotter in interactors)
        assert [plotter.render_window.finalize_calls for plotter in interactors] == [1]
        # With no native window to draw in, a render would build a context on the destroyed one.
        assert all(plotter.suppress_rendering for plotter in interactors)
        assert all(plotter.paint_requests == 0 for plotter in interactors)

        dialog.show()
        qapp.processEvents()

        for plotter in interactors:
            assert plotter.internalWinId() != 0
            assert plotter.render_window.window_info == str(int(plotter.internalWinId()))
            assert plotter.render_window.finalize_calls == 1
            assert not plotter.suppress_rendering
            # The new native window is drawn even though the scene has not changed.
            assert plotter.paint_requests == 1
        assert len(interactors) == 1
        viewer.shutdown()
        dialog.close()

    def test_a_viewer_shown_while_another_builds_its_interactor_is_ready_once_that_returns(
        self, qapp, monkeypatch
    ) -> None:
        """A second viewer shown mid-construction gets its backend after the construction.

        Events processed during the construction do not finish its show early, which
        would start a nested interactor and leave the viewer without a backend.
        """

        ready_inside_construction: list[bool] = []

        def show_the_second_viewer(_parent) -> None:
            if ready_inside_construction:
                return
            second.show()
            QCoreApplication.processEvents()
            ready_inside_construction.append(second.backend_ready())

        interactors = count_created_interactors(
            monkeypatch, while_constructing=show_the_second_viewer
        )
        # Built after the production canvas is installed, as the first viewer is.
        second = AtomicStructureViewer()
        second.set_structure(_magnetic_host())
        second.resize(600, 500)
        first = AtomicStructureViewer()
        first.set_structure(_magnetic_host())
        first.resize(600, 500)
        first.show()
        qapp.processEvents()

        assert ready_inside_construction == [False]
        assert first.backend_ready()
        assert second.backend_ready()
        assert len(interactors) == 2
        first.close()
        second.close()

    def test_a_failed_interactor_construction_is_not_retried_by_its_own_viewer(
        self, qapp, monkeypatch
    ) -> None:
        """A construction that shows its own viewer and then raises is not tried again.

        The viewer's own show handles the failure; finishing the deferred show as well
        would start the construction again, and fail again, without end.
        """

        from PySide6.QtGui import QShowEvent

        viewers: list[AtomicStructureViewer] = []
        attempts: list[object] = []

        def show_the_viewer_then_fail(parent) -> None:
            attempts.append(parent)
            for viewer in viewers:
                QCoreApplication.sendEvent(viewer, QShowEvent())
            raise RuntimeError("no OpenGL context")

        count_created_interactors(monkeypatch, while_constructing=show_the_viewer_then_fail)
        viewer = AtomicStructureViewer()
        viewers.append(viewer)
        viewer.set_structure(_magnetic_host())
        viewer.resize(600, 500)
        with pytest.raises(RuntimeError, match="no OpenGL context"):
            viewer.show()
        for _ in range(5):
            qapp.processEvents()

        assert len(attempts) == 1
        assert not viewer.backend_ready()
        viewer.close()

    def test_atomic_structure_viewer_pauses_camera_poll_while_hidden(self, qapp) -> None:
        """The camera poll timer must stop while hidden and resume when shown again.

        It only needs to tick while the view is visible (to store
        user-driven camera moves); leaving it running on tabs without the view is
        wasted work.
        """

        from PySide6.QtGui import QHideEvent, QShowEvent

        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        # Lazy: the timer is not started in __init__, so an unshown viewer never polls.
        assert not viewer._pyvista_camera_timer.isActive()
        viewer.showEvent(QShowEvent())
        assert viewer._pyvista_camera_timer.isActive()
        viewer.hideEvent(QHideEvent())
        assert not viewer._pyvista_camera_timer.isActive()
        viewer.showEvent(QShowEvent())
        assert viewer._pyvista_camera_timer.isActive()

        widget.close()

    def test_atomic_structure_viewer_resyncs_camera_on_show(self, qapp, monkeypatch) -> None:
        """showEvent must poll the camera once when it restarts the timer.

        The poll is paused while hidden, so a camera change made off-screen would
        otherwise stay unstored until the first tick.
        """

        from PySide6.QtGui import QHideEvent, QShowEvent

        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer
        viewer.showEvent(QShowEvent())
        viewer.hideEvent(QHideEvent())

        polls = 0
        original = viewer._poll_pyvista_camera

        def _counting() -> None:
            nonlocal polls
            polls += 1
            original()

        monkeypatch.setattr(viewer, "_poll_pyvista_camera", _counting)
        viewer.showEvent(QShowEvent())
        assert viewer._pyvista_camera_timer.isActive()
        assert polls == 1

        # An already-visible viewer should not re-poll on a redundant show.
        viewer.showEvent(QShowEvent())
        assert polls == 1

        widget.close()

    def test_atomic_structure_viewer_requires_pyvista_modules(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "mufinder.app.atomic_structure_viewer._pyvista_installed", lambda: False
        )

        with pytest.raises(RuntimeError, match="requires PyVista"):
            AtomicStructureViewer()

    def test_pyvista_installed_checks_without_importing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib.util

        import mufinder.app.atomic_structure_viewer as module

        assert module._pyvista_installed()
        found = {"pyvista": object(), "pyvistaqt": None}
        monkeypatch.setattr(importlib.util, "find_spec", found.get)
        assert not module._pyvista_installed()


class TestViewerSelectionAndPicking:
    def test_atomic_structure_viewer_selection_label_uses_fixed_single_line_height(
        self, qapp
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())

        viewer = widget._viewer
        assert viewer._selection_label.wordWrap() is False
        assert viewer._selection_label.minimumHeight() == viewer._selection_label.maximumHeight()

        viewer.select_atom(1)

        assert "#2 O" in viewer._selection_label.text()
        assert viewer._selection_label.toolTip() == viewer._selection_label.text()
        assert viewer._selection_label.minimumHeight() == viewer._selection_label.maximumHeight()
        widget.close()

    def test_atomic_structure_viewer_handles_empty_structure_and_mismatched_spin_payload(
        self, qapp
    ) -> None:
        widget = HostStructureWidget()
        viewer = widget._viewer

        viewer.set_structure(None)
        assert viewer._atoms is None

        viewer.set_spins([1.0, -1.0])
        assert viewer._spins is None

        widget.close()

    def test_atomic_structure_viewer_blank_click_clears_selection(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())

        viewer = widget._viewer
        viewer.select_atom(1)
        assert "#2 O" in viewer._selection_label.text()

        install_fake_picker(viewer, monkeypatch, picked_point=None, position=(9, 11))
        viewer._on_pyvista_left_button_press()
        assert "#2 O" in viewer._selection_label.text()
        viewer._on_pyvista_left_button_release()

        assert viewer._selection_label.text() == "Selected atom: -"
        widget.close()

    def test_atomic_structure_viewer_shift_selection_adds_and_removes_atoms(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        monkeypatch.setattr(viewer, "_selection_modifier_active", lambda _event=None: True)

        viewer._apply_pick_selection(1)
        assert viewer._selected_indexes == [0, 1]
        assert "Selected atoms: 2" in viewer._selection_label.text()

        viewer._apply_pick_selection(0)
        assert viewer._selected_indexes == [1]
        assert "#2 O" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_shift_selection_uses_latched_modifier_when_pick_event_loses_it(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        monkeypatch.setattr(viewer, "_selection_modifier_active", lambda _event=None: False)
        viewer._latched_selection_modifier = True

        viewer._apply_pick_selection(1)

        assert viewer._selected_indexes == [0, 1]
        assert "Selected atoms: 2" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_shift_selection_uses_native_mouse_modifier_when_backend_event_loses_it(
        self,
        qapp,
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        native_target = viewer._canvas
        native_press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
        )
        viewer.eventFilter(native_target, native_press)

        viewer._pyvista_atom_positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
        viewer._pyvista_atom_radii = np.array([0.6, 0.45], dtype=float)
        viewer._pyvista_atom_lookup_indices = np.array([0, 1], dtype=int)
        viewer._canvas = SimpleNamespace(
            plotter=SimpleNamespace(
                iren=SimpleNamespace(interactor=SimpleNamespace(GetShiftKey=lambda: 0))
            )
        )

        assert viewer._selected_indexes == [0]

        viewer._on_pyvista_point_picked(np.array([1.1, 1.0, 1.0], dtype=float))

        assert viewer._selected_indexes == [0, 1]
        assert "Selected atoms: 2" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_blank_click_clears_multi_selection(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atoms([0, 1])
        assert viewer._selected_indexes == [0, 1]

        install_fake_picker(viewer, monkeypatch, picked_point=None, position=(9, 11))
        viewer._on_pyvista_left_button_press()
        assert viewer._selected_indexes == [0, 1]
        viewer._on_pyvista_left_button_release()

        assert viewer._selected_indexes == []
        assert viewer._selection_label.text() == "Selected atom: -"
        widget.close()

    def test_camera_state_from_vectors_round_trips_default_view(self) -> None:
        state = _camera_state_from_vectors(
            position=(5.0, 5.0, 3.0),
            focal_point=(0.0, 0.0, 0.0),
            view_up=(0.0, 0.0, 1.0),
        )

        assert isinstance(state, _CameraState)
        assert -180.0 <= state.azim <= 180.0
        assert -90.0 <= state.elev <= 90.0

    def test_atomic_structure_viewer_pyvista_pick_selects_nearest_atom(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        monkeypatch.setattr(viewer, "_store_view", lambda *_args: None)
        monkeypatch.setattr(viewer, "_render", lambda: None)
        viewer._canvas = SimpleNamespace(
            plotter=SimpleNamespace(
                iren=SimpleNamespace(interactor=SimpleNamespace(GetShiftKey=lambda: 0))
            )
        )
        viewer._pyvista_atom_positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
        viewer._pyvista_atom_radii = np.array([0.6, 0.45], dtype=float)
        viewer._on_pyvista_point_picked(np.array([1.1, 1.0, 1.0], dtype=float))

        assert "#2 O" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_pyvista_pick_uses_interactor_shift_state_for_multi_select(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        monkeypatch.setattr(viewer, "_store_view", lambda *_args: None)
        monkeypatch.setattr(viewer, "_render", lambda: None)
        viewer._native_selection_modifier = False
        viewer._canvas = SimpleNamespace(
            plotter=SimpleNamespace(
                iren=SimpleNamespace(interactor=SimpleNamespace(GetShiftKey=lambda: 1))
            )
        )
        viewer._pyvista_atom_positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
        viewer._pyvista_atom_radii = np.array([0.6, 0.45], dtype=float)
        viewer._pyvista_atom_lookup_indices = np.array([0, 1], dtype=int)

        viewer._on_pyvista_point_picked(np.array([1.1, 1.0, 1.0], dtype=float))

        assert viewer._selected_indexes == [0, 1]
        assert "Selected atoms: 2" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_pyvista_left_click_release_uses_interactor_shift_state_for_multi_select(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        picker, _position = install_fake_picker(
            viewer, monkeypatch, picked_point=(1.1, 1.0, 1.0), shift=True
        )
        viewer._native_selection_modifier = False
        viewer._pyvista_atom_positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
        viewer._pyvista_atom_radii = np.array([0.6, 0.45], dtype=float)
        viewer._pyvista_atom_lookup_indices = np.array([0, 1], dtype=int)

        viewer._on_pyvista_left_button_press()
        viewer._on_pyvista_left_button_release()

        assert picker.calls == [(18, 24, 0, "renderer")]
        assert viewer._selected_indexes == [0, 1]
        assert "Selected atoms: 2" in viewer._selection_label.text()
        widget.close()

    def test_atomic_structure_viewer_pyvista_left_click_release_clears_selection_on_empty_pick(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(1)
        picker, _position = install_fake_picker(
            viewer, monkeypatch, picked_point=None, position=(9, 11)
        )
        viewer._native_selection_modifier = False

        viewer._on_pyvista_left_button_press()
        viewer._on_pyvista_left_button_release()

        assert picker.calls == [(9, 11, 0, "renderer")]
        assert viewer._selected_indexes == []
        assert viewer._selection_label.text() == "Selected atom: -"
        widget.close()

    def test_atomic_structure_viewer_pyvista_drag_does_not_trigger_click_selection(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        viewer.select_atom(0)
        picker, current_position = install_fake_picker(
            viewer, monkeypatch, picked_point=(1.1, 1.0, 1.0), position=(5, 7)
        )
        viewer._pyvista_atom_positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)
        viewer._pyvista_atom_radii = np.array([0.6, 0.45], dtype=float)
        viewer._pyvista_atom_lookup_indices = np.array([0, 1], dtype=int)

        viewer._on_pyvista_left_button_press()
        current_position["value"] = (22, 29)
        viewer._on_pyvista_left_button_release()

        assert picker.calls == []
        assert viewer._selected_indexes == [0]
        assert "#1 Si" in viewer._selection_label.text()
        widget.close()


class TestViewerCameraAndShutdown:
    def test_viewer_background_helpers_and_color_blending_are_stable(self, qapp) -> None:
        assert _blend_hex_colors("#000000", "#ffffff", 0.5) == "#808080"

        style = _viewer_style()
        assert style.background == _viewer_background_color()
        assert len(style.triad_axis_colors) == 3

        captured: dict[str, str] = {}

        class _GoodPlotter:
            def set_background(self, color: str) -> None:
                captured["color"] = color

        class _BadPlotter:
            def set_background(self, _color: str) -> None:
                raise RuntimeError("boom")

        _configure_transparent_pyvista_background(_GoodPlotter())
        _configure_transparent_pyvista_background(_BadPlotter())

        assert captured["color"] == style.background

    def test_canvas_shutdown_releases_the_interactor_once_even_if_finalize_fails(
        self, qapp
    ) -> None:
        canvas = _PyVistaCanvas()
        plotter = Mock()
        plotter.ren_win.Finalize.side_effect = RuntimeError("render window already gone")
        canvas._plotter = plotter
        try:
            canvas.shutdown()
            canvas.shutdown()

            assert canvas.signalsBlocked()
            assert not canvas.updatesEnabled()
            assert canvas.ensure_plotter() is None
            assert plotter.mock_calls == [
                call.blockSignals(True),
                call.setUpdatesEnabled(False),
                call.hide(),
                call.render_timer.stop(),
                call.ren_win.SetAbortRender(1),
                call.ren_win.Finalize(),
                call.close(),
                call.setParent(None),
                call.deleteLater(),
            ]
        finally:
            canvas.deleteLater()

    def test_shutdown_pyvista_widget_stops_render_timer_and_closes_plotter(self) -> None:
        events: list[str] = []

        class _Timer:
            def stop(self) -> None:
                events.append("stop")

        class _Plotter:
            def __init__(self) -> None:
                self.render_timer = _Timer()

            def close(self) -> None:
                events.append("close")

        _shutdown_pyvista_widget(None)
        _shutdown_pyvista_widget(SimpleNamespace(plotter=_Plotter()))

        assert events == ["stop", "close"]

    def test_shutdown_pyvista_widget_ignores_timer_and_close_errors(self) -> None:
        events: list[str] = []

        class _Timer:
            def stop(self) -> None:
                events.append("stop")
                raise RuntimeError("timer")

        class _Plotter:
            def __init__(self) -> None:
                self.render_timer = _Timer()

            def close(self) -> None:
                events.append("close")
                raise RuntimeError("close")

        _shutdown_pyvista_widget(SimpleNamespace(_plotter=_Plotter()))

        assert events == ["stop", "close"]

    def test_atomic_structure_viewer_reuses_pyvista_camera_snapshot_on_redraw(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.show()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        camera = SimpleNamespace(
            position=(9.0, 8.0, 7.0),
            focal_point=(1.0, 2.0, 3.0),
            up=(0.0, 1.0, 0.0),
            parallel_scale=2.5,
        )
        plotter = SimpleNamespace(camera=camera, reset_camera_clipping_range=lambda: None)
        viewer._backend_name = "pyvista"
        viewer._canvas = SimpleNamespace(plotter=plotter)
        viewer._limits = ((0.0, 4.0), (0.0, 5.0), (0.0, 6.0))

        monkeypatch.setattr(viewer, "_configure_pyvista_lighting", lambda *_args, **_kwargs: None)

        viewer._capture_pyvista_camera_snapshot()
        camera.position = (0.0, 0.0, 0.0)
        camera.focal_point = (0.0, 0.0, 0.0)
        camera.up = (0.0, 0.0, 1.0)
        camera.parallel_scale = 0.25

        viewer._apply_pyvista_camera()

        assert camera.position == (9.0, 8.0, 7.0)
        assert camera.focal_point == (1.0, 2.0, 3.0)
        assert camera.up == (0.0, 1.0, 0.0)
        assert camera.parallel_scale == pytest.approx(2.5)
        widget.close()

    def test_atomic_structure_viewer_set_structure_preserving_view_keeps_camera_limits_and_spin_toggle(
        self,
        qapp,
    ) -> None:
        viewer = AtomicStructureViewer()
        viewer.set_structure(magnetic_silicon_oxide_host())
        viewer._camera_state = _CameraState(17.0, 38.0, 9.0)
        viewer._axis.set_from_state(viewer._camera_state)
        viewer._view = (17.0, 38.0)
        viewer._view_roll = 9.0
        viewer._limits = ((0.0, 4.0), (0.0, 5.0), (0.0, 6.0))
        viewer._show_spins.setChecked(False)
        viewer.select_atoms([1])

        updated = Structure(
            label="Host shifted",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]],
            species=["Si", "O"],
            fractional_positions=[[0.05, 0.0, 0.0], [0.30, 0.5, 0.75]],
            properties={"pbc": [True, True, True], "atomic_spins": [1.0, -1.5]},
        )

        viewer.set_structure_preserving_view(updated)

        assert viewer._camera_state == _CameraState(17.0, 38.0, 9.0)
        assert viewer._limits == ((0.0, 4.0), (0.0, 5.0), (0.0, 6.0))
        assert not viewer._show_spins.isChecked()
        assert viewer.selected_atom_indices() == (1,)
        viewer.close()

    def test_atomic_structure_viewer_update_structure_geometry_preserving_view_keeps_camera_and_updates_positions(
        self,
        qapp,
    ) -> None:
        viewer = AtomicStructureViewer()
        viewer.set_structure(magnetic_silicon_oxide_host())
        viewer._camera_state = _CameraState(19.0, 44.0, 7.0)
        viewer._axis.set_from_state(viewer._camera_state)
        viewer._view = (19.0, 44.0)
        viewer._view_roll = 7.0
        viewer._limits = ((0.0, 4.0), (0.0, 5.0), (0.0, 6.0))
        viewer.select_atoms([1])

        updated = Structure(
            label="Host shifted",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]],
            species=["Si", "O"],
            fractional_positions=[[0.10, 0.0, 0.0], [0.35, 0.5, 0.75]],
            properties={"pbc": [True, True, True], "atomic_spins": [1.0, -1.5]},
        )

        viewer.update_structure_geometry_preserving_view(updated)

        assert viewer._camera_state == _CameraState(19.0, 44.0, 7.0)
        assert viewer._limits == ((0.0, 4.0), (0.0, 5.0), (0.0, 6.0))
        assert viewer.selected_atom_indices() == (1,)
        assert viewer._atoms is not None
        assert np.allclose(
            viewer._atoms.get_scaled_positions(wrap=True),
            np.asarray(updated.fractional_positions, dtype=float),
        )
        viewer.close()

    def test_atomic_structure_viewer_pyvista_zoom_only_poll_updates_camera_snapshot(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = HostStructureWidget()
        widget.show()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        camera = SimpleNamespace(
            position=(9.0, 8.0, 7.0),
            focal_point=(1.0, 2.0, 3.0),
            up=(0.0, 1.0, 0.0),
            parallel_scale=2.5,
        )
        viewer._backend_name = "pyvista"
        viewer._canvas = SimpleNamespace(plotter=SimpleNamespace(camera=camera))

        viewer._capture_pyvista_camera_snapshot()
        viewer._pyvista_last_camera_signature = viewer._pyvista_camera_signature()
        camera.parallel_scale = 0.75

        viewer._poll_pyvista_camera()

        assert viewer._pyvista_camera_snapshot is not None
        assert viewer._pyvista_camera_snapshot[3] == pytest.approx(0.75)
        widget.close()


class TestViewerThemeAndControls:
    def test_atomic_structure_viewer_style_tracks_theme_palette(self, qapp) -> None:
        del qapp
        palette = current_palette()
        style = _viewer_style()

        assert style.background == palette.bg_primary
        assert style.text_primary == palette.text_primary
        assert style.triad_axis_colors == (
            palette.accent,
            palette.success,
            palette.status_submitting,
        )
        assert style.isosurface == palette.status_submitting
        assert style.selection_stroke == palette.accent_pressed
        assert style.triad_hub_mid == _blend_hex_colors(
            palette.bg_surface_alt, palette.bg_surface, 0.5
        )

    def test_viewer_style_signature_changes_with_active_theme(self, qapp) -> None:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        light_signature = _viewer_style_signature()

        theme_module.apply_theme(qapp, theme_module.THEME_DARK)
        try:
            dark_signature = _viewer_style_signature()

            assert dark_signature != light_signature
            assert theme_module.current_palette().bg_primary in dark_signature
            assert theme_module.current_palette().text_primary in dark_signature
        finally:
            theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    def test_atomic_structure_viewer_theme_refresh_rerenders_scene(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        viewer = AtomicStructureViewer()
        viewer.show()
        calls = {"store": 0, "render": 0, "canvas": 0}

        draws: list[bool] = []

        class _Canvas:
            # A shown viewer's canvas has its plotter.
            plotter = object()

            def refresh_theme(self, *, draw: bool = True) -> None:
                calls["canvas"] += 1
                draws.append(draw)

        viewer._canvas = _Canvas()
        monkeypatch.setattr(
            viewer, "_store_view", lambda: calls.__setitem__("store", calls["store"] + 1)
        )
        monkeypatch.setattr(
            viewer, "_render", lambda: calls.__setitem__("render", calls["render"] + 1)
        )

        viewer.refresh_theme()

        assert calls == {"store": 1, "render": 1, "canvas": 1}
        # The scene rebuild draws the new palette; the canvas does not draw first.
        assert draws == [False]
        viewer.close()

    def test_atomic_structure_viewer_coalesces_theme_change_events(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        viewer = AtomicStructureViewer()
        calls = {"refresh": 0}
        monkeypatch.setattr(
            viewer, "refresh_theme", lambda: calls.__setitem__("refresh", calls["refresh"] + 1)
        )

        viewer._style_signature = ("stale",)
        event = QEvent(QEvent.Type.ApplicationPaletteChange)
        viewer.changeEvent(event)
        viewer.changeEvent(event)
        qapp.processEvents()

        assert calls["refresh"] == 1

        viewer._style_signature = _viewer_style_signature()
        viewer.changeEvent(event)
        qapp.processEvents()

        assert calls["refresh"] == 1
        viewer.close()

    def test_atomic_structure_viewer_shutdown_closes_pyvista_resources(
        self, qapp, monkeypatch
    ) -> None:
        widget = HostStructureWidget()
        widget.set_structure(magnetic_silicon_oxide_host())
        viewer = widget._viewer

        class _FakePlotter:
            def __init__(self) -> None:
                self.render_timer = FakeRenderTimer()
                self.close_calls = 0

            def close(self) -> None:
                self.close_calls += 1

        main_plotter = _FakePlotter()
        viewer._backend_name = "pyvista"
        viewer._pyvista_camera_timer = FakeRenderTimer()
        viewer._canvas = SimpleNamespace(plotter=main_plotter)

        viewer.shutdown()
        viewer.shutdown()
        # A queued palette change after close must leave the released canvases alone.
        with monkeypatch.context() as patch:
            patch.setattr(viewer, "isVisible", lambda: pytest.fail("queried a closed viewer"))
            viewer.refresh_theme()

        assert viewer._shutting_down is True
        assert viewer._pyvista_camera_timer.stop_calls == 1
        assert main_plotter.render_timer.stop_calls == 1
        assert main_plotter.close_calls == 1
        widget.close()

    def test_wrapping_hint_label_reports_height_for_width(self, qapp) -> None:
        label = _WrappingHintLabel(
            "Left click atom: select | Left click empty: clear | Right drag: rotate | Middle drag: pan | Wheel: zoom"
        )
        label.setWordWrap(True)
        label.resize(220, 10)
        label.show()
        qapp.processEvents()

        assert label.hasHeightForWidth()
        assert label.heightForWidth(220) > label.fontMetrics().lineSpacing()
        assert label.minimumHeight() >= label.heightForWidth(220)
        label.close()


class TestViewerVectorsAndLabels:
    def test_atomic_structure_viewer_accepts_vector_moments(self, qapp) -> None:
        viewer = AtomicStructureViewer()
        viewer.set_structure(feo_host_structure())

        viewer.set_moment_vectors(np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))

        assert viewer._spins is not None
        assert viewer._spins.shape == (2, 3)
        viewer.close()

    def test_same_style_arrow_overlays_batch_into_bounded_actors(self, viewer) -> None:
        pv = pytest.importorskip("pyvista")
        viewer.set_structure(_magnetic_host())

        host_arrows = [
            {
                "start": [float(index) * 0.2, 0.0, 0.0],
                "end": [float(index) * 0.2 + 0.5, 0.3, -0.2],
                "color": "#2563eb",
                "width": 3.5,
                "alpha": 0.72,
                "arrow": True,
            }
            for index in range(40)
        ]
        muon_arrow = {
            "start": [1.0, 1.0, 1.0],
            "end": [1.0, 1.0, 2.0],
            "color": "#ff1493",
            "width": 6.0,
            "alpha": 0.95,
            "arrow": True,
        }
        plain_lines = [
            {
                "start": [0.0, float(index), 0.0],
                "end": [0.0, float(index) + 1.0, 0.0],
                "color": "#2563eb",
                "width": 3.5,
                "alpha": 0.72,
                "arrow": False,
            }
            for index in range(3)
        ]
        zero_length_arrows = [
            {
                "start": [0.0, 0.0, 0.0],
                "end": [0.0, 0.0, 0.0],
                "color": "#2563eb",
                "width": 3.5,
                "alpha": 0.72,
                "arrow": True,
            },
            {
                "start": [1.0, 1.0, 1.0],
                "end": [1.0 + 1e-12, 1.0, 1.0],
                "color": "#10b981",
                "width": 4.0,
                "alpha": 0.8,
                "arrow": True,
            },
        ]

        viewer.set_line_overlays([*host_arrows, muon_arrow, *plain_lines, *zero_length_arrows])

        # Three distinct non-empty style groups: host arrows (2 actors), muon arrow (2 actors),
        # plain lines (1 actor); zero-length overlays produce no actors.
        actors = viewer._pyvista_line_overlay_actors
        assert len(actors) == 5

        host_shaft_actor, host_cone_actor, muon_shaft_actor, muon_cone_actor, plain_line_actor = (
            actors
        )
        assert host_shaft_actor.mesh.n_lines == 40
        assert host_shaft_actor.mesh.n_points == 80
        # Among the atoms, so at half its width.
        assert host_shaft_actor.kwargs["line_width"] == pytest.approx(1.75)
        assert host_shaft_actor.kwargs["opacity"] == pytest.approx(0.72)
        assert host_shaft_actor.kwargs["render_lines_as_tubes"] is True

        unit_cone = pv.Cone(radius=1.0, height=1.0, resolution=20, capping=True)
        assert host_cone_actor.mesh.n_cells == 40 * unit_cone.n_cells
        assert host_cone_actor.mesh.n_points == 40 * unit_cone.n_points

        assert muon_shaft_actor.mesh.n_lines == 1
        assert muon_cone_actor.mesh.n_cells == unit_cone.n_cells
        # Verify batched cone vertices match PyVista's pv.Cone directly.
        expected_muon_cone = pv.Cone(
            center=(1.0, 1.0, 2.0 - 0.5 * 0.18),
            direction=(0.0, 0.0, 1.0),
            height=0.18,
            radius=max(0.06, 0.02 * 6.0),
            resolution=20,
            capping=True,
        )
        assert np.allclose(muon_cone_actor.mesh.points, expected_muon_cone.points, atol=1e-5)

        assert plain_line_actor.mesh.n_lines == 3
        assert plain_line_actor.mesh.n_points == 6

        # Clearing removes every batched actor cleanly from the plotter.
        viewer.set_line_overlays(None)
        assert viewer._pyvista_line_overlay_actors == []
        for actor in actors:
            assert actor not in viewer._canvas.plotter._actors

        # Only zero-length overlays add no actors.
        viewer.set_line_overlays(zero_length_arrows)
        assert viewer._pyvista_line_overlay_actors == []

    def test_selection_text_shows_structure_species_and_angstrom_unit(self, viewer) -> None:
        structure = host_structure(
            lattice=5.0,
            species=("Gd", "   ", "H:mu", "Fe:<i>site1</i>"),
            positions=(
                (0.0, 0.0, 0.0),
                (0.5, 0.5, 0.5),
                (0.25, 0.25, 0.25),
                (0.75, 0.25, 0.25),
            ),
        )
        viewer.set_structure(structure)

        viewer.select_atom(2)
        single_muon_text = viewer._selection_label.text()
        assert single_muon_text.startswith("Selected atom: #3 H:mu | ")
        assert "#3 X" not in single_muon_text
        assert single_muon_text.endswith(") Å")
        assert not single_muon_text.endswith(") A")
        assert viewer._selection_label.toolTip() == single_muon_text

        viewer.select_atom(0)
        single_host_text = viewer._selection_label.text()
        assert single_host_text.startswith("Selected atom: #1 Gd | ")
        assert single_host_text.endswith(") Å")

        # Blank species falls back to the ASE symbol through the public selection API.
        viewer.select_atom(1)
        blank_species_text = viewer._selection_label.text()
        assert blank_species_text.startswith("Selected atom: #2 X | ")
        assert blank_species_text.endswith(") Å")

        # Tag-like species labels stay literal in the label and are HTML-escaped in the tooltip.
        viewer.select_atom(3)
        tagged_text = viewer._selection_label.text()
        assert tagged_text.startswith("Selected atom: #4 Fe:<i>site1</i> | ")
        assert "&lt;i&gt;site1&lt;/i&gt;" in viewer._selection_label.toolTip()
        assert "<i>" not in viewer._selection_label.toolTip()

        viewer.select_atoms([0, 2])
        multi_text = viewer._selection_label.text()
        assert multi_text == "Selected atoms: 2 | #1 Gd, #3 H:mu"
        assert "#3 X" not in multi_text
        assert viewer._selection_label.toolTip() == multi_text

        viewer.select_atoms([2, 3])
        multi_tagged_text = viewer._selection_label.text()
        assert multi_tagged_text == "Selected atoms: 2 | #3 H:mu, #4 Fe:<i>site1</i>"
        assert "&lt;i&gt;site1&lt;/i&gt;" in viewer._selection_label.toolTip()
        assert "<i>" not in viewer._selection_label.toolTip()


# --- Point-overlay glyph shapes & in-place vertex translation -----------------


class TestViewerPointOverlays:
    def test_point_overlays_render_sphere_and_diamond_glyphs_and_clean_up(self, viewer) -> None:
        viewer.set_structure(cof2_host())
        atom_sphere_points = _points_per_sphere(viewer._pyvista_atom_actor.mesh, 6)

        viewer.set_point_overlays(
            [
                {
                    "positions": [[0.5, 0.5, 0.5]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.25],
                },
                {
                    "positions": [[1.0, 1.5, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.path_end,
                    "radii": [0.2],
                    "shape": "sphere",
                },
                {
                    "positions": [[2.0, 1.0, 0.5], [3.0, 2.5, 1.5]],
                    "colors": [
                        theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                        theme_module.STRUCTURE_OVERLAY_COLOURS.symmetry_axis,
                    ],
                    "radii": [0.3, 0.45],
                    "alpha": 0.85,
                    "shape": "diamond",
                },
            ]
        )

        assert len(viewer._pyvista_point_overlay_actors) == 3
        default_sphere, explicit_sphere, diamond = viewer._pyvista_point_overlay_actors

        for sphere_actor in (default_sphere, explicit_sphere):
            assert sphere_actor.mesh.n_points == atom_sphere_points
            assert sphere_actor.kwargs["smooth_shading"] is True
            assert sphere_actor.kwargs["render"] is False

        # Each diamond is a 6-vertex, 8-face manifold octahedron rendered flat-shaded.
        assert diamond.mesh.n_points == 12
        assert diamond.mesh.n_cells == 16
        assert diamond.mesh.is_manifold
        assert diamond.kwargs["smooth_shading"] is False
        assert diamond.kwargs["opacity"] == pytest.approx(0.85)
        assert diamond.kwargs["render"] is False
        assert diamond.kwargs["rgb"] is True
        assert diamond.kwargs["scalars"] == "atom_rgb"

        expected_centres = np.array([[2.0, 1.0, 0.5], [3.0, 2.5, 1.5]], dtype=float)
        assert np.allclose(_block_centres(diamond.mesh, 2), expected_centres)
        for index, (centre, radius) in enumerate(zip(expected_centres, (0.3, 0.45))):
            block = np.asarray(diamond.mesh.points, dtype=float)[index * 6 : (index + 1) * 6]
            assert np.allclose(np.linalg.norm(block - centre, axis=1), radius)
            assert np.allclose(block.min(axis=0), centre - radius)
            assert np.allclose(block.max(axis=0), centre + radius)

        # Clearing removes every actor and resets cached metadata.
        actors = list(viewer._pyvista_point_overlay_actors)
        viewer.set_point_overlays([])
        assert viewer._pyvista_point_overlay_actors == []
        assert viewer._pyvista_drawn_point_overlay_specs == []
        assert viewer._pyvista_point_overlay_resolution is None
        for actor in actors:
            assert actor not in viewer._canvas.plotter._actors

    def test_overlays_on_top_are_drawn_over_the_atoms_and_taken_off_with_them(self, viewer) -> None:
        viewer.set_structure(cof2_host())
        viewer.set_point_overlays(
            [
                {"positions": [[0.5, 0.5, 0.5]], "colors": "#ff0000", "on_top": True},
                {"positions": [[1.0, 1.0, 1.0]], "colors": "#00ff00"},
            ]
        )
        viewer.set_line_overlays(
            [{"start": [0.0, 0.0, 0.0], "end": [1.0, 0.0, 0.0], "arrow": True, "on_top": True}]
        )

        on_top, beneath = viewer._pyvista_point_overlay_actors
        raised = viewer._pyvista_on_top_actors
        assert any(actor is on_top for actor in raised)
        assert not any(actor is beneath for actor in raised)
        # The arrow's shaft and head both go over the atoms.
        assert all(
            any(actor is drawn for drawn in raised) for actor in viewer._pyvista_line_overlay_actors
        )
        assert len(viewer._pyvista_line_overlay_actors) == 2

        viewer.set_point_overlays(None)
        viewer.set_line_overlays(None)
        assert viewer._pyvista_on_top_actors == []

    def test_the_on_top_renderer_is_a_layer_above_the_scene_sharing_its_camera(
        self, viewer
    ) -> None:
        from types import SimpleNamespace

        from vtkmodules.vtkRenderingCore import vtkActor, vtkRenderer, vtkRenderWindow

        window = vtkRenderWindow()
        scene = vtkRenderer()
        window.AddRenderer(scene)
        plotter = SimpleNamespace(renderer=scene, render_window=window)
        actor = vtkActor()
        scene.AddActor(actor)

        viewer._raise_pyvista_actor(plotter, actor)

        renderer = viewer._pyvista_on_top_renderer
        viewer._triad.attach(plotter, viewer._pyvista_layers(plotter)[1])
        layers = sorted(drawn.GetLayer() for drawn in window.GetRenderers())
        assert layers == [scene.GetLayer(), renderer.GetLayer(), renderer.GetLayer() + 1]
        # A layer above the scene's starts from an empty depth buffer: nothing hides it.
        assert renderer.GetLayer() > scene.GetLayer()
        assert window.GetNumberOfLayers() > renderer.GetLayer()
        assert not renderer.GetPreserveDepthBuffer()
        assert not renderer.GetInteractive()
        assert renderer.GetActiveCamera() is scene.GetActiveCamera()
        assert renderer.GetActors().IsItemPresent(actor)
        assert not scene.GetActors().IsItemPresent(actor)

        viewer._lower_pyvista_actor(actor)
        assert not renderer.GetActors().IsItemPresent(actor)

    def test_the_axis_triad_turns_with_the_scene_and_keeps_its_corner_in_the_same_frame(
        self, qapp
    ) -> None:
        import pyvista as pv
        from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow

        window = vtkRenderWindow()
        window.SetSize(1600, 1000)
        scene = vtkRenderer()
        window.AddRenderer(scene)
        plotter = SimpleNamespace(
            renderer=scene, render_window=window, devicePixelRatioF=lambda: 2.0
        )
        triad = _AxisTriad()
        triad.attach(plotter, 1)
        triad.set_scene(pv, cell=np.diag([2.0, 3.0, 4.0]), light_direction=np.array([0, 0, 1.0]))
        (renderer,) = (drawn for drawn in window.GetRenderers() if drawn is not scene)
        # The hub, and a shaft, a head and a letter for each axis.
        assert renderer.GetViewProps().GetNumberOfItems() == 10
        assert not renderer.GetInteractive()

        camera = scene.GetActiveCamera()
        camera.SetFocalPoint(5.0, 5.0, 5.0)
        camera.SetPosition(25.0, 5.0, 5.0)
        camera.SetViewUp(0.0, 0.0, 1.0)
        # VTK sends this as it starts to draw the scene, before the triad's layer.
        scene.InvokeEvent("StartEvent")

        followed = renderer.GetActiveCamera()
        assert followed.GetDirectionOfProjection() == pytest.approx((-1.0, 0.0, 0.0))
        assert followed.GetViewUp() == pytest.approx((0.0, 0.0, 1.0))
        assert renderer.GetViewport() == pytest.approx((0.0, 0.0, 220 / 1600, 220 / 1000))

        # A small view gives it a share of its shorter side instead.
        window.SetSize(600, 300)
        scene.InvokeEvent("StartEvent")
        assert renderer.GetViewport() == pytest.approx((0.0, 0.0, 120 / 600, 120 / 300))

        triad.set_scene(pv, cell=None, light_direction=np.array([0, 0, 1.0]))
        assert renderer.GetViewProps().GetNumberOfItems() == 0
        triad.shutdown()
        assert not scene.HasObserver("StartEvent")

    @pytest.mark.parametrize(("samples", "supersampled"), [(0, True), (4, False)])
    def test_edges_are_supersampled_only_where_the_window_has_no_multisamples(
        self, qapp, samples, supersampled
    ) -> None:
        canvas = _PyVistaCanvas()
        plotter = Mock()
        plotter.render_window.GetMultiSamples.return_value = samples
        canvas._plotter = plotter
        canvas.draw_idle()
        canvas.draw_idle()

        smoothing = [call.enable_anti_aliasing("ssaa"), call.render()] if supersampled else []
        drawn = [c for c in plotter.mock_calls if not c[0].startswith("render_window")]
        assert drawn == [call.render(), *smoothing, call.render()]
        canvas.shutdown()

    @pytest.mark.parametrize("bad_shape", ["cube", "", "DIAMOND", 42])
    def test_point_overlays_reject_unknown_shape_without_corrupting_drawn_state(
        self, viewer, bad_shape
    ) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 2.0, 3.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                }
            ]
        )
        (original_actor,) = viewer._pyvista_point_overlay_actors
        original_specs = list(viewer._pyvista_drawn_point_overlay_specs)

        with pytest.raises(ValueError, match="Unsupported point overlay shape"):
            viewer.set_point_overlays(
                [
                    {
                        "positions": [[2.0, 2.0, 2.0]],
                        "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                        "shape": bad_shape,
                    }
                ]
            )

        assert viewer._pyvista_point_overlay_actors == [original_actor]
        assert viewer._pyvista_drawn_point_overlay_specs == original_specs
        assert np.allclose(_block_centres(original_actor.mesh, 1), [[1.0, 2.0, 3.0]])

    def test_point_overlays_translate_in_place_across_repeated_moves(
        self, viewer, monkeypatch
    ) -> None:
        viewer.set_structure(_magnetic_host())
        sphere_positions = np.array([[0.5, 0.5, 0.5], [1.5, 1.0, 0.5]], dtype=float)
        diamond_positions = np.array([[2.0, 2.0, 2.0]], dtype=float)

        viewer.set_point_overlays(
            [
                {
                    "positions": sphere_positions,
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.2, 0.3],
                    "alpha": 0.9,
                    "shape": "sphere",
                },
                {
                    "positions": diamond_positions,
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.35],
                    "alpha": 0.95,
                    "shape": "diamond",
                },
            ]
        )
        # Mutating caller-owned arrays afterwards must not taint cached specs.
        sphere_positions[0] = [99.0, 99.0, 99.0]
        diamond_positions[0] = [-99.0, -99.0, -99.0]

        actors = list(viewer._pyvista_point_overlay_actors)
        assert len(actors) == 2
        initial_actor_count = len(viewer._canvas.plotter._actors)
        renders = count_scene_renders(monkeypatch)
        counter = _RenderCounter(viewer, monkeypatch)

        moves = [
            (
                np.array([[0.75, 0.5, 0.5], [1.6, 1.25, 0.75]], dtype=float),
                np.array([[2.25, 2.1, 1.8]], dtype=float),
            ),
            (
                np.array([[1.2, 0.9, 0.6], [1.9, 1.5, 1.0]], dtype=float),
                np.array([[2.8, 2.4, 2.2]], dtype=float),
            ),
            (
                np.array([[0.25, 0.25, 0.25], [1.0, 1.0, 1.0]], dtype=float),
                np.array([[1.5, 1.5, 1.5]], dtype=float),
            ),
        ]
        for next_spheres, next_diamonds in moves:
            counter.reset()
            mtimes_before = [actor.mesh.GetMTime() for actor in actors]
            viewer.set_point_overlays(
                [
                    {
                        "positions": next_spheres,
                        "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                        "radii": [0.2, 0.3],
                        "alpha": 0.9,
                        "shape": "sphere",
                    },
                    {
                        "positions": next_diamonds,
                        "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                        "radii": [0.35],
                        "alpha": 0.95,
                        "shape": "diamond",
                    },
                ]
            )

            assert renders[viewer] == 0
            assert counter.add_mesh_render_flags == []
            assert counter.main == 1
            assert len(viewer._canvas.plotter._actors) == initial_actor_count
            assert len(viewer._pyvista_point_overlay_actors) == 2
            assert viewer._pyvista_point_overlay_actors[0] is actors[0]
            assert viewer._pyvista_point_overlay_actors[1] is actors[1]
            assert [actor.mesh.GetMTime() for actor in actors] > mtimes_before
            assert np.allclose(_block_centres(actors[0].mesh, 2), next_spheres, atol=1e-6)
            assert np.allclose(_block_centres(actors[1].mesh, 1), next_diamonds, atol=1e-12)
            diamond_pts = np.asarray(actors[1].mesh.points, dtype=float)
            assert np.allclose(diamond_pts.min(axis=0), next_diamonds[0] - 0.35, atol=1e-12)
            assert np.allclose(diamond_pts.max(axis=0), next_diamonds[0] + 0.35, atol=1e-12)

    @pytest.mark.parametrize(
        "changed_overlays",
        [
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3, 0.3],
                    "alpha": 0.9,
                    "shape": "diamond",
                },
                {
                    "positions": [[3.0, 3.0, 3.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.2],
                    "alpha": 0.9,
                    "shape": "sphere",
                },
            ],
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ],
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3, 0.3],
                    "alpha": 0.9,
                    "shape": "sphere",
                }
            ],
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3, 0.45],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ],
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3, 0.3],
                    "alpha": 0.5,
                    "shape": "diamond",
                }
            ],
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.3, 0.3],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ],
        ],
        ids=["overlay-count", "point-count", "shape", "radius", "alpha", "colour"],
    )
    def test_point_overlays_rebuild_when_topology_or_style_changes(
        self, viewer, monkeypatch, changed_overlays
    ) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3, 0.3],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ]
        )
        (original_actor,) = viewer._pyvista_point_overlay_actors
        counter = _RenderCounter(viewer, monkeypatch)

        viewer.set_point_overlays(changed_overlays)

        assert counter.add_mesh_render_flags
        assert all(flag is False for flag in counter.add_mesh_render_flags)
        assert original_actor not in viewer._canvas.plotter._actors
        assert len(viewer._pyvista_point_overlay_actors) == len(changed_overlays)
        assert all(actor is not original_actor for actor in viewer._pyvista_point_overlay_actors)

    def test_point_overlays_skip_non_finite_coordinates_and_keep_state_synced(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                }
            ]
        )
        (original_actor,) = viewer._pyvista_point_overlay_actors

        viewer.set_point_overlays(
            [
                {
                    "positions": [[np.nan, 1.0, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                },
                {
                    "positions": [[1.0, np.inf, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.3],
                },
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [np.nan],
                },
            ]
        )

        assert original_actor not in viewer._canvas.plotter._actors
        assert viewer._pyvista_point_overlay_actors == []
        assert viewer._pyvista_drawn_point_overlay_specs == []

        # A subsequent valid overlay rebuilds cleanly with no stale cache.
        viewer.set_point_overlays(
            [
                {
                    "positions": [[2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                }
            ]
        )
        assert len(viewer._pyvista_point_overlay_actors) == 1
        assert np.allclose(
            _block_centres(viewer._pyvista_point_overlay_actors[0].mesh, 1), [[2.0, 2.0, 2.0]]
        )

    def test_point_overlays_rebuild_on_small_style_step_without_cached_drift(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": [[0.5, 0.25, 0.75]],
                    "radii": [0.3],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ]
        )
        (first_actor,) = viewer._pyvista_point_overlay_actors

        # A radius change smaller than np.allclose's default tolerance must still rebuild
        # rather than overwriting the cached style without updating the mesh.
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": [[0.5, 0.25, 0.75]],
                    "radii": [0.3 + 1e-6],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ]
        )
        (second_actor,) = viewer._pyvista_point_overlay_actors
        assert second_actor is not first_actor
        pts = np.asarray(second_actor.mesh.points, dtype=float)
        assert np.allclose(np.linalg.norm(pts - [1.0, 1.0, 1.0], axis=1), 0.3 + 1e-6, atol=1e-12)

        # Likewise a tiny colour step rebuilds rather than drifting out of sync.
        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": [[0.5 + 1e-6, 0.25, 0.75]],
                    "radii": [0.3 + 1e-6],
                    "alpha": 0.9,
                    "shape": "diamond",
                }
            ]
        )
        (third_actor,) = viewer._pyvista_point_overlay_actors
        assert third_actor is not second_actor

    def test_diamond_point_overlays_do_not_coarsen_sphere_overlay_detail(self, viewer) -> None:
        viewer.set_structure(cof2_host())
        atom_sphere = _points_per_sphere(viewer._pyvista_atom_actor.mesh, 6)
        diamond_grid = np.stack(np.meshgrid(*[np.linspace(0.5, 3.0, 8)] * 3), axis=-1).reshape(
            -1, 3
        )

        viewer.set_point_overlays(
            [
                {
                    "positions": [[1.0, 1.0, 1.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.2],
                    "shape": "sphere",
                },
                {
                    "positions": diamond_grid,
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": np.full(len(diamond_grid), 0.12),
                    "shape": "diamond",
                },
            ]
        )

        sphere_actor, diamond_actor = viewer._pyvista_point_overlay_actors
        assert sphere_actor.mesh.n_points == atom_sphere
        assert diamond_actor.mesh.n_points == len(diamond_grid) * 6

    def test_stationary_point_overlay_skips_mesh_mutation_while_sibling_moves(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())
        viewer.set_point_overlays(
            [
                {
                    "positions": [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.2, 0.2],
                    "shape": "sphere",
                },
                {
                    "positions": [[2.0, 2.0, 2.0]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                },
            ]
        )
        stationary_actor, moving_actor = viewer._pyvista_point_overlay_actors
        stationary_mtime = stationary_actor.mesh.GetMTime()
        moving_mtime = moving_actor.mesh.GetMTime()

        viewer.set_point_overlays(
            [
                {
                    "positions": [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.muon,
                    "radii": [0.2, 0.2],
                    "shape": "sphere",
                },
                {
                    "positions": [[2.5, 2.25, 1.75]],
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": [0.3],
                    "shape": "diamond",
                },
            ]
        )

        assert viewer._pyvista_point_overlay_actors == [stationary_actor, moving_actor]
        assert stationary_actor.mesh.GetMTime() == stationary_mtime
        assert moving_actor.mesh.GetMTime() > moving_mtime
        assert np.allclose(_block_centres(moving_actor.mesh, 1), [[2.5, 2.25, 1.75]], atol=1e-12)

    def test_point_overlays_broadcast_numpy_scalar_radii_for_multiple_points(self, viewer) -> None:
        viewer.set_structure(_magnetic_host())
        positions = np.array([[0.5, 0.5, 0.5], [2.0, 1.5, 1.0]], dtype=float)
        radius = np.float32(0.3)

        viewer.set_point_overlays(
            [
                {
                    "positions": positions,
                    "colors": theme_module.STRUCTURE_OVERLAY_COLOURS.transition_state_marker,
                    "radii": radius,
                    "shape": "diamond",
                }
            ]
        )

        (actor,) = viewer._pyvista_point_overlay_actors
        assert actor.mesh.n_points == 12
        assert np.allclose(_block_centres(actor.mesh, 2), positions)
        for index, centre in enumerate(positions):
            block = np.asarray(actor.mesh.points, dtype=float)[index * 6 : (index + 1) * 6]
            assert np.allclose(np.linalg.norm(block - centre, axis=1), float(radius))

    def test_a_visible_width_fit_matches_the_rendered_camera_and_follows_the_canvas(
        self, qapp
    ) -> None:
        viewer = AtomicStructureViewer()
        viewer.resize(600, 400)
        viewer.show()
        viewer.set_structure(_magnetic_host(lattice=12.0))
        qapp.processEvents()

        def shown_width() -> float:
            camera = viewer._canvas.plotter.camera
            canvas = viewer._canvas
            return 2.0 * float(camera.parallel_scale) * canvas.width() / canvas.height()

        # A hop from x = 0 to 2 Å, with a saddle off to the side at x = 4 Å.
        viewer.frame_points(
            [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0)],
            padding_ang=0.5,
            look_across=(1.0, 0.0, 0.0),
            visible_width_ang=6.0,
            centre=(1.0, 0.0, 0.0),
        )
        qapp.processEvents()
        # The rendered view keeps the hop in the middle, widening only for the saddle:
        # 3 Å from the middle to the saddle and 0.5 Å beyond it, each side.
        assert viewer._canvas.plotter.camera.focal_point[0] == pytest.approx(1.0)
        assert shown_width() == pytest.approx(7.0)
        assert viewer.visible_extent_ang()[0] == pytest.approx(7.0)

        # The canvas changes shape: the fit follows it.
        viewer.resize(900, 400)
        QTest.qWait(20)
        assert shown_width() == pytest.approx(7.0)

        # Once the view is zoomed by hand, a resize leaves it alone.
        viewer._canvas.plotter.camera.parallel_scale = 1.0
        viewer.resize(500, 400)
        QTest.qWait(20)
        assert viewer._canvas.plotter.camera.parallel_scale == pytest.approx(1.0)
        viewer.close()
