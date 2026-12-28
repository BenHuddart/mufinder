"""Behavior tests for structural-relaxation analysis UI."""

from __future__ import annotations

import warnings
from uuid import UUID, uuid4

from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from matplotlib import colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, PathPatch
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
)

from mufinder.app import relaxation_analysis_widget as relaxation_analysis_widget_module
from mufinder.app import relaxation_clustering_dialog as relaxation_clustering_dialog_module
from mufinder.app import theme as theme_module
from mufinder.app import workflow_table_utils
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.displacement_analysis_dialog import DisplacementAnalysisDialog
from mufinder.app.export_dialogs import CASTEP_CELL_FORMAT, CIF_FORMAT
from mufinder.app.relaxation_analysis_widget import (
    RelaxationAnalysisJobDialog,
    RelaxationAnalysisWidget,
)
from mufinder.app.relaxation_clustering_dialog import (
    GRAPH_NODE_GID,
    _GRAPH_COMPONENT_GAP,
    RelaxationClusteringDialog,
    _graph_component_layout,
    _graph_edge_strip,
    pack_graph_components,
)
from mufinder.domain.models import Structure
from mufinder.science.relaxation_analysis import RelaxedMuonSite
from mufinder.services.analysis_workspaces import GroupingConfirmation, default_workspace_state
from mufinder.services.source_candidates import CompletedRelaxationAnalysisSource
from mufinder.services.structure_export import RelaxedStructureExport
from tests.support.qt import assert_tab_leaves_table, pump_until
from tests.support.structures import host_structure
from tests.support.viewer_camera import camera_direction, turn_and_zoom


def _relaxed_site(
    host: Structure, fractional: tuple[float, float, float], energy: float
) -> RelaxedMuonSite:
    return RelaxedMuonSite(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=fractional,
        cartesian_position_ang=(
            fractional[0] * host.lattice_vectors[0][0],
            fractional[1] * host.lattice_vectors[1][1],
            fractional[2] * host.lattice_vectors[2][2],
        ),
        total_energy_ev=energy,
    )


def test_relaxation_analysis_workspace_headers_show_wyckoff_assignments(qapp) -> None:
    host = Structure(
        id=uuid4(),
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    job_id = uuid4()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[job_id],
    )
    workspace["clustering"] = {
        "method": "connected",
        "connected_tolerance_ang": 0.25,
        "hierarchical_t": 0.3,
        "kmeans_k": 1,
        "wyckoff_match_tolerance_ang": 0.25,
        "tolerance_scan": [],
        "result": {
            "cluster_labels": [1],
            "clusters": [
                {
                    "cluster_index": 1,
                    "size": 1,
                    "representative_index": 0,
                    "representative_job_id": str(job_id),
                    "representative_fractional_position": [0.5, 0.0, 0.0],
                    "representative_cartesian_position_ang": [2.5, 0.0, 0.0],
                    "minimum_relative_energy_ev": 0.0,
                    "average_relative_energy_ev": 0.0,
                    "standard_deviation_ev": 0.0,
                    "member_indexes": [0],
                }
            ],
            "wyckoff_assignments": [
                {
                    "cluster_index": 1,
                    "match": {
                        "matched": True,
                        "label": "6b",
                        "fractional_position": [0.5, 0.0, 0.0],
                        "cartesian_position_ang": [2.5, 0.0, 0.0],
                        "multiplicity": 6,
                        "letter": "b",
                        "space_group_number": 229,
                        "space_group_symbol": "Im-3m",
                        "site_symmetry_symbol": "4/mm.m",
                        "max_distance_ang": 0.0,
                        "mean_distance_ang": 0.0,
                        "occupied": False,
                        "special": True,
                        "warnings": [],
                    },
                }
            ],
        },
    }
    source = CompletedRelaxationAnalysisSource(
        job_id=job_id,
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=(0.5, 0.0, 0.0),
        total_energy_ev=-10.0,
    )
    widget = RelaxationAnalysisWidget()

    widget.set_context(
        workspaces=[workspace],
        sources=[source],
        structures={host.id: host},
        host_structure=host,
        comparison_options=[],
    )

    table = widget.findChild(QTreeWidget)
    assert table is not None
    assert table.topLevelItem(0).text(0) == "Cluster 1: (0.5000, 0.0000, 0.0000) 6b"
    assert table.topLevelItem(0).isFirstColumnSpanned()
    assert table.topLevelItem(0).childCount() == 1

    tabs = widget.findChild(QTabWidget, "analysisWorkspaceTabs")
    assert tabs is not None
    splitter = widget.findChild(QSplitter, "analysisWorkspaceContentSplitter")
    assert splitter is not None
    widget.resize(1890, 1120)
    widget.show()
    for _ in range(4):
        qapp.processEvents()
    sizes = splitter.sizes()
    assert sum(sizes) > 0
    table_share = sizes[0] / sum(sizes)
    assert 0.45 <= table_share <= 0.55
    widget.shutdown()


def test_relaxation_analysis_add_dialog_shows_relative_energies(qapp) -> None:
    included_id = uuid4()
    lower_candidate_id = uuid4()
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=included_id,
            job_label="Included",
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=(0.1, 0.2, 0.3),
            total_energy_ev=-10.0,
        ),
        CompletedRelaxationAnalysisSource(
            job_id=lower_candidate_id,
            job_label="Lower candidate",
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=(0.4, 0.5, 0.6),
            total_energy_ev=-10.25,
        ),
    ]

    dialog = RelaxationAnalysisJobDialog(
        title="Add Structure to Analysis",
        sources=sources,
        excluded_job_ids={included_id},
        reference_job_ids={included_id},
    )

    assert (
        dialog._table.horizontalHeaderItem(dialog._ENERGY_COLUMN).text()
        == "ΔE vs workspace min (eV)"
    )
    assert dialog._table.item(0, dialog._ENERGY_COLUMN).text() == "0.00000"
    assert dialog._table.item(1, dialog._ENERGY_COLUMN).text() == "-0.25000"
    from PySide6.QtWidgets import QDialogButtonBox

    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons is not None
    ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None
    assert ok_button.text() == "Add structure"
    assert ok_button.isDefault() is True


def test_relaxation_clustering_dialog_close_shuts_down_viewer(qapp, monkeypatch) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[_relaxed_site(host, (0.49, 0.01, 0.0), -10.0)],
    )
    calls: list[str] = []

    def _shutdown() -> None:
        calls.append("shutdown")

    monkeypatch.setattr(dialog._viewer, "shutdown", _shutdown)

    dialog.close()
    qapp.processEvents()

    assert calls == ["shutdown"]


def test_relaxation_connected_graph_uses_paper_style_nodes_and_edges(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.9),
            _relaxed_site(host, (0.124, 0.100, 0.100), -9.8),
            _relaxed_site(host, (0.600, 0.600, 0.600), -9.7),
        ],
    )

    axis = dialog._graph_figure.axes[0]
    nodes = [patch for patch in axis.patches if patch.get_gid() == GRAPH_NODE_GID]
    fills = [
        patch
        for patch in axis.patches
        if isinstance(patch, Circle) and patch.get_gid() != GRAPH_NODE_GID
    ]
    node_labels = [patch for patch in axis.patches if isinstance(patch, PathPatch)]

    assert axis.get_title() == ""
    assert dialog._graph_figure.get_facecolor()[3] == 0.0
    assert axis.get_facecolor()[3] == 0.0
    assert len(nodes) == len(fills) == len(node_labels) == 4
    # Nodes share one radius, sized in data units so they scale with the canvas,
    # and a lighter fill inside leaves a thick coloured border ring.
    assert len({round(node.get_radius(), 9) for node in nodes}) == 1
    assert all(isinstance(node, Circle) for node in nodes)
    assert all(0.7 < fill.get_radius() / nodes[0].get_radius() < 0.9 for fill in fills)
    # Edges are filled strips in data units (so they thin with the nodes), one per
    # connected pair, and opaque for a sparse component like this one.
    result, _layouts = dialog._graph_layouts
    edge_count = int(np.triu(np.asarray(result.adjacency_matrix), k=1).sum())
    edge_collections = [
        collection for collection in axis.collections if isinstance(collection, PolyCollection)
    ]
    assert edge_count > 0
    assert sum(len(collection.get_paths()) for collection in edge_collections) == edge_count
    assert all(collection.get_alpha() in (None, 1.0) for collection in edge_collections)

    dialog.close()


def test_relaxation_tolerance_scan_plot_uses_convergence_style(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.9),
        ],
    )

    axis = dialog._scan_figure.axes[0]

    assert dialog._scan_figure.get_facecolor() != axis.get_facecolor()
    assert all(spine.get_visible() for spine in axis.spines.values())
    assert any(line.get_visible() for line in axis.get_xgridlines())
    assert axis.lines[0].get_color() == theme_module.categorical_colour(0)

    dialog.close()


def test_relaxation_clustering_regroup_keeps_the_view(qapp) -> None:
    host = host_structure()
    dialog = RelaxationClusteringDialog(
        workspace={"name": "Workspace"},
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.200, 0.100, 0.100), -9.9),
        ],
    )
    try:
        dialog.show()
        viewer = dialog._viewer
        direction = turn_and_zoom(viewer)
        camera = viewer._canvas.plotter.camera
        zoomed = camera.parallel_scale
        actor = viewer._pyvista_atom_actor
        colours = viewer._point_overlay_specs[0].colors.tolist()

        dialog._tolerance_input.setValue(5.0)
        dialog._tolerance_input.editingFinished.emit()
        dialog._flush_pending_refresh()

        assert viewer._point_overlay_specs[0].colors.tolist() != colours
        assert viewer._pyvista_atom_actor is actor  # the host was not rebuilt
        assert camera_direction(viewer) == pytest.approx(direction, abs=1e-6)
        assert camera.parallel_scale == pytest.approx(zoomed)
    finally:
        dialog.close()


def test_relaxation_tolerance_scan_does_not_shrink_summary_headers(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.9),
            _relaxed_site(host, (0.500, 0.500, 0.500), -9.8),
        ],
    )
    header = dialog._summary_table.horizontalHeader()
    before = [header.sectionSize(column) for column in range(dialog._summary_table.columnCount())]

    dialog._scan_tolerances()
    assert dialog._scan_thread is not None
    assert dialog._scan_thread.wait(5000)
    assert pump_until(lambda: dialog._scan_thread is None, timeout=5.0)

    after = [header.sectionSize(column) for column in range(dialog._summary_table.columnCount())]
    assert after[0] >= before[0]
    assert after[2] >= before[2]
    assert after[3] >= before[3]
    assert after[4] >= before[4]
    assert after[5] >= before[5]

    dialog.close()


def test_displacement_plot_uses_transparent_surround_species_colours_and_boxed_legend(qapp) -> None:
    comparison_id = uuid4()
    relaxed_id = uuid4()
    comparison = Structure(
        id=comparison_id,
        label="Host",
        lattice_vectors=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        species=["Fe", "O"],
        fractional_positions=[[0.2, 0.5, 0.5], [0.4, 0.5, 0.5]],
    )
    relaxed = Structure(
        id=relaxed_id,
        label="Relaxed",
        lattice_vectors=comparison.lattice_vectors,
        species=["Fe", "O", "H:mu"],
        fractional_positions=[[0.22, 0.5, 0.5], [0.41, 0.5, 0.5], [0.0, 0.5, 0.5]],
    )
    site = RelaxedMuonSite(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=relaxed_id,
        site_id=None,
        folded_fractional_position=(0.0, 0.5, 0.5),
        cartesian_position_ang=(0.0, 5.0, 5.0),
        total_energy_ev=-10.0,
    )

    dialog = DisplacementAnalysisDialog(
        workspace_name="Relaxation analysis",
        sites=[site],
        structures_by_id={comparison_id: comparison, relaxed_id: relaxed},
        comparison_options=[(comparison_id, "Host", False)],
    )

    axis = dialog._figure.axes[0]
    legend = axis.get_legend()
    fe_collection = next(
        collection for collection in axis.collections if collection.get_label() == "Fe"
    )

    assert dialog._figure.get_facecolor()[3] == 0.0
    assert axis.get_xlabel() == "Distance from muon (Å)"
    assert axis.get_ylabel() == "Radial displacement (Å)"
    assert legend is not None
    assert legend.get_frame().get_visible()
    assert legend.get_bbox_to_anchor().x0 > axis.bbox.x1
    assert mcolors.to_hex(fe_collection.get_facecolors()[0]) == mcolors.to_hex(
        jmol_colors[atomic_numbers["Fe"]]
    )

    dialog.close()


def test_displacement_view_does_not_overlay_second_muon_when_relaxed_structure_contains_one(
    qapp,
) -> None:
    comparison_id = uuid4()
    relaxed_id = uuid4()
    comparison = Structure(
        id=comparison_id,
        label="Host",
        lattice_vectors=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        species=["Cu", "Cu"],
        fractional_positions=[[0.2, 0.5, 0.5], [0.4, 0.5, 0.5]],
    )
    relaxed = Structure(
        id=relaxed_id,
        label="Relaxed",
        lattice_vectors=comparison.lattice_vectors,
        species=["H:mu", "Cu", "Cu"],
        fractional_positions=[[0.0, 0.5, 0.5], [0.22, 0.5, 0.5], [0.41, 0.5, 0.5]],
    )
    site = RelaxedMuonSite(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=relaxed_id,
        site_id=None,
        folded_fractional_position=(0.0, 0.5, 0.5),
        cartesian_position_ang=(0.0, 5.0, 5.0),
        total_energy_ev=-10.0,
    )

    dialog = DisplacementAnalysisDialog(
        workspace_name="Relaxation analysis",
        sites=[site],
        structures_by_id={comparison_id: comparison, relaxed_id: relaxed},
        comparison_options=[(comparison_id, "Host", False)],
    )

    assert len(dialog._viewer._point_overlay_specs) == 1
    assert dialog._viewer._point_overlay_specs[0].positions.shape == (2, 3)
    expected_numbers = np.asarray([atomic_numbers["Cu"], atomic_numbers["Cu"]], dtype=int)
    expected_radii = np.clip(0.9 * covalent_radii[expected_numbers], 0.2, 1.15)
    expected_colors = np.asarray(jmol_colors[expected_numbers], dtype=float)
    assert np.allclose(dialog._viewer._point_overlay_specs[0].radii, expected_radii)
    assert np.allclose(dialog._viewer._point_overlay_specs[0].colors, expected_colors)

    # Photo mode gets them as atoms of the structure before it relaxed, not as markers.
    scene = dialog._viewer.photo_scene()
    assert [(source.kind, source.id, len(source.atoms)) for source in scene.sources] == [
        ("structure", str(relaxed_id), 3),
        ("undistorted", str(comparison_id), 2),
    ]
    atoms = scene.atoms
    assert [atom.key.name for atom in atoms] == [
        "#1 Muon",
        "#2 Cu",
        "#3 Cu",
        "#2 Cu, undistorted",
        "#3 Cu, undistorted",
    ]
    assert [atom.partner for atom in atoms[3:]] == ["#2 Cu", "#3 Cu"]
    assert [atom.moved for atom in atoms[3:]] == pytest.approx([0.2, 0.1])
    assert np.allclose([atom.position for atom in atoms[3:]], [[2.0, 5.0, 5.0], [4.0, 5.0, 5.0]])
    assert np.allclose([atom.color for atom in atoms[3:]], expected_colors)

    dialog.close()


def test_relaxation_analysis_widget_opens_displacements_without_clustering(
    qapp, monkeypatch
) -> None:
    host = host_structure()
    relaxed_id = uuid4()
    source = CompletedRelaxationAnalysisSource(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=relaxed_id,
        site_id=None,
        folded_fractional_position=(0.0, 0.5, 0.5),
        total_energy_ev=-10.0,
    )
    relaxed = Structure(
        id=relaxed_id,
        label="Relaxed",
        lattice_vectors=host.lattice_vectors,
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.02, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.5, 0.5]],
    )
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[source.job_id],
    )

    opened: dict[str, object] = {}

    class _FakeDialog:
        def __init__(
            self,
            *,
            workspace_name,
            sites,
            structures_by_id,
            comparison_options,
            default_comparison_id=None,
            parent=None,
        ):
            opened["workspace_name"] = workspace_name
            opened["site_count"] = len(sites)
            opened["comparison_options"] = list(comparison_options)
            opened["default_comparison_id"] = default_comparison_id

        def exec(self):
            opened["shown"] = True
            return 0

    widget = RelaxationAnalysisWidget()
    pristine_id = uuid4()
    widget.set_context(
        workspaces=[workspace],
        sources=[source],
        structures={host.id: host, relaxed_id: relaxed},
        host_structure=host,
        comparison_options=[(host.id, "Host", False), (pristine_id, "Pristine", False)],
        default_comparison_id=pristine_id,
    )
    monkeypatch.setattr(
        "mufinder.app.relaxation_analysis_widget.DisplacementAnalysisDialog", _FakeDialog
    )

    widget._open_displacements(str(workspace["id"]))

    assert opened["workspace_name"] == "Relaxation analysis"
    assert opened["site_count"] == 1
    assert opened["comparison_options"] == [
        (host.id, "Host", False),
        (pristine_id, "Pristine", False),
    ]
    assert opened["default_comparison_id"] == pristine_id
    assert opened["shown"] is True

    widget.close()


def test_relaxation_analysis_export_cif_writes_all_relaxed_sites(
    qapp, tmp_path, monkeypatch
) -> None:
    host = host_structure()
    source_a = CompletedRelaxationAnalysisSource(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=(0.1, 0.1, 0.1),
        total_energy_ev=-10.0,
    )
    source_b = CompletedRelaxationAnalysisSource(
        job_id=uuid4(),
        job_label="Site B",
        charge_state="positive_muon",
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=(0.2, 0.2, 0.2),
        total_energy_ev=-9.5,
    )
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[source_a.job_id, source_b.job_id],
    )
    # No clustering applied: this exercises the un-clustered path, since the
    # export must include every relaxed site, not only cluster representatives.
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[source_a, source_b],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        output_path = tmp_path / "sites.cif"
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
            lambda *args, **kwargs: (str(output_path), "CIF files (*.cif)"),
        )
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QMessageBox.information",
            lambda *args, **kwargs: None,
        )

        widget._export_workspace_cif(str(workspace["id"]))

        assert output_path.read_bytes().isascii()
        text = output_path.read_text(encoding="ascii")
        assert "Si  Si1" in text
        assert "Si  Si2" in text
        assert "H   Mu1" in text
        assert "H   Mu2" in text
    finally:
        widget.close()


def test_relaxation_analysis_export_cif_warns_when_site_coincides_with_host_atom(
    qapp, tmp_path, monkeypatch
) -> None:
    host = host_structure()
    # Coincides exactly with the host's first Si atom at (0, 0, 0).
    source = CompletedRelaxationAnalysisSource(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=(0.0, 0.0, 0.0),
        total_energy_ev=-10.0,
    )
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[source.job_id],
    )
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[source],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        output_path = tmp_path / "sites.cif"
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
            lambda *args, **kwargs: (str(output_path), "CIF files (*.cif)"),
        )
        warned: list[str] = []
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QMessageBox.warning",
            lambda _parent, title, message: warned.append(f"{title}: {message}"),
        )

        widget._export_workspace_cif(str(workspace["id"]))

        assert output_path.exists()
        assert len(warned) == 1
        assert warned[0].startswith("Muon sites coincide with host atoms: ")
        assert "Mu1" in warned[0]
    finally:
        widget.close()


def test_relaxation_analysis_export_cif_reports_when_workspace_empty(qapp, monkeypatch) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        informed: list[str] = []
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QMessageBox.information",
            lambda _parent, title, message: informed.append(message),
        )
        called = []
        monkeypatch.setattr(
            "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
            lambda *args, **kwargs: called.append(True) or ("", ""),
        )

        widget._export_workspace_cif(str(workspace["id"]))

        assert informed
        assert called == []
    finally:
        widget.close()


def test_relaxation_clustering_dialog_show_does_not_warn_about_collapsed_layout(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[_relaxed_site(host, (0.49, 0.01, 0.0), -10.0)],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dialog.show()
        qapp.processEvents()

    collapsed_layout_warnings = [
        warning
        for warning in caught
        if "constrained_layout not applied because axes sizes collapsed to zero"
        in str(warning.message)
    ]
    assert collapsed_layout_warnings == []

    dialog.close()


def test_relaxation_clustering_dialog_switches_to_hierarchical_when_shown(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.9),
            _relaxed_site(host, (0.500, 0.500, 0.500), -9.8),
            _relaxed_site(host, (0.520, 0.500, 0.500), -9.7),
        ],
    )
    dialog.show()
    qapp.processEvents()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("hier"))
        for _ in range(3):
            qapp.processEvents()

    collapsed_layout_warnings = [
        warning
        for warning in caught
        if "constrained_layout not applied because axes sizes collapsed to zero"
        in str(warning.message)
    ]
    assert collapsed_layout_warnings == []
    assert not dialog._hier_toolbar.isHidden()
    assert dialog._left_figure.axes

    dialog.close()


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_relaxation_dendrogram_links_carry_the_viewer_cluster_colours(qapp, mode) -> None:
    theme_module.apply_theme(qapp, mode)
    host = host_structure()
    dialog = _clustering_dialog(
        host,
        [
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.99),
            _relaxed_site(host, (0.300, 0.300, 0.300), -9.5),
            _relaxed_site(host, (0.312, 0.300, 0.300), -9.49),
            _relaxed_site(host, (0.480, 0.100, 0.400), -9.0),
        ],
    )
    overlays = []
    dialog._viewer.set_point_overlays = overlays.append
    try:
        dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("hier"))
        dialog._hierarchical_input.setValue(0.2)
        dialog._flush_pending_refresh()

        labels = dialog._current_labels
        assert len(set(labels)) == 3
        viewer_colours = dict(zip(labels, overlays[-1][0]["colors"]))
        # The single-site cluster has no link of its own to colour.
        cluster_colours = {
            label: colour for label, colour in viewer_colours.items() if labels.count(label) > 1
        }
        assert len(set(cluster_colours.values())) == 2

        below_cut, above_cut = [], []
        for collection in dialog._left_figure.axes[0].collections:
            colour = mcolors.to_hex(collection.get_color()[0])
            for segment in collection.get_segments():
                (above_cut if segment[:, 1].max() > 0.2 else below_cut).append(colour)

        assert set(below_cut) == {mcolors.to_hex(c) for c in cluster_colours.values()}
        reference = mcolors.to_hex(theme_module.plot_series_colours().reference)
        assert set(above_cut) == {reference}
    finally:
        dialog.close()
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_relaxation_dendrogram_colours_a_same_site_group_as_one_cluster(qapp) -> None:
    """Relaxations the physical floors call one site share a cluster at every cut."""

    host = host_structure()
    dialog = _clustering_dialog(
        host,
        [
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.1000001, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.400, 0.400, 0.300), -9.0),
        ],
    )
    overlays = []
    dialog._viewer.set_point_overlays = overlays.append
    try:
        dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("hier"))
        dialog._hierarchical_input.setValue(0.01)
        dialog._flush_pending_refresh()

        labels = dialog._current_labels
        assert labels[0] == labels[1] != labels[2]
        colours = {
            mcolors.to_hex(collection.get_color()[0])
            for collection in dialog._left_figure.axes[0].collections
        }
        reference = mcolors.to_hex(theme_module.plot_series_colours().reference)
        assert colours == {mcolors.to_hex(overlays[-1][0]["colors"][0]), reference}
    finally:
        dialog.close()


def test_relaxation_clustering_dialog_shows_only_active_method_controls(qapp) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[_relaxed_site(host, (0.49, 0.01, 0.0), -10.0)],
    )

    assert dialog._tolerance_label.text() == "Distance tolerance (Å)"
    assert dialog._wyckoff_tolerance_label.text() == "Wyckoff tolerance (Å)"
    # The scan button shares the scan plot's corner overlay with its pop-out button.
    scan_panel = dialog._scan_frame.parentWidget()
    assert scan_panel.objectName() == "connectedToleranceScanPanel"
    assert isinstance(scan_panel, QFrame)
    assert dialog._scan_frame.isAncestorOf(dialog._scan_button)
    assert not dialog._tolerance_label.isHidden()
    assert not dialog._tolerance_input.isHidden()
    assert dialog._hierarchical_label.isHidden()
    assert dialog._hierarchical_input.isHidden()
    assert dialog._kmeans_label.isHidden()
    assert dialog._kmeans_spin.isHidden()

    dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("hier"))
    qapp.processEvents()

    assert dialog._tolerance_label.isHidden()
    assert not dialog._hierarchical_label.isHidden()
    assert not dialog._hierarchical_input.isHidden()
    assert not dialog._hier_toolbar.isHidden()
    assert dialog._kmeans_label.isHidden()

    dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("kmeans"))
    qapp.processEvents()

    assert not dialog._kmeans_label.isHidden()
    assert not dialog._kmeans_spin.isHidden()
    assert dialog._hier_toolbar.isHidden()
    assert dialog._hierarchical_label.isHidden()

    dialog.close()


def _square_components(count: int, *, nodes: int = 1, first_node: int = 0) -> list:
    """Return ``count`` components of ``nodes`` nodes each, numbered from ``first_node``."""

    components = []
    for index in range(count):
        members = list(range(first_node + index * nodes, first_node + (index + 1) * nodes))
        points = np.array([[1.5 * offset, 0.0] for offset in range(nodes)], dtype=float)
        components.append(_graph_component_layout(members, points))
    return components


def _rows(positions: dict[int, tuple[float, float]], components) -> list[list[int]]:
    """Group component indexes by the row (y) their first node sits on, top row first."""

    by_row: dict[float, list[int]] = {}
    for index, component in enumerate(components):
        by_row.setdefault(round(positions[component.members[0]][1], 6), []).append(index)
    return [by_row[y] for y in sorted(by_row, reverse=True)]


def test_pack_graph_components_matches_rows_to_the_target_shape() -> None:
    components = _square_components(6)

    wide = _rows(pack_graph_components(components, 6.0), components)
    landscape = _rows(pack_graph_components(components, 1.6), components)
    tall = _rows(pack_graph_components(components, 0.2), components)

    assert wide == [[0, 1, 2, 3, 4, 5]]
    assert landscape == [[0, 1, 2], [3, 4, 5]]
    assert tall == [[0], [1], [2], [3], [4], [5]]


def test_pack_graph_components_keeps_component_order_and_shape() -> None:
    components = _square_components(5, nodes=3)
    positions = pack_graph_components(components, 1.0)

    # Reading the rows top to bottom, left to right, gives the components in order.
    reading_order = [
        index
        for row in _rows(positions, components)
        for index in sorted(row, key=lambda item: positions[components[item].members[0]][0])
    ]
    assert reading_order == list(range(5))
    for component in components:
        placed = np.array([positions[member] for member in component.members])
        # Each component is only translated, never rotated or rescaled.
        assert np.allclose(placed - placed[0], component.points - component.points[0])


def test_pack_graph_components_never_overlaps_components() -> None:
    components = _square_components(4, nodes=2) + _square_components(3, nodes=4, first_node=8)
    for target_aspect in (0.3, 1.0, 1.6, 4.0):
        positions = pack_graph_components(components, target_aspect)
        boxes = []
        for component in components:
            placed = np.array([positions[member] for member in component.members])
            centre = 0.5 * (placed.min(axis=0) + placed.max(axis=0))
            half = 0.5 * np.array([component.width, component.height])
            boxes.append((centre - half, centre + half))
        for first in range(len(boxes)):
            for second in range(first + 1, len(boxes)):
                (low_a, high_a), (low_b, high_b) = boxes[first], boxes[second]
                separated = (
                    high_a[0] + _GRAPH_COMPONENT_GAP <= low_b[0] + 1e-9
                    or high_b[0] + _GRAPH_COMPONENT_GAP <= low_a[0] + 1e-9
                    or high_a[1] + _GRAPH_COMPONENT_GAP <= low_b[1] + 1e-9
                    or high_b[1] + _GRAPH_COMPONENT_GAP <= low_a[1] + 1e-9
                )
                assert separated, (
                    f"components {first} and {second} overlap at aspect {target_aspect}"
                )


def test_pack_graph_components_draws_larger_than_one_row_or_one_column() -> None:
    components = _square_components(3, nodes=4) + _square_components(4, first_node=12)
    target_aspect = 1.4

    def drawn_scale(positions: dict[int, tuple[float, float]]) -> float:
        points = np.array(list(positions.values()))
        span = points.max(axis=0) - points.min(axis=0) + 0.9
        return min(target_aspect / span[0], 1.0 / span[1])

    chosen = drawn_scale(pack_graph_components(components, target_aspect))
    one_row = drawn_scale(pack_graph_components(components, 1e6))
    one_column = drawn_scale(pack_graph_components(components, 1e-6))
    assert chosen >= one_row and chosen >= one_column
    assert chosen > 1.2 * min(one_row, one_column)


def test_graph_edge_strip_is_a_rectangle_of_the_requested_width() -> None:
    strip = _graph_edge_strip((0.0, 0.0), (3.0, 4.0), 0.1)

    assert strip.shape == (4, 2)
    assert np.isclose(np.linalg.norm(strip[0] - strip[3]), 0.2)
    assert np.isclose(np.linalg.norm(strip[0] - strip[1]), 5.0)


def test_relaxation_connected_graph_makes_dense_component_edges_thin_and_translucent(qapp) -> None:
    host = host_structure()
    # Eight sites within 0.25 A of each other: every pair is connected (28 edges).
    sites = [
        _relaxed_site(
            host,
            (0.100 + 0.008 * (index % 4), 0.100 + 0.008 * (index // 4), 0.100),
            -10.0 + 0.01 * index,
        )
        for index in range(8)
    ]
    # A separate connected pair, at a general position so no symmetry image of it
    # falls near the dense cluster in this body-centred host.
    sites.extend(
        [
            _relaxed_site(host, (0.300, 0.050, 0.400), -9.0),
            _relaxed_site(host, (0.340, 0.050, 0.400), -9.0),
        ]
    )
    dialog = RelaxationClusteringDialog(
        workspace={"name": "Workspace"},
        host_structure=host,
        sites=sites,
    )

    axis = dialog._graph_figure.axes[0]
    edge_collections = sorted(
        (collection for collection in axis.collections if isinstance(collection, PolyCollection)),
        key=lambda collection: len(collection.get_paths()),
    )
    sparse, dense = edge_collections

    def strip_width(collection) -> float:
        corners = collection.get_paths()[0].vertices
        return float(np.linalg.norm(corners[0] - corners[3]))

    assert len(dense.get_paths()) == 28
    assert len(sparse.get_paths()) == 1
    assert 0.0 < dense.get_alpha() < 1.0
    assert sparse.get_alpha() in (None, 1.0)
    assert strip_width(dense) < strip_width(sparse)
    dialog.close()


def _two_site_export_widget(monkeypatch):
    """A workspace with two relaxed sites, an export provider and recorded export calls."""

    host = host_structure()
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=uuid4(),
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=position,
            total_energy_ev=energy,
        )
        for label, position, energy in (
            ("Site A", (0.1, 0.1, 0.1), -10.0),
            ("Site B", (0.2, 0.2, 0.2), -9.5),
        )
    ]
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[source.job_id for source in sources],
    )
    widget = RelaxationAnalysisWidget()
    widget.set_context(
        workspaces=[workspace],
        sources=sources,
        structures={host.id: host},
        host_structure=host,
        comparison_options=[],
    )
    exports = {
        source.job_id: RelaxedStructureExport(None, f"export of {source.job_label}")
        for source in sources
    }
    widget.set_relaxed_structure_export_provider(exports.__getitem__)
    calls: dict[str, list] = {"single": [], "folder": []}
    monkeypatch.setattr(
        relaxation_analysis_widget_module,
        "export_relaxed_structure",
        lambda _parent, export, fmt: calls["single"].append((export, fmt)),
    )
    monkeypatch.setattr(
        relaxation_analysis_widget_module,
        "export_relaxed_structures_to_folder",
        lambda _parent, items, fmt: calls["folder"].append((list(items), fmt)),
    )
    return widget, workspace, sources, exports, calls


def _site_items(widget: RelaxationAnalysisWidget) -> list:
    table = widget._workspace_tabs.currentWidget().findChild(QTreeWidget)
    return [table.topLevelItem(row) for row in range(table.topLevelItemCount())]


def test_relaxation_analysis_export_relaxed_saves_the_one_selected_site(qapp, monkeypatch) -> None:
    widget, workspace, sources, exports, calls = _two_site_export_widget(monkeypatch)
    try:
        _site_items(widget)[1].setSelected(True)
        button = widget.findChild(QPushButton, "analysisExportRelaxedButton")
        assert button is not None and button.text() == "Export relaxed structures"
        entries = {action.text(): action for action in button.menu().actions()}
        assert list(entries) == ["CIF (.cif)…", "CASTEP cell (.cell)…"]

        entries["CASTEP cell (.cell)…"].trigger()

        assert calls == {
            "single": [(exports[sources[1].job_id], CASTEP_CELL_FORMAT)],
            "folder": [],
        }
    finally:
        widget.close()


def test_relaxation_analysis_export_relaxed_without_selection_exports_every_site_to_a_folder(
    qapp, monkeypatch
) -> None:
    widget, workspace, sources, exports, calls = _two_site_export_widget(monkeypatch)
    try:
        widget._export_relaxed_structures(str(workspace["id"]), CIF_FORMAT)

        assert calls["single"] == []
        assert calls["folder"] == [([exports[source.job_id] for source in sources], CIF_FORMAT)]
    finally:
        widget.close()


def test_relaxation_analysis_export_relaxed_with_several_selected_exports_those_to_a_folder(
    qapp, monkeypatch
) -> None:
    widget, workspace, sources, exports, calls = _two_site_export_widget(monkeypatch)
    try:
        for item in _site_items(widget):
            item.setSelected(True)

        widget._export_relaxed_structures(str(workspace["id"]), CIF_FORMAT)

        assert calls["folder"] == [([exports[source.job_id] for source in sources], CIF_FORMAT)]
    finally:
        widget.close()


def test_relaxation_analysis_export_relaxed_on_empty_workspace_says_so(qapp, monkeypatch) -> None:
    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        informed: list[str] = []
        monkeypatch.setattr(
            "mufinder.app.relaxation_analysis_widget.QMessageBox.information",
            lambda _parent, title, _message: informed.append(title),
        )

        widget._export_relaxed_structures(str(workspace["id"]), CIF_FORMAT)

        assert informed == ["Nothing to export"]
    finally:
        widget.close()


def _three_workspace_widget() -> tuple[RelaxationAnalysisWidget, list[dict]]:
    host = host_structure()
    workspaces = [
        default_workspace_state(
            name=name,
            charge_state="positive_muon",
            host_structure_id=host.id,
            job_ids=[uuid4()],
        )
        for name in ("First", "Second", "Third")
    ]
    widget = RelaxationAnalysisWidget()
    widget.set_context(
        workspaces=workspaces,
        sources=[],
        structures={host.id: host},
        host_structure=host,
        comparison_options=[],
    )
    return widget, workspaces


def _tab_viewers(widget: RelaxationAnalysisWidget) -> list[int]:
    return [
        len(widget._workspace_tabs.widget(index).findChildren(AtomicStructureViewer))
        for index in range(widget._workspace_tabs.count())
    ]


def test_relaxation_analysis_builds_only_the_current_tab_viewer(qapp) -> None:
    widget, _workspaces = _three_workspace_widget()
    try:
        assert _tab_viewers(widget) == [1, 0, 0]

        widget._workspace_tabs.setCurrentIndex(2)

        assert _tab_viewers(widget) == [1, 0, 1]
    finally:
        widget.shutdown()
        widget.deleteLater()


def _set_workspaces(
    widget: RelaxationAnalysisWidget,
    workspaces: list[dict],
    *,
    sources: list | None = None,
    host: Structure | None = None,
) -> None:
    widget.set_context(
        workspaces=workspaces,
        sources=sources or [],
        structures=dict(widget._structures_by_id),
        host_structure=host or widget._host_structure,
        comparison_options=[],
    )


def test_relaxation_analysis_unchanged_context_keeps_every_tab(qapp, monkeypatch) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        pages = [widget._workspace_tabs.widget(index) for index in range(3)]
        viewer = pages[0].findChild(AtomicStructureViewer)
        monkeypatch.setattr(widget, "_rebuild_tabs", lambda *_: pytest.fail("rebuilt every tab"))
        monkeypatch.setattr(
            widget, "_populate_workspace_table", lambda *_: pytest.fail("refilled a table")
        )

        _set_workspaces(widget, [dict(workspace) for workspace in workspaces])

        assert [widget._workspace_tabs.widget(index) for index in range(3)] == pages
        assert pages[0].findChild(AtomicStructureViewer) is viewer
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_unchanged_context_still_opens_the_named_workspace(qapp) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        widget.set_context(
            workspaces=workspaces,
            sources=[],
            structures=dict(widget._structures_by_id),
            host_structure=widget._host_structure,
            comparison_options=[],
            current_workspace_id=str(workspaces[2]["id"]),
        )

        assert widget.current_workspace_id() == str(workspaces[2]["id"])
        assert _tab_viewers(widget) == [1, 0, 1]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_new_workspace_adds_one_tab_and_one_viewer(qapp) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        pages = [widget._workspace_tabs.widget(index) for index in range(3)]
        added = default_workspace_state(
            name="Fourth",
            charge_state="positive_muon",
            host_structure_id=widget._host_structure.id,
            job_ids=[uuid4()],
        )

        widget.set_context(
            workspaces=[*workspaces, added],
            sources=[],
            structures=dict(widget._structures_by_id),
            host_structure=widget._host_structure,
            comparison_options=[],
            current_workspace_id=str(added["id"]),
        )

        assert [widget._workspace_tabs.widget(index) for index in range(3)] == pages
        assert widget._workspace_tabs.tabText(3) == "Fourth"
        assert widget.current_workspace_id() == str(added["id"])
        assert _tab_viewers(widget) == [1, 0, 0, 1]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_removed_workspace_shuts_down_its_viewer(qapp, monkeypatch) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        old_viewer = widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer)
        kept = widget._workspace_tabs.widget(1)
        shut_down: list[object] = []
        monkeypatch.setattr(old_viewer, "shutdown", lambda: shut_down.append(old_viewer))

        _set_workspaces(widget, workspaces[1:])

        assert shut_down == [old_viewer]
        assert widget._workspace_tabs.count() == 2
        assert widget._workspace_tabs.widget(0) is kept
        # The tab that became current builds its viewer.
        assert _tab_viewers(widget) == [1, 0]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_reordered_workspaces_move_their_tabs(qapp) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        pages = [widget._workspace_tabs.widget(index) for index in range(3)]

        _set_workspaces(widget, [workspaces[2], workspaces[0], workspaces[1]])

        assert [widget._workspace_tabs.widget(index) for index in range(3)] == [
            pages[2],
            pages[0],
            pages[1],
        ]
        assert [widget._workspace_tabs.tabText(index) for index in range(3)] == [
            "Third",
            "First",
            "Second",
        ]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_changed_workspace_refills_its_tab_in_place(qapp) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        page = widget._workspace_tabs.widget(0)
        viewer = page.findChild(AtomicStructureViewer)
        changed = dict(workspaces[0], name="Renamed elsewhere", show_shifted_positions=True)

        _set_workspaces(widget, [changed, *workspaces[1:]])

        assert widget._workspace_tabs.widget(0) is page
        assert page.findChild(AtomicStructureViewer) is viewer
        assert widget._workspace_tabs.tabText(0) == "Renamed elsewhere"
        assert page.findChild(QLineEdit).text() == "Renamed elsewhere"
        assert page.findChild(QCheckBox, "analysisShowShiftedCheckBox").isChecked()
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_new_completed_relaxation_refills_the_existing_tab(
    qapp, monkeypatch
) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        page = widget._workspace_tabs.widget(0)
        viewer = page.findChild(AtomicStructureViewer)
        overlays: list[list] = []
        monkeypatch.setattr(viewer, "set_point_overlays", overlays.append)
        source = CompletedRelaxationAnalysisSource(
            job_id=UUID(workspaces[0]["job_ids"][0]),
            job_label="Site A",
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=(0.25, 0.25, 0.25),
            total_energy_ev=-10.0,
        )

        _set_workspaces(widget, workspaces, sources=[source])

        assert widget._workspace_tabs.widget(0) is page
        assert page.findChild(QTreeWidget).topLevelItemCount() == 1
        assert len(overlays) == 1 and len(overlays[0][0]["positions"]) == 1
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_host_change_rebuilds_and_shuts_down_the_viewers(
    qapp, monkeypatch
) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        old_viewer = widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer)
        shut_down: list[object] = []
        monkeypatch.setattr(old_viewer, "shutdown", lambda: shut_down.append(old_viewer))

        _set_workspaces(widget, workspaces, host=host_structure())

        assert shut_down == [old_viewer]
        assert widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer) is not old_viewer
        assert _tab_viewers(widget) == [1, 0, 0]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_rename_relabels_the_tab_without_rebuilding(qapp, monkeypatch) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        viewer = widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer)
        monkeypatch.setattr(
            widget, "_rebuild_tabs", lambda: pytest.fail("rename rebuilt every tab")
        )
        emitted: list[list] = []
        widget.state_changed.connect(emitted.append)

        widget._rename_workspace(str(workspaces[0]["id"]), "Renamed")

        assert widget._workspace_tabs.tabText(0) == "Renamed"
        assert widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer) is viewer
        assert emitted[-1][0]["name"] == "Renamed"

        widget._rename_workspace(str(workspaces[1]["id"]), "   ")

        assert widget._workspace_tabs.tabText(1) == "Relaxation analysis"
        assert widget._workspace_tabs.widget(1).findChild(QLineEdit).text() == (
            "Relaxation analysis"
        )
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_show_shifted_updates_the_tab_in_place(qapp, monkeypatch) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        viewer = widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer)
        overlays: list[object] = []
        monkeypatch.setattr(viewer, "set_point_overlays", overlays.append)
        monkeypatch.setattr(
            widget, "_rebuild_tabs", lambda: pytest.fail("show shifted rebuilt every tab")
        )

        widget._set_show_shifted(str(workspaces[0]["id"]), True)

        assert widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer) is viewer
        assert len(overlays) == 1
        assert widget._workspaces[0]["show_shifted_positions"] is True
        # A tab whose viewer is not built yet keeps the edit for when it is.
        widget._set_show_shifted(str(workspaces[2]["id"]), True)
        assert _tab_viewers(widget) == [1, 0, 0]
        widget._workspace_tabs.setCurrentIndex(2)
        assert _tab_viewers(widget) == [1, 0, 1]
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_added_structures_and_clustering_update_the_tab_in_place(
    qapp, monkeypatch
) -> None:
    host = host_structure()
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=uuid4(),
            job_label=f"Site {name}",
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=position,
            total_energy_ev=-10.0,
        )
        for name, position in (("A", (0.0, 0.5, 0.5)), ("B", (0.5, 0.0, 0.5)))
    ]
    workspace = default_workspace_state(
        name="Analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[sources[0].job_id],
    )
    widget = RelaxationAnalysisWidget()
    widget.set_context(
        workspaces=[workspace],
        sources=sources,
        structures={host.id: host},
        host_structure=host,
        comparison_options=[],
    )
    try:
        page = widget._workspace_tabs.widget(0)
        viewer = page.findChild(AtomicStructureViewer)
        overlays: list[list] = []
        monkeypatch.setattr(viewer, "set_point_overlays", overlays.append)
        monkeypatch.setattr(widget, "_rebuild_tabs", lambda *_: pytest.fail("rebuilt every tab"))
        table = page.findChild(QTreeWidget)
        workspace_id = str(workspace["id"])

        widget.add_job_ids_to_workspace(workspace_id, [sources[1].job_id])

        # The workspace is not grouped, and adding a relaxation does not group it.
        assert table.topLevelItemCount() == 2
        assert widget._workspaces[0]["clustering"]["result"] is None
        assert len(overlays[-1][0]["positions"]) == 2

        widget._apply_clustering(workspace_id, {"result": {"cluster_labels": [1, 2]}})

        assert [table.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole) for row in range(2)] == [
            1,
            2,
        ]
        assert page.findChild(AtomicStructureViewer) is viewer
        assert len(overlays) == 2
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_relaxation_analysis_edit_to_the_host_geometry_rebuilds_the_tabs(qapp) -> None:
    widget, workspaces = _three_workspace_widget()
    try:
        old_viewer = widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer)
        host = widget._host_structure
        # The same host object takes a new cell, as a refreshed relaxed host does.
        host.lattice_vectors = [[value * 1.01 for value in row] for row in host.lattice_vectors]

        _set_workspaces(widget, workspaces, host=host)

        assert widget._workspace_tabs.widget(0).findChild(AtomicStructureViewer) is not old_viewer
    finally:
        widget.shutdown()
        widget.deleteLater()


def _plot_canvas_rect(dialog, artist_bbox, canvas):
    """``artist_bbox`` (display pixels, origin bottom left) as a rectangle in ``dialog``."""

    from PySide6.QtCore import QPoint, QRect

    ratio = canvas.device_pixel_ratio
    height = canvas.figure.bbox.height
    top_left = canvas.mapTo(
        dialog, QPoint(int(artist_bbox.x0 / ratio), int((height - artist_bbox.y1) / ratio))
    )
    return QRect(
        top_left.x(), top_left.y(), int(artist_bbox.width / ratio), int(artist_bbox.height / ratio)
    )


def test_displacement_legend_stays_clear_of_the_pop_out_button(qapp) -> None:
    comparison_id = uuid4()
    relaxed_id = uuid4()
    comparison = Structure(
        id=comparison_id,
        label="Host",
        lattice_vectors=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        species=["Co", "F"],
        fractional_positions=[[0.2, 0.5, 0.5], [0.4, 0.5, 0.5]],
    )
    relaxed = Structure(
        id=relaxed_id,
        label="Relaxed",
        lattice_vectors=comparison.lattice_vectors,
        species=["Co", "F", "H:mu"],
        fractional_positions=[[0.22, 0.5, 0.5], [0.41, 0.5, 0.5], [0.0, 0.5, 0.5]],
    )
    site = RelaxedMuonSite(
        job_id=uuid4(),
        job_label="Site A",
        charge_state="positive_muon",
        structure_id=relaxed_id,
        site_id=None,
        folded_fractional_position=(0.0, 0.5, 0.5),
        cartesian_position_ang=(0.0, 5.0, 5.0),
        total_energy_ev=-10.0,
    )
    dialog = DisplacementAnalysisDialog(
        workspace_name="Relaxation analysis",
        sites=[site],
        structures_by_id={comparison_id: comparison, relaxed_id: relaxed},
        comparison_options=[(comparison_id, "Host", False)],
    )
    try:
        dialog.resize(1180, 720)
        dialog.show()
        qapp.processEvents()
        canvas = dialog._canvas
        canvas.draw()
        legend = dialog._figure.axes[0].get_legend()
        legend_rect = _plot_canvas_rect(dialog, legend.get_window_extent(), canvas)
        button = dialog._plot_frame.pop_out_button
        button_rect = button.rect().translated(button.mapTo(dialog, button.rect().topLeft()))

        assert legend_rect.isValid()
        assert not legend_rect.intersects(button_rect)
    finally:
        dialog.close()


def test_displacement_dialog_opens_on_the_default_comparison(qapp) -> None:
    host = host_structure()
    pristine = host_structure(label="Pristine")
    relaxed_id = uuid4()
    relaxed = Structure(
        id=relaxed_id,
        label="Relaxed",
        lattice_vectors=host.lattice_vectors,
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.02, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.5, 0.5]],
    )
    site = _relaxed_site(host, (0.0, 0.5, 0.5), -10.0)
    site = RelaxedMuonSite(
        **{**{f: getattr(site, f) for f in site.__dataclass_fields__}, "structure_id": relaxed_id}
    )

    dialog = DisplacementAnalysisDialog(
        workspace_name="Relaxation analysis",
        sites=[site],
        structures_by_id={host.id: host, pristine.id: pristine, relaxed_id: relaxed},
        comparison_options=[(host.id, "Host", False), (pristine.id, "Pristine", False)],
        default_comparison_id=pristine.id,
    )
    try:
        assert dialog._comparison_combo.currentText() == "Pristine"
        assert dialog._selected_comparison() is pristine
    finally:
        dialog.close()


def _clustering_dialog(host, sites):
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    return RelaxationClusteringDialog(workspace=workspace, host_structure=host, sites=sites)


def test_clustering_dialog_regroups_once_edits_pause_and_applies_what_the_controls_show(
    qapp,
) -> None:
    host = host_structure()
    sites = [
        _relaxed_site(host, (0.10, 0.10, 0.10), -10.0),
        _relaxed_site(host, (0.112, 0.10, 0.10), -9.9),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.8),
    ]
    dialog = _clustering_dialog(host, sites)
    applied: list[dict] = []
    dialog.clustering_applied.connect(applied.append)
    try:
        labels_before = dialog._current_labels
        dialog._tolerance_input.setValue(5.0)
        dialog._tolerance_input.editingFinished.emit()
        dialog._tolerance_input.editingFinished.emit()

        # The edit waits for the pause; nothing has regrouped yet.
        assert dialog._refresh_timer.isActive()
        assert dialog._current_labels == labels_before

        dialog._apply()

        assert not dialog._refresh_timer.isActive()
        assert applied[-1]["connected_tolerance_ang"] == 5.0
        assert applied[-1]["result"]["cluster_labels"] == [1, 1, 1]
        assert applied[-1]["grouping"]["connected_tolerance_ang"] == 5.0
    finally:
        dialog.close()


_PINNED_APPLY = GroupingConfirmation(
    title="Apply grouping",
    text="Apply this grouping to 'Relaxation analysis'?",
    detail="Its positive muon sites are pinned to the Muon Sites summary.",
    accept_label="Apply grouping",
)


def _pinned_clustering_dialog(host):
    sites = [
        _relaxed_site(host, (0.10, 0.10, 0.10), -10.0),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.8),
    ]
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    return RelaxationClusteringDialog(
        workspace=workspace, host_structure=host, sites=sites, apply_confirmation=_PINNED_APPLY
    )


def test_applying_to_a_pinned_analysis_asks_and_cancel_keeps_the_dialog_open(
    qapp, answered_choices
) -> None:
    dialog = _pinned_clustering_dialog(host_structure())
    applied: list[dict] = []
    dialog.clustering_applied.connect(applied.append)
    try:
        dialog.show()
        dialog._tolerance_input.setValue(5.0)

        dialog._apply_button.click()

        (prompt,) = answered_choices
        assert prompt["title"] == "Apply grouping"
        assert prompt["text"] == "Apply this grouping to 'Relaxation analysis'?"
        assert prompt["detail"] == _PINNED_APPLY.detail
        assert prompt["choices"] == [("apply", "Apply grouping"), ("cancel", "Cancel")]
        assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")
        assert applied == []
        assert dialog.isVisible()
        assert dialog._tolerance_input.value() == 5.0
    finally:
        dialog.close()


def test_applying_to_a_pinned_analysis_applies_once_confirmed(qapp, monkeypatch) -> None:
    dialog = _pinned_clustering_dialog(host_structure())
    applied: list[dict] = []
    dialog.clustering_applied.connect(applied.append)
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "apply")
    try:
        dialog.show()
        dialog._apply_button.click()

        assert len(applied) == 1
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert not dialog.isVisible()
    finally:
        dialog.close()


def test_applying_to_an_unpinned_analysis_does_not_ask(qapp, answered_choices) -> None:
    host = host_structure()
    dialog = _clustering_dialog(
        host,
        [_relaxed_site(host, (0.10, 0.10, 0.10), -10.0)],
    )
    applied: list[dict] = []
    dialog.clustering_applied.connect(applied.append)
    try:
        dialog.show()
        dialog._apply_button.click()

        assert answered_choices == []
        assert len(applied) == 1
    finally:
        dialog.close()


def test_a_failed_tolerance_scan_is_reported_and_the_button_works_again(qapp, monkeypatch) -> None:
    host = host_structure()
    sites = [
        _relaxed_site(host, (0.10, 0.10, 0.10), -10.0),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.8),
    ]
    dialog = _clustering_dialog(host, sites)
    warnings_shown: list[str] = []

    def broken(*_args, **_kwargs):
        raise ArithmeticError("singular cell")

    monkeypatch.setattr(
        relaxation_clustering_dialog_module, "scan_connected_component_tolerances", broken
    )
    monkeypatch.setattr(
        relaxation_clustering_dialog_module.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings_shown.append(text),
    )
    try:
        dialog._scan_tolerances()
        assert dialog._scan_thread is not None
        assert dialog._scan_thread.wait(5000)
        assert pump_until(lambda: dialog._scan_thread is None, timeout=5.0)

        assert warnings_shown == ["singular cell"]
        assert dialog._scan_button.isEnabled()
        assert dialog._scan_thread is None
    finally:
        dialog.close()


def test_clustering_dialog_scans_tolerances_on_a_worker(qapp) -> None:
    host = host_structure()
    sites = [
        _relaxed_site(host, (0.10, 0.10, 0.10), -10.0),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.8),
    ]
    dialog = _clustering_dialog(host, sites)
    try:
        dialog._scan_tolerances()

        assert not dialog._scan_button.isEnabled()
        assert dialog._scan_button.text() == "Scanning…"
        assert dialog._scan_thread is not None
        assert dialog._scan_thread.wait(5000)
        assert pump_until(lambda: dialog._scan_thread is None, timeout=5.0)

        assert dialog._scan_thread is None
        assert dialog._scan_button.isEnabled()
        assert dialog._scan_button.text() == "Scan tolerances"
        assert len(dialog._tolerance_scan) >= 51
    finally:
        dialog.close()


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("soprano") is None,
    reason="soprano optional dependency not installed",
)
def test_clustering_dialog_says_when_k_means_used_fewer_clusters(qapp) -> None:
    host = host_structure()
    sites = [
        _relaxed_site(host, (0.5, 0.25, 0.0), -10.0),
        _relaxed_site(host, (0.5, 0.25, 1e-7), -10.0),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.5),
    ]
    dialog = _clustering_dialog(host, sites)
    applied: list[dict] = []
    dialog.clustering_applied.connect(applied.append)
    try:
        dialog._method_combo.setCurrentIndex(dialog._method_combo.findData("kmeans"))
        dialog._kmeans_spin.setValue(3)
        dialog._refresh()

        assert len(set(dialog._current_labels)) == 2
        assert not dialog._kmeans_note.isHidden()
        assert "used 2 clusters" in dialog._kmeans_note.text()

        dialog._apply()

        assert applied[-1]["kmeans_k"] == 3
        assert applied[-1]["grouping"]["kmeans_k"] == 2
    finally:
        dialog.close()


def test_closing_the_clustering_dialog_mid_scan_drops_the_late_result(qapp) -> None:
    host = host_structure()
    sites = [
        _relaxed_site(host, (0.10, 0.10, 0.10), -10.0),
        _relaxed_site(host, (0.25, 0.25, 0.25), -9.8),
    ]
    dialog = _clustering_dialog(host, sites)
    before = dialog._tolerance_scan
    dialog._scan_tolerances()
    thread = dialog._scan_thread

    dialog.reject()
    assert thread is not None
    assert thread.isFinished()
    assert pump_until(lambda: dialog._scan_thread is None, timeout=5.0)

    assert dialog._tolerance_scan == before
    assert not dialog._refresh_timer.isActive()


def test_tab_leaves_the_add_dialogs_and_the_clustering_summarys_tables(qapp) -> None:
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=uuid4(),
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=position,
            total_energy_ev=energy,
        )
        for label, position, energy in (
            ("One", (0.1, 0.2, 0.3), -10.0),
            ("Two", (0.4, 0.5, 0.6), -10.25),
        )
    ]
    add_dialog = RelaxationAnalysisJobDialog(
        title="Add Structure to Analysis",
        sources=sources,
        excluded_job_ids=set(),
        reference_job_ids=set(),
    )
    host = host_structure()
    clustering = RelaxationClusteringDialog(
        workspace=default_workspace_state(
            name="Relaxation analysis",
            charge_state="positive_muon",
            host_structure_id=host.id,
            job_ids=[],
        ),
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.500, 0.500, 0.500), -9.8),
        ],
    )
    try:
        assert_tab_leaves_table(add_dialog._table)
        assert_tab_leaves_table(clustering._summary_table)
    finally:
        add_dialog.close()
        clustering.close()


def test_tab_reaches_the_graph_pop_out_before_scan_tolerances_once_connected_is_chosen(
    qapp,
) -> None:
    """Choosing Connected Components shows Scan Tolerances under the graph's pop-out.

    The scan itself is not run: the button and both pop-outs are there without it.

    Tab reaches the upper plot's pop-out first, then the scan plot's controls.
    """

    from PySide6.QtCore import Qt as QtKeys

    from tests.support.keyboard import describe
    from tests.support.qt import open_and_take_focus, press_key

    host = host_structure()
    workspace = default_workspace_state(
        name="Relaxation analysis",
        charge_state="positive_muon",
        host_structure_id=host.id,
        job_ids=[],
    )
    dialog = RelaxationClusteringDialog(
        workspace=workspace,
        host_structure=host,
        sites=[
            _relaxed_site(host, (0.100, 0.100, 0.100), -10.0),
            _relaxed_site(host, (0.112, 0.100, 0.100), -9.9),
            _relaxed_site(host, (0.500, 0.500, 0.500), -9.8),
        ],
    )
    dialog._method_combo.setCurrentIndex(dialog._method_combo.findText("Hierarchical"))
    open_and_take_focus(dialog)
    try:
        dialog._method_combo.setCurrentIndex(dialog._method_combo.findText("Connected Components"))
        qapp.processEvents()
        dialog._method_combo.setFocus()
        qapp.processEvents()

        names = [describe(press_key(QtKeys.Key.Key_Tab)) for _ in range(60)]
        graph_pop_out = names.index("QToolButton('Open Connected components in a separate window')")
        scan_index = names.index("QPushButton('Scan tolerances')")

        assert graph_pop_out < scan_index
        assert (
            names.index("QToolButton('Open Tolerance scan in a separate window')") == scan_index + 1
        )
    finally:
        dialog.close()


def test_relaxation_analysis_tree_foregrounds_follow_theme_preserving_selection_and_expansion(
    restore_app_theme,
) -> None:
    qapp = restore_app_theme
    host = host_structure()
    job_a1, job_a2 = uuid4(), uuid4()
    job_b1, job_b2 = uuid4(), uuid4()

    def _clustered_workspace(name: str, first: UUID, second: UUID) -> dict[str, object]:
        workspace = default_workspace_state(
            name=name,
            charge_state="positive_muon",
            host_structure_id=host.id,
            job_ids=[first, second],
        )
        workspace["show_shifted_positions"] = True
        workspace["clustering"] = {
            "method": "connected",
            "connected_tolerance_ang": 0.25,
            "hierarchical_t": 0.3,
            "kmeans_k": 1,
            "wyckoff_match_tolerance_ang": 0.25,
            "tolerance_scan": [],
            "result": {
                "cluster_labels": [1, 1],
                "clusters": [
                    {
                        "cluster_index": 1,
                        "size": 2,
                        "representative_index": 0,
                        "representative_job_id": str(first),
                        "representative_fractional_position": [0.5, 0.0, 0.0],
                        "representative_cartesian_position_ang": [2.5, 0.0, 0.0],
                        "minimum_relative_energy_ev": 0.0,
                        "average_relative_energy_ev": 0.05,
                        "standard_deviation_ev": 0.05,
                        "member_indexes": [0, 1],
                    }
                ],
                "wyckoff_assignments": [],
            },
        }
        return workspace

    def _source(job_id: UUID, label: str, frac: tuple[float, float, float], energy: float):
        return CompletedRelaxationAnalysisSource(
            job_id=job_id,
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=frac,
            total_energy_ev=energy,
        )

    ws_a = _clustered_workspace("Workspace A", job_a1, job_a2)
    ws_b = _clustered_workspace("Workspace B", job_b1, job_b2)
    sources = [
        _source(job_a1, "Site A1", (0.5, 0.0, 0.0), -10.0),
        _source(job_a2, "Site A2", (0.0, 0.5, 0.0), -9.9),
        _source(job_b1, "Site B1", (0.5, 0.0, 0.0), -10.0),
        _source(job_b2, "Site B2", (0.0, 0.5, 0.0), -9.9),
    ]

    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    qapp.processEvents()
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[ws_a, ws_b],
            sources=sources,
            structures={},
            host_structure=host,
            comparison_options=[],
            current_workspace_id=str(ws_a["id"]),
        )
        qapp.processEvents()

        assert widget._workspace_tabs.count() == 2
        assert widget._workspace_tabs.currentIndex() == 0

        active_tree = widget._workspace_tabs.widget(0).findChild(QTreeWidget)
        inactive_tree = widget._workspace_tabs.widget(1).findChild(QTreeWidget)
        assert active_tree is not None and inactive_tree is not None

        active_cluster = active_tree.topLevelItem(0)
        assert active_cluster is not None and active_cluster.childCount() == 2
        selected_site = active_cluster.child(1)
        active_tree.setCurrentItem(selected_site)
        selected_site.setSelected(True)
        active_cluster.setExpanded(False)

        for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
            theme_module.apply_theme(qapp, mode)
            qapp.processEvents()

            expected_cluster = theme_module.status_brush("running").color().name()
            expected_shifted = theme_module.status_brush("submitting").color().name()

            for tree in (active_tree, inactive_tree):
                cluster = tree.topLevelItem(0)
                assert cluster is not None and cluster.childCount() == 2
                unshifted_row = cluster.child(0)
                shifted_row = cluster.child(1)

                assert (
                    unshifted_row.foreground(widget._CLUSTER_COLUMN).color().name()
                    == expected_cluster
                )
                assert (
                    shifted_row.foreground(widget._CLUSTER_COLUMN).color().name()
                    == expected_cluster
                )
                for col in (widget._FX_COLUMN, widget._FY_COLUMN, widget._FZ_COLUMN):
                    assert shifted_row.foreground(col).color().name() == expected_shifted
                    assert unshifted_row.foreground(col).style() == Qt.BrushStyle.NoBrush

            assert active_tree.currentItem() is selected_site
            assert selected_site.isSelected() is True
            assert active_cluster.isExpanded() is False
            assert widget._workspace_tabs.currentIndex() == 0
    finally:
        widget.shutdown()
        widget.close()


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_add_dialog_checkbox_cell_shows_focus_on_indicator_without_sliver(
    designed_text_scale, restore_app_theme, mode: str
) -> None:
    """Cell (0, 0) paints no focus sliver beside the checkbox while keeping indicator focus on Ctrl+Down."""

    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

    qapp = designed_text_scale
    theme_module.apply_theme(qapp, mode)
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=uuid4(),
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=pos,
            total_energy_ev=energy,
        )
        for label, pos, energy in (
            ("mu_site_1", (0.25, 0.25, 0.25), -100.5),
            ("mu_site_2", (0.50, 0.50, 0.50), -100.2),
        )
    ]
    dialog = RelaxationAnalysisJobDialog(
        title="Add completed relaxations",
        sources=sources,
    )
    try:
        dialog.show()
        qapp.processEvents()
        table = dialog._table
        index0 = table.model().index(0, dialog._CHECK_COLUMN)
        cell0_rect = table.visualRect(index0)
        image0 = table.viewport().grab(cell0_rect).toImage()
        palette = theme_module.current_palette()
        surface = QColor(palette.bg_surface)
        accent = QColor(palette.accent)

        # The empty strip to the right of the checkbox indicator has no focus sliver.
        strip_left = max(0, image0.width() - 8)
        for y in range(2, max(2, image0.height() - 2)):
            for x in range(strip_left, image0.width() - 1):
                color = image0.pixelColor(x, y)
                assert abs(color.red() - surface.red()) <= 8
                assert abs(color.green() - surface.green()) <= 8
                assert abs(color.blue() - surface.blue()) <= 8

        # Move focus with Ctrl+Down without changing selection: row 1's indicator gets focus cue.
        table.setFocus()
        qapp.processEvents()
        QTest.keyClick(table, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert table.currentRow() == 1
        assert table.selectedIndexes() == []

        index1 = table.model().index(1, dialog._CHECK_COLUMN)
        cell1_rect = table.visualRect(index1)
        image1 = table.viewport().grab(cell1_rect).toImage()
        opt = QStyleOptionViewItem()
        opt.initFrom(table)
        opt.rect = cell1_rect
        opt.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        opt.checkState = Qt.CheckState.Unchecked
        indicator = table.style().subElementRect(
            QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, table
        )
        local_ind = indicator.translated(-cell1_rect.topLeft())
        ring_box = local_ind.adjusted(-2, -2, 2, 2)
        accent_pixels = 0
        for y in range(max(0, ring_box.top()), min(image1.height(), ring_box.bottom() + 1)):
            for x in range(max(0, ring_box.left()), min(image1.width(), ring_box.right() + 1)):
                color = image1.pixelColor(x, y)
                if (
                    abs(color.red() - accent.red()) <= 25
                    and abs(color.green() - accent.green()) <= 25
                    and abs(color.blue() - accent.blue()) <= 25
                ):
                    accent_pixels += 1
        assert accent_pixels >= 20

        # Empty strip to the right of row 1's checkbox still stays clean.
        alt_surface = QColor(palette.bg_surface_alt)
        for y in range(2, max(2, image1.height() - 2)):
            for x in range(strip_left, image1.width() - 1):
                color = image1.pixelColor(x, y)
                assert abs(color.red() - alt_surface.red()) <= 8
                assert abs(color.green() - alt_surface.green()) <= 8
                assert abs(color.blue() - alt_surface.blue()) <= 8

        # Space toggles the focused row (row 1).
        QTest.keyClick(table, Qt.Key.Key_Space)
        qapp.processEvents()
        assert table.item(1, dialog._CHECK_COLUMN).checkState() == Qt.CheckState.Checked
        assert table.item(0, dialog._CHECK_COLUMN).checkState() == Qt.CheckState.Unchecked
    finally:
        dialog.close()
