"""Behaviour tests for deleting a structural-relaxation analysis workspace."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton, QTreeWidget

from mufinder.app import workflow_table_utils
from mufinder.app.main_window import MainWindow
from mufinder.app.relaxation_analysis_widget import RelaxationAnalysisWidget
from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.models import Structure
from mufinder.services.analysis_workspaces import (
    analysis_workspaces,
    default_workspace_state,
    set_analysis_workspaces,
)
from mufinder.services.muon_sites_summary import (
    muon_sites_summary_snapshots,
    store_muon_sites_summary_snapshot,
)
from mufinder.services.project_summary import relaxation_analysis_complete
from mufinder.services.source_candidates import CompletedRelaxationAnalysisSource
from tests.support.main_window import select_route, window_with_host
from tests.support.muon_sites import ClusterSpec, clustered_workspace, with_one_cluster
from tests.support.structures import host_structure


def _workspace(
    host: Structure, name: str, *, charge_state: str = POSITIVE_MUON_CHARGE_STATE
) -> dict:
    return default_workspace_state(
        name=name,
        charge_state=charge_state,
        host_structure_id=host.id,
        job_ids=[uuid4()],
    )


def _snapshot(workspace: dict, host: Structure) -> dict:
    return {
        "charge_state": workspace["charge_state"],
        "workspace_id": workspace["id"],
        "workspace_name": workspace["name"],
        "host_structure_id": str(host.id),
    }


_window_with_host = partial(window_with_host, filename="analysis.mufinder", name="Analysis Doc")


def test_delete_button_emits_workspace_id(qapp) -> None:
    host = host_structure()
    workspace = _workspace(host, "Preliminary analysis")
    widget = RelaxationAnalysisWidget()
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[],
            structures={},
            host_structure=host,
            comparison_options=[],
        )
        captured: list[str] = []
        widget.delete_requested.connect(captured.append)
        button = widget.findChild(QPushButton, "analysisWorkspaceDeleteButton")
        assert button is not None
        button.click()
        assert captured == [str(workspace["id"])]
    finally:
        widget.deleteLater()


def test_delete_removes_only_the_chosen_workspace_and_persists(
    qapp, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window, service, doc, host = _window_with_host(tmp_path)
    try:
        stale = _workspace(host, "Preliminary analysis")
        kept = _workspace(host, "Full analysis")
        set_analysis_workspaces(window._document, [stale, kept])
        window._refresh_relaxation_analysis_context()
        window._refresh_navigator()
        window._set_active_route("muon_analysis")

        window._analysis_workspaces_controller.delete_workspace(str(stale["id"]))

        assert [w["id"] for w in analysis_workspaces(window._document)] == [kept["id"]]
        assert window._relaxation_analysis_view._workspace_tabs.count() == 1
        prompt = confirmed_destructive_actions[-1]
        assert prompt["text"] == "Delete analysis 'Preliminary analysis'?"
        assert prompt["accept_label"] == "Delete"
        assert "relaxations it uses are kept" in prompt["detail"]
        assert "pin" not in prompt["detail"]
        reloaded = service.load_project(doc.project_root)
        assert [w["id"] for w in analysis_workspaces(reloaded)] == [kept["id"]]
    finally:
        window.close()


def test_declining_the_confirmation_keeps_the_workspace(qapp, tmp_path: Path, monkeypatch) -> None:
    window, _service, _doc, host = _window_with_host(tmp_path)
    try:
        workspace = _workspace(host, "Preliminary analysis")
        set_analysis_workspaces(window._document, [workspace])
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

        window._analysis_workspaces_controller.delete_workspace(str(workspace["id"]))

        assert [w["id"] for w in analysis_workspaces(window._document)] == [workspace["id"]]
    finally:
        window.close()


def test_delete_removes_a_summary_pin_taken_from_the_workspace(
    qapp, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window, _service, doc, host = _window_with_host(tmp_path)
    try:
        stale = with_one_cluster(_workspace(host, "Preliminary analysis"))
        other = with_one_cluster(
            _workspace(host, "Muonium analysis", charge_state=MUONIUM_CHARGE_STATE)
        )
        set_analysis_workspaces(window._document, [stale, other])
        store_muon_sites_summary_snapshot(doc, POSITIVE_MUON_CHARGE_STATE, _snapshot(stale, host))
        store_muon_sites_summary_snapshot(doc, MUONIUM_CHARGE_STATE, _snapshot(other, host))

        window._analysis_workspaces_controller.delete_workspace(str(stale["id"]))

        snapshots = muon_sites_summary_snapshots(doc)
        assert POSITIVE_MUON_CHARGE_STATE not in snapshots
        assert snapshots[MUONIUM_CHARGE_STATE]["workspace_id"] == other["id"]
        assert "pin is removed" in confirmed_destructive_actions[-1]["detail"]
    finally:
        window.close()


def test_deleting_the_last_workspace_clears_the_analysis_stage(qapp, tmp_path: Path) -> None:
    window, _service, doc, host = _window_with_host(tmp_path)
    try:
        workspace = _workspace(host, "Preliminary analysis")
        set_analysis_workspaces(window._document, [workspace])
        window._refresh_navigator()
        window._set_active_route("muon_analysis")
        assert relaxation_analysis_complete(doc)

        window._analysis_workspaces_controller.delete_workspace(str(workspace["id"]))

        assert not relaxation_analysis_complete(doc)
        assert window._relaxation_analysis_view._workspace_tabs.count() == 0
    finally:
        window.close()


# --- Navigator rows and right-click delete ---------------------------------


def _analysis_route(window: MainWindow, workspace: dict) -> str:
    return window._relaxation_analysis_workspace_route(str(workspace["id"]))


def _window_with_workspaces(tmp_path: Path, *names: str) -> tuple[MainWindow, object, list[dict]]:
    window, _service, doc, host = _window_with_host(tmp_path)
    workspaces = [_workspace(host, name) for name in names]
    set_analysis_workspaces(window._document, workspaces)
    window._refresh_relaxation_analysis_context()
    window._refresh_navigator()
    return window, doc, workspaces


def test_each_workspace_has_a_navigator_row_that_opens_its_tab(qapp, tmp_path: Path) -> None:
    window, _doc, (first, second) = _window_with_workspaces(
        tmp_path, "Preliminary analysis", "Full analysis"
    )
    try:
        labels = [(row.indent, row.label) for row in window._project_navigator.rows()]
        analysis = labels.index((1, "Analysis"))
        assert labels[analysis + 1 : analysis + 3] == [
            (2, "Preliminary analysis"),
            (2, "Full analysis"),
        ]

        select_route(window, _analysis_route(window, second))

        assert window._main_stack.currentWidget() is window._relaxation_analysis_view
        assert window._relaxation_analysis_view.current_workspace_id() == second["id"]
    finally:
        window.close()


def test_switching_analysis_tabs_selects_the_matching_row(qapp, tmp_path: Path) -> None:
    window, _doc, (first, second) = _window_with_workspaces(
        tmp_path, "Preliminary analysis", "Full analysis"
    )
    try:
        window._set_active_route(window._relaxation_analysis_workspace_route(str(first["id"])))

        window._relaxation_analysis_view._workspace_tabs.setCurrentIndex(1)

        assert (
            window._project_navigator.active_route()
            == window._relaxation_analysis_workspace_route(str(second["id"]))
        )
    finally:
        window.close()


def test_renaming_a_workspace_relabels_its_row(qapp, tmp_path: Path) -> None:
    window, _doc, (workspace,) = _window_with_workspaces(tmp_path, "Preliminary analysis")
    try:
        window._set_active_route(window._relaxation_analysis_workspace_route(str(workspace["id"])))
        window._relaxation_analysis_view._rename_workspace(str(workspace["id"]), "Early look")

        assert window._project_navigator.row(_analysis_route(window, workspace)).label == (
            "Early look"
        )
    finally:
        window.close()


def test_navigator_context_menu_deletes_an_analysis(
    qapp, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window, _doc, (stale, kept) = _window_with_workspaces(
        tmp_path, "Preliminary analysis", "Full analysis"
    )
    try:
        # Deleting the node that is showing must land on the Analysis page,
        # not drop back to the project home page.
        window._set_active_route(window._relaxation_analysis_workspace_route(str(stale["id"])))

        menu = window._project_navigator.context_menu(_analysis_route(window, stale))
        assert menu is not None
        assert [action.text() for action in menu.actions()] == ["Delete analysis…"]
        menu.actions()[0].trigger()

        assert [w["id"] for w in analysis_workspaces(window._document)] == [kept["id"]]
        assert (
            confirmed_destructive_actions[-1]["text"] == "Delete analysis 'Preliminary analysis'?"
        )
        assert not window._project_navigator.has_route(_analysis_route(window, stale))
        assert window._main_stack.currentWidget() is window._relaxation_analysis_view
        assert window._project_navigator.active_route() == "muon_analysis"
    finally:
        window.close()


def test_navigator_context_menu_offers_magnetic_workspace_delete(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    window, doc, _workspaces = _window_with_workspaces(tmp_path)
    try:
        doc.ui_state[window._MAGNETIC_FIELD_WORKSPACES_KEY] = [{"id": "mag-1", "title": "Helix"}]
        window._refresh_navigator()
        deleted: list[str] = []
        monkeypatch.setattr(window, "_delete_magnetic_field_workspace", deleted.append)

        menu = window._project_navigator.context_menu(
            window._magnetic_field_workspace_route("mag-1")
        )
        assert menu is not None
        assert [action.text() for action in menu.actions()] == ["Delete workspace…"]
        menu.actions()[0].trigger()

        assert deleted == ["mag-1"]
    finally:
        window.close()


def test_workflow_stage_rows_have_no_context_menu(qapp, tmp_path: Path) -> None:
    window, _doc, _workspaces = _window_with_workspaces(tmp_path)
    try:
        for route in ("host_structure", "muon_analysis", "muon_sites"):
            assert window._project_navigator.context_menu(route) is None
    finally:
        window.close()


def test_deleting_one_magnetic_workspace_keeps_another_shown(qapp, tmp_path: Path) -> None:
    window, doc, _workspaces = _window_with_workspaces(tmp_path)
    try:
        doc.ui_state[window._MAGNETIC_FIELD_WORKSPACES_KEY] = [
            {"id": "mag-1", "title": "Helix"},
            {"id": "mag-2", "title": "Cone"},
        ]
        window._sync_magnetic_field_workspace_views()
        window._refresh_navigator()
        shown = window._magnetic_field_workspace_route("mag-2")
        select_route(window, shown)

        window._delete_magnetic_field_workspace("mag-1")

        # The surviving workspace's page is rebuilt; its row and its page stay in step.
        assert window._project_navigator.current_route() == shown
        assert (
            window._main_stack.currentWidget() is window._magnetic_field_workspace_widgets["mag-2"]
        )
    finally:
        window.close()


# --- Removing individual relaxations from a workspace -----------------------


def _analysis_source(label: str, energy: float) -> CompletedRelaxationAnalysisSource:
    return CompletedRelaxationAnalysisSource(
        job_id=uuid4(),
        job_label=label,
        charge_state=POSITIVE_MUON_CHARGE_STATE,
        structure_id=uuid4(),
        site_id=None,
        folded_fractional_position=(0.25, 0.25, 0.25),
        total_energy_ev=energy,
    )


def test_remove_selected_button_context_menu_and_delete_backspace_shortcuts(qapp) -> None:
    host = host_structure()
    src_a = _analysis_source("Site A", -10.0)
    src_b = _analysis_source("Site B", -9.5)
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, src_a.job_id, (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, src_b.job_id, (0.5, 0.0, 0.0), 0.5, "6b"),
        ],
        name="Grouped",
    )
    workspace["job_ids"] = [str(src_a.job_id), str(src_b.job_id)]
    workspace["clustering"]["result"]["cluster_labels"] = [1, 2]
    widget = RelaxationAnalysisWidget()
    captured: list[tuple[str, list]] = []
    widget.remove_sites_requested.connect(lambda wid, ids: captured.append((wid, list(ids))))
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[src_a, src_b],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        widget.resize(1100, 700)
        widget.show()
        qapp.processEvents()

        page = widget._workspace_tabs.currentWidget()
        assert page is not None
        remove_btn = page.findChild(QPushButton, "analysisRemoveSelectedButton")
        tree = page.findChild(QTreeWidget)
        assert remove_btn is not None
        assert tree is not None
        assert not remove_btn.isEnabled()

        # Right-clicking a cluster header row opens no menu.
        cluster_header = tree.topLevelItem(0)
        assert cluster_header is not None
        header_rect = tree.visualItemRect(cluster_header)
        assert (
            widget._build_site_tree_menu(str(workspace["id"]), tree, header_rect.center()) is None
        )

        # Pressing Delete/Backspace with nothing selected does nothing.
        tree.setFocus(Qt.FocusReason.TabFocusReason)
        qapp.processEvents()
        QTest.keyClick(tree, Qt.Key.Key_Delete)
        QTest.keyClick(tree, Qt.Key.Key_Backspace)
        assert captured == []

        # Selecting a member site row enables Remove selected and triggers button + shortcuts.
        member_a = cluster_header.child(0)
        assert member_a is not None
        member_a.setSelected(True)
        tree.setCurrentItem(member_a)
        qapp.processEvents()
        assert remove_btn.isEnabled()

        captured.clear()
        remove_btn.click()
        assert captured == [(str(workspace["id"]), [src_a.job_id])]

        tree.setFocus(Qt.FocusReason.TabFocusReason)
        qapp.processEvents()
        captured.clear()
        QTest.keyClick(tree, Qt.Key.Key_Delete)
        assert captured == [(str(workspace["id"]), [src_a.job_id])]

        captured.clear()
        QTest.keyClick(tree, Qt.Key.Key_Backspace)
        assert captured == [(str(workspace["id"]), [src_a.job_id])]

        # Context menu on a member row offers "Remove from analysis" and emits a distinct request.
        member_rect = tree.visualItemRect(member_a)
        menu = widget._build_site_tree_menu(str(workspace["id"]), tree, member_rect.center())
        assert menu is not None
        assert [action.text() for action in menu.actions()] == ["Remove from analysis"]
        captured.clear()
        menu.actions()[0].trigger()
        assert captured == [(str(workspace["id"]), [src_a.job_id])]
        menu.deleteLater()

        tree.clearSelection()
        qapp.processEvents()
        assert not remove_btn.isEnabled()
    finally:
        widget.close()
        widget.deleteLater()


def test_collapsing_cluster_excludes_hidden_members_from_removal(qapp) -> None:
    host = host_structure()
    src_a = _analysis_source("Site A", -10.0)
    src_b = _analysis_source("Site B", -9.5)
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, src_a.job_id, (0.25, 0.25, 0.25), 0.0, "8c"),
            ClusterSpec(2, src_b.job_id, (0.5, 0.0, 0.0), 0.5, "6b"),
        ],
        name="Grouped",
    )
    workspace["job_ids"] = [str(src_a.job_id), str(src_b.job_id)]
    workspace["clustering"]["result"]["cluster_labels"] = [1, 2]
    widget = RelaxationAnalysisWidget()
    captured: list[tuple[str, list]] = []
    widget.remove_sites_requested.connect(lambda wid, ids: captured.append((wid, list(ids))))
    try:
        widget.set_context(
            workspaces=[workspace],
            sources=[src_a, src_b],
            structures={host.id: host},
            host_structure=host,
            comparison_options=[],
        )
        widget.resize(1100, 700)
        widget.show()
        qapp.processEvents()

        page = widget._workspace_tabs.currentWidget()
        assert page is not None
        remove_btn = page.findChild(QPushButton, "analysisRemoveSelectedButton")
        tree = page.findChild(QTreeWidget)
        assert remove_btn is not None and tree is not None

        cluster_1 = tree.topLevelItem(0)
        cluster_2 = tree.topLevelItem(1)
        assert cluster_1 is not None and cluster_2 is not None
        member_a = cluster_1.child(0)
        member_b = cluster_2.child(0)
        assert member_a is not None and member_b is not None

        # Selecting member A then collapsing Cluster 1 disables Remove selected and ignores Delete,
        # while default selection lookup (used by Export relaxed structures) still sees member A.
        member_a.setSelected(True)
        qapp.processEvents()
        assert remove_btn.isEnabled()
        tree.collapseItem(cluster_1)
        qapp.processEvents()
        assert not remove_btn.isEnabled()
        assert widget._selected_site_job_ids(str(workspace["id"])) == [src_a.job_id]
        tree.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(tree, Qt.Key.Key_Delete)
        assert captured == []

        # Selecting visible member B while hidden member A stays selected removes ONLY member B.
        member_b.setSelected(True)
        qapp.processEvents()
        assert remove_btn.isEnabled()
        remove_btn.click()
        assert captured == [(str(workspace["id"]), [src_b.job_id])]

        # Expanding Cluster 1 restores member A to the visible selection.
        tree.expandItem(cluster_1)
        qapp.processEvents()
        captured.clear()
        remove_btn.click()
        assert captured == [(str(workspace["id"]), [src_a.job_id, src_b.job_id])]
    finally:
        widget.close()
        widget.deleteLater()


def test_removing_all_relaxations_leaves_clean_empty_workspace_in_window(
    qapp, tmp_path: Path, confirmed_destructive_actions, monkeypatch
) -> None:
    window, _service, doc, host = _window_with_host(tmp_path)
    try:
        src = _analysis_source("Only site", -10.0)
        workspace = clustered_workspace(
            host,
            [ClusterSpec(1, src.job_id, (0.25, 0.25, 0.25), 0.0, "8c")],
            name="Solo",
        )
        set_analysis_workspaces(doc, [workspace])
        window._completed_muon_relaxation_sources = lambda: [src]  # type: ignore[method-assign]
        window._refresh_navigator()
        window._set_active_route(window._relaxation_analysis_workspace_route(str(workspace["id"])))
        window._refresh_relaxation_analysis_context(force=True)

        window._analysis_workspaces_controller.remove_relaxations(
            str(workspace["id"]), [src.job_id]
        )

        (updated,) = analysis_workspaces(doc)
        assert updated["job_ids"] == []
        assert updated["clustering"]["result"] is None
        page = window._relaxation_analysis_view._workspace_tabs.currentWidget()
        assert page is not None
        tree = page.findChild(QTreeWidget)
        remove_btn = page.findChild(QPushButton, "analysisRemoveSelectedButton")
        assert tree is not None and tree.topLevelItemCount() == 0
        assert remove_btn is not None and not remove_btn.isEnabled()

        # Opening clustering or displacements on an empty workspace shows a clean notice.
        notices: list[str] = []
        monkeypatch.setattr(
            "mufinder.app.relaxation_analysis_widget.QMessageBox.warning",
            lambda _p, title, _msg: notices.append(title),
        )
        monkeypatch.setattr(
            "mufinder.app.relaxation_analysis_widget.QMessageBox.information",
            lambda _p, title, _msg: notices.append(title),
        )
        window._relaxation_analysis_view._open_clustering(str(workspace["id"]))
        window._relaxation_analysis_view._open_displacements(str(workspace["id"]))
        assert notices == ["No sites", "No sites"]
    finally:
        window.close()
