"""Behaviour tests for the ``Site catalogue`` (:mod:`mufinder.app.muon_sites_dialog`)."""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QStandardItemModel
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLayout,
    QMenu,
    QPushButton,
    QTableWidget,
    QWidget,
)

from mufinder.app import theme as theme_module
from mufinder.app import workflow_table_utils
from mufinder.app.page_registry import PageRegistry
from mufinder.app.muon_sites_dialog import (
    CAN_BE_USED_HERE_TEXT,
    EMPTY_TEXT,
    MARK_AS_STOPPING_SITE_TEXT,
    MARK_AS_TRANSITION_STATE_TEXT,
    NO_SITE_SHOWN_TEXT,
    TRANSITION_STATE_PINNED_TIP,
    MuonSitesDialog,
    SiteCatalogueController,
    SiteChoice,
    choose_sites,
)
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    Result,
)
from mufinder.domain.workflows import HYPERFINE_SET_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE
from mufinder.services.magnetic_field_results import UNRELAXED_SITE_NOTE
from mufinder.services.muon_sites_summary import store_muon_sites_summary_snapshot
from mufinder.services.site_generation_service import UEP_COORDINATE_WARNING
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    phonon_source_candidate_by_key,
    phonon_source_geometry_fingerprint,
)
from mufinder.services.stopping_sites import (
    NEEDS_RELAXED_STRUCTURE_REASON,
    NOT_GROUPED_ANALYSIS,
    SITE_CATALOGUE_COLUMNS,
    SITE_CATALOGUE_STATE_KEY,
    STALE_REPRESENTATIVE_REASON,
    STOPPING_SITE_NOT_ACCEPTED_REASON,
    TRANSITION_STATE_NOT_ACCEPTED_REASON,
    ON_PAGE_REASON,
    SiteSelectionRequest,
    create_transition_state_site,
    preview_stopping_site_kind_change,
    reconcile_after_relaxation_change,
    reconcile_stopping_sites,
    relaxed_site_selection_reason,
    rename_stopping_site,
    set_site_notes,
    set_stopping_site_kind,
    stopping_sites,
)
from mufinder.services.uep_results import forget_uep_source_jobs
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE
from tests.support.controllers import make_context
from tests.support.muon_sites import host_project, relaxation_job_id, two_site_project
from tests.support.pyvista_fakes import count_created_interactors
from tests.support.qt import open_and_take_focus
from tests.support.uep_results import store_grouped_uep_search


@pytest.fixture
def project(tmp_path: Path):
    _service, doc, host = host_project(tmp_path, "Catalogue")
    low_a, low_b, high, workspace = two_site_project(doc, host)
    return SimpleNamespace(
        doc=doc, host=host, low_a=low_a, low_b=low_b, high=high, workspace=workspace
    )


def _pin(project) -> None:
    store_muon_sites_summary_snapshot(
        project.doc,
        POSITIVE_MUON_CHARGE_STATE,
        {
            "workspace_id": project.workspace["id"],
            "host_structure_id": project.workspace["host_structure_id"],
        },
    )


def _dialog(doc, **kwargs) -> MuonSitesDialog:
    dialog = MuonSitesDialog(doc, **kwargs)
    dialog.show()
    QApplication.processEvents()
    return dialog


def _names(dialog: MuonSitesDialog) -> list[str]:
    column = 1 if dialog.accept_button is not None else 0
    return [dialog.table.item(row, column).text() for row in range(dialog.table.rowCount())]


#: The catalogue's two modes: browsing, and choosing sites for a page.
MODES = ("browse", "select")
PROMPT = "Select sites for hyperfine coupling"


def _request(doc, *, on_page=(), many: bool = True) -> SiteSelectionRequest:
    """The request Hyperfine Coupling's ``Add sites…`` makes."""

    return SiteSelectionRequest(
        prompt=PROMPT,
        reason=relaxed_site_selection_reason(doc),
        on_page=frozenset(on_page),
        many=many,
    )


def _check(dialog: MuonSitesDialog, name: str):
    """The select-mode check box of the row ``name`` names."""

    return dialog.table.item(_names(dialog).index(name), 0)


def _record(doc, name: str):
    return next(record for record in stopping_sites(doc) if record.name == name)


def _chosen(record, label: str) -> dict[str, object]:
    """A relaxed-site page's parameters with ``record``'s site chosen for it (``Add sites…``)."""

    return {
        "configuration": {
            "sources": [{"key": record.source_key, "label": label}],
            "selected_sources": [record.source_key],
        }
    }


def test_rows_list_every_site_in_order_with_its_columns(qapp, project) -> None:
    dialog = _dialog(project.doc)

    assert dialog.windowTitle() == "Site catalogue"
    assert _names(dialog) == ["8c · site 1", "4b · site 2", "low_b"]
    assert [dialog.table.item(1, column).text() for column in range(7)] == [
        "4b · site 2",
        "Positive muon",
        "4b",
        "500",
        "1",
        "Analysis",
        "No",
    ]
    assert dialog.table.item(2, 2).text() == "—"
    assert dialog.table.item(2, 5).text() == "Not grouped"
    assert dialog.count_label.text() == "3 of 3 sites shown"
    assert dialog.selected_row().name == "8c · site 1"
    assert dialog.site_title.text() == "8c · site 1"
    assert dialog.fact_card.facts()[0] == [
        ("Kind", "Stopping site"),
        ("Origin", "Analysis, cluster 1"),
        ("Grouped by", "Connected components"),
    ]
    assert dialog.fact_card.facts()[2] == [("Relaxed with", "—")]
    dialog.reject()


def test_pinned_only_is_on_by_default_with_pins_and_off_without(qapp, project) -> None:
    unpinned = _dialog(project.doc)
    assert not unpinned.pinned_only_box.isChecked()
    assert not unpinned.pinned_only_box.isEnabled()
    assert len(unpinned.shown_rows()) == 3
    unpinned.reject()
    # A visit that changed nothing stores nothing, and asks for no save.
    assert SITE_CATALOGUE_STATE_KEY not in project.doc.ui_state
    assert not unpinned.changed

    _pin(project)
    pinned = _dialog(project.doc)
    assert pinned.pinned_only_box.isChecked() and pinned.pinned_only_box.isEnabled()
    assert _names(pinned) == ["8c · site 1", "4b · site 2"]
    assert [pinned.table.item(row, 6).text() for row in range(2)] == ["Yes", "Yes"]
    assert pinned.count_label.text() == "2 of 3 sites shown"

    pinned.pinned_only_box.setChecked(False)
    assert len(pinned.shown_rows()) == 3
    pinned.reject()


def test_each_filter_narrows_the_table_and_clear_filters_shows_every_site(qapp, project) -> None:
    dialog = _dialog(project.doc)

    dialog.search_edit.setText("4B")
    assert _names(dialog) == ["4b · site 2"]
    dialog.search_edit.setText("")

    dialog.analysis_combo.setCurrentIndex(dialog.analysis_combo.findData(NOT_GROUPED_ANALYSIS))
    assert _names(dialog) == ["low_b"]
    assert dialog.count_label.text() == "1 of 3 sites shown"
    assert dialog.clear_filters_button.isEnabled()

    dialog.analysis_combo.setCurrentIndex(0)
    charge = dialog.charge_combo
    assert [charge.itemText(index) for index in range(charge.count())] == ["All", "Positive muon"]
    charge.setCurrentIndex(1)
    assert len(dialog.shown_rows()) == 3
    # The charge filter hides nothing now, but it is set, so it can be cleared.
    assert dialog.clear_filters_button.isEnabled()

    dialog.search_edit.setText("nothing like it")
    assert dialog.shown_rows() == []
    assert dialog.fact_card.message() == NO_SITE_SHOWN_TEXT
    assert not dialog.rename_button.isEnabled()

    dialog.clear_filters_button.click()
    assert dialog.search_edit.text() == ""
    assert dialog.charge_combo.currentIndex() == 0
    assert len(dialog.shown_rows()) == 3
    assert not dialog.clear_filters_button.isEnabled()
    dialog.reject()


def test_a_column_header_sorts_the_rows_and_a_second_click_reverses_them(qapp, project) -> None:
    dialog = _dialog(project.doc)

    dialog.table.horizontalHeader().sectionClicked.emit(0)
    assert _names(dialog) == ["4b · site 2", "8c · site 1", "low_b"]
    dialog.table.horizontalHeader().sectionClicked.emit(0)
    assert _names(dialog) == ["low_b", "8c · site 1", "4b · site 2"]
    assert dialog.table.horizontalHeader().isSortIndicatorShown()
    dialog.reject()


def test_rename_by_button_and_by_cell_edit_persists_on_the_record(
    qapp, project, monkeypatch
) -> None:
    dialog = _dialog(project.doc)
    first = _record(project.doc, "8c · site 1")
    seen: list[tuple[str, str, str]] = []

    def _fake_prompt(_parent, title, _label, *, accept_label, text="", **_kwargs):
        seen.append((title, accept_label, text))
        return ("Interstitial", True)

    monkeypatch.setattr(workflow_table_utils, "prompt_text", _fake_prompt)

    dialog.rename_button.click()

    assert seen == [("Rename site", "Rename", "8c · site 1")]

    assert project.doc.stopping_sites[first.id].name == "Interstitial"
    assert project.doc.stopping_sites[first.id].name_is_custom
    assert dialog.selected_row().site_id == first.id
    assert dialog.site_title.text() == "Interstitial"
    assert dialog.changed

    row = next(index for index, r in enumerate(dialog.shown_rows()) if r.site_id == first.id)
    dialog.table.item(row, 0).setText("")
    assert project.doc.stopping_sites[first.id].name == "8c · site 1"
    assert not project.doc.stopping_sites[first.id].name_is_custom

    second = _record(project.doc, "4b · site 2")
    row = next(index for index, r in enumerate(dialog.shown_rows()) if r.site_id == second.id)
    dialog.table.item(row, 0).setText("Octahedral")
    assert project.doc.stopping_sites[second.id].name == "Octahedral"
    dialog.reject()


def test_notes_are_stored_on_the_selected_site(qapp, project) -> None:
    dialog = _dialog(project.doc)
    first = dialog.selected_row()

    dialog.notes_edit.setPlainText("Near the oxygen plane")

    assert project.doc.stopping_sites[first.site_id].notes == "Near the oxygen plane"
    assert dialog.changed
    dialog.select_site(dialog.shown_rows()[1].site_id)
    assert dialog.notes_edit.toPlainText() == ""
    dialog.select_site(first.site_id)
    assert dialog.notes_edit.toPlainText() == "Near the oxygen plane"
    dialog.reject()


def test_a_used_in_link_closes_the_dialog_and_asks_for_its_page_and_row(
    qapp, project, designed_text_scale
) -> None:
    first = _record(project.doc, "8c · site 1")
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(first, "Row A"),
    )
    project.doc.calculations[definition.id] = definition
    dialog = _dialog(project.doc, site_id=first.id)

    # The link names the row as the page's Site column does: by the record's name.
    assert [button.text() for button in dialog.link_buttons] == [
        "Hyperfine Coupling: 8c · site 1 →"
    ]
    assert dialog.no_use_label.isHidden()
    dialog.link_buttons[0].click()

    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.requested_route == ("hyperfine_coupling", first.source_key, "8c · site 1")


def test_selecting_another_site_leaves_only_its_own_links(qapp, project) -> None:
    # A modal dialog's event loop runs no deferred delete of a widget made before it
    # started: the old links must leave the panel at once, not when the dialog closes.
    first = _record(project.doc, "8c · site 1")
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(first, "Row A"),
    )
    project.doc.calculations[definition.id] = definition
    dialog = MuonSitesDialog(project.doc, site_id=first.id)
    panel = dialog.facts_area.widget()

    def shown_links() -> list[QPushButton]:
        return [
            button
            for button in panel.findChildren(QPushButton)
            if button.objectName() == "overviewActionButton" and not button.isHidden()
        ]

    assert len(shown_links()) == 1
    dialog.select_site(dialog.shown_rows()[1].site_id)
    assert shown_links() == []
    dialog.select_site(first.id)
    assert shown_links() == dialog.link_buttons
    assert len(shown_links()) == 1
    dialog.reject()


def _layout_holding(layout: QLayout, widget: QWidget) -> QLayout | None:
    """The layout, at any depth under ``layout``, that holds ``widget`` directly."""
    if layout.indexOf(widget) >= 0:
        return layout
    for index in range(layout.count()):
        item = layout.itemAt(index)
        inner = item.layout() or (item.widget().layout() if item.widget() else None)
        found = _layout_holding(inner, widget) if inner is not None else None
        if found is not None:
            return found
    return None


def _shrunk(doc, mode: str = "browse") -> MuonSitesDialog:
    """The catalogue shown and then shrunk as far as Qt lets it go, in ``mode``."""
    dialog = MuonSitesDialog(doc, select=_request(doc) if mode == "select" else None)
    dialog.show()
    QApplication.processEvents()
    dialog.resize(1, 1)
    QApplication.processEvents()
    return dialog


@pytest.mark.parametrize(
    "light_theme_at_text_scale", [1.0, 1.5, 2.0], ids=["x1", "x1.5", "x2"], indirect=True
)
@pytest.mark.parametrize("mode", MODES)
def test_the_catalogue_never_goes_below_its_layouts_minimum(
    qapp, project, light_theme_at_text_scale, mode
) -> None:
    dialog = _shrunk(project.doc, mode)
    needed = dialog.layout().totalMinimumSize()

    assert dialog.minimumWidth() >= needed.width()
    assert dialog.minimumHeight() >= needed.height()
    assert dialog.width() >= needed.width()
    assert dialog.height() >= needed.height()
    if light_theme_at_text_scale == 1.0:
        # At the designed text size the smallest catalogue fits a 1366×768 screen,
        # with room for the window frame and a desktop panel.
        assert dialog.minimumWidth() <= 1300
        assert dialog.minimumHeight() <= 700
    dialog.reject()


@pytest.mark.parametrize(
    "light_theme_at_text_scale", [1.0, 1.5, 2.0], ids=["x1", "x1.5", "x2"], indirect=True
)
@pytest.mark.parametrize("mode", MODES)
def test_at_its_smallest_the_filter_bar_keeps_every_control_whole(
    qapp, project, light_theme_at_text_scale, mode
) -> None:
    dialog = _shrunk(project.doc, mode)
    bar = _layout_holding(dialog.layout(), dialog.search_edit)
    controls = [bar.itemAt(index).widget() for index in range(bar.count())]
    controls = [control for control in controls if control is not None and control.isVisible()]

    assert (
        dialog.kind_combo in controls
        and dialog.charge_combo in controls
        and dialog.analysis_combo in controls
    )
    for control in controls:
        least = max(control.minimumWidth(), control.minimumSizeHint().width())
        assert control.width() >= least, control.accessibleName() or control.objectName()
    for before, after in itertools.pairwise(controls):
        assert not before.geometry().intersects(after.geometry())
    average = dialog.search_edit.fontMetrics().averageCharWidth()
    assert dialog.search_edit.width() >= 16 * average
    dialog.reject()


@pytest.mark.parametrize(
    "light_theme_at_text_scale", [1.0, 1.5, 2.0], ids=["x1", "x1.5", "x2"], indirect=True
)
@pytest.mark.parametrize("mode", MODES)
def test_at_its_smallest_the_3d_view_facts_and_table_keep_their_room(
    qapp, project, light_theme_at_text_scale, mode
) -> None:
    dialog = _shrunk(project.doc, mode)
    line = dialog.fontMetrics().height()
    survey = dialog.survey
    facts = dialog.facts_area

    assert survey.width() >= max(survey.minimumWidth(), survey.minimumSizeHint().width())
    assert survey.height() >= max(survey.minimumHeight(), survey.minimumSizeHint().height())
    assert facts.width() >= facts.minimumWidth()
    # A readable facts panel: the site's title and several facts, not a sliver.
    assert facts.minimumHeight() >= 10 * line
    assert facts.height() >= facts.minimumHeight()
    assert facts.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert not survey.geometry().intersects(facts.geometry())
    # Every column fits beside the shortened Site column, so the table does not scroll sideways.
    assert dialog.table.horizontalScrollBar().maximum() == 0
    dialog.reject()


def test_a_long_site_name_wraps_and_long_entries_are_shortened(qapp, project) -> None:
    long_name = " ".join(["A site with a name far longer than the panel is wide"] * 2)
    rename_stopping_site(project.doc, _record(project.doc, "8c · site 1").id, long_name)
    dialog = MuonSitesDialog(project.doc, site_id=_record(project.doc, long_name).id)
    dialog.show()
    qapp.processEvents()
    panel = dialog.facts_area.viewport().width()

    assert dialog.site_title.wordWrap()
    assert dialog.facts_area.widget().width() <= panel
    analysis = dialog.analysis_combo
    assert analysis.sizeAdjustPolicy() == (
        analysis.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    assert analysis.toolTip() == analysis.currentText()
    for index in range(1, analysis.count()):
        assert analysis.itemData(index, Qt.ItemDataRole.ToolTipRole) == analysis.itemText(index)
    dialog.reject()


def test_a_long_site_name_without_spaces_does_not_widen_the_facts_panel(qapp, project) -> None:
    long_name = "site" * 80
    rename_stopping_site(project.doc, _record(project.doc, "8c · site 1").id, long_name)
    dialog = _dialog(project.doc, site_id=_record(project.doc, long_name).id)
    panel = dialog.facts_area.viewport().width()

    assert dialog.facts_area.widget().width() <= panel
    assert dialog.notes_edit.width() <= panel
    dialog.reject()


def test_a_long_analysis_name_is_shortened_in_the_table_and_whole_in_its_tooltip(
    qapp, project
) -> None:
    title = "An analysis of the relaxed sites with a very long descriptive name"
    project.doc.analysis_workspaces[UUID(project.workspace["id"])].name = title
    dialog = MuonSitesDialog(project.doc)
    dialog.show()
    qapp.processEvents()
    item = dialog.table.item(0, 5)

    assert item.text() == title
    assert title in item.toolTip()
    assert dialog.table.horizontalHeader().sectionSize(5) < (
        dialog.table.fontMetrics().horizontalAdvance(title)
    )
    assert dialog.table.horizontalScrollBar().maximum() == 0
    analysis = dialog.analysis_combo
    assert analysis.width() < analysis.fontMetrics().horizontalAdvance(title)
    dialog.reject()


def test_a_long_link_is_shortened_to_the_panel_and_whole_in_its_tooltip(qapp, project) -> None:
    first = _record(project.doc, "8c · site 1")
    long_label = "Row" + " with a long label" * 8
    first.name = long_label
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(first, long_label),
    )
    project.doc.calculations[definition.id] = definition
    dialog = MuonSitesDialog(project.doc, site_id=first.id)
    dialog.show()
    qapp.processEvents()
    (button,) = dialog.link_buttons
    full = button.accessibleName()

    assert full.startswith("Hyperfine Coupling: ")
    assert "…" in button.text()
    assert button.toolTip() == full
    assert button.width() <= dialog.facts_area.viewport().width()
    dialog.reject()


def test_used_in_shows_without_scrolling_at_the_default_size(qapp, project) -> None:
    first = _record(project.doc, "8c · site 1")
    for label in ("Row A", "Row B"):
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type="hyperfine_definition",
            parameters=_chosen(first, label),
        )
        project.doc.calculations[definition.id] = definition
    dialog = MuonSitesDialog(project.doc, site_id=first.id)
    dialog.show()
    qapp.processEvents()
    viewport = dialog.facts_area.viewport()

    assert dialog.link_buttons
    for button in dialog.link_buttons:
        bottom = button.mapTo(viewport, button.rect().bottomLeft()).y()
        assert bottom <= viewport.height()
    dialog.reject()


def test_a_site_no_workflow_uses_says_so(qapp, project) -> None:
    dialog = _dialog(project.doc)

    assert dialog.link_buttons == []
    assert not dialog.no_use_label.isHidden()
    dialog.reject()


def test_with_no_sites_the_empty_state_links_to_muon_sites(qapp, tmp_path) -> None:
    _service, doc, _host = host_project(tmp_path, "Empty")
    dialog = _dialog(doc)

    assert dialog.empty_label.text() == EMPTY_TEXT
    assert dialog.go_to_muon_sites_button.isVisible()
    assert not dialog.rename_button.isVisible()
    dialog.go_to_muon_sites_button.click()

    assert dialog.requested_route == ("muon_sites", "", "")
    assert SITE_CATALOGUE_STATE_KEY not in doc.ui_state


def test_a_stale_site_is_greyed_with_its_reason_in_the_facts(qapp, project) -> None:
    job = project.doc.jobs[relaxation_job_id(project.doc, project.low_a)]
    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [job])
    stale = _record(project.doc, "8c · site 1")
    assert stale.stale_reason == STALE_REPRESENTATIVE_REASON

    dialog = _dialog(project.doc, site_id=stale.id)

    item = dialog.table.item(0, 0)
    assert item.toolTip() == f"Stale: {STALE_REPRESENTATIVE_REASON}"
    assert item.foreground().color() != dialog.table.item(1, 0).foreground().color()
    # A stale site counts no members.
    members = SITE_CATALOGUE_COLUMNS.index("Members")
    assert (dialog.table.item(0, members).text(), dialog.table.item(1, members).text()) == (
        "—",
        "1",
    )
    assert dialog.stale_label.isVisible()
    assert dialog.stale_label.text() == f"This site is stale. {STALE_REPRESENTATIVE_REASON}"
    dialog.select_site(dialog.shown_rows()[1].site_id)
    assert dialog.stale_label.isHidden()
    dialog.reject()


def test_the_open_catalogue_follows_a_relaxation_reset_while_it_is_open(qapp, project) -> None:
    dialog = _dialog(project.doc)
    selected = dialog.selected_row()
    dialog.search_edit.setText("site")
    assert not dialog.refresh_if_changed()

    job = project.doc.jobs[relaxation_job_id(project.doc, project.low_a)]
    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [job])

    assert dialog.refresh_if_changed()
    assert dialog.search_edit.text() == "site"
    assert dialog.selected_row().site_id == selected.site_id
    assert dialog.stale_label.isVisible()
    # Typing notes changes no row, so it reloads nothing.
    dialog.notes_edit.setPlainText("Still here")
    assert not dialog.refresh_if_changed()
    dialog.reject()


def test_only_a_shown_catalogue_looks_for_changed_sites(qapp, project) -> None:
    dialog = MuonSitesDialog(project.doc)
    assert not dialog._refresh_timer.isActive()

    dialog.show()
    assert dialog._refresh_timer.isActive()
    dialog.reject()

    assert not dialog._refresh_timer.isActive()


def test_a_refresh_resets_an_analysis_filter_whose_sites_went(qapp, project) -> None:
    dialog = _dialog(project.doc)
    dialog.analysis_combo.setCurrentIndex(dialog.analysis_combo.findData(project.workspace["id"]))
    assert len(dialog.shown_rows()) == 2

    project.doc.analysis_workspaces.clear()
    project.doc.stopping_sites = {
        key: record
        for key, record in project.doc.stopping_sites.items()
        if record.workspace_id is None
    }

    assert dialog.refresh_if_changed()
    assert dialog.analysis_combo.currentIndex() == 0
    assert dialog.current_filter().analysis == ""
    assert _names(dialog) == ["low_b"]
    dialog.reject()


def test_a_refresh_leaves_the_notes_being_typed_alone(qapp, project) -> None:
    dialog = _dialog(project.doc)
    dialog.notes_edit.setPlainText("Typed so far")
    cursor = dialog.notes_edit.textCursor()
    cursor.setPosition(5)
    dialog.notes_edit.setTextCursor(cursor)

    job = project.doc.jobs[relaxation_job_id(project.doc, project.high)]
    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [job])

    assert dialog.refresh_if_changed()
    assert dialog.notes_edit.toPlainText() == "Typed so far"
    assert dialog.notes_edit.textCursor().position() == 5
    dialog.reject()


def test_a_filter_set_before_the_sites_go_is_still_stored(qapp, project) -> None:
    dialog = _dialog(project.doc)
    dialog.search_edit.setText("site")
    project.doc.analysis_workspaces.clear()
    project.doc.stopping_sites = {}

    assert dialog.refresh_if_changed()
    assert dialog.go_to_muon_sites_button.isVisible()
    dialog.reject()

    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["search"] == "site"


def test_the_first_site_appears_in_an_open_empty_catalogue(qapp, tmp_path) -> None:
    _service, doc, host = host_project(tmp_path, "Filling")
    dialog = _dialog(doc)
    assert dialog.go_to_muon_sites_button.isVisible()

    two_site_project(doc, host)

    assert dialog.refresh_if_changed()
    assert not dialog.go_to_muon_sites_button.isVisible()
    assert len(dialog.shown_rows()) == 3
    dialog.reject()


def test_an_ampersand_in_a_row_label_is_shown_not_taken_as_a_mnemonic(qapp, project) -> None:
    first = _record(project.doc, "8c · site 1")
    first.name = "A & B"
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(first, "A & B"),
    )
    project.doc.calculations[definition.id] = definition
    dialog = _dialog(project.doc, site_id=first.id)

    assert [button.text() for button in dialog.link_buttons] == ["Hyperfine Coupling: A && B →"]
    dialog.reject()


def test_the_filters_are_stored_when_the_dialog_closes_and_restored_next_time(
    qapp, project
) -> None:
    dialog = _dialog(project.doc)
    dialog.search_edit.setText("site")
    dialog.analysis_combo.setCurrentIndex(dialog.analysis_combo.findData(project.workspace["id"]))
    dialog.reject()

    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY] == {
        "search": "site",
        "charge_state": "",
        "analysis": project.workspace["id"],
        "pinned_only": True,
    }
    again = _dialog(project.doc)
    assert again.search_edit.text() == "site"
    assert again.analysis_combo.currentData() == project.workspace["id"]
    assert _names(again) == ["8c · site 1", "4b · site 2"]
    again.reject()


def test_opening_at_a_site_the_filters_hide_clears_the_filters(qapp, project) -> None:
    project.doc.ui_state[SITE_CATALOGUE_STATE_KEY] = {"search": "8c", "pinned_only": True}
    single = _record(project.doc, "low_b")

    dialog = _dialog(project.doc, site_id=single.id)

    assert dialog.search_edit.text() == ""
    assert dialog.selected_row().site_id == single.id
    dialog.reject()
    # The cleared filters were for that visit only.
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["search"] == "8c"


def test_clearing_the_filters_after_opening_at_a_hidden_site_is_stored(qapp, project) -> None:
    project.doc.ui_state[SITE_CATALOGUE_STATE_KEY] = {"search": "8c", "pinned_only": True}
    dialog = _dialog(project.doc, site_id=_record(project.doc, "low_b").id)

    dialog.search_edit.setText("4b")
    dialog.clear_filters_button.click()
    dialog.reject()

    assert dialog.changed
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["search"] == ""


def test_catalogue_stays_modal_through_deferred_opengl_startup(qapp, project, monkeypatch) -> None:
    # Create real GL children during interactor construction without asking
    # the offscreen platform to draw into them.
    count_created_interactors(
        monkeypatch, while_constructing=lambda parent: QOpenGLWidget(parent).hide()
    )
    parent = QPushButton()
    parent.show()

    def visit():
        dialog = MuonSitesDialog(project.doc, parent=parent)
        assert dialog.survey.viewer is None
        observations = []

        def select_and_close():
            observations.append(QApplication.activeModalWidget() is dialog)
            observations.append(dialog.survey.highlighted_marker())
            dialog.table.selectRow(1)
            observations.append(dialog.survey.highlighted_marker())
            dialog.close_button.click()

        # Let Qt return to the modal loop after constructing the viewer.
        dialog.survey.viewer_created.connect(lambda: QTimer.singleShot(0, dialog, select_and_close))
        QTimer.singleShot(5000, dialog, dialog.reject)
        dialog.exec()
        assert observations == [True, 0, 1]
        assert dialog.viewers_shut_down()
        assert dialog.survey.viewer is None
        assert QApplication.activeModalWidget() is None
        assert parent.isEnabled()
        dialog.deleteLater()

    visit()
    visit()


# --- the controller ---------------------------------------------------------------


class _Page:
    def __init__(self, found: bool) -> None:
        self.found = found
        self.asked: list[list[object]] = []

    def select_rows_for_keys(self, keys) -> bool:
        self.asked.append(list(keys))
        return self.found


def _controller(qapp, page, shown: list[str], messages: list[str]) -> SiteCatalogueController:
    from PySide6.QtWidgets import QWidget

    context = SimpleNamespace(status_message=messages.append, document=lambda: None)
    pages = SimpleNamespace(widget_for=lambda route: page)
    window = QWidget()

    def show_page(route: str) -> bool:
        shown.append(route)
        return True

    return SiteCatalogueController(window, context, show_page, pages)  # type: ignore[arg-type]


def test_a_link_opens_its_page_and_selects_its_row(qapp) -> None:
    page, shown, messages = _Page(found=True), [], []
    controller = _controller(qapp, page, shown, messages)

    controller.open_route("hyperfine_coupling", "site-key", "Row A")

    assert shown == ["hyperfine_coupling"]
    assert page.asked == [["site-key"]]
    assert messages == []


def test_a_link_whose_row_is_not_listed_says_so(qapp) -> None:
    page, shown, messages = _Page(found=False), [], []
    controller = _controller(qapp, page, shown, messages)

    controller.open_route("hyperfine_coupling", "site-key", "Row A")
    controller.open_route("magnetic_fields", "", "Magnetic fields")

    assert shown == ["hyperfine_coupling", "magnetic_fields"]
    assert page.asked == [["site-key"]]
    assert messages == ["Row A has no row on this page now"]


def test_the_action_has_ctrl_l_and_is_enabled_only_with_a_project(qapp) -> None:
    controller = _controller(qapp, _Page(found=True), [], [])

    assert controller.open_action.text() == "&Site catalogue…"
    assert controller.open_action.shortcut() == QKeySequence("Ctrl+L")
    assert not controller.open_action.isEnabled()
    controller.set_project_open(True)
    assert controller.open_action.isEnabled()
    # With no project the action does nothing.
    controller.open_action.trigger()


# --- in the main window -----------------------------------------------------------


@pytest.fixture
def window_with_sites(shown_main_window, tmp_path, monkeypatch):
    from tests.support.main_window import open_project_with_host

    window = shown_main_window
    _service, doc, host = open_project_with_host(window, tmp_path)
    two_site_project(doc, host)
    # What each opened dialog showed, read while it is open: it is deleted once it closes.
    opened: list[SimpleNamespace] = []
    steps: list = []

    def fake_exec(dialog) -> int:
        row = dialog.selected_row()
        opened.append(
            SimpleNamespace(
                parent=dialog.parent(), selected=row.site_id if row is not None else None
            )
        )
        for step in steps:
            step(dialog)
        return 0

    monkeypatch.setattr(MuonSitesDialog, "exec", fake_exec)
    return SimpleNamespace(window=window, doc=doc, opened=opened, steps=steps)


def test_ctrl_l_and_the_view_menu_open_the_catalogue(qapp, window_with_sites) -> None:
    window = window_with_sites.window
    open_and_take_focus(window)
    action = window._site_catalogue.open_action
    (view_menu,) = [menu for menu in window.findChildren(QMenu) if menu.title() == "&View"]

    assert action in view_menu.actions()
    assert action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)

    assert len(window_with_sites.opened) == 1
    assert window_with_sites.opened[0].parent is window


def test_the_navigator_button_and_the_home_table_open_the_catalogue(
    qapp, window_with_sites
) -> None:
    window, doc, opened = window_with_sites.window, window_with_sites.doc, window_with_sites.opened
    single = _record(doc, "low_b")

    window._project_navigator.site_catalogue_button.click()
    window._home_page.site_catalogue_requested.emit(single.id)

    assert len(opened) == 2
    assert opened[1].selected == single.id


def test_what_the_catalogue_changed_is_saved_and_a_link_opens_its_page(
    qapp, window_with_sites, monkeypatch
) -> None:
    window, doc = window_with_sites.window, window_with_sites.doc
    saved: list[object] = []
    monkeypatch.setattr(window._project_service, "save_project", saved.append)
    window_with_sites.steps.extend(
        [
            lambda dialog: dialog.rename(dialog.shown_rows()[0].site_id, "Saved name"),
            lambda dialog: dialog.go_to_muon_sites_button.click(),
        ]
    )

    window._site_catalogue.open()

    assert saved == [doc]
    assert _record(doc, "Saved name") is not None
    assert window._project_navigator.current_route() == "muon_sites"


def test_on_changed_runs_only_when_the_catalogue_changed(qapp, project, monkeypatch) -> None:
    page, shown, messages, persisted, changed = _Page(found=True), [], [], [], []
    context = make_context(document=project.doc, statuses=messages, persisted=persisted)
    pages = PageRegistry(fallback=page)
    pages.register("muon_sites", page)
    window = QWidget()
    controller = SiteCatalogueController(
        window,
        context,
        lambda route: (shown.append(route), True)[1],
        pages,
        on_changed=lambda: changed.append(True),
    )

    monkeypatch.setattr(MuonSitesDialog, "exec", lambda _dialog: 0)
    controller.open()
    assert persisted == []
    assert changed == []

    def rename_and_link(dialog: MuonSitesDialog) -> int:
        dialog.rename(dialog.shown_rows()[0].site_id, "Renamed site")
        dialog.go_to_muon_sites_button.click()
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(MuonSitesDialog, "exec", rename_and_link)
    controller.open()
    assert len(persisted) == 1
    assert changed == [True]
    assert shown == ["muon_sites"]


@pytest.mark.parametrize(
    ("route", "stage", "calc_type", "view_attr"),
    [
        (
            "hyperfine_coupling",
            WorkflowStage.HYPERFINE_COUPLING,
            HYPERFINE_SET_CALC_TYPE,
            "_hyperfine_coupling_view",
        ),
        (
            "quantum_corrections",
            WorkflowStage.QUANTUM_CORRECTIONS,
            QUANTUM_PHONON_SET_CALC_TYPE,
            "_quantum_corrections_view",
        ),
    ],
)
def test_renaming_a_site_refreshes_the_open_relaxed_site_page_immediately(
    qapp,
    window_with_sites,
    route: str,
    stage: WorkflowStage,
    calc_type: str,
    view_attr: str,
) -> None:
    window, doc = window_with_sites.window, window_with_sites.doc
    first = _record(doc, "8c · site 1")
    definition = CalculationDefinition(
        workflow_stage=stage,
        calc_type=calc_type,
        parameters=_chosen(first, "8c · site 1"),
    )
    doc.calculations[definition.id] = definition
    assert window.show_page(route)
    view = getattr(window, view_attr)
    assert view._sources_table.item(0, 0).text() == "8c · site 1"

    window_with_sites.steps.append(lambda dialog: dialog.rename(first.id, "Interstitial site"))
    window._site_catalogue.open()

    assert window._project_navigator.current_route() == route
    assert view._sources_table.item(0, 0).text() == "Interstitial site"


def test_renaming_a_site_refreshes_project_home_and_muon_sites_summary(
    qapp, window_with_sites, monkeypatch
) -> None:
    window, doc = window_with_sites.window, window_with_sites.doc
    first = _record(doc, "8c · site 1")
    refreshed: list[str] = []
    real_home = window._sync_project_home
    real_summary = window._refresh_muon_sites_summary

    def track_home() -> None:
        refreshed.append("home")
        real_home()

    def track_summary() -> None:
        refreshed.append("summary")
        real_summary()

    monkeypatch.setattr(window, "_sync_project_home", track_home)
    monkeypatch.setattr(window, "_refresh_muon_sites_summary", track_summary)
    window_with_sites.steps.append(lambda dialog: dialog.rename(first.id, "Renamed"))

    window._site_catalogue.open()

    assert "home" in refreshed
    assert "summary" in refreshed


# --- select mode ------------------------------------------------------------------------


def test_select_mode_ticks_the_pinned_sites_and_counts_them_on_its_button(qapp, project) -> None:
    _pin(project)
    dialog = _dialog(project.doc, select=_request(project.doc))

    assert dialog.windowTitle() == PROMPT
    assert dialog.table.horizontalHeaderItem(0).text() == "Add"
    assert dialog.rename_button.isHidden()
    assert dialog.can_be_used_box.text() == CAN_BE_USED_HERE_TEXT
    assert dialog.can_be_used_box.isChecked() and not dialog.can_be_used_box.isHidden()
    # The pinned sites start ticked; low_b is not pinned, so Pinned only hides it.
    assert _names(dialog) == ["8c · site 1", "4b · site 2"]
    assert dialog.chosen_keys() == [str(project.low_a.id), str(project.high.id)]
    assert dialog.accept_button.text() == "Add 2 sites"
    assert dialog.accept_button.isDefault()

    _check(dialog, "4b · site 2").setCheckState(Qt.CheckState.Unchecked)
    assert dialog.accept_button.text() == "Add 1 site"
    assert dialog.accept_button.isEnabled()
    dialog.set_chosen(_record(project.doc, "8c · site 1").id, False)
    assert dialog.accept_button.text() == "Add sites"
    assert not dialog.accept_button.isEnabled()
    dialog.reject()


def test_a_site_the_page_lists_is_hidden_then_greyed_with_why(qapp, project) -> None:
    _pin(project)
    low_a = str(project.low_a.id)
    dialog = _dialog(project.doc, select=_request(project.doc, on_page={low_a}))

    assert _names(dialog) == ["4b · site 2"]
    assert dialog.chosen_keys() == [str(project.high.id)]

    dialog.can_be_used_box.setChecked(False)
    assert _names(dialog) == ["8c · site 1", "4b · site 2"]
    check = _check(dialog, "8c · site 1")
    assert check.toolTip() == ON_PAGE_REASON
    assert not check.flags() & Qt.ItemFlag.ItemIsEnabled
    dialog.set_chosen(_record(project.doc, "8c · site 1").id, True)
    assert dialog.chosen_keys() == [str(project.high.id)]

    dialog._clear_filters()
    assert not dialog.can_be_used_box.isChecked()
    dialog.reject()


def test_one_mode_keeps_a_single_site(qapp, project) -> None:
    _pin(project)
    dialog = _dialog(project.doc, select=_request(project.doc, many=False))

    assert dialog.chosen_keys() == []
    assert dialog.accept_button.text() == "Add site"
    dialog.set_chosen(_record(project.doc, "8c · site 1").id, True)
    dialog.set_chosen(_record(project.doc, "4b · site 2").id, True)
    assert dialog.chosen_keys() == [str(project.high.id)]
    assert dialog.accept_button.text() == "Add 1 site"
    dialog.reject()


def test_a_ticked_site_that_goes_stale_while_open_is_unticked(qapp, project) -> None:
    _pin(project)
    dialog = _dialog(project.doc, select=_request(project.doc))
    assert dialog.accept_button.text() == "Add 2 sites"

    job = project.doc.jobs[relaxation_job_id(project.doc, project.high)]
    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [job])

    assert dialog.refresh_if_changed()
    assert dialog.chosen_keys() == [str(project.low_a.id)]
    assert dialog.accept_button.text() == "Add 1 site"
    dialog.reject()


def test_a_relaxation_that_completes_while_open_makes_its_site_usable(qapp, project) -> None:
    _pin(project)
    job = project.doc.jobs[relaxation_job_id(project.doc, project.high)]
    job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [job])
    dialog = _dialog(project.doc, select=_request(project.doc))
    dialog.can_be_used_box.setChecked(False)
    assert "4b · site 2" not in [
        row.name for row in dialog.shown_rows() if not dialog.selection_reason(row)
    ]

    job.status = JobStatus.COMPLETED
    reconcile_after_relaxation_change(project.doc, [job])

    assert dialog.refresh_if_changed()
    (row,) = [row for row in dialog.shown_rows() if row.name == "4b · site 2"]
    assert dialog.selection_reason(row) == ""
    dialog.set_chosen(row.site_id, True)
    assert str(project.high.id) in dialog.chosen_keys()
    dialog.reject()


def test_a_ticked_site_whose_record_names_another_source_gives_none(qapp, project) -> None:
    import dataclasses

    _pin(project)
    dialog = _dialog(project.doc, select=_request(project.doc))
    low_a = _record(project.doc, "8c · site 1")
    high = str(project.high.id)

    # Before the catalogue's next reload, the record's representative changes.
    project.doc.stopping_sites[low_a.id] = dataclasses.replace(
        low_a, source_key=str(project.low_b.id)
    )

    assert dialog.chosen_keys() == [high]
    # Ticking another site again does not take the record's new source either.
    dialog.set_chosen(_record(project.doc, "4b · site 2").id, False)
    dialog.set_chosen(_record(project.doc, "4b · site 2").id, True)
    assert dialog.chosen_keys() == [high]
    dialog.reject()


def test_the_first_sites_in_an_open_picker_ignore_the_saved_search(qapp, tmp_path) -> None:
    _service, doc, host = host_project(tmp_path, "Filling")
    doc.ui_state[SITE_CATALOGUE_STATE_KEY] = {"search": "matches nothing"}
    dialog = _dialog(doc, select=_request(doc))
    dialog.can_be_used_box.setChecked(False)

    two_site_project(doc, host)

    assert dialog.refresh_if_changed()
    assert dialog.search_edit.text() == ""
    assert len(dialog.shown_rows()) == 3
    dialog.reject()


def test_select_table_handles_events_as_soon_as_its_filter_is_installed(
    qapp, project, monkeypatch
) -> None:
    install = QTableWidget.installEventFilter
    delivered = []

    def install_and_polish(table, event_filter):
        install(table, event_filter)
        if isinstance(event_filter, MuonSitesDialog):
            QApplication.sendEvent(table, QEvent(QEvent.Type.Polish))
            delivered.append(table)

    monkeypatch.setattr(QTableWidget, "installEventFilter", install_and_polish)
    dialog = _dialog(project.doc, select=_request(project.doc))
    assert delivered == [dialog.table]
    dialog.reject()


def test_space_ticks_the_current_site(qapp, project) -> None:
    dialog = _dialog(project.doc, select=_request(project.doc))
    open_and_take_focus(dialog)
    dialog.select_site(_record(project.doc, "low_b").id)
    dialog.table.setFocus()

    QTest.keyClick(dialog.table, Qt.Key.Key_Space)
    assert str(project.low_b.id) in dialog.chosen_keys()
    QTest.keyClick(dialog.table, Qt.Key.Key_Space)
    assert str(project.low_b.id) not in dialog.chosen_keys()
    dialog.reject()


def test_select_mode_renames_nothing_links_nowhere_and_stores_no_filter(qapp, project) -> None:
    first = _record(project.doc, "8c · site 1")
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type="hyperfine_definition",
        parameters=_chosen(first, "Row A"),
    )
    project.doc.calculations[definition.id] = definition
    dialog = _dialog(project.doc, select=_request(project.doc), site_id=first.id)

    name_cell = dialog.table.item(_names(dialog).index("8c · site 1"), 1)
    assert not name_cell.flags() & Qt.ItemFlag.ItemIsEditable
    assert dialog.notes_edit.isReadOnly()
    assert all(not button.isEnabled() for button in dialog.link_buttons)
    dialog.search_edit.setText("8c")
    dialog.accept()

    assert SITE_CATALOGUE_STATE_KEY not in project.doc.ui_state
    assert first.name == "8c · site 1"


def test_choose_sites_returns_the_ticked_keys_or_nothing_on_cancel(
    qapp, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(project)
    request = _request(project.doc)

    monkeypatch.setattr(MuonSitesDialog, "exec", lambda _self: QDialog.DialogCode.Rejected)
    assert choose_sites(project.doc, request) == SiteChoice()

    monkeypatch.setattr(MuonSitesDialog, "exec", lambda _self: QDialog.DialogCode.Accepted)
    assert choose_sites(project.doc, request) == SiteChoice(
        (str(project.low_a.id), str(project.high.id))
    )


def test_uep_only_project_shows_unrelaxed_sites_and_estimate_facts(qapp, tmp_path) -> None:
    _service, doc, host = host_project(tmp_path, "UEP only")
    job = store_grouped_uep_search(
        doc, host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
    )

    dialog = _dialog(doc)
    assert not dialog.pinned_only_box.isChecked()
    assert not dialog.pinned_only_box.isEnabled()
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 1).text() == "—"
    assert dialog.table.item(0, 4).text() == "3"
    assert dialog.table.item(0, 5).text() == "UEP (FeO UEP)"
    assert dialog.table.item(0, 6).text() == "No"
    assert dialog.estimate_label.isVisible()
    assert dialog.estimate_label.text() == UNRELAXED_SITE_NOTE
    assert not dialog.warning_label.isVisible()
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["UEP source job"] == "FeO UEP"
    assert "Relaxed with" not in facts
    assert "Å" in facts["Nearest atoms"]
    # Charge filter offers only "All" (no bogus "—" entry); Analysis offers the UEP source.
    assert [dialog.charge_combo.itemText(i) for i in range(dialog.charge_combo.count())] == ["All"]
    assert dialog.analysis_combo.findData(f"uep:{job.id}") > 0

    # Renaming and annotating a UEP site persists on its record.
    uep_record = stopping_sites(doc)[0]
    dialog.rename(uep_record.id, "Octahedral UEP")
    dialog.notes_edit.setPlainText("Unrelaxed estimate")
    assert dialog.changed
    assert doc.stopping_sites[uep_record.id].name == "Octahedral UEP"
    assert doc.stopping_sites[uep_record.id].notes == "Unrelaxed estimate"
    dialog.reject()


def test_unverified_generated_uep_site_shows_coordinate_warning_in_catalogue(qapp, project) -> None:
    unverified = MuonSite(
        label="UEP cluster 1",
        generation_method="uep_cluster",
        source_structure_id=project.host.id,
        initial_fractional_position=[0.25, 0.25, 0.25],
        initial_cartesian_position=[1.0, 1.0, 1.0],
        properties={"source_job_label": "Legacy UEP"},
    )
    project.doc.sites[unverified.id] = unverified
    reconcile_stopping_sites(project.doc)
    uep_record = next(
        record
        for record in stopping_sites(project.doc)
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )

    dialog = _dialog(project.doc, site_id=uep_record.id)
    assert dialog.estimate_label.isVisible()
    assert dialog.warning_label.isVisible()
    assert dialog.warning_label.text() == UEP_COORDINATE_WARNING
    uep_row_index = _names(dialog).index(uep_record.name)
    assert UEP_COORDINATE_WARNING in dialog.table.item(uep_row_index, 0).toolTip()

    # Switching back to a relaxed site hides both UEP warning and estimate labels.
    dialog.select_site(_record(project.doc, "8c · site 1").id)
    assert not dialog.warning_label.isVisible()
    assert not dialog.estimate_label.isVisible()
    dialog.reject()


def test_clearing_magnetic_fields_reference_and_deleting_workspace_prunes_stale_uep_site(
    qapp, shown_main_window, tmp_path, monkeypatch
) -> None:

    from mufinder.app import workflow_table_utils

    from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

    service, doc, host = host_project(tmp_path, "MF UEP prune")
    job = store_grouped_uep_search(
        doc, host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 2)]
    )
    (uep_record,) = stopping_sites(doc)
    row_1 = add_row_from_stopping_site(doc, uep_record.id, label="UEP field 1")
    row_2 = add_row_from_stopping_site(doc, uep_record.id, label="UEP field 2")
    forget_uep_source_jobs(doc, {job.id})
    assert uep_record.id in doc.stopping_sites
    assert doc.stopping_sites[uep_record.id].stale_reason
    service.save_project(doc)

    window = shown_main_window
    window.open_project(doc.project_root)
    loaded = window._document
    assert loaded is not None
    assert uep_record.id in loaded.stopping_sites

    confirmations: list[str] = []

    def _confirm(_parent, title, _text, **_kwargs) -> bool:
        confirmations.append(title)
        return True

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)

    # Removing the first row keeps the stale UEP site while the second row still references it.
    window._magnetic_fields_controller.remove_rows([row_1.id])
    assert uep_record.id in loaded.stopping_sites

    # Removing the last row referencing the stale site prunes it immediately.
    window._magnetic_fields_controller.remove_rows([row_2.id])
    assert len(confirmations) == 2
    assert uep_record.id not in loaded.stopping_sites
    dialog = _dialog(loaded)
    assert dialog.table.rowCount() == 0
    dialog.reject()


def test_uep_rows_filter_cleanly_alongside_relaxed_sites(qapp, project) -> None:
    _pin(project)
    job = store_grouped_uep_search(
        project.doc, project.host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
    )
    dialog = _dialog(project.doc)

    # Pinned relaxed sites start shown; unticking Pinned only reveals the UEP site too.
    assert dialog.pinned_only_box.isChecked()
    assert len(dialog.shown_rows()) == 2
    assert not dialog.estimate_label.isVisible()

    dialog.pinned_only_box.setChecked(False)
    assert len(dialog.shown_rows()) == 4
    uep_row = next(
        row for row in dialog.shown_rows() if row.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )
    dialog.select_site(uep_row.site_id)
    assert dialog.estimate_label.isVisible()

    # Filtering by positive muon excludes the UEP site; All includes it again.
    dialog.charge_combo.setCurrentIndex(dialog.charge_combo.findData(POSITIVE_MUON_CHARGE_STATE))
    assert all(row.origin_kind != STOPPING_SITE_UEP_ORIGIN for row in dialog.shown_rows())
    dialog.charge_combo.setCurrentIndex(0)
    assert any(row.origin_kind == STOPPING_SITE_UEP_ORIGIN for row in dialog.shown_rows())

    # Filtering by the UEP analysis shows only the UEP site.
    dialog.analysis_combo.setCurrentIndex(dialog.analysis_combo.findData(f"uep:{job.id}"))
    assert [row.site_id for row in dialog.shown_rows()] == [uep_row.site_id]
    dialog.reject()


def test_castep_select_mode_hides_and_greys_uep_sites_with_relaxed_reason(qapp, project) -> None:
    store_grouped_uep_search(
        project.doc, project.host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
    )
    dialog = _dialog(project.doc, select=_request(project.doc))

    # Can be used here is checked by default and hides the UEP site.
    assert dialog.can_be_used_box.isChecked()
    assert all(row.origin_kind != STOPPING_SITE_UEP_ORIGIN for row in dialog.shown_rows())

    # Unticking Can be used here reveals the UEP site greyed with the exact tooltip reason.
    dialog.can_be_used_box.setChecked(False)
    uep_index = next(
        index
        for index, row in enumerate(dialog.shown_rows())
        if row.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )
    uep_row = dialog.shown_rows()[uep_index]
    check_item = dialog.table.item(uep_index, 0)
    name_item = dialog.table.item(uep_index, 1)
    assert not (check_item.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert check_item.toolTip() == NEEDS_RELAXED_STRUCTURE_REASON
    assert NEEDS_RELAXED_STRUCTURE_REASON in name_item.toolTip()
    dialog.set_chosen(uep_row.site_id, True)
    assert uep_row.site_id not in dialog.chosen_sites()
    dialog.reject()


def test_select_mode_allows_unrelaxed_and_already_selected_sites(qapp, project) -> None:
    _pin(project)
    store_grouped_uep_search(
        project.doc, project.host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 3)]
    )
    uep_record = next(
        record
        for record in stopping_sites(project.doc)
        if record.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )
    request = SiteSelectionRequest(
        prompt="Select muon sites",
        on_page=frozenset({str(project.low_a.id)}),
        allow_unrelaxed=True,
        allow_already_selected=True,
    )
    dialog = _dialog(project.doc, select=request)
    dialog.pinned_only_box.setChecked(False)

    # Already-on-page pinned site starts unticked (predictable) yet enabled and checkable,
    # while the other pinned site starts ticked.
    low_a_check = _check(dialog, "8c · site 1")
    high_check = _check(dialog, "4b · site 2")
    uep_check = _check(dialog, uep_record.name)
    assert low_a_check.checkState() == Qt.CheckState.Unchecked
    assert bool(low_a_check.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert low_a_check.toolTip() == ""
    assert high_check.checkState() == Qt.CheckState.Checked
    assert uep_check.checkState() == Qt.CheckState.Unchecked
    assert bool(uep_check.flags() & Qt.ItemFlag.ItemIsEnabled)

    # User can tick both the already-selected relaxed site and the UEP site.
    dialog.set_chosen(_record(project.doc, "8c · site 1").id, True)
    dialog.set_chosen(uep_record.id, True)
    assert dialog.chosen_keys() == [
        str(project.low_a.id),
        str(project.high.id),
        uep_record.source_key,
    ]
    assert dialog.accept_button is not None
    assert dialog.accept_button.text() == "Add 3 sites"
    assert dialog.accept_button.isEnabled()
    dialog.reject()


# --- transition states, Kind filter, diamond survey markers & reclassification ----------


def _overlay_specs(dialog: MuonSitesDialog) -> list[tuple[str, str, float]]:
    """Each overlay drawn by the catalogue's survey viewer: ``(shape, #RRGGBB, radius)``."""

    specs = []
    for spec in dialog.survey.viewer._point_overlay_specs:
        colour = "#{:02X}{:02X}{:02X}".format(*(round(value * 255) for value in spec.colors[0]))
        specs.append((spec.shape, colour, float(spec.radii[0])))
    return specs


def _store_phonon_result_for_record(
    doc,
    record,
    *,
    modes: list[dict[str, object]],
    zpe_ev: float,
    phonon_scope: str = "muon_only",
    unrelaxed_estimate: bool = False,
    unconstrained_force: float | None = None,
) -> Job:
    candidate = phonon_source_candidate_by_key(
        doc, record.source_key, include_unrelaxed_transition_states=True
    )
    assert candidate is not None
    fp = phonon_source_geometry_fingerprint(candidate)
    phonon_job = Job(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
        label=f"phonon-{record.name}",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[phonon_job.id] = phonon_job
    payload: dict[str, object] = {
        "phonon_scope": phonon_scope,
        "muon_zpe_modes": modes,
        "muon_zpe_total_eV": zpe_ev,
        "source_geometry_fingerprint": fp,
    }
    if unrelaxed_estimate:
        payload["source_unrelaxed_transition_state"] = True
        payload["unrelaxed_estimate"] = True
    else:
        payload["source_relaxation_run_id"] = str(candidate.run.id)
    if unconstrained_force is not None:
        payload["unconstrained_muon_force_eV_per_A"] = unconstrained_force
    result = Result(result_type=QUANTUM_PHONON_CALC_TYPE, data=payload)
    doc.results[result.id] = result
    run = CalculationRun(
        job_id=phonon_job.id,
        run_index=1,
        status=JobStatus.COMPLETED,
        result_id=result.id,
    )
    doc.runs[run.id] = run
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={
            "job_ids_by_label": {record.source_key: str(phonon_job.id)},
            "source_geometry_fingerprints_by_label": {record.source_key: fp},
            **(
                {}
                if unrelaxed_estimate
                else {
                    "source_relaxation_run_ids_by_label": {record.source_key: str(candidate.run.id)}
                }
            ),
        },
    )
    doc.calculations[definition.id] = definition
    return phonon_job


def test_kind_filter_narrows_rows_and_persists_in_browse_mode_only(qapp, project) -> None:
    _pin(project)
    ts = create_transition_state_site(
        project.doc,
        (0.5, 0.5, 0.5),
        name="Saddle A",
        origin="symmetry_locus",
        metadata={"locus_dimension": 0, "site_symmetry": "m-3m"},
    )

    dialog = _dialog(project.doc)
    assert [dialog.kind_combo.itemText(i) for i in range(dialog.kind_combo.count())] == [
        "All",
        "Stopping sites",
        "Transition states",
    ]
    assert dialog.kind_combo.currentData() == "all"
    assert dialog.pinned_only_box.isChecked()
    assert _names(dialog) == ["8c · site 1", "4b · site 2"]

    # Switching to Transition states disables Pinned only (TS are never pinned) and shows TS rows.
    dialog.kind_combo.setCurrentIndex(dialog.kind_combo.findData("transition_states"))
    assert _names(dialog) == ["Saddle A"]
    assert not dialog.pinned_only_box.isEnabled()
    assert not dialog.pinned_only_box.isChecked()
    assert dialog.pinned_only_box.toolTip() == TRANSITION_STATE_PINNED_TIP
    assert dialog.clear_filters_button.isEnabled()
    dialog.accept()

    assert dialog.changed
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["kind"] == "transition_states"

    # Reopening in browse mode restores the saved Kind filter.
    reopened = _dialog(project.doc)
    assert reopened.kind_combo.currentData() == "transition_states"
    assert [row.site_id for row in reopened.shown_rows()] == [ts.id]

    # Switching back to All and closing omits the default "kind" key from ui_state.
    reopened.kind_combo.setCurrentIndex(reopened.kind_combo.findData("all"))
    assert reopened.pinned_only_box.isEnabled() and reopened.pinned_only_box.isChecked()
    reopened.accept()
    assert "kind" not in project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]


def test_select_mode_presets_kind_greys_ineligible_and_preserves_browse_preference(
    qapp, project
) -> None:
    _pin(project)
    ts = create_transition_state_site(
        project.doc,
        (0.5, 0.5, 0.5),
        name="Saddle B",
        origin="symmetry_locus",
        metadata={"locus_dimension": 2, "site_symmetry": "m"},
    )
    project.doc.ui_state[SITE_CATALOGUE_STATE_KEY] = {
        "search": "",
        "charge_state": "",
        "analysis": "",
        "pinned_only": False,
        "kind": "transition_states",
    }

    # Equilibrium-only picker pre-selects Stopping sites and disables Transition states.
    eq_dialog = _dialog(project.doc, select=_request(project.doc))
    assert eq_dialog.kind_combo.currentData() == "stopping_sites"
    eq_model = eq_dialog.kind_combo.model()
    assert isinstance(eq_model, QStandardItemModel)
    ts_idx = eq_dialog.kind_combo.findData("transition_states")
    assert not eq_model.item(ts_idx).isEnabled()
    assert eq_dialog.kind_combo.itemData(ts_idx, Qt.ItemDataRole.ToolTipRole) == (
        TRANSITION_STATE_NOT_ACCEPTED_REASON
    )
    assert "Saddle B" not in _names(eq_dialog)

    # Clearing filters shows every site, with the transition state greyed and uncheckable.
    eq_dialog.clear_filters_button.click()
    assert "Saddle B" in _names(eq_dialog)
    ts_check = _check(eq_dialog, "Saddle B")
    assert not (ts_check.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert ts_check.toolTip() == TRANSITION_STATE_NOT_ACCEPTED_REASON
    eq_dialog.set_chosen(ts.id, True)
    assert ts.id not in eq_dialog.chosen_sites()
    eq_dialog.reject()

    # Browse preference was NOT overwritten by select mode.
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["kind"] == "transition_states"

    # Transition-state-only picker pre-selects Transition states and disables Stopping sites.
    ts_request = SiteSelectionRequest(
        prompt="Select transition state",
        accepted_kinds="transition_states",
        allow_unrelaxed=True,
        many=False,
    )
    ts_dialog = _dialog(project.doc, select=ts_request)
    assert ts_dialog.kind_combo.currentData() == "transition_states"
    ts_model = ts_dialog.kind_combo.model()
    assert isinstance(ts_model, QStandardItemModel)
    ss_idx = ts_dialog.kind_combo.findData("stopping_sites")
    assert not ts_model.item(ss_idx).isEnabled()
    assert ts_dialog.kind_combo.itemData(ss_idx, Qt.ItemDataRole.ToolTipRole) == (
        STOPPING_SITE_NOT_ACCEPTED_REASON
    )
    assert _names(ts_dialog) == ["Saddle B"]
    ts_dialog.set_chosen(ts.id, True)
    assert ts_dialog.chosen_keys() == [ts.source_key]

    ts_dialog.clear_filters_button.click()
    ss_check = _check(ts_dialog, "8c · site 1")
    assert not (ss_check.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert ss_check.toolTip() == STOPPING_SITE_NOT_ACCEPTED_REASON
    ts_dialog.reject()

    # Picker with accepted_kinds="all" keeps every kind enabled.
    all_request = SiteSelectionRequest(
        prompt="Select sites for quantum corrections",
        accepted_kinds="all",
        allow_unrelaxed=True,
    )
    all_dialog = _dialog(project.doc, select=all_request)
    assert all_dialog.kind_combo.currentData() == "all"
    all_model = all_dialog.kind_combo.model()
    assert isinstance(all_model, QStandardItemModel)
    assert all(all_model.item(i).isEnabled() for i in range(all_dialog.kind_combo.count()))
    all_dialog.reject()

    # Saved browse preference remains intact after all select-mode visits.
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["kind"] == "transition_states"


def test_cell_survey_renders_diamond_markers_and_updates_on_theme_switch(qapp, project) -> None:
    ts = create_transition_state_site(
        project.doc,
        (0.5, 0.5, 0.5),
        name="Diamond TS",
        origin="symmetry_locus",
        metadata={"locus_dimension": 0},
    )
    theme_module.apply_theme(qapp, "light")
    dialog = _dialog(project.doc, site_id=ts.id)
    try:
        dialog.survey.create_viewer()
        assert dialog.survey.viewer is not None

        light_ts_colour = theme_module.structure_overlay_colours(
            theme_module.light_palette()
        ).transition_state_marker
        muon_colour = theme_module.structure_overlay_colours(theme_module.light_palette()).muon
        highlight_colour = theme_module.structure_overlay_colours(
            theme_module.light_palette()
        ).highlight

        specs = _overlay_specs(dialog)
        # 3 stopping-site spheres, 1 transition-state diamond, plus 1 diamond halo on the selected TS.
        assert sum(shape == "sphere" and colour == muon_colour for shape, colour, _ in specs) == 3
        assert (
            sum(shape == "diamond" and colour == light_ts_colour for shape, colour, _ in specs) == 1
        )
        assert specs[-1][0] == "diamond" and specs[-1][1] == highlight_colour

        # Switching to Dark theme re-renders the transition-state diamond with the Dark token.
        theme_module.apply_theme(qapp, "dark")
        qapp.processEvents()
        dark_ts_colour = theme_module.structure_overlay_colours(
            theme_module.dark_palette()
        ).transition_state_marker
        assert dark_ts_colour != light_ts_colour
        dark_specs = _overlay_specs(dialog)
        assert (
            sum(shape == "diamond" and colour == dark_ts_colour for shape, colour, _ in dark_specs)
            == 1
        )

        # Switching back to Light restores the Light token.
        theme_module.apply_theme(qapp, "light")
        qapp.processEvents()
        restored_specs = _overlay_specs(dialog)
        assert (
            sum(
                shape == "diamond" and colour == light_ts_colour
                for shape, colour, _ in restored_specs
            )
            == 1
        )
    finally:
        dialog.reject()
        theme_module.apply_theme(qapp, "light")


def test_transition_state_fact_card_shows_locus_force_hessian_zpe_and_energy_barriers_links(
    qapp, project
) -> None:
    # 1) Unrelaxed NEB interior peak with an unrelaxed pre-screen Hessian & Energy Barriers link.
    neb_ts = create_transition_state_site(
        project.doc,
        (0.25, 0.25, 0.25),
        name="NEB peak TS",
        origin="neb_peak",
    )
    _store_phonon_result_for_record(
        project.doc,
        neb_ts,
        modes=[
            {"frequency_cm": -410.0, "muon_weight": 0.99},
            {"frequency_cm": 1150.0, "muon_weight": 0.99},
            {"frequency_cm": 1220.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.75,
        phonon_scope="muon_only",
        unrelaxed_estimate=True,
    )
    project.doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
        "generated_sources": [{"key": "hop-1", "label": "8c · site 1 → 4b · site 2"}],
        "row_settings": {
            "hop-1": {
                "saddle_site_id": str(neb_ts.id),
                "saddle_source_key": neb_ts.source_key,
            }
        },
    }

    # 2) Relaxed TS (reclassified from low_b) with symmetry locus, physical |F_μ|, and muon Hessian.
    low_b_record = _record(project.doc, "low_b")
    set_stopping_site_kind(project.doc, low_b_record.id, "transition_state")
    relaxed_ts = project.doc.stopping_sites[low_b_record.id]
    project.doc.sites[project.low_b.id].properties["transition_state"] = {
        "origin": "symmetry_locus",
        "locus_dimension": 2,
        "site_symmetry": "m",
    }
    relax_job_id = relaxed_ts.representative_job_id
    assert relax_job_id is not None
    relax_run = next(run for run in project.doc.runs.values() if run.job_id == relax_job_id)
    assert relax_run.result_id is not None
    project.doc.results[relax_run.result_id].data["unconstrained_muon_force_eV_per_A"] = 0.012
    _store_phonon_result_for_record(
        project.doc,
        relaxed_ts,
        modes=[
            {"frequency_cm": -520.0, "muon_weight": 0.99},
            {"frequency_cm": 1300.0, "muon_weight": 0.99},
            {"frequency_cm": 1400.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.835,
        phonon_scope="muon_only",
        unrelaxed_estimate=False,
    )

    # 3) Symmetry-derived loci without explicit metadata: 0D point, 1D line, and 3D general.
    point_ts = create_transition_state_site(
        project.doc,
        (0.5, 0.5, 0.5),
        name="Point TS",
        origin="manual",
    )
    line_ts = create_transition_state_site(
        project.doc,
        (0.25, 0.0, 0.0),
        name="Line TS",
        origin="manual",
    )
    general_ts = create_transition_state_site(
        project.doc,
        (0.13, 0.27, 0.41),
        name="General TS",
        origin="manual",
    )

    dialog = _dialog(project.doc, site_id=neb_ts.id)
    neb_facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert neb_facts["Kind"] == "Transition state"
    assert neb_facts["Symmetry locus"] == "NEB interior peak"
    assert neb_facts["Relaxation"] == "Unrelaxed"
    assert neb_facts["Pre-constraint |F_μ|"] == "n/a"
    assert neb_facts["Hessian"] == "1 imag (unrelaxed estimate)"
    assert neb_facts["ZPE"] == "750 meV"
    assert "Relaxed with" not in neb_facts
    link_texts = [button.accessibleName() for button in dialog.link_buttons]
    assert "Energy Barriers: 8c · site 1 → 4b · site 2 →" in link_texts
    assert any(text.startswith("Quantum Corrections:") for text in link_texts)

    # Select relaxed TS and inspect its provenance facts.
    assert dialog.select_site(relaxed_ts.id)
    relaxed_facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert relaxed_facts["Kind"] == "Transition state"
    assert relaxed_facts["Symmetry locus"] == "2D mirror (m)"
    assert relaxed_facts["Relaxation"] == "Relaxed"
    assert relaxed_facts["Pre-constraint |F_μ|"] == "0.012 eV/Å"
    assert relaxed_facts["Hessian"] == "1 imag (muon Hessian)"
    assert relaxed_facts["ZPE"] == "835 meV"
    assert "Relaxed with" in relaxed_facts

    # Symmetry-derived loci without explicit metadata resolve 0D point, 1D line, and 3D general.
    assert dialog.select_site(point_ts.id)
    point_facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert point_facts["Symmetry locus"].startswith("0D point")

    assert dialog.select_site(line_ts.id)
    line_facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert line_facts["Symmetry locus"].startswith("1D line")

    assert dialog.select_site(general_ts.id)
    gen_facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert gen_facts["Symmetry locus"] == "3D general"
    assert gen_facts["Hessian"] == "Not run"
    assert gen_facts["ZPE"] == "—"

    # Clicking the Energy Barriers saddle Used in link navigates to energy_barriers at hop-1.
    assert dialog.select_site(neb_ts.id)
    eb_link = next(
        button
        for button in dialog.link_buttons
        if button.accessibleName() == "Energy Barriers: 8c · site 1 → 4b · site 2 →"
    )
    eb_link.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.requested_route == ("energy_barriers", "hop-1", "8c · site 1 → 4b · site 2")


def test_reclassify_button_confirms_reclassifies_roundtrip_and_disables_ineligible(
    qapp, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(project)
    unrelaxed_ts = create_transition_state_site(
        project.doc,
        (0.5, 0.5, 0.5),
        name="Unrelaxed TS",
    )
    store_grouped_uep_search(
        project.doc, project.host, label="FeO UEP", minima=[((0.25, 0.25, 0.25), -16.0, 2)]
    )
    uep_record = next(
        rec for rec in stopping_sites(project.doc) if rec.origin_kind == STOPPING_SITE_UEP_ORIGIN
    )
    pinned_site = _record(project.doc, "8c · site 1")
    rename_stopping_site(project.doc, pinned_site.id, "Custom site")
    set_site_notes(project.doc, pinned_site.id, "Keep this note")
    # Add an unsubmitted Hyperfine Coupling row so confirmation explains downstream impact.
    hf_def = CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_SET_CALC_TYPE,
        parameters=_chosen(pinned_site, "Custom site"),
    )
    project.doc.calculations[hf_def.id] = hf_def

    dialog = _dialog(project.doc, site_id=pinned_site.id)
    dialog.pinned_only_box.setChecked(False)
    dialog.survey.create_viewer()

    # 1) UEP record disables reclassification cleanly.
    assert dialog.select_site(uep_record.id)
    assert not dialog.reclassify_button.isEnabled()
    assert "UEP" in dialog.reclassify_button.toolTip()

    # 2) Unrelaxed TS disables Mark as stopping site with clear explanation.
    assert dialog.select_site(unrelaxed_ts.id)
    assert dialog.reclassify_button.text() == MARK_AS_STOPPING_SITE_TEXT
    assert not dialog.reclassify_button.isEnabled()
    assert "Relax" in dialog.reclassify_button.toolTip()

    # 3) Stopping site offers Mark as transition state; cancelling changes nothing.
    assert dialog.select_site(pinned_site.id)
    assert dialog.reclassify_button.text() == MARK_AS_TRANSITION_STATE_TEXT
    assert dialog.reclassify_button.isEnabled()
    prompts: list[tuple[str, str, str, str]] = []

    def _reject_confirm(_parent, title, text, detail="", accept_label="Remove", **_kwargs) -> bool:
        prompts.append((title, text, detail, accept_label))
        return False

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _reject_confirm)
    dialog.reclassify_button.click()
    assert len(prompts) == 1
    assert prompts[0][0] == MARK_AS_TRANSITION_STATE_TEXT
    assert prompts[0][3] == MARK_AS_TRANSITION_STATE_TEXT
    assert "clears 1 grouping and the pinned summary" in prompts[0][2]
    assert "changes 1 downstream row" in prompts[0][2]
    assert not dialog.changed
    assert project.doc.stopping_sites[pinned_site.id].origin_kind != (
        STOPPING_SITE_TRANSITION_STATE_ORIGIN
    )

    # 4) Confirming reclassifies Stopping site -> Transition state, updates FactCard & diamond marker.
    def _accept_confirm(_parent, title, text, detail="", accept_label="Remove", **_kwargs) -> bool:
        prompts.append((title, text, detail, accept_label))
        return True

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _accept_confirm)
    dialog.reclassify_button.click()
    assert dialog.changed
    migrated = project.doc.stopping_sites[pinned_site.id]
    assert migrated.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
    assert migrated.name == "Custom site"
    assert migrated.notes == "Keep this note"
    assert dialog.selected_row().site_id == pinned_site.id
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["Kind"] == "Transition state"
    assert dialog.reclassify_button.text() == MARK_AS_STOPPING_SITE_TEXT
    assert dialog.reclassify_button.isEnabled()
    # Selected site's highlight halo is now a diamond.
    assert _overlay_specs(dialog)[-1][0] == "diamond"

    # 5) Confirming Mark as stopping site moves it back to stopping sites and restores sphere marker.
    dialog.reclassify_button.click()
    restored = project.doc.stopping_sites[pinned_site.id]
    assert restored.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    assert restored.name == "Custom site"
    assert restored.notes == "Keep this note"
    facts_after = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts_after["Kind"] == "Stopping site"
    assert dialog.reclassify_button.text() == MARK_AS_TRANSITION_STATE_TEXT
    assert _overlay_specs(dialog)[-1][0] == "sphere"
    dialog.reject()


def test_reclassifying_from_site_catalogue_refreshes_loaded_relaxation_analysis_workspace(
    qapp, shown_main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, doc, host = host_project(tmp_path, "ReclassifySync")
    low_a, _low_b, _high, workspace = two_site_project(doc, host)
    store_muon_sites_summary_snapshot(
        doc,
        POSITIVE_MUON_CHARGE_STATE,
        {"workspace_id": workspace["id"], "host_structure_id": workspace["host_structure_id"]},
    )
    pinned_site = _record(doc, "8c · site 1")
    detached_job_id = str(relaxation_job_id(doc, low_a))
    service.save_project(doc)

    window = shown_main_window
    window.open_project(doc.project_root)
    loaded = window._document
    assert loaded is not None

    # Visit Relaxation Analysis so it loads the grouped workspace into memory, then leave the page.
    window.show_page("muon_analysis")
    qapp.processEvents()
    assert window._relaxation_analysis_view._workspaces
    assert detached_job_id in window._relaxation_analysis_view._workspaces[0]["job_ids"]
    assert window._relaxation_analysis_view._workspaces[0]["clustering"].get("result") is not None

    window.show_page("project_home")
    qapp.processEvents()

    def _reclassify_on_exec(dialog: MuonSitesDialog) -> int:
        dialog.reclassify(pinned_site.id, "transition_state")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MuonSitesDialog, "exec", _reclassify_on_exec)
    window._site_catalogue.open()
    qapp.processEvents()

    # The loaded Relaxation Analysis view must be refreshed immediately so its in-memory copy
    # cannot write the detached relaxation or cleared grouping back into the document.
    loaded_ws = window._relaxation_analysis_view._workspaces[0]
    assert detached_job_id not in loaded_ws["job_ids"]
    assert loaded_ws["clustering"].get("result") is None
    assert loaded.project.muon_sites_summary == {}

    window._analysis_workspaces_controller.store_workspaces(
        window._relaxation_analysis_view._workspaces
    )
    doc_ws = loaded.analysis_workspaces[UUID(workspace["id"])]
    assert UUID(detached_job_id) not in doc_ws.job_ids
    assert doc_ws.clustering.get("result") is None


def test_jobs_controller_persists_unconstrained_muon_force_for_site_catalogue_facts(
    qapp, shown_main_window, tmp_path: Path
) -> None:
    from mufinder.castep_io.cell_parser import parse_cell_text
    from mufinder.castep_io.output_parser import parse_castep_output
    from mufinder.services.job_artifacts import ParsedJobArtifacts

    service, doc, host = host_project(tmp_path, "ForceIngest")
    _low_a, low_b, _high, _workspace = two_site_project(doc, host)
    low_b_record = _record(doc, "low_b")
    set_stopping_site_kind(doc, low_b_record.id, "transition_state")
    job_id = doc.stopping_sites[low_b_record.id].representative_job_id
    assert job_id is not None
    service.save_project(doc)

    window = shown_main_window
    window.open_project(doc.project_root)
    loaded = window._document
    assert loaded is not None
    job = loaded.jobs[job_id]
    job.status = JobStatus.ACTIVE

    castep_file = tmp_path / "ts.castep"
    castep_file.write_text(
        "\n".join(
            [
                "Final energy = -100.0000 eV",
                "******************** Symmetrised Forces ********************",
                " *  Fe              1       0.00000    0.00000    0.00000  *",
                " *  H:mu            1       0.00000    0.04200    0.00000  *",
                "************************************************************",
                "BFGS: Geometry optimization completed successfully.",
                "Total time          =       1.00 s",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_castep_output(castep_file)
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.042)

    relaxed_cell = parse_cell_text(
        "\n".join(
            [
                "%BLOCK LATTICE_CART",
                "4.0 0.0 0.0",
                "0.0 4.0 0.0",
                "0.0 0.0 4.0",
                "%ENDBLOCK LATTICE_CART",
                "%BLOCK POSITIONS_FRAC",
                "Fe 0.0 0.0 0.0",
                "H:mu 0.5 0.5 0.5",
                "%ENDBLOCK POSITIONS_FRAC",
            ]
        )
    )
    artifacts = ParsedJobArtifacts(relaxed_cell=relaxed_cell, lattice_abc=(4.0, 4.0, 4.0))
    window._jobs._record_finished_job(job, parsed, artifacts)
    latest_run = max(
        (run for run in loaded.runs.values() if run.job_id == job.id),
        key=lambda run: run.run_index,
    )
    assert latest_run.result_id is not None
    stored_data = loaded.results[latest_run.result_id].data
    assert stored_data["unconstrained_muon_force_eV_per_A"] == pytest.approx(0.042)
    assert stored_data["unconstrained_muon_force_vector_eV_per_A"] == pytest.approx(
        [0.0, 0.042, 0.0]
    )

    dialog = _dialog(loaded, site_id=low_b_record.id)
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["Pre-constraint |F_μ|"] == "0.042 eV/Å"
    dialog.reject()


def test_open_catalogue_refreshes_hessian_and_zpe_when_phonon_job_changes(qapp, project) -> None:
    low_b_record = _record(project.doc, "low_b")
    set_stopping_site_kind(project.doc, low_b_record.id, "transition_state")
    ts = project.doc.stopping_sites[low_b_record.id]

    dialog = _dialog(project.doc, site_id=ts.id)
    facts_before = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts_before["Hessian"] == "Not run"
    assert facts_before["ZPE"] == "—"

    phonon_job = _store_phonon_result_for_record(
        project.doc,
        ts,
        modes=[
            {"frequency_cm": -520.0, "muon_weight": 0.99},
            {"frequency_cm": 1300.0, "muon_weight": 0.99},
            {"frequency_cm": 1400.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.835,
        phonon_scope="muon_only",
        unrelaxed_estimate=False,
    )
    assert dialog.refresh_if_changed()
    facts_after = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts_after["Hessian"] == "1 imag (muon Hessian)"
    assert facts_after["ZPE"] == "835 meV"

    # Resetting the phonon job reverts the open catalogue's Hessian and ZPE facts immediately.
    phonon_job.status = JobStatus.DEFINED
    assert dialog.refresh_if_changed()
    facts_reset = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts_reset["Hessian"] == "Not run"
    assert facts_reset["ZPE"] == "—"
    dialog.reject()


def test_earlier_geometry_phonon_force_is_not_mixed_with_current_facts_or_verdict(
    qapp, project
) -> None:
    low_b_record = _record(project.doc, "low_b")
    set_stopping_site_kind(project.doc, low_b_record.id, "transition_state")
    ts = project.doc.stopping_sites[low_b_record.id]
    relax_job_id = ts.representative_job_id
    assert relax_job_id is not None
    relax_run = next(run for run in project.doc.runs.values() if run.job_id == relax_job_id)
    assert relax_run.result_id is not None

    # Case A: Current relaxation has no force; earlier-geometry phonon carries a stale 0.25 eV/Å force.
    phonon_job = _store_phonon_result_for_record(
        project.doc,
        ts,
        modes=[
            {"frequency_cm": -520.0, "muon_weight": 0.99},
            {"frequency_cm": 1300.0, "muon_weight": 0.99},
            {"frequency_cm": 1400.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.835,
        phonon_scope="muon_only",
        unrelaxed_estimate=False,
        unconstrained_force=0.25,
    )
    phonon_run = next(run for run in project.doc.runs.values() if run.job_id == phonon_job.id)
    assert phonon_run.result_id is not None
    phonon_data = project.doc.results[phonon_run.result_id].data
    phonon_data["source_geometry_fingerprint"] = "earlier-fingerprint"
    phonon_data["source_relaxation_run_id"] = "00000000-0000-0000-0000-000000000001"

    dialog = _dialog(project.doc, site_id=ts.id)
    facts_a = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts_a["Pre-constraint |F_μ|"] == "n/a"
    assert facts_a["Hessian"].endswith("(earlier geometry)")
    assert facts_a["ZPE"] == "835 meV (earlier geometry)"
    dialog.reject()

    # Case B: Current relaxation has a large force (0.25 eV/Å); earlier-geometry phonon has no force.
    # The current relaxation force must NOT be injected into the earlier geometry's Hessian verdict.
    phonon_data.pop("unconstrained_muon_force_eV_per_A", None)
    project.doc.results[relax_run.result_id].data["unconstrained_muon_force_eV_per_A"] = 0.25

    dialog_b = _dialog(project.doc, site_id=ts.id)
    facts_b = dict(item for group in dialog_b.fact_card.facts() for item in group)
    assert facts_b["Pre-constraint |F_μ|"] == "0.250 eV/Å"
    assert facts_b["Hessian"] == "1 imag (muon Hessian) (earlier geometry)"
    dialog_b.reject()


def test_reclassify_confirmation_uses_deduplicated_preview_and_mentions_sibling_grouping(
    qapp, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_SET_CALC_TYPE

    _pin(project)
    pinned_site = _record(project.doc, "8c · site 1")
    source_entry = {
        "key": "hop-1",
        "label": "8c · site 1 → 4b · site 2",
        "reactant_job_id": str(pinned_site.representative_job_id),
        "reactant_site_id": str(project.low_a.id),
        "charge_state": POSITIVE_MUON_CHARGE_STATE,
    }
    # Same Energy Barriers path appears in both form state and calculation definition (must count once).
    project.doc.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {
        "generated_sources": [dict(source_entry)]
    }
    eb_def = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={"configuration": {"sources": [dict(source_entry)]}},
    )
    project.doc.calculations[eb_def.id] = eb_def

    preview = preview_stopping_site_kind_change(project.doc, pinned_site.id, "transition_state")
    assert preview.can_change
    assert preview.cleared_grouped_workspace_names == ("Analysis",)
    assert preview.cleared_pin_charges == (POSITIVE_MUON_CHARGE_STATE,)
    assert preview.affected_unsubmitted_rows == ("energy_barriers:hop-1",)

    captured: list[str] = []
    names: list[str] = []

    def _capture(_parent, _title, _text, detail="", detailed_text="", **_kwargs) -> bool:
        captured.append(detail)
        names.append(detailed_text)
        return False

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _capture)
    dialog = _dialog(project.doc, site_id=pinned_site.id)
    dialog.reclassify_button.click()
    assert len(captured) == 1
    assert captured[0] == (
        "This detaches the site from 1 analysis workspace, clears 1 grouping and the pinned "
        "summary, and changes 1 downstream row."
    )
    # The details name the grouping, the pin, the sibling site and the row once, the hop
    # by its name on its page.
    assert names[0].splitlines()[2:] == [
        "Clears the grouping in 'Analysis', sibling sites included",
        "Clears the pinned Muon Sites summary for the positive muon; site names taken from it "
        "revert to their defaults",
        "Sibling site becomes an ungrouped relaxation and keeps its notes and the rows that use it",
        "Sibling site '4b · site 2' → 'high'",
        "Reads stale: Energy Barriers: '8c · site 1 → 4b · site 2'",
        "Completed downstream results are kept",
    ]
    dialog.reject()


def test_reclassifying_relaxes_blocking_filter_to_keep_site_visible_and_selected(
    qapp, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_transition_state_site(project.doc, (0.5, 0.5, 0.5), name="Other TS")
    low_b_record = _record(project.doc, "low_b")
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_kw: True)

    # Filter to Stopping sites only; reclassify low_b while other stopping sites still exist.
    dialog = _dialog(project.doc, site_id=low_b_record.id)
    dialog.kind_combo.setCurrentIndex(dialog.kind_combo.findData("stopping_sites"))
    assert dialog.select_site(low_b_record.id)
    dialog.reclassify_button.click()
    assert dialog.kind_combo.currentData() == "all"
    assert dialog.selected_row() is not None
    assert dialog.selected_row().site_id == low_b_record.id
    # Closing persists the user's explicit Stopping sites filter, NOT the temporary All override.
    dialog.accept()
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["kind"] == "stopping_sites"

    # Reopen and filter to Transition states only; reclassify low_b back while Other TS still exists.
    dialog_2 = _dialog(project.doc, site_id=low_b_record.id)
    dialog_2.kind_combo.setCurrentIndex(dialog_2.kind_combo.findData("transition_states"))
    assert dialog_2.select_site(low_b_record.id)
    dialog_2.reclassify_button.click()
    assert dialog_2.kind_combo.currentData() == "all"
    assert dialog_2.selected_row() is not None
    assert dialog_2.selected_row().site_id == low_b_record.id
    dialog_2.accept()
    assert project.doc.ui_state[SITE_CATALOGUE_STATE_KEY]["kind"] == "transition_states"


def test_historical_hessian_keeps_its_own_provenance_after_relaxation_reset(qapp, project) -> None:
    low_b_record = _record(project.doc, "low_b")
    set_stopping_site_kind(project.doc, low_b_record.id, "transition_state")
    ts = project.doc.stopping_sites[low_b_record.id]
    relax_job_id = ts.representative_job_id
    assert relax_job_id is not None

    # Store a relaxed phonon result that failed stationarity (|F_μ| = 0.25 > 0.05 eV/Å).
    _store_phonon_result_for_record(
        project.doc,
        ts,
        modes=[
            {"frequency_cm": -520.0, "muon_weight": 0.99},
            {"frequency_cm": 1300.0, "muon_weight": 0.99},
            {"frequency_cm": 1400.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.835,
        phonon_scope="muon_only",
        unrelaxed_estimate=False,
        unconstrained_force=0.25,
    )

    # Reset the relaxation so the TS becomes unrelaxed; the historical phonon verdict must stay
    # non-stationary (from its own relaxed provenance), never flipping into an unrelaxed estimate.
    relax_job = project.doc.jobs[relax_job_id]
    relax_job.status = JobStatus.DEFINED
    reconcile_after_relaxation_change(project.doc, [relax_job])

    dialog = _dialog(project.doc, site_id=ts.id)
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["Relaxation"] == "Unrelaxed"
    assert facts["Pre-constraint |F_μ|"] == "n/a"
    assert facts["Hessian"] == "non-stationary (|F_μ| > tol) ⚠ (earlier geometry)"
    dialog.reject()


def test_current_phonon_force_and_tolerance_match_energy_barriers_precedence(qapp, project) -> None:
    low_b_record = _record(project.doc, "low_b")
    set_stopping_site_kind(project.doc, low_b_record.id, "transition_state")
    ts = project.doc.stopping_sites[low_b_record.id]
    relax_job_id = ts.representative_job_id
    assert relax_job_id is not None
    relax_run = next(run for run in project.doc.runs.values() if run.job_id == relax_job_id)
    assert relax_run.result_id is not None
    project.doc.results[relax_run.result_id].data["unconstrained_muon_force_eV_per_A"] = 0.01
    project.doc.results[relax_run.result_id].data["geom_force_tol_eV_per_A"] = 0.05

    # Current phonon result carries its own force (0.08) and tolerance (0.10 -> stationary),
    # which must win over the relaxation's 0.01 / 0.05 (matching source_candidates.py).
    phonon_job = _store_phonon_result_for_record(
        project.doc,
        ts,
        modes=[
            {"frequency_cm": -520.0, "muon_weight": 0.99},
            {"frequency_cm": 1300.0, "muon_weight": 0.99},
            {"frequency_cm": 1400.0, "muon_weight": 0.99},
        ],
        zpe_ev=0.835,
        phonon_scope="muon_only",
        unrelaxed_estimate=False,
        unconstrained_force=0.08,
    )
    phonon_run = next(run for run in project.doc.runs.values() if run.job_id == phonon_job.id)
    assert phonon_run.result_id is not None
    project.doc.results[phonon_run.result_id].data["geom_force_tol_eV_per_A"] = 0.10

    dialog = _dialog(project.doc, site_id=ts.id)
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["Pre-constraint |F_μ|"] == "0.080 eV/Å"
    assert facts["Hessian"] == "1 imag (muon Hessian)"
    dialog.reject()


def test_charge_specific_by_charge_ts_metadata_is_used_for_symmetry_locus(qapp, project) -> None:
    ts = create_transition_state_site(
        project.doc,
        (0.13, 0.27, 0.41),
        name="By-charge TS",
        origin="symmetry_locus",
        metadata={
            "locus_dimension": 3,
            "by_charge": {
                POSITIVE_MUON_CHARGE_STATE: {
                    "locus_dimension": 1,
                    "site_symmetry": "mm2",
                }
            },
        },
    )

    dialog = _dialog(project.doc, site_id=ts.id)
    facts = dict(item for group in dialog.fact_card.facts() for item in group)
    assert facts["Symmetry locus"] == "1D line (mm2)"
    dialog.reject()


def test_marking_a_grouped_site_as_a_transition_state_keeps_its_siblings(
    qapp, tmp_path: Path, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    """The catalogue's question says the siblings keep their names, notes and rows, and
    after it each sibling is the same site, listed under the name the question gave."""

    from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
    from mufinder.services.project_service import ProjectService
    from mufinder.services.site_reclassification import site_reclassification_impact
    from tests.support.energy_barriers import grouped_siblings_project

    project = grouped_siblings_project(ProjectService(), tmp_path)
    document = project.document
    dialog = _dialog(document, site_id=project.site.id)
    dialog.pinned_only_box.setChecked(False)
    try:
        assert dialog.select_site(project.site.id)
        expected = site_reclassification_impact(
            document,
            preview_stopping_site_kind_change(document, project.site.id, "transition_state"),
        )
        dialog.reclassify_button.click()

        (prompt,) = confirmed_destructive_actions
        # The catalogue shows the shared confirmation's text as it is.
        assert (prompt["detail"], prompt["detailed_text"]) == (expected.detail, expected.names)
        details = prompt["detailed_text"].splitlines()
        assert (
            "Sibling sites become ungrouped relaxations and keep their notes and the rows that "
            "use them"
        ) in details
        assert {
            "Sibling site 'Sibling custom' keeps its name",
            "Sibling site '4e · site 3' → 'Sib three'",
        } <= set(details)
        assert not any(line.startswith("Loses its site:") for line in details)
        custom = document.stopping_sites[project.custom.id]
        noted = document.stopping_sites[project.noted.id]
        assert (custom.name, noted.name, noted.notes) == (
            "Sibling custom",
            "Sib three",
            "notes on sib three",
        )
        assert {"Sibling custom", "Sib three"} <= set(_names(dialog))
        assert dialog.select_site(project.custom.id)
        field_row = document.magnetic_field_rows[project.field_row.id]
        assert field_row.stopping_site_id == custom.id
        assert str(magnetic_field_row_status_detail(document, field_row).status) == "ready"
    finally:
        dialog.reject()
