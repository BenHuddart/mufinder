"""Tests for comparison-table integration in the navigator and its routes."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mufinder.app import workflow_table_utils
from mufinder.app.project_navigator import PROJECT_HOME_ROUTE
from mufinder.app.workflow_controllers.comparison_tables import comparison_route
from mufinder.domain.models import ComparisonTable, Structure
from mufinder.services.project_service import ProjectService
from tests.support.main_window import open_project_with_host


def test_main_window_adds_and_deletes_comparison_subtab(
    main_window, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "comparison_ui.mufinder", "ComparisonUI")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    table = ComparisonTable(
        label="Comparison 1",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT-1"],
        result_data={
            "metric_definitions": [],
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    service.add_comparison_table(doc, table)
    service.save_project(doc)

    window._document = doc
    window._refresh_ui_after_project_change()

    route = comparison_route(table.id)
    assert window._project_navigator.has_route(route)

    window._set_active_route(route)
    assert window._main_stack.currentWidget() is window._comparison_tables_view
    table_widget = window._comparison_tables_view.table_widget(table.id)
    assert window._comparison_tables_view.currentWidget() is table_widget

    window._comparison_tables_controller.delete_table(table.id)
    assert table.id not in doc.comparison_tables
    assert len(confirmed_destructive_actions) == 1
    assert table.id not in service.load_project(doc.project_root).comparison_tables


def test_navigator_delete_keeps_other_open_comparison_table_and_persists(
    shown_main_window, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window = shown_main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "comparison_ui_multi.mufinder", "ComparisonUIMulti")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    table_a = ComparisonTable(
        label="Comparison A",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT-A"],
        result_data={
            "metric_definitions": [],
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    table_b = ComparisonTable(
        label="Comparison B",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT-B"],
        result_data={
            "metric_definitions": [],
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    service.add_comparison_table(doc, table_a)
    service.add_comparison_table(doc, table_b)
    service.save_project(doc)

    window._document = doc
    window._refresh_ui_after_project_change()
    window._set_active_route(comparison_route(table_b.id))
    window.show()
    QApplication.processEvents()

    view = window._project_navigator.view
    target_index = window._project_navigator.index_of(comparison_route(table_a.id))
    view.scrollTo(target_index)
    target_point = view.visualRect(target_index).center()

    # Right-clicking Comparison A while viewing Comparison B must not switch pages.
    QTest.mousePress(
        view.viewport(),
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
        target_point,
    )
    QTest.mouseRelease(
        view.viewport(),
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
        target_point,
    )
    assert window._project_navigator.active_route() == comparison_route(table_b.id)
    assert window._comparison_tables_view.currentWidget() is (
        window._comparison_tables_view.table_widget(table_b.id)
    )

    menu = window._project_navigator.context_menu(
        view.indexAt(target_point).data(Qt.ItemDataRole.UserRole)
    )
    assert menu is not None
    assert [action.text() for action in menu.actions()] == ["Delete comparison table…"]
    menu.actions()[0].trigger()

    assert table_a.id not in doc.comparison_tables
    assert table_b.id in doc.comparison_tables
    assert len(confirmed_destructive_actions) == 1
    assert window._project_navigator.active_route() == comparison_route(table_b.id)
    assert window._main_stack.currentWidget() is window._comparison_tables_view
    assert window._comparison_tables_view.currentWidget() is (
        window._comparison_tables_view.table_widget(table_b.id)
    )
    reloaded = service.load_project(doc.project_root)
    assert list(reloaded.comparison_tables) == [table_b.id]


def test_comparison_delete_button_confirms_once_through_the_shared_helper(
    main_window, tmp_path: Path, monkeypatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "comparison_delete.mufinder", "ComparisonDelete")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    table = ComparisonTable(
        label="Comparison 1",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT-1"],
        result_data={
            "metric_definitions": [],
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    service.add_comparison_table(doc, table)
    window._document = doc
    window._refresh_ui_after_project_change()

    answers = [False, True]
    prompts: list[tuple[str, str, str]] = []

    def _confirm(_parent, title, text, detail="", accept_label="Remove", *_args, **_kwargs):
        prompts.append((title, text, accept_label))
        return answers.pop(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    window._comparison_tables_view.table_widget(table.id)._delete_button.click()
    assert table.id in doc.comparison_tables

    window._comparison_tables_view.table_widget(table.id)._delete_button.click()

    assert table.id not in doc.comparison_tables
    # One prompt per click, quoting the table label.
    assert (
        prompts
        == [("Delete comparison table", "Delete comparison table 'Comparison 1'?", "Delete table")]
        * 2
    )


@pytest.fixture
def renaming_table(main_window, tmp_path: Path):
    """``(window, table, title_edit)``: a table on screen with an edited title holding focus."""

    window = main_window
    service, doc, host = open_project_with_host(window, tmp_path)
    table = ComparisonTable(
        label="Original",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT-1"],
        result_data={
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    service.add_comparison_table(doc, table)
    window._refresh_ui_after_project_change()
    window._set_active_route(comparison_route(table.id))
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)

    title_edit = window._comparison_tables_view.table_widget(table.id)._title_edit
    title_edit.setFocus()
    QApplication.processEvents()
    assert title_edit.hasFocus()
    title_edit.setText("Renamed")

    yield window, table, title_edit

    # Hidden, the window closes at clean-up without asking to save the project.
    window.hide()


def _assert_renamed_in_navigator(window, table: ComparisonTable) -> None:
    assert table.label == "Renamed"
    row = window._project_navigator.row(comparison_route(table.id))
    assert row is not None
    assert row.label == "Renamed"


def test_rename_caused_by_navigating_away_stays_on_the_new_page(renaming_table) -> None:
    window, table, _title_edit = renaming_table

    window._set_active_route("provenance_log")
    QApplication.processEvents()

    assert window._project_navigator.active_route() == "provenance_log"
    assert window._main_stack.currentWidget() is window._journal_view
    _assert_renamed_in_navigator(window, table)


def test_rename_caused_by_clicking_project_home_opens_the_home(renaming_table) -> None:
    window, table, _title_edit = renaming_table
    view = window._project_navigator.view
    index = window._project_navigator.index_of(PROJECT_HOME_ROUTE)
    view.scrollTo(index)

    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        view.visualRect(index).center(),
    )
    QApplication.processEvents()

    assert window._project_navigator.active_route() is None
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE
    assert window._main_stack.currentWidget() is window._home_page
    _assert_renamed_in_navigator(window, table)


def test_rename_caused_by_clicking_the_navigator_opens_the_clicked_page(
    renaming_table,
) -> None:
    window, table, _title_edit = renaming_table
    view = window._project_navigator.view
    index = window._project_navigator.index_of("provenance_log")
    view.scrollTo(index)

    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        view.visualRect(index).center(),
    )
    QApplication.processEvents()

    assert window._project_navigator.active_route() == "provenance_log"
    assert window._main_stack.currentWidget() is window._journal_view
    _assert_renamed_in_navigator(window, table)


def test_rename_with_enter_keeps_the_table_open(renaming_table) -> None:
    window, table, title_edit = renaming_table

    QTest.keyClick(title_edit, Qt.Key.Key_Return)
    QApplication.processEvents()

    assert window._project_navigator.active_route() == comparison_route(table.id)
    assert window._main_stack.currentWidget() is window._comparison_tables_view
    _assert_renamed_in_navigator(window, table)


def test_deleting_comparison_table_while_journal_is_open_hides_its_open_button(
    shown_main_window, tmp_path: Path, confirmed_destructive_actions
) -> None:
    window = shown_main_window
    service, doc, host = open_project_with_host(window, tmp_path)
    table = ComparisonTable(
        label="Comparison 1",
        experimental_structure_id=host.id,
        dft_structure_ids=[host.id],
        dft_labels=["DFT (relax_1)"],
        result_data={
            "experimental_values": {},
            "dft_columns": [],
            "parameter_differences": [],
            "warnings": [],
        },
    )
    service.add_comparison_table(doc, table)
    service.record_comparison_table_created(doc, table=table)
    service.save_project(doc)

    window._refresh_ui_after_project_change()
    window._set_active_route("provenance_log")
    window.show()
    QApplication.processEvents()

    route = comparison_route(table.id)
    matching_cards = [card for card in window._journal_view._cards() if card._entry.route == route]
    assert len(matching_cards) == 1
    card = matching_cards[0]
    card.set_expanded(True)
    QApplication.processEvents()
    assert card._open_button is not None
    assert card._open_button.isVisible() is True

    menu = window._project_navigator.context_menu(route)
    assert menu is not None
    menu.actions()[0].trigger()
    QApplication.processEvents()

    assert len(confirmed_destructive_actions) == 1
    assert table.id not in doc.comparison_tables
    assert window._project_navigator.active_route() == "provenance_log"
    assert window._main_stack.currentWidget() is window._journal_view
    assert card._open_button.isHidden() is True
