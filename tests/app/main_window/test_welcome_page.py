"""The welcome page: its cards, its recent entries and the shell around it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from mufinder.settings import application_settings
from mufinder.app import main_window as main_window_module
from mufinder.app import workflow_table_utils
from mufinder.app.main_window import MainWindow
from mufinder.app.navigator_panel import WIDTH_SETTINGS_KEY
from mufinder.app.project_navigator import PROJECT_HOME_ROUTE
from mufinder.app.recent_project_button import RecentProjectButton
from mufinder.app.workflow_table_utils import confirm_destructive as _real_confirm_destructive
from mufinder.services.project_service import ProjectService
from tests.support.main_window import answer_new_project
from tests.support.qt import answer_next_message_box, shown_text

_WINDOW_SIZE = (1280, 840)


def _shown(window: MainWindow) -> MainWindow:
    window.show()
    window.resize(*_WINDOW_SIZE)
    QApplication.processEvents()
    return window


@pytest.fixture
def window(main_window: MainWindow) -> Iterator[MainWindow]:
    """A shown window, closed while ``confirm_choice`` still answers its save question."""

    yield _shown(main_window)
    main_window.close()


def _dock(window: MainWindow) -> QDockWidget:
    return window.findChild(QDockWidget, "jobDashboardDock")


def _recent_buttons(window: MainWindow) -> list[RecentProjectButton]:
    return window._home_page.welcome_page.findChildren(RecentProjectButton)


def _set_recents(window: MainWindow, paths: list[str]) -> None:
    window._recent_projects.set_paths(paths)
    QApplication.processEvents()


def test_no_demo_action_exists(main_window: MainWindow) -> None:
    button_texts = [button.text() for button in main_window.findChildren(QPushButton)]
    action_texts = [action.text() for action in main_window.findChildren(QAction)]
    card_titles = [
        label.text()
        for label in main_window._home_page.welcome_page.findChildren(QLabel, "subsectionTitle")
    ]

    assert card_titles == ["New project", "Open project", "Recent projects"]
    assert not [text for text in button_texts + action_texts if "demo" in text.lower()]


def test_a_long_recent_path_leaves_the_window_minimum_width_unchanged(
    window: MainWindow, tmp_path: Path
) -> None:
    minimum = window.minimumSizeHint().width()
    width = window.width()

    long_path = str(tmp_path / ("d" * 300) / "Deep.mufinder")
    _set_recents(window, [long_path, str(tmp_path / ("e" * 300 + ".mufinder"))])

    assert window.minimumSizeHint().width() == minimum
    assert window.width() == width
    for button in _recent_buttons(window):
        assert button.minimumSizeHint().width() <= button.parentWidget().width()
        assert button.width() <= button.parentWidget().width()


def test_clicking_a_recent_entry_opens_that_project(window: MainWindow, tmp_path: Path) -> None:
    created = ProjectService().create_project(tmp_path / "CoF2.mufinder", "CoF2")
    _set_recents(window, [str(created.project_root)])

    _recent_buttons(window)[0].click()

    assert window._document is not None
    assert window._document.project_root == created.project_root


@pytest.mark.parametrize("size", [(1280, 840), (1800, 1000)])
def test_the_three_welcome_card_titles_share_a_height(
    window: MainWindow, size: tuple[int, int]
) -> None:
    window.resize(*size)
    QApplication.processEvents()

    titles = window._home_page.welcome_page.findChildren(QLabel, "subsectionTitle")

    assert len(titles) == 3
    assert len({title.height() for title in titles}) == 1


def test_navigator_and_dashboard_hidden_with_no_project(window: MainWindow) -> None:

    assert not window._project_navigator.isVisible()
    assert not _dock(window).isVisible()
    assert window._home_page.content_stack.currentWidget() is window._home_page.welcome_page
    # The welcome page fills the window's central area, with no splitter handle beside it.
    assert not window._navigator_splitter.handle(1).isVisible()
    assert window._main_stack.width() == window._navigator_splitter.width()


def test_navigator_and_dashboard_shown_after_open_project(
    window: MainWindow, tmp_path: Path
) -> None:
    created = ProjectService().create_project(tmp_path / "shown.mufinder", "Shown")

    assert window.open_project(created.project_root)
    QApplication.processEvents()

    assert window._project_navigator.isVisible()
    assert _dock(window).isVisible()
    assert window._navigator_splitter.handle(1).isVisible()
    assert window._home_page.content_stack.currentWidget() is window._home_page.project_page


def test_navigator_and_dashboard_shown_after_new_project(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer_new_project(monkeypatch, "Fresh", location=tmp_path)

    window._new_project()
    QApplication.processEvents()

    assert window._document is not None
    assert window._project_navigator.isVisible()
    assert _dock(window).isVisible()


def test_a_failed_open_leaves_the_welcome_page_alone(window: MainWindow, tmp_path: Path) -> None:

    assert not window._open_project_from_path(tmp_path / "missing.mufinder", show_errors=False)
    QApplication.processEvents()

    assert not window._project_navigator.isVisible()
    assert not _dock(window).isVisible()


def test_navigator_opens_at_its_saved_width_after_the_welcome_page(qapp, tmp_path: Path) -> None:
    created = ProjectService().create_project(tmp_path / "wide.mufinder", "Wide")
    settings = application_settings()
    settings.setValue(WIDTH_SETTINGS_KEY, 280)

    window = _shown(MainWindow())
    try:
        assert window.open_project(created.project_root)
        QApplication.processEvents()

        assert window._project_navigator.width() == 280
    finally:
        window.close()
    # Hiding and showing the panel is not a drag, so it saves nothing new.
    assert int(settings.value(WIDTH_SETTINGS_KEY)) == 280


def test_opening_a_project_does_not_resize_the_window(window: MainWindow, tmp_path: Path) -> None:
    created = ProjectService().create_project(tmp_path / "same.mufinder", "Same")
    window.resize(window.minimumSize())
    QApplication.processEvents()
    size = window.size()

    assert window.open_project(created.project_root)
    QApplication.processEvents()

    assert window.size() == size


def test_panels_appear_even_if_a_refresh_fails(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise RuntimeError("bad job entry")

    window._document = ProjectService().create_project(tmp_path / "bad.mufinder", "Bad")
    monkeypatch.setattr(window, "_refresh_jobs_table", fail)

    with pytest.raises(RuntimeError):
        window._refresh_ui_after_project_change()

    assert window._project_navigator.isVisible()
    assert _dock(window).isVisible()


def _active(window: QWidget) -> QWidget:
    """Activate ``window`` and wait until the application reports it as active."""

    window.activateWindow()
    for _attempt in range(200):
        if QApplication.activeWindow() is window:
            return window
        QTest.qWait(10)
    raise AssertionError("the window never became active")


def _assert_down_walks_the_navigator(
    window: MainWindow, rows: tuple[str, ...] = ("Journal", "Photo album", "Host Structure")
) -> None:
    """Down from where the user is reaches ``rows`` in turn, and each opens its page.

    From the project home that is Journal, Photo album, then Host Structure: the
    Prepare heading before it is stepped over.
    """

    view = window._project_navigator.view
    assert QApplication.focusWidget() is view

    walked = []
    for _press in rows:
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Down)
        QApplication.processEvents()
        assert view.selectionModel().selectedIndexes() == [view.currentIndex()]
        walked.append(view.currentIndex().data())

    assert QApplication.focusWidget() is view
    assert tuple(walked) == rows
    assert window._main_stack.currentWidget() is not window._home_page


def _open_through_the_file_menu(window: MainWindow, root: Path, monkeypatch) -> None:
    monkeypatch.setattr(window._file_dialogs, "get_existing_directory", lambda **kwargs: str(root))
    window._open_project()


def _open_from_the_command_line(window: MainWindow, root: Path, monkeypatch) -> None:
    assert window.open_project(root)


def _open_from_the_command_line_on_a_page(window: MainWindow, root: Path, monkeypatch) -> None:
    assert window.open_project(root)
    window.show_page("uep")


def _open_a_recent_entry(window: MainWindow, root: Path, monkeypatch) -> None:
    _set_recents(window, [str(root)])
    _recent_buttons(window)[0].click()


@pytest.mark.parametrize(
    "open_route",
    [_open_through_the_file_menu, _open_from_the_command_line, _open_a_recent_entry],
)
def test_keyboard_focus_lands_on_the_navigator_after_opening(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_route
) -> None:
    root = ProjectService().create_project(tmp_path / "keys.mufinder", "Keys").project_root
    _active(window)

    open_route(window, root, monkeypatch)
    QApplication.processEvents()

    assert window._document is not None
    # The project home has its own row, which is current.
    assert window._main_stack.currentWidget() is window._home_page
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE
    _assert_down_walks_the_navigator(window)


def test_up_from_the_project_home_stays_on_the_first_row(
    window: MainWindow, tmp_path: Path
) -> None:
    root = ProjectService().create_project(tmp_path / "up.mufinder", "Up").project_root
    _active(window)
    assert window.open_project(root)
    QApplication.processEvents()

    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Up)
    QApplication.processEvents()

    view = window._project_navigator.view
    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE
    assert view.selectionModel().selectedIndexes() == [view.currentIndex()]
    assert window._main_stack.currentWidget() is window._home_page


def test_opening_on_a_page_walks_down_from_that_page(window: MainWindow, tmp_path: Path) -> None:
    root = ProjectService().create_project(tmp_path / "page.mufinder", "Page").project_root
    _active(window)
    assert window.open_project(root)
    assert window.show_page("uep")
    QApplication.processEvents()

    _assert_down_walks_the_navigator(window, ("Muon Sites", "Generation"))


def test_opening_a_second_project_starts_at_the_first_row_again(
    window: MainWindow, tmp_path: Path
) -> None:
    first = ProjectService().create_project(tmp_path / "first.mufinder", "First").project_root
    second = ProjectService().create_project(tmp_path / "second.mufinder", "Second").project_root
    _active(window)
    assert window.open_project(first)
    assert window.show_page("uep")

    assert window.open_project(second)
    QApplication.processEvents()

    _assert_down_walks_the_navigator(window)


def test_returning_to_the_window_after_an_open_keeps_down_on_the_first_row(
    window: MainWindow, tmp_path: Path
) -> None:
    root = ProjectService().create_project(tmp_path / "away.mufinder", "Away").project_root
    _active(window)
    assert window.open_project(root)
    QApplication.processEvents()

    # Focus coming back to the list leaves the Project Home row current.
    window._project_navigator.view.clearFocus()
    window._project_navigator.view.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
    QApplication.processEvents()

    assert window._project_navigator.current_route() == PROJECT_HOME_ROUTE
    _assert_down_walks_the_navigator(window)


def _missing_recents(window: MainWindow, tmp_path: Path, count: int) -> list[str]:
    paths = [str(tmp_path / f"Missing{index}.mufinder") for index in range(count)]
    _set_recents(window, paths)
    return paths


def _click_recent_row(window: MainWindow, row: int) -> None:
    layout = window._home_page.recent_projects_layout
    button = layout.itemAt(row).widget()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


@pytest.fixture
def warned(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer warning boxes at once, recording the widget holding focus at the time."""

    focused: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda *args, **kwargs: focused.append(QApplication.focusWidget().accessibleName()),
    )
    return focused


def test_a_missing_recent_entry_passes_focus_to_the_next_entry(
    window: MainWindow, tmp_path: Path, warned: list[str]
) -> None:
    _active(window)
    _missing_recents(window, tmp_path, 3)

    _click_recent_row(window, 0)

    assert window._recent_projects.paths() == [
        str(tmp_path / "Missing1.mufinder"),
        str(tmp_path / "Missing2.mufinder"),
    ]
    assert warned == ["Open recent project Missing1"]
    assert QApplication.focusWidget() is window._home_page.recent_projects_layout.itemAt(0).widget()


def test_the_last_missing_recent_entry_passes_focus_to_the_entry_above(
    window: MainWindow, tmp_path: Path, warned: list[str]
) -> None:
    _active(window)
    _missing_recents(window, tmp_path, 2)

    _click_recent_row(window, 1)

    assert QApplication.focusWidget() is window._home_page.recent_projects_layout.itemAt(0).widget()
    assert warned == ["Open recent project Missing0"]


def test_the_only_missing_recent_entry_passes_focus_to_create_new_project(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *args, **kwargs: None)
    _active(window)
    _missing_recents(window, tmp_path, 1)

    _click_recent_row(window, 0)

    focused = QApplication.focusWidget()
    assert isinstance(focused, QPushButton)
    assert focused.text() == "Create new project"


@pytest.mark.parametrize("focused_row", [1, 2])
def test_removing_another_recent_entry_keeps_focus_on_the_same_project(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    focused_row: int,
) -> None:
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *args, **kwargs: None)
    _active(window)
    paths = [str(tmp_path / f"{name}.mufinder") for name in ("nope", "Alpha", "Beta")]
    _set_recents(window, paths)
    layout = window._home_page.recent_projects_layout
    layout.itemAt(focused_row).widget().setFocus()
    focused_name = layout.itemAt(focused_row).widget().accessibleName()

    # What File > Open Recent > nope does: the entry above the focused one goes.
    window._open_recent_project(paths[0])
    QApplication.processEvents()

    assert window._recent_projects.paths() == paths[1:]
    assert QApplication.focusWidget().accessibleName() == focused_name
    assert QApplication.focusWidget() is layout.itemAt(focused_row - 1).widget()


def test_a_failed_open_from_the_menu_leaves_focus_on_the_welcome_page_alone(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *args, **kwargs: None)
    _active(window)
    paths = _missing_recents(window, tmp_path, 2)
    open_button = window._home_page.welcome_page.findChildren(QPushButton)[1]
    open_button.setFocus()

    window._open_recent_project(paths[0])
    QApplication.processEvents()

    assert QApplication.focusWidget() is open_button


def test_keyboard_focus_lands_on_the_navigator_after_new_project(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _active(window)
    answer_new_project(monkeypatch, "Keys", location=tmp_path)

    window._new_project()
    QApplication.processEvents()

    assert window._document is not None
    _assert_down_walks_the_navigator(window)


def test_a_failed_open_leaves_keyboard_focus_where_it_was(
    window: MainWindow, tmp_path: Path
) -> None:
    _active(window)
    button = window._home_page.welcome_page.findChildren(QPushButton)[0]
    button.setFocus()
    assert QApplication.focusWidget() is button

    assert not window._open_project_from_path(tmp_path / "missing.mufinder", show_errors=False)
    QApplication.processEvents()

    assert QApplication.focusWidget() is button


def test_a_refresh_of_the_open_project_leaves_keyboard_focus_alone(
    window: MainWindow, tmp_path: Path
) -> None:
    root = ProjectService().create_project(tmp_path / "keep.mufinder", "Keep").project_root
    _active(window)
    assert window.open_project(root)
    # The dashboard lists no jobs, so its table is hidden; the strip's box takes focus.
    window._job_dashboard.show_dismissed_box.setFocus()
    assert QApplication.focusWidget() is window._job_dashboard.show_dismissed_box

    window._refresh_ui_after_project_change()
    QApplication.processEvents()

    assert QApplication.focusWidget() is window._job_dashboard.show_dismissed_box


def test_opening_under_a_dialog_leaves_its_focus_and_lands_on_the_navigator_after(
    window: MainWindow, tmp_path: Path
) -> None:
    root = ProjectService().create_project(tmp_path / "under.mufinder", "Under").project_root
    _active(window)
    dialog = QDialog(window)
    field = QLineEdit(dialog)
    dialog.setModal(True)
    dialog.show()
    _active(dialog)
    field.setFocus()
    assert QApplication.focusWidget() is field

    assert window.open_project(root)
    QApplication.processEvents()
    assert QApplication.focusWidget() is field

    dialog.close()
    _active(window)
    QApplication.processEvents()
    _assert_down_walks_the_navigator(window)


def test_integrity_warning_keeps_focus_until_dismissed_then_the_navigator_has_it(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    root = service.create_project(tmp_path / "warned.mufinder", "Warned").project_root
    real_load = service.load_project
    focus_during_warning: list[bool] = []

    def load_with_warning(path: Path):
        document = real_load(path)
        document.integrity_warnings = ["A warning."]
        return document

    monkeypatch.setattr(window._project_service, "load_project", load_with_warning)
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda *args, **kwargs: focus_during_warning.append(
            window._project_navigator.view.hasFocus()
        ),
    )
    _active(window)

    assert window.open_project(root)
    QApplication.processEvents()

    assert focus_during_warning == [False]
    _assert_down_walks_the_navigator(window)


def test_welcome_window_minimum_is_the_page_minimum_alone(window: MainWindow) -> None:

    assert window.minimumSizeHint().width() == window._main_stack.minimumSizeHint().width() + 18


def _trigger_clear_recent_projects(window: MainWindow) -> None:
    menu = window._recent_projects_menu
    next(
        action for action in menu.actions() if shown_text(action.text()) == "Clear recent projects"
    ).trigger()
    QApplication.processEvents()


def _open_recent_texts(window: MainWindow) -> list[str]:
    return [
        shown_text(action.text())
        for action in window._recent_projects_menu.actions()
        if action.text()
    ]


def _welcome_recent_rows(window: MainWindow) -> list[str]:
    """The welcome page's recent rows: each entry's tooltip, or the empty-list label."""

    layout = window._home_page.recent_projects_layout
    rows = [layout.itemAt(index).widget() for index in range(layout.count())]
    return [row.toolTip() if isinstance(row, RecentProjectButton) else row.text() for row in rows]


def test_clearing_recent_projects_asks_then_empties_the_menu_and_the_welcome_page(
    window: MainWindow, tmp_path: Path, confirmed_destructive_actions: list[dict[str, str]]
) -> None:
    _missing_recents(window, tmp_path, 3)

    _trigger_clear_recent_projects(window)

    assert [prompt["title"] for prompt in confirmed_destructive_actions] == [
        "Clear recent projects"
    ]
    assert window._recent_projects.paths() == []
    assert _open_recent_texts(window) == ["(No recent projects)"]
    assert _welcome_recent_rows(window) == ["No recent projects yet."]


@pytest.mark.parametrize("answer", ["Cancel", "Escape"])
def test_declining_to_clear_recent_projects_keeps_both_lists(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _real_confirm_destructive)
    paths = _missing_recents(window, tmp_path, 3)

    seen = answer_next_message_box(click=None if answer == "Escape" else "Cancel")
    _trigger_clear_recent_projects(window)

    assert seen["parent"] is window
    assert seen["default"] == "Cancel"
    assert "missing" not in seen
    assert window._recent_projects.paths() == paths
    assert _open_recent_texts(window) == [*paths, "Clear recent projects"]
    assert _welcome_recent_rows(window) == paths


def test_a_missing_recent_entry_is_removed_without_asking(
    window: MainWindow,
    tmp_path: Path,
    warned: list[str],
    confirmed_destructive_actions: list[dict[str, str]],
) -> None:
    paths = _missing_recents(window, tmp_path, 2)

    _click_recent_row(window, 0)

    assert window._recent_projects.paths() == paths[1:]
    assert confirmed_destructive_actions == []
