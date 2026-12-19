"""Every job table meets one contract for removing, running, configuring and its menu.

The app has four job-table families: the row table (Pristine Relaxation, UEP,
each Muon Relaxations charge-state tab), the source table (Hyperfine Coupling,
Quantum Corrections, Energy Barriers), the sweep table (Cutoff and K-Point
Convergence) and the Job Dashboard. ``JOB_TABLES`` in
``tests/support/job_tables.py`` registers each table with a small adapter, and
every clause below runs against every one of them in a project with rows in the
states the clause needs (:func:`~tests.support.job_tables.open_job_table`).

A clause that does not apply to a table is named in that table's
``not_applicable`` with the reason, and is reported as skipped with it. A
clause a table does not meet yet is in ``KNOWN_DIVERGENCES`` for that table
alone, as a strict expected failure naming its issue: when the divergence is
fixed the test passes, the strict mark fails, and the entry must go. The
variants of one clause (its entry points, keys or answers) run as subtests in
one scene: each sets the selection it starts from and otherwise leaves the
page as it found it (:func:`each_variant`).
``test_every_job_table_is_registered`` fails when a page gains a table with a
row menu that is in neither ``JOB_TABLES`` nor ``NOT_JOB_TABLES``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from uuid import uuid4

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialogButtonBox,
    QPushButton,
)

from mufinder.app.blocking_call import BlockingCallCancelled
from mufinder.domain.enums import JobStatus
from mufinder.app.theme import (
    THEME_DARK,
    THEME_LIGHT,
    apply_theme,
    scaled_to_text,
    status_brush,
)
from mufinder.app.workflow_table_utils import (
    CANCEL_ACTION_TEXT,
    PADDED_CELL_HORIZONTAL_PADDING,
    TEXT_COLUMN_MAXIMUM_FLOOR,
    _spare_width_distributor,
    REMOVE_SELECTED_TEXT,
    RUN_CLUSTER_ACTION_TEXT,
    RUN_LOCAL_ACTION_TEXT,
    RUN_SELECTED_LOCAL_TEXT,
    selected_table_rows,
)
from tests.support.job_tables import (
    CONFIGURE_SELECTED_TEXTS,
    JOB_TABLES,
    READY,
    REMOVAL_ENTRY_POINTS,
    Scene,
    answer_parameter_dialogs,
    answer_questions,
    block_modal_dialogs,
    changes,
    click,
    configure_rows,
    configured_rows,
    install_fake_menus,
    menu_action,
    open_job_table,
    page_button,
    press_on_table,
    remove,
    require,
    right_click,
    row_control,
    scene_states,
    select_rows,
    snapshot,
    start_removal,
    status_message,
)
from tests.support.main_window import fake_local_submission
from tests.support.accessible_names import buddy_addresses, unnamed_controls
from tests.support.keyboard import address
from tests.support.qt import select_table_rows
from tests.support.qt import shown_alignment
from tests.support.row_menu import FakeMenu, trigger
from tests.support.ui_text import title_case_words

SWEEPS = ("convergence_cutoff", "convergence_kpoint")
RELAXATIONS = (
    "pristine_relaxation",
    "muon_relaxations:positive_muon",
    "muon_relaxations:muonium",
)
WORKFLOW_TABLES = tuple(name for name in JOB_TABLES if not JOB_TABLES[name].is_dashboard)

# (clause, table) -> "<issue>: <what the table does instead>", or the same line
# without a number where no issue covers it yet. A clause with a variant (an
# entry point, a key, an answer) may be named "clause:variant"; the bare clause
# covers every variant.
KNOWN_DIVERGENCES: dict[tuple[str, str], str] = {}

# Tables with a row menu that are not job tables, with the reason.
NOT_JOB_TABLES: dict[str, str] = {
    "muon_candidates:Candidate Sites": (
        "Candidate muon sites before any job: staged into Muon Relaxations, never run."
    ),
    "magnetic_fields:Field Calculations": (
        "Local in-app magnetic-field calculations, not CASTEP jobs tracked on the Job Dashboard."
    ),
    "magnetic_fields:Polarisation Simulations": (
        "Local in-app polarisation simulations, not CASTEP jobs tracked on the Job Dashboard."
    ),
}


#: Each clause, with the variants its test runs (none: one case per table). A clause's
#: variants share one scene, so each sets the selection it starts from and otherwise
#: leaves the page as it found it.
CLAUSES: dict[str, tuple[str, ...]] = {
    "removal_asks_first": REMOVAL_ENTRY_POINTS,
    "file_question_cancel_changes_nothing": ("cancel", "escape", "enter"),
    "running_job_cancelled_before_record_goes": (),
    "every_question_before_any_change": (),
    "status_counts_rows_removed": (),
    "status_uses_word_of_button": (),
    "focus_on_table_after_removal": (),
    "menu_opens_on_right_click": (),
    "menu_opens_from_keyboard": ("Menu", "Shift+F10"),
    "menu_on_row_outside_selection": (),
    "cancel_asks_first": (),
    "run_buttons_disabled_with_reason": (),
    "run_menu_disabled_with_reason": (),
    "blank_rows_run_nothing": ("button", "menu"),
    "row_configure_opens_that_row": (),
    "configure_selected_opens_selection": (),
    "completed_row_dialog_read_only": (),
    "resubmit_writes_what_run_writes": (),
    "dashboard_redraw_reads_rows_once": ("redraw", "menu", "row_button", "resubmit"),
    "accessible_names": (),
    "blank_row_controls_named": (),
    "status_colors_follow_theme": (),
    "headers_are_in_sentence_case": (),
    "columns_follow_the_rule": ("fit_contents", "short_columns_stay_near_contents", "aligned"),
}


def cases(clause: str) -> list:
    """One case per registered table, marked as the registry says for the whole clause.

    A clause with variants expects its divergence in each variant instead
    (:func:`each_variant`).
    """

    params = []
    for name, entry in JOB_TABLES.items():
        marks = []
        reason = entry.not_applicable.get(clause)
        if reason:
            marks.append(pytest.mark.skip(reason=f"not applicable: {reason}"))
        elif (clause, name) in KNOWN_DIVERGENCES and not CLAUSES[clause]:
            # Only a failed assertion is the divergence; an error is a broken test.
            marks.append(
                pytest.mark.xfail(
                    strict=True, raises=AssertionError, reason=KNOWN_DIVERGENCES[(clause, name)]
                )
            )
        params.append(pytest.param(name, marks=marks, id=name))
    return params


def each_variant(subtests, clause: str, name: str, check: Callable[[str], None]) -> None:
    """Run ``check`` for each variant of ``clause`` on table ``name``, each as a subtest.

    The variants share the scene the test opened: building it is most of a case's
    cost, and every variant sets the selection it starts from and otherwise leaves
    the page as it found it. A variant the
    registry names as not applicable is skipped. One with a divergence, its own or
    the clause's, must fail its assertion and fails the test if it passes, as a
    strict expected failure does.
    """

    entry = JOB_TABLES[name]
    if clause in entry.not_applicable:
        with subtests.test(clause):
            pytest.skip(f"not applicable: {entry.not_applicable[clause]}")
        return
    for variant in CLAUSES[clause]:
        key = f"{clause}:{variant}"
        with subtests.test(key):
            reason = entry.not_applicable.get(key)
            if reason:
                pytest.skip(f"not applicable: {reason}")
            if (key, name) not in KNOWN_DIVERGENCES and (clause, name) not in KNOWN_DIVERGENCES:
                check(variant)
                continue
            with pytest.raises(AssertionError):
                check(variant)


def _run_clause(
    subtests,
    clause: str,
    name: str,
    check: Callable[[], None],
    *,
    label: str | None = None,
) -> None:
    """Run a single non-variant ``clause`` on table ``name`` as a subtest."""

    entry = JOB_TABLES[name]
    with subtests.test(label or clause):
        reason = entry.not_applicable.get(clause)
        if reason:
            pytest.skip(f"not applicable: {reason}")
        if (clause, name) not in KNOWN_DIVERGENCES:
            check()
            return
        with pytest.raises(AssertionError):
            check()


def _reset_and_assert_unchanged(scene: Scene, initial, *, when: str) -> None:
    """Restore neutral selection/status and verify the shared scene did not leak state."""

    select_rows(scene, [])
    scene.window.statusBar().clearMessage()
    _assert_unchanged(initial, snapshot(scene), when=when)


@pytest.fixture(autouse=True)
def messages(monkeypatch) -> list[tuple[str, str]]:
    """No message box or nested dialog may block a test; each box is recorded."""

    return block_modal_dialogs(monkeypatch)


@pytest.fixture
def window(shown_main_window):
    return shown_main_window


def _open(window, tmp_path, monkeypatch, name: str, *states: str) -> Scene:
    entry = JOB_TABLES[name]
    return open_job_table(window, tmp_path, monkeypatch, entry, scene_states(entry, *states))


def _assert_unchanged(before, after, *, when: str = "") -> None:
    changed = changes(before, after)
    assert not changed, f"{when}: {changed}" if when else changed


# ------------------------------------------------------------------- shared non-mutating scenes


# ------------------------------------------------------------------- removal


def _describe_focus(widget) -> str:
    if widget is None:
        return "nothing has focus"
    text = getattr(widget, "text", lambda: "")()
    return f"{type(widget).__name__} {widget.accessibleName() or text!r}"


# ------------------------------------------------------------------- the row menu


# ------------------------------------------------------------------- running


def _not_runnable(name: str) -> tuple[str, ...]:
    entry = JOB_TABLES[name]
    count = entry.fixed_rows or 2
    return tuple(("completed", "running")[index % 2] for index in range(count))


# ------------------------------------------------------------------- configuring


# ------------------------------------------------------------------- names


def _row_control_names(table, row: int) -> list[str]:
    names: list[str] = []
    for column in range(table.columnCount()):
        widget = table.cellWidget(row, column)
        if widget is None:
            continue
        for control in getattr(widget, "row_controls", None) or (widget,):
            names.append(control.accessibleName())
    return names


# ------------------------------------------------------------------- theme & columns


def _status_column(table) -> int:
    for column in range(table.columnCount()):
        header = table.horizontalHeaderItem(column)
        if header is not None and header.text() == "Status":
            return column
    raise AssertionError("table has no Status column")


#: Window widths the columns are measured at: the default and the narrowest a user sets.
COLUMN_WINDOW_WIDTHS = (1280, 1100)


def _column_floors(table) -> dict[int, int]:
    """Each shown column's contents (header and cells), a long text counted at its cap."""

    header = table.horizontalHeader()
    cap = scaled_to_text(TEXT_COLUMN_MAXIMUM_FLOOR)
    return {
        column: max(
            min(max(table.sizeHintForColumn(column), header.sectionSizeHint(column)), cap),
            header.sectionSizeHint(column),
            header.minimumSectionSize(),
        )
        for column in range(table.columnCount())
        if not table.isColumnHidden(column)
    }


# ------------------------------------------------------------------- the registry


def _tables_with_a_row_menu(window) -> list[tuple[str, int]]:
    """``(name, C++ address)`` of every item view with a row menu on a page, or the dashboard.

    Every page the navigator lists is opened. A view is named ``route:accessible
    name``; two views of one name are both listed.
    """

    found: list[tuple[str, int]] = []
    routes = [row.route for row in window._project_navigator.rows() if row.route]
    assert len(routes) > 10, routes
    for route in routes:
        assert window.show_page(route)
        QApplication.processEvents()
        page = window._main_stack.currentWidget()
        for view in page.findChildren(QAbstractItemView):
            if view.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu:
                found.append((f"{route}:{view.accessibleName()}", address(view)))
    found.append(("job_dashboard", address(window._job_dashboard.table)))
    return found


class TestJobTableRemovalClauses:
    @pytest.mark.slow
    @pytest.mark.parametrize("name", list(JOB_TABLES))
    def test_non_mutating_clauses_on_failed_and_running_rows(
        self, restore_app_theme, window, tmp_path, monkeypatch, subtests, name
    ) -> None:
        """Share one ``("failed", "running", "failed")`` scene across every non-mutating clause.

        Each clause runs with a fresh monkeypatch context and restores neutral
        selection/window geometry, verifying ``_assert_unchanged`` against the
        initial snapshot so any state leakage fails immediately.
        """

        app = restore_app_theme
        scene = _open(window, tmp_path, monkeypatch, name, "failed", "running", "failed")
        select_rows(scene, [])
        initial = snapshot(scene)
        failed_rows = scene.rows_with("failed")
        (running_row,) = scene.rows_with("running")
        require(len(failed_rows) == 2, f"{name}: expected two failed rows, got {scene.states}")

        # 1. removal_asks_first (all REMOVAL_ENTRY_POINTS)
        def check_removal_asks_first(via: str) -> None:
            with monkeypatch.context() as patch:
                asked = answer_questions(scene, patch, confirm=False)
                trigger = start_removal(scene, [failed_rows[0]], via, patch)
                before = snapshot(scene)

                trigger()

                assert asked.confirmations, "removed without the shared confirmation"
                _assert_unchanged(before, asked.confirmations[0]["page"], when="as it asked")
                _assert_unchanged(before, snapshot(scene), when="after declining")
            _reset_and_assert_unchanged(scene, initial, when=f"removal_asks_first:{via}")

        each_variant(subtests, "removal_asks_first", name, check_removal_asks_first)

        # 2. every_question_before_any_change
        def check_every_question() -> None:
            with monkeypatch.context() as patch:
                asked = answer_questions(scene, patch, files=("delete", "delete", "cancel"))
                folders = [scene.folder(job).name for job in scene.jobs]
                trigger = start_removal(scene, [0, 1, 2], "Delete", patch)
                before = snapshot(scene)

                trigger()

                asked_about = [
                    next(
                        (row for row, folder in enumerate(folders) if folder in str(q["text"])),
                        None,
                    )
                    for q in asked.questions
                ]
                assert asked_about == [0, 1, 2], f"asked about rows {asked_about}"
                for number, question in enumerate(asked.questions, start=1):
                    _assert_unchanged(before, question["page"], when=f"at question {number}")
                _assert_unchanged(before, snapshot(scene))
            _reset_and_assert_unchanged(scene, initial, when="every_question_before_any_change")

        _run_clause(subtests, "every_question_before_any_change", name, check_every_question)

        # 3. closing-window cancel stops removal without changing anything
        def check_closing_window_cancel() -> None:
            with monkeypatch.context() as patch:
                answer_questions(scene, patch, files=("delete",))
                stopped: list[int] = []

                def closing_cancel(jobs, *, removing_rows: int = 0) -> int:
                    stopped.append(removing_rows)
                    raise BlockingCallCancelled("the window closed while Cancel was reconnecting")

                patch.setattr(window._jobs, "cancel_jobs", closing_cancel)
                select_rows(scene, [running_row])
                before = snapshot(scene)

                remove(scene, [running_row], "Delete", patch)

                assert stopped == [1]
                _assert_unchanged(before, snapshot(scene))
            _reset_and_assert_unchanged(scene, initial, when="closing_window_cancel")

        _run_clause(
            subtests,
            "running_job_cancelled_before_record_goes",
            name,
            check_closing_window_cancel,
            label="closing_window_cancel_changes_nothing",
        )

        # 4. cancel_asks_first
        def check_cancel_asks_first() -> None:
            with monkeypatch.context() as patch:
                asked = answer_questions(scene, patch, confirm=False)
                install_fake_menus(patch)
                select_rows(scene, [running_row])
                before = snapshot(scene)

                menu = right_click(scene, running_row)
                require(menu is not None, f"{name}: no row menu")
                action = menu_action(menu, CANCEL_ACTION_TEXT)
                assert action is not None and action.enabled, menu.texts()
                action.triggered.emit()
                QApplication.processEvents()

                assert asked.confirmations, "cancelled without a confirmation"
                _assert_unchanged(before, asked.confirmations[0]["page"])
                _assert_unchanged(before, snapshot(scene))
            _reset_and_assert_unchanged(scene, initial, when="cancel_asks_first")

        _run_clause(subtests, "cancel_asks_first", name, check_cancel_asks_first)

        # 5. menu_opens_on_right_click
        def check_menu_right_click() -> None:
            with monkeypatch.context() as patch:
                install_fake_menus(patch)
                menu = right_click(scene, 0)
                assert menu is not None and menu.actions
            _reset_and_assert_unchanged(scene, initial, when="menu_opens_on_right_click")

        _run_clause(subtests, "menu_opens_on_right_click", name, check_menu_right_click)

        # 6. menu_opens_from_keyboard
        def check_menu_keyboard(key: str) -> None:
            with monkeypatch.context() as patch:
                install_fake_menus(patch)
                select_rows(scene, [0], current=1)
                if key == "Menu":
                    press_on_table(scene, Qt.Key.Key_Menu)
                else:
                    press_on_table(scene, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
                assert [menu for menu in FakeMenu.instances if menu.shown], f"{key} showed no menu"
                assert selected_table_rows(scene.table) == (1,)
            _reset_and_assert_unchanged(scene, initial, when=f"menu_opens_from_keyboard:{key}")

        each_variant(subtests, "menu_opens_from_keyboard", name, check_menu_keyboard)

        # 7. accessible_names
        def check_accessible_names() -> None:
            area = window._job_tray.dock if scene.entry.is_dashboard else scene.view
            assert unnamed_controls(area, buddy_addresses(window)) == []
            _reset_and_assert_unchanged(scene, initial, when="accessible_names")

        _run_clause(subtests, "accessible_names", name, check_accessible_names)

        # 7b. headers_are_in_sentence_case
        def check_headers_sentence_case() -> None:
            bad: dict[str, list[str]] = {}
            for column in range(scene.table.columnCount()):
                if scene.table.isColumnHidden(column):
                    continue
                header_item = scene.table.horizontalHeaderItem(column)
                if header_item is None:
                    continue
                text = header_item.text().strip()
                if not text:
                    continue
                words = title_case_words(text, controls=True)
                if words:
                    bad[text] = words
            assert not bad, f"{name}: non-sentence-case headers {bad}"
            _reset_and_assert_unchanged(scene, initial, when="headers_are_in_sentence_case")

        _run_clause(subtests, "headers_are_in_sentence_case", name, check_headers_sentence_case)

        # 8. columns_follow_the_rule
        table = scene.table
        orig_size = (window.width(), window.height())

        def at_each_width(check: Callable[[int], None]) -> None:
            try:
                for width in COLUMN_WINDOW_WIDTHS:
                    window.resize(width, orig_size[1])
                    QApplication.processEvents()
                    check(width)
            finally:
                window.resize(*orig_size)
                QApplication.processEvents()
            _reset_and_assert_unchanged(scene, initial, when="columns_follow_the_rule")

        def fit_contents(width: int) -> None:
            floors = _column_floors(table)
            widths = {column: table.columnWidth(column) for column in floors}
            viewport = table.viewport().width()
            padding = (
                PADDED_CELL_HORIZONTAL_PADDING if table.horizontalScrollBar().maximum() == 0 else 0
            )
            short = {
                column: (widths[column], floor)
                for column, floor in floors.items()
                if widths[column] < floor - padding
            }
            assert not short, (width, short)
            if sum(floors.values()) <= viewport:
                assert table.horizontalScrollBar().maximum() == 0, (width, widths, viewport)
                assert table.horizontalHeader().length() == viewport, (width, widths, viewport)

        def near_contents(width: int) -> None:
            floors = _column_floors(table)
            spare = {column: table.columnWidth(column) - floor for column, floor in floors.items()}
            if _spare_width_distributor(table)._main_column is None:
                ratios = [spare[column] / floors[column] for column in floors if spare[column] > 0]
                assert not ratios or max(ratios) - min(ratios) < 0.05, (width, spare, floors)
                return
            main = max(spare, key=spare.__getitem__)
            wide = {
                column: (spare[column], floors[column])
                for column in floors
                if column != main and spare[column] > floors[column] // 2 + 1
            }
            assert not wide, (width, main, wide)

        def aligned(_width: int) -> None:
            for column in range(table.columnCount()):
                header_item = table.horizontalHeaderItem(column)
                header_right = bool(
                    header_item is not None
                    and header_item.textAlignment() & Qt.AlignmentFlag.AlignRight
                )
                for row in range(table.rowCount()):
                    if table.item(row, column) is None:
                        continue
                    cell_right = shown_alignment(table, row, column) == Qt.AlignmentFlag.AlignRight
                    assert cell_right == header_right, (column, row, table.item(row, column).text())

        column_checks = {
            "fit_contents": fit_contents,
            "short_columns_stay_near_contents": near_contents,
            "aligned": aligned,
        }
        each_variant(
            subtests,
            "columns_follow_the_rule",
            name,
            lambda variant: at_each_width(column_checks[variant]),
        )

        # 9. status_colors_follow_theme (runs last; restore_app_theme resets the app theme at teardown)
        def check_status_colors() -> None:
            status_column = _status_column(scene.table)
            for mode in (THEME_DARK, THEME_LIGHT, THEME_DARK):
                apply_theme(app, mode)
                QApplication.processEvents()
                for row in range(scene.table.rowCount()):
                    item = scene.table.item(row, status_column)
                    assert item is not None, (name, mode, row)
                    word = item.text().split(" · ", 1)[0]
                    assert item.foreground().color().name() == status_brush(word).color().name(), (
                        name,
                        mode,
                        row,
                        item.text(),
                    )
            _reset_and_assert_unchanged(scene, initial, when="status_colors_follow_theme")

        _run_clause(subtests, "status_colors_follow_theme", name, check_status_colors)

    @pytest.mark.parametrize("name", cases("file_question_cancel_changes_nothing"))
    def test_cancel_escape_or_enter_at_the_file_question_leaves_the_page_as_it_was(
        self, window, tmp_path, monkeypatch, subtests, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "failed", READY)
        if scene.entry.fixed_rows is None:
            # A row added since the rows were last run, and so not yet stored with them.
            rows = scene.table.rowCount()
            scene.entry.add_rows(window, 1)
            QApplication.processEvents()
            require(scene.table.rowCount() == rows + 1, f"{name}: no row was added")

        def check(answer: str) -> None:
            asked = answer_questions(scene, monkeypatch, files=(answer,))
            trigger = start_removal(scene, [0], "Delete", monkeypatch)
            before = snapshot(scene)

            trigger()

            assert asked.questions, "no question about the job folder, which holds the job's inputs"
            _assert_unchanged(before, snapshot(scene))

        each_variant(subtests, "file_question_cancel_changes_nothing", name, check)

    @pytest.mark.parametrize("name", cases("running_job_cancelled_before_record_goes"))
    def test_removing_a_running_job_cancels_it_first_and_says_so(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "running", "failed")
        job = scene.jobs[0]
        asked = answer_questions(scene, monkeypatch, files=("delete",))

        remove(scene, [0], "Delete", monkeypatch)

        assert asked.confirmations
        said = " ".join(
            f"{c['text']} {c['detail']} {c['detailed_text']}" for c in asked.confirmations
        ).casefold()
        assert "cancel" in said, (
            f"the confirmation does not say the job will be cancelled: {said!r}"
        )
        # Asked for while the job's record and its folder are both still there.
        assert scene.cancelled == [(job.id, True, True)]
        # As a removal of one row, so Cancel's reconnect question can say the row goes.
        assert scene.cancel_rows == [1]
        assert job.id not in scene.document.jobs
        assert scene.jobs[1].id in scene.document.jobs


class TestJobTableRemovalFeedbackAndMenus:
    @pytest.mark.parametrize("name", cases("status_counts_rows_removed"))
    def test_the_status_message_counts_the_rows_removed(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        answer_questions(scene, monkeypatch, files=("delete_all",))
        rows = scene.table.rowCount()

        remove(scene, [0, 1], "Delete", monkeypatch)

        require(scene.table.rowCount() == rows - 2, f"{name}: the rows were not removed")
        message = status_message(scene)
        assert re.search(r"remov|dismiss", message, re.IGNORECASE), (
            f"no removal message: {message!r}"
        )
        assert set(re.findall(r"\d+", message)) == {"2"}, message

    @pytest.mark.parametrize("name", cases("status_uses_word_of_button"))
    def test_the_status_message_uses_the_word_of_the_button_chosen(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        asked = answer_questions(scene, monkeypatch, files=("archive",))

        remove(scene, [0], "Delete", monkeypatch)

        message = status_message(scene).casefold()
        if asked.questions:
            # "Move files" moved the folder.
            assert re.search(r"\bmoved\b", message) and "archived" not in message, message
        else:
            assert asked.confirmations, "removed without the shared confirmation"
            word = str(asked.confirmations[0]["accept_label"]).split()[0].casefold()
            assert word[:-1] in message, (word, message)

    @pytest.mark.parametrize("name", cases("focus_on_table_after_removal"))
    def test_focus_is_on_the_table_after_a_removal(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        answer_questions(scene, monkeypatch, files=("delete",))
        via = (
            "row control" if page_button(scene, REMOVE_SELECTED_TEXT) is None else "Remove selected"
        )
        rows = scene.table.rowCount()

        remove(scene, [0], via, monkeypatch)

        require(scene.table.rowCount() == rows - 1, f"{name}: the row was not removed")
        focus = QApplication.focusWidget()
        assert focus is scene.table or scene.table.isAncestorOf(focus), _describe_focus(focus)

    @pytest.mark.parametrize("name", cases("menu_on_row_outside_selection"))
    def test_a_menu_raised_on_a_row_outside_the_selection_acts_on_that_row(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        install_fake_menus(monkeypatch)
        select_rows(scene, [0])

        menu = right_click(scene, 1)

        assert menu is not None
        assert selected_table_rows(scene.table) == (1,)
        if scene.entry.is_dashboard:
            # The dashboard configures nothing: its Dismiss names the job it acts on.
            asked = answer_questions(scene, monkeypatch, confirm=False)
            trigger(menu, menu_action(menu, "Dismiss").text)
            assert scene.jobs[1].label in str(asked.confirmations[0]["text"])
            assert scene.jobs[0].label not in str(asked.confirmations[0]["text"])
            return
        answer_parameter_dialogs(monkeypatch)
        trigger(menu, "Configure…")
        QApplication.processEvents()
        assert configured_rows(scene) == {1}

    @pytest.mark.parametrize("name", cases("cancel_asks_first"))
    def test_cancel_from_the_menu_is_a_cancel_not_a_removal(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        # Cancel's reconnect question says a row goes only when a removal takes it.
        scene = _open(window, tmp_path, monkeypatch, name, "running", "failed")
        answer_questions(scene, monkeypatch, confirm=True)
        install_fake_menus(monkeypatch)
        (running,) = scene.rows_with("running")
        select_rows(scene, [running])

        menu = right_click(scene, running)
        require(menu is not None, f"{name}: no row menu")
        menu_action(menu, CANCEL_ACTION_TEXT).triggered.emit()
        QApplication.processEvents()

        assert [job_id for job_id, *_ in scene.cancelled] == [scene.jobs[running].id]
        assert scene.cancel_rows == [0]


class TestJobTableRunConfigureAndRegistry:
    @pytest.mark.parametrize("name", list(JOB_TABLES))
    def test_non_mutating_clauses_on_non_runnable_rows(
        self, window, tmp_path, monkeypatch, subtests, name
    ) -> None:
        """Share one non-runnable scene across run-disabled and read-only dialog clauses."""

        entry = JOB_TABLES[name]
        states = ("running", "running") if entry.is_dashboard else _not_runnable(name)
        scene = _open(window, tmp_path, monkeypatch, name, *states)
        select_rows(scene, [])
        initial = snapshot(scene)

        def check_run_buttons_disabled() -> None:
            if entry.is_dashboard:
                pytest.fail("the dashboard has no run buttons")
            for rows in ((), (0,)):
                select_rows(scene, rows)
                buttons = [
                    button
                    for button in scene.view.findChildren(QPushButton)
                    if button.isVisible() and button.text().startswith("Run ")
                ]
                require(buttons, f"{name} shows no run button")
                assert [(b.text(), b.isEnabled(), bool(b.toolTip())) for b in buttons] == [
                    (b.text(), False, True) for b in buttons
                ]
            _reset_and_assert_unchanged(scene, initial, when="run_buttons_disabled_with_reason")

        _run_clause(subtests, "run_buttons_disabled_with_reason", name, check_run_buttons_disabled)

        def check_run_menu_disabled() -> None:
            with monkeypatch.context() as patch:
                install_fake_menus(patch)
                select_rows(scene, [0])

                menu = right_click(scene, 0)
                require(menu is not None, f"{name}: no row menu")

                texts = (
                    ("Resubmit…",)
                    if entry.is_dashboard
                    else (RUN_LOCAL_ACTION_TEXT, RUN_CLUSTER_ACTION_TEXT)
                )
                entries = {text: menu_action(menu, text) for text in texts}
                require(all(action is not None for action in entries.values()), menu.texts())
                assert {text: (a.enabled, bool(a.tooltip)) for text, a in entries.items()} == {
                    text: (False, True) for text in texts
                }
            _reset_and_assert_unchanged(scene, initial, when="run_menu_disabled_with_reason")

        _run_clause(subtests, "run_menu_disabled_with_reason", name, check_run_menu_disabled)

        def check_completed_row_read_only() -> None:
            with monkeypatch.context() as patch:
                opened = answer_parameter_dialogs(patch)
                configure_rows(scene, [0])

                assert len(opened) == 1
                dialog = opened[0]
                accept = [
                    button.text()
                    for box in dialog.findChildren(QDialogButtonBox)
                    for button in box.buttons()
                    if box.buttonRole(button) == QDialogButtonBox.ButtonRole.AcceptRole
                    and button.isVisibleTo(dialog)
                    and button.isEnabled()
                ]
                assert not accept, f"{dialog.windowTitle()!r} opens editable: {accept}"
            _reset_and_assert_unchanged(scene, initial, when="completed_row_dialog_read_only")

        _run_clause(subtests, "completed_row_dialog_read_only", name, check_completed_row_read_only)

    @pytest.mark.parametrize("name", cases("blank_rows_run_nothing"))
    def test_a_selection_of_only_blank_rows_runs_nothing_and_says_why(
        self, window, tmp_path, monkeypatch, subtests, name, messages
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, READY, READY)
        scene.table.item(0, 0).setText("")
        QApplication.processEvents()

        def check(via: str) -> None:
            select_rows(scene, [0])
            runs = len(scene.submitted)
            shown = len(messages)

            if via == "button":
                button = page_button(scene, RUN_SELECTED_LOCAL_TEXT)
                require(button is not None, f"{name} has no {RUN_SELECTED_LOCAL_TEXT}")
                if not button.isEnabled():
                    assert button.toolTip(), f"{RUN_SELECTED_LOCAL_TEXT} is disabled with no reason"
                    return
                click(button)
            else:
                install_fake_menus(monkeypatch)
                menu = right_click(scene, 0)
                require(menu is not None, f"{name}: no row menu")
                action = menu_action(menu, RUN_LOCAL_ACTION_TEXT)
                require(action is not None, menu.texts())
                if not action.enabled:
                    assert action.tooltip, "Run Local is disabled with no reason"
                    return
                action.triggered.emit()
                QApplication.processEvents()

            assert len(scene.submitted) == runs, [job.label for job in scene.submitted[-1]]
            assert len(messages) > shown, "nothing said why"

        each_variant(subtests, "blank_rows_run_nothing", name, check)

    @pytest.mark.parametrize("name", cases("dashboard_redraw_reads_rows_once"))
    def test_a_dashboard_redraw_reads_each_pages_rows_once_however_many_jobs_it_lists(
        self, window, tmp_path, monkeypatch, name, subtests
    ) -> None:
        """Finding every ended job's row costs one read of the page, not one per job.

        The failed rows' jobs are on the page; the copies of them are on no row, so
        finding that out reads every row's jobs: once for the redraw, the context
        menu of the whole selection, a row button's multi-row prompt or
        ``Resubmit…`` of the selection, not once per job.
        """

        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed", "failed")
        failed = [job for job in scene.jobs if job is not None]
        require(len(failed) == 3, "three failed rows")
        for job in failed:
            copy = replace(job, id=uuid4(), label=f"{job.label} copy")
            scene.document.jobs[copy.id] = copy
        dashboard = window._job_dashboard
        dashboard.refresh()
        asked = {job.id for job in scene.document.jobs.values() if job.status == JobStatus.ENDED}
        shown = [
            row
            for row in range(dashboard.table.rowCount())
            if dashboard.job_id_at_row(row) in asked
        ]
        require(len(shown) == 6, "the failed jobs and their copies are on the dashboard")
        select_table_rows(dashboard.table, shown)
        before = snapshot(scene)
        for controller in window._workflow_controllers:
            monkeypatch.setattr(controller, "run_rows", lambda *_a, **_k: None)
        reads: Counter[tuple[int, str]] = Counter()
        for controller in window._workflow_controllers:
            for method in ("build_states", "jobs_for_keys", "listed_rows"):
                if not hasattr(controller, method):
                    continue

                def counted(
                    *args,
                    _real=getattr(controller, method),
                    _key=(id(controller), method),
                    **kwargs,
                ):
                    reads[_key] += 1
                    return _real(*args, **kwargs)

                monkeypatch.setattr(controller, method, counted)
        rows = scene.table.rowCount()

        def check(via: str) -> None:
            select_table_rows(dashboard.table, shown)
            with monkeypatch.context() as patch:
                install_fake_menus(patch)
                reads.clear()
                if via == "redraw":
                    dashboard.refresh()
                elif via == "menu":
                    require(
                        dashboard._open_context_menu_on_row(shown[0], QPoint()) is not None,
                        "a menu",
                    )
                elif via == "row_button":
                    button = dashboard.table.cellWidget(
                        shown[0], dashboard.ACTION_COLUMN
                    ).row_controls[0]
                    patch.setattr(button, "selection_snapshot_rows", tuple(shown))
                    dashboard.dispatch_action(button, dashboard.job_id_at_row(shown[0]), "resubmit")
                else:
                    window._jobs._on_resubmit_from_dashboard(sorted(asked))

            for controller in window._workflow_controllers:
                assert reads[(id(controller), "build_states")] <= 2, type(controller).__name__
                assert reads[(id(controller), "jobs_for_keys")] <= rows + 1, type(
                    controller
                ).__name__
                assert reads[(id(controller), "listed_rows")] <= 2, type(controller).__name__
            _assert_unchanged(before, snapshot(scene), when=via)

        each_variant(subtests, "dashboard_redraw_reads_rows_once", name, check)

    @pytest.mark.parametrize("name", cases("row_configure_opens_that_row"))
    def test_a_rows_configure_opens_that_row_alone(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        entry = JOB_TABLES[name]
        scene = _open(window, tmp_path, monkeypatch, name, *([READY] * (entry.fixed_rows or 3)))
        opened = answer_parameter_dialogs(monkeypatch)
        every = list(range(scene.table.rowCount()))
        select_rows(scene, every)

        click(row_control(scene, 1, "Configure"))

        assert len(opened) == 1
        assert configured_rows(scene) == {1}
        assert list(selected_table_rows(scene.table)) == every

    @pytest.mark.parametrize("name", cases("configure_selected_opens_selection"))
    def test_configure_selected_opens_the_selection(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        entry = JOB_TABLES[name]
        scene = _open(window, tmp_path, monkeypatch, name, *([READY] * (entry.fixed_rows or 3)))
        opened = answer_parameter_dialogs(monkeypatch)
        chosen = [0, 1] if scene.table.rowCount() >= 2 else [0]
        select_rows(scene, chosen)

        click(page_button(scene, *CONFIGURE_SELECTED_TEXTS))

        assert len(opened) == 1
        assert configured_rows(scene) == set(chosen)

    @pytest.mark.parametrize("name", cases("blank_row_controls_named"))
    def test_a_blank_rows_controls_are_named_row_n_and_refresh_when_rows_leave(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        scene = _open(window, tmp_path, monkeypatch, name, READY, READY, READY)
        scene.table.item(1, 0).setText("")
        QApplication.processEvents()

        suffix = f" ({scene.entry.tab.lower()})" if scene.entry.tab else ""
        before = _row_control_names(scene.table, 1)
        require(bool(before), f"{name}: row 1 has no cell controls")
        assert all(label.endswith(f" row 2{suffix}") for label in before), before

        answer_questions(scene, monkeypatch, confirm=True)
        remove(scene, [0], "Delete", monkeypatch)

        after = _row_control_names(scene.table, 0)
        require(len(after) == len(before), (before, after))
        assert all(label.endswith(f" row 1{suffix}") for label in after), after

    def test_every_job_table_is_registered(self, window, tmp_path, monkeypatch) -> None:
        scene = _open(window, tmp_path, monkeypatch, "pristine_relaxation", READY)
        found = _tables_with_a_row_menu(scene.window)
        registered = {
            address(entry.table(scene.window)): name for name, entry in JOB_TABLES.items()
        }
        seen = {address for _name, address in found}

        unregistered = sorted(
            name
            for name, address in found
            if address not in registered and name not in NOT_JOB_TABLES
        )
        assert unregistered == [], (
            "Add each new job table to JOB_TABLES in tests/support/job_tables.py"
        )
        assert sorted(set(NOT_JOB_TABLES) - {name for name, _address in found}) == [], (
            "Remove tables that are gone from NOT_JOB_TABLES"
        )
        assert sorted(name for address, name in registered.items() if address not in seen) == [], (
            "These registered tables are not on their page with a row menu"
        )

    def test_every_exception_names_a_table_and_a_clause(self) -> None:
        named = [(clause, name) for clause, name in KNOWN_DIVERGENCES]
        named += [
            (clause, name) for name, entry in JOB_TABLES.items() for clause in entry.not_applicable
        ]
        for key, name in named:
            assert name in JOB_TABLES, name
            clause, _, variant = key.partition(":")
            assert clause in CLAUSES, key
            assert not variant or variant in CLAUSES[clause], key
        for (clause, name), reason in KNOWN_DIVERGENCES.items():
            not_applicable = JOB_TABLES[name].not_applicable
            assert reason.strip(), (clause, name)
            # A clause that does not apply is skipped, so a divergence under it would never run.
            assert clause not in not_applicable and clause.split(":")[0] not in not_applicable, (
                clause,
                name,
            )
            assert not any(key.startswith(f"{clause}:") for key in not_applicable), (clause, name)


class TestJobTableResubmission:
    @pytest.mark.parametrize("name", cases("resubmit_writes_what_run_writes"))
    def test_resubmit_after_an_edit_not_yet_run_writes_what_run_writes(
        self, window, tmp_path, monkeypatch, name
    ) -> None:
        """``Resubmit…`` of an ended job whose row was edited and not run takes the edit.

        The inputs it writes are those the row's own ``Run`` then writes again, and
        the other row's job, whose row was not edited, gets its inputs byte for byte.
        """

        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        edited, unedited = scene.jobs[0], scene.jobs[1]
        require(edited is not None and unedited is not None, "both rows have a job")
        answer_parameter_dialogs(monkeypatch)
        configure_rows(scene, [0])
        require(configured_rows(scene) == {0}, "the edit is on row 0 alone")
        unedited_folder = scene.folder(unedited)
        require(unedited_folder is not None, "the unedited job has a folder")
        before = snapshot(scene)["files"]

        scene.window._jobs._on_resubmit_from_dashboard([edited.id, unedited.id])

        resubmitted = snapshot(scene)["files"]
        folder = str(unedited_folder.relative_to(scene.document.project_root / "files"))
        assert {
            path: digest for path, digest in resubmitted.items() if path.startswith(folder)
        } == {path: digest for path, digest in before.items() if path.startswith(folder)}
        assert resubmitted != before, "Resubmit wrote the inputs the row had before its edit"
        select_rows(scene, [0, 1])
        click(page_button(scene, RUN_SELECTED_LOCAL_TEXT))
        assert snapshot(scene)["files"] == resubmitted

    @pytest.mark.parametrize("name", cases("resubmit_writes_what_run_writes"))
    @pytest.mark.parametrize("cancelled", ["resubmit", "run"])
    def test_resubmit_is_still_offered_after_a_cancelled_run_of_an_edited_row(
        self, window, tmp_path, monkeypatch, name, cancelled
    ) -> None:
        """A cancelled ``Resubmit…`` or ``Run`` leaves the edit stored, and the ended job resubmittable.

        The second ``Resubmit…`` writes what the row's own ``Run`` writes.
        """

        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        edited = scene.jobs[0]
        require(edited is not None, "row 0 has a job")
        answer_parameter_dialogs(monkeypatch)
        configure_rows(scene, [0])
        before = snapshot(scene)["files"]

        with monkeypatch.context() as patch:
            fake_local_submission(scene.window, patch, accept=False)
            if cancelled == "resubmit":
                scene.window._jobs._on_resubmit_from_dashboard([edited.id])
            else:
                select_rows(scene, [0])
                click(page_button(scene, RUN_SELECTED_LOCAL_TEXT))
        require(snapshot(scene)["files"] == before, "the cancelled submission wrote nothing")
        assert scene.window._jobs.can_resubmit(edited)

        submitted = fake_local_submission(scene.window, monkeypatch)
        scene.window._jobs._on_resubmit_from_dashboard([edited.id])
        assert submitted, "the second Resubmit submitted nothing"
        resubmitted = snapshot(scene)["files"]
        assert resubmitted != before
        select_rows(scene, [0])
        click(page_button(scene, RUN_SELECTED_LOCAL_TEXT))
        assert snapshot(scene)["files"] == resubmitted

    @pytest.mark.parametrize("name", cases("resubmit_writes_what_run_writes"))
    @pytest.mark.parametrize("then", ["run", "remove"])
    def test_an_earlier_job_is_not_resubmittable_once_its_row_ran_again_or_went(
        self, window, tmp_path, monkeypatch, name, then
    ) -> None:
        """After a cancelled Run, the earlier job is the row's until the row runs again or is removed."""

        scene = _open(window, tmp_path, monkeypatch, name, "failed", "failed")
        edited = scene.jobs[0]
        require(edited is not None, "row 0 has a job")
        answer_parameter_dialogs(monkeypatch)
        configure_rows(scene, [0])
        fake_local_submission(scene.window, monkeypatch, accept=False)
        select_rows(scene, [0])
        click(page_button(scene, RUN_SELECTED_LOCAL_TEXT))
        require(scene.window._jobs.can_resubmit(edited), "the cancelled Run left it resubmittable")

        if then == "run":
            fake_local_submission(scene.window, monkeypatch)
            select_rows(scene, [0])
            click(page_button(scene, RUN_SELECTED_LOCAL_TEXT))
        else:
            answer_questions(scene, monkeypatch, confirm=True)
            remove(scene, [0], "Delete", monkeypatch)

        assert edited.id not in scene.document.jobs or not scene.window._jobs.can_resubmit(edited)
