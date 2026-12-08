"""The relaxed-site source table shared by Hyperfine Coupling and Quantum Corrections.

Both pages list the sites chosen for them with ``Add sites…``: an empty-table
text names the button, the Site cell is read-only, a chosen site that went
stale is greyed with the reason, and a chosen site that has not run is removed
after confirming, by Delete, Backspace or the row menu.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mufinder.app import workflow_table_utils
from mufinder.app.hyperfine_coupling_widget import HyperfineCouplingWidget, HyperfineSourceRow
from mufinder.app.quantum_corrections_widget import QuantumCorrectionsWidget, QuantumSourceRow
from mufinder.app.theme import muted_text_brush
from mufinder.app.workflow_row_widget import (
    NO_SITES_TEXT,
    REMOVAL_DETAIL_TEXT,
    STALE_NOT_CONFIGURABLE_TEXT,
    STALE_REMOVAL_DETAIL_TEXT,
    RelaxedSiteSourceTableWidget,
    removal_detail_text,
)
from mufinder.services.stopping_sites import (
    STALE_ANALYSIS_DELETED_REASON,
    STALE_GROUPED_REASON,
    STALE_GROUPING_CLEARED_REASON,
    STALE_REGROUPED_REASON,
    STALE_RELAXATION_REASON,
    STALE_REPRESENTATIVE_REASON,
)
from tests.support.qt import open_and_take_focus
from tests.support.row_menu import install_fake_menu, open_row_menu, trigger

STALE_REASON = "Its relaxation was run again, so this site no longer stands."


def _hyperfine_row(key: str, status: str = "ready", **fields) -> HyperfineSourceRow:
    values = {
        "key": key,
        "label": f"8c · {key}",
        "charge_state": "positive muon",
        "source_job": f"relax_{key}",
        "status": status,
    }
    return HyperfineSourceRow(**{**values, **fields})


def _quantum_row(key: str, status: str = "ready", **fields) -> QuantumSourceRow:
    values = {
        "key": key,
        "label": f"8c · {key}",
        "charge_state": "positive muon",
        "relative_energy": "0.000",
        "displacements": "9",
        "source_job": f"relax_{key}",
        "num_farms_display": "1",
        "status": status,
    }
    return QuantumSourceRow(**{**values, **fields})


PAGES: dict[str, tuple[type[RelaxedSiteSourceTableWidget], Callable[..., object], str]] = {
    "hyperfine": (HyperfineCouplingWidget, _hyperfine_row, "Hyperfine Coupling"),
    "quantum": (QuantumCorrectionsWidget, _quantum_row, "Quantum Corrections"),
}


@pytest.fixture(params=sorted(PAGES))
def page(request, qapp):
    widget_type, make_row, title = PAGES[request.param]
    widget = widget_type()
    yield widget, make_row, title
    widget.close()


def _remove_like_the_controller(widget: RelaxedSiteSourceTableWidget) -> list[list[str]]:
    """Record each removal and take the rows off, as the page's controller does."""

    removed: list[list[str]] = []

    def _remove(keys: list[str]) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.remove_requested.connect(_remove)
    return removed


def test_an_empty_page_names_add_sites_in_place_of_the_table(page) -> None:
    widget, make_row, _title = page

    assert widget._sources_table.isHidden()
    assert not widget._empty_sites_label.isHidden()
    assert widget._empty_sites_label.text() == NO_SITES_TEXT

    widget.set_sources([make_row("a")])
    assert not widget._sources_table.isHidden()
    assert widget._empty_sites_label.isHidden()

    widget.set_sources([])
    assert widget._sources_table.isHidden()


def test_add_sites_asks_for_the_catalogue(page) -> None:
    widget, _make_row, _title = page
    requested: list[bool] = []
    widget.add_sites_requested.connect(lambda: requested.append(True))

    assert widget._add_sites_button.text() == "Add sites…"
    assert widget._add_sites_button.accessibleName() == "Add sites"
    widget._add_sites_button.click()

    assert requested == [True]


def test_the_site_cell_is_read_only(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a")])
    table = widget._sources_table

    assert table.editTriggers() == table.EditTrigger.NoEditTriggers
    assert not table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_delete_keys_remove_a_chosen_site_that_has_not_run_after_confirming(
    page, key: Qt.Key, confirmed_destructive_actions
) -> None:
    widget, make_row, title = page
    widget.set_sources([make_row("a", removable=True), make_row("b", removable=True)])
    removed = _remove_like_the_controller(widget)

    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.setFocus()
    QApplication.processEvents()
    QTest.keyClick(widget._sources_table, key)

    expected_text = (
        "Remove 1 site?" if widget._ALLOWS_JOB_REMOVAL else f"Remove 1 site from {title}?"
    )
    assert confirmed_destructive_actions == [
        {
            "title": "Remove site",
            "text": expected_text,
            "detail": "A removed site stays in the Site catalogue and can be added again.",
            "accept_label": "Remove 1 site",
            "reject_label": "Cancel",
        }
    ]
    assert removed == [["a"]]
    assert [row.key for row in widget._source_rows] == ["b"]
    assert widget._sources_table.hasFocus()


def test_removing_several_sites_counts_them_and_respects_job_removal_policy(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, title = page
    widget.set_sources(
        [
            make_row("a", removable=True),
            make_row("b", "completed"),
            make_row("c", removable=True),
        ]
    )
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectAll()

    trigger(open_row_menu(widget._sources_table), "Remove")

    assert confirmed_destructive_actions[0]["title"] == "Remove sites"
    if widget._ALLOWS_JOB_REMOVAL:
        assert confirmed_destructive_actions[0]["text"] == "Remove 3 sites?"
        assert "1 site already has a submitted job." in confirmed_destructive_actions[0]["detail"]
        assert removed == [["a", "b", "c"]]
        assert widget._source_rows == []
    else:
        assert confirmed_destructive_actions[0]["text"] == f"Remove 2 sites from {title}?"
        assert removed == [["a", "c"]]
        assert [row.key for row in widget._source_rows] == ["b"]


def test_declining_the_removal_changes_nothing(page, monkeypatch: pytest.MonkeyPatch) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True)])
    removed = _remove_like_the_controller(widget)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)
    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.setFocus()
    QApplication.processEvents()

    QTest.keyClick(widget._sources_table, Qt.Key.Key_Delete)

    assert removed == []
    assert [row.key for row in widget._source_rows] == ["a"]


def test_the_row_menu_removes_the_site_it_opened_on_after_the_rows_reorder(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True), make_row("b", removable=True)])
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)
    menu = open_row_menu(widget._sources_table)

    # A refresh while the menu is open puts another site on the row it opened on.
    widget.set_sources([make_row("b", removable=True), make_row("a", removable=True)])
    trigger(menu, "Remove")

    assert removed == [["a"]]
    assert [row.key for row in widget._source_rows] == ["b"]


def test_a_row_with_a_job_follows_the_pages_removal_policy(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", "completed")])
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)
    menu = open_row_menu(widget._sources_table)
    remove = menu.action("Remove")
    assert remove is not None

    if widget._ALLOWS_JOB_REMOVAL:
        assert remove.enabled is True
        open_and_take_focus(widget)
        widget._sources_table.selectRow(0)
        widget._sources_table.setFocus()
        QApplication.processEvents()
        QTest.keyClick(widget._sources_table, Qt.Key.Key_Delete)
        assert len(confirmed_destructive_actions) == 1
        assert removed == [["a"]]
    else:
        open_and_take_focus(widget)
        widget._sources_table.selectRow(0)
        widget._sources_table.setFocus()
        QApplication.processEvents()
        QTest.keyClick(widget._sources_table, Qt.Key.Key_Delete)
        assert confirmed_destructive_actions == []
        assert removed == []
        assert remove.enabled is False
        assert remove.tooltip == "Only a site that has not been run can be removed."


def test_the_row_menu_removes_a_chosen_site(page, monkeypatch, confirmed_destructive_actions):
    widget, make_row, _title = page
    widget.set_sources([make_row("a", removable=True)])
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)

    trigger(open_row_menu(widget._sources_table), "Remove")

    assert removed == [["a"]]


def test_configure_never_targets_a_stale_site(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    requested: list[list[str]] = []
    widget.configure_requested.connect(lambda keys: requested.append(list(keys)))
    button = widget._batch_configure_button

    widget._sources_table.selectRow(1)
    assert not button.isEnabled()

    widget._sources_table.selectAll()
    assert button.isEnabled()
    button.click()

    assert requested == [["a"]]


def test_the_row_menu_configures_no_stale_site(page, monkeypatch: pytest.MonkeyPatch) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    requested: list[list[str]] = []
    widget.configure_requested.connect(lambda keys: requested.append(list(keys)))
    install_fake_menu(monkeypatch)

    widget._sources_table.selectRow(1)
    configure = open_row_menu(widget._sources_table, row=1).action("Configure…")
    assert configure is not None and configure.enabled is False
    assert configure.tooltip == STALE_NOT_CONFIGURABLE_TEXT

    widget._sources_table.selectAll()
    trigger(open_row_menu(widget._sources_table), "Configure… (1 of 2)")
    assert requested == [["a"]]


@pytest.mark.parametrize(
    ("leaving", "detail"),
    [
        ((), REMOVAL_DETAIL_TEXT),
        (
            ("a",),
            "'8c · a' leaves the Site catalogue with its name and notes: it is stale and no "
            "other page uses it. The other sites stay in the Site catalogue and can be added "
            "again.",
        ),
        (
            ("a", "b"),
            "'8c · a' and '8c · b' leave the Site catalogue with their names and notes: they "
            "are stale and no other page uses them. The other site stays in the Site catalogue "
            "and can be added again.",
        ),
        (
            ("a", "b", "c"),
            "'8c · a', '8c · b' and '8c · c' leave the Site catalogue with their names and "
            "notes: they are stale and no other page uses them.",
        ),
    ],
)
def test_the_removal_question_says_which_sites_leave_the_catalogue(
    page,
    monkeypatch: pytest.MonkeyPatch,
    confirmed_destructive_actions,
    leaving: tuple[str, ...],
    detail: str,
) -> None:
    widget, make_row, _title = page
    widget.set_sources(
        [
            make_row(key, STALE_REASON, stale=True, removable=True, leaves_catalogue=True)
            if key in leaving
            else make_row(key, removable=True)
            for key in ("a", "b", "c")
        ]
    )
    removed = _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectAll()

    trigger(open_row_menu(widget._sources_table), "Remove")

    assert confirmed_destructive_actions[0]["detail"] == detail
    assert removed == [["a", "b", "c"]]


def test_a_row_that_stops_being_stale_loses_the_grey_and_the_reason(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a", STALE_REASON, stale=True, removable=True)])
    table = widget._sources_table

    # Its relaxation completes again: the table reuses the row's items.
    widget.set_sources([make_row("a", removable=True)])

    for column in range(table.columnCount()):
        item = table.item(0, column)
        if item is None:
            continue
        assert STALE_REASON not in item.toolTip()
        if column != widget._SOURCE_STATUS_COLUMN:
            # Back to the palette's text colour: no foreground of its own.
            assert item.data(Qt.ItemDataRole.ForegroundRole) is None


def test_a_stale_site_that_stays_in_the_catalogue_is_not_said_to_leave_or_be_readdable(
    page,
) -> None:
    _widget, make_row, _title = page
    row = make_row("a", STALE_REPRESENTATIVE_REASON, stale=True, removable=True)

    detail = removal_detail_text([row])
    assert detail == STALE_REMOVAL_DETAIL_TEXT
    assert "can be added again" not in detail


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        (
            [("a", False, False), ("b", True, False)],
            "The stale site stays in the Site catalogue. "
            "The other site stays in the Site catalogue and can be added again.",
        ),
        (
            [("a", False, False), ("b", False, False), ("c", True, False)],
            "The stale site stays in the Site catalogue. "
            "The other sites stay in the Site catalogue and can be added again.",
        ),
        (
            [("a", False, False), ("b", True, False), ("c", True, False)],
            "The stale sites stay in the Site catalogue. "
            "The other site stays in the Site catalogue and can be added again.",
        ),
        (
            [("a", True, True), ("b", True, False)],
            "'8c · a' leaves the Site catalogue with its name and notes: it is stale and no "
            "other page uses it. The other stale site stays in the Site catalogue.",
        ),
        (
            [("a", True, True), ("b", True, False), ("c", True, False)],
            "'8c · a' leaves the Site catalogue with its name and notes: it is stale and no "
            "other page uses it. The other stale sites stay in the Site catalogue.",
        ),
        (
            [("a", True, True), ("b", True, False), ("c", False, False)],
            "'8c · a' leaves the Site catalogue with its name and notes: it is stale and no "
            "other page uses it. The other stale site stays in the Site catalogue. "
            "The remaining site stays in the Site catalogue and can be added again.",
        ),
        (
            [
                ("a", True, True),
                ("b", True, False),
                ("c", True, False),
                ("d", False, False),
                ("e", False, False),
            ],
            "'8c · a' leaves the Site catalogue with its name and notes: it is stale and no "
            "other page uses it. The other stale sites stay in the Site catalogue. "
            "The remaining sites stay in the Site catalogue and can be added again.",
        ),
    ],
)
def test_removal_detail_text_distinguishes_live_and_stale_staying_sites(
    page, specs: list[tuple[str, bool, bool]], expected: str
) -> None:
    _widget, make_row, _title = page
    rows = [
        make_row(
            key,
            STALE_REPRESENTATIVE_REASON if stale else "ready",
            stale=stale,
            removable=True,
            leaves_catalogue=leaves,
        )
        for key, stale, leaves in specs
    ]

    assert removal_detail_text(rows) == expected


def test_removal_detail_text_disambiguates_leaving_sites_by_charge_state(page) -> None:
    _widget, make_row, _title = page
    pos = make_row(
        "pos",
        STALE_REASON,
        label="4d · site 2",
        charge_state="positive muon",
        stale=True,
        removable=True,
        leaves_catalogue=True,
    )
    muo = make_row(
        "muo",
        STALE_REASON,
        label="4d · site 2",
        charge_state="muonium",
        stale=True,
        removable=True,
        leaves_catalogue=True,
    )
    other = make_row(
        "other",
        STALE_REASON,
        label="8c · site 1",
        charge_state="muonium",
        stale=True,
        removable=True,
        leaves_catalogue=True,
    )

    # Removing one charge state when the page lists both qualifies it.
    assert removal_detail_text([pos], all_rows=[pos, muo]) == (
        "'4d · site 2' (positive muon) leaves the Site catalogue with its name and notes: "
        "it is stale and no other page uses it."
    )
    # Removing both charge states qualifies each.
    assert removal_detail_text([pos, muo]) == (
        "'4d · site 2' (positive muon) and '4d · site 2' (muonium) leave the Site catalogue "
        "with their names and notes: they are stale and no other page uses them."
    )
    # A different site in another charge state does not force a charge qualifier.
    assert removal_detail_text([pos], all_rows=[pos, other]) == (
        "'4d · site 2' leaves the Site catalogue with its name and notes: it is stale and "
        "no other page uses it."
    )


def test_the_removal_question_disambiguates_charge_state_on_a_dual_charge_page(
    page, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget, make_row, _title = page
    widget.set_sources(
        [
            make_row(
                "pos",
                STALE_REASON,
                label="4d · site 2",
                charge_state="positive muon",
                stale=True,
                removable=True,
                leaves_catalogue=True,
            ),
            make_row(
                "muo",
                "ready",
                label="4d · site 2",
                charge_state="muonium",
                stale=False,
                removable=True,
            ),
        ]
    )
    _remove_like_the_controller(widget)
    install_fake_menu(monkeypatch)
    widget._sources_table.selectRow(0)

    trigger(open_row_menu(widget._sources_table, row=0), "Remove")

    assert confirmed_destructive_actions[0]["detail"] == (
        "'4d · site 2' (positive muon) leaves the Site catalogue with its name and notes: "
        "it is stale and no other page uses it."
    )


STALE_REASONS = (
    STALE_ANALYSIS_DELETED_REASON,
    STALE_GROUPED_REASON,
    STALE_GROUPING_CLEARED_REASON,
    STALE_REGROUPED_REASON,
    STALE_RELAXATION_REASON,
    STALE_REPRESENTATIVE_REASON,
)


@pytest.mark.parametrize("reason", STALE_REASONS)
def test_run_says_a_stale_row_is_stale_whatever_its_reason(
    page, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    widget, make_row, _title = page
    widget.set_sources(
        [make_row("a", "completed"), make_row("b", reason, stale=True, removable=True)]
    )
    install_fake_menu(monkeypatch)
    button = widget._submit_local_button

    widget._sources_table.selectRow(1)
    assert not button.isEnabled()
    assert button.toolTip() == "The selected row is stale."
    menu = open_row_menu(widget._sources_table, row=1)
    runs = [menu.action(text) for text in menu.texts() if text.startswith("Run")]
    assert runs and all(action.tooltip == "The selected row is stale." for action in runs)

    widget._sources_table.selectAll()
    assert button.toolTip() == "Every selected row is completed or stale."


def test_a_never_configured_stale_row_reads_configure(page) -> None:
    widget, make_row, _title = page
    widget.set_sources(
        [
            make_row("a", STALE_REASON, stale=True, removable=True),
            make_row("b", STALE_REASON, stale=True, removable=True, configured=True),
        ]
    )
    column = widget._SOURCE_CONFIGURE_COLUMN
    assert column is not None
    never, configured = (widget._sources_table.cellWidget(row, column) for row in (0, 1))

    assert never.text() == "Configure…"
    assert configured.text() == "Configured…"


def test_the_selection_follows_its_sites_when_rows_are_added_ahead(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("b"), make_row("c")])
    widget._sources_table.selectRow(1)

    widget.set_sources([make_row("a"), make_row("b"), make_row("c")])

    assert widget.selected_source_keys() == ["c"]


def test_a_stale_chosen_site_is_greyed_with_the_reason(page) -> None:
    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b", STALE_REASON, stale=True, removable=True)])
    table = widget._sources_table
    muted = muted_text_brush().color().name()

    for column in range(table.columnCount()):
        item = table.item(1, column)
        if item is not None:
            assert item.toolTip().startswith(STALE_REASON)
            assert item.foreground().color().name() == muted
        cell = table.cellWidget(1, column)
        if cell is not None:
            if column == widget._SOURCE_REMOVE_COLUMN:
                assert cell.isEnabled()
            else:
                assert not cell.isEnabled()
    assert STALE_REASON in [
        table.item(1, c).text() for c in range(table.columnCount()) if table.item(1, c)
    ]


def test_removal_revalidates_targets_when_table_rebuilds_during_confirmation(
    page, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.controllers import StubRowRemover

    widget, make_row, _title = page
    widget.set_sources([make_row("a"), make_row("b"), make_row("c")])
    removed: list[list[str]] = []

    def _drop(keys) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.set_row_remover(StubRowRemover(_drop))

    # Simulate a dashboard refresh while the confirmation dialog is open: row "b"
    # disappears (turning into an orphan key) before the user clicks Remove.
    def _confirm_with_rebuild(*_args, **_kwargs) -> bool:
        widget.set_sources([make_row("a"), make_row("result:orphan-b"), make_row("c")])
        return True

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm_with_rebuild)
    open_and_take_focus(widget)
    widget._sources_table.selectRow(0)
    widget._sources_table.selectRow(1)
    widget._remove_source_keys(["a", "b"])

    assert removed == [["a"]]
    assert [row.key for row in widget._source_rows] == ["result:orphan-b", "c"]
    assert widget._sources_table.hasFocus()
