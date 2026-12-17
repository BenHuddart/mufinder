"""Tests for the unified Hyperfine Coupling widget."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from mufinder.app import workflow_table_utils
from mufinder.app.hyperfine_coupling_widget import (
    HYPERFINE_COLUMNS,
    USE_IN_MAGNETIC_FIELDS_TEXT,
    HyperfineCouplingWidget,
    HyperfineSourceRow,
)
from mufinder.app.workflow_row_widget import READ_ONLY_NOT_CONFIGURABLE_TEXT
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT, REMOVE_SELECTED_TEXT
from mufinder.services.quantum_results import WARNING_MARK
from tests.support.qt import open_and_take_focus
from tests.support.row_configure import check_row_configure_targets
from tests.support.row_menu import (
    ENDED_ROW_STATUSES,
    assert_offers_no_reset,
    install_fake_menu,
    open_row_menu,
    trigger,
)
from tests.support.controllers import StubRowRemover


def _source_row(
    key: str = "site-a",
    status: str = "ready",
    **fields,
) -> HyperfineSourceRow:
    values = {
        "key": key,
        "label": "Site A",
        "charge_state": "positive muon",
        "source_job": "relax-a",
        "status": status,
    }
    return HyperfineSourceRow(**{**values, **fields})


def _completed_row(
    key: str = "site-a",
    *,
    result_id: str = "res-a",
    handoff_reason: str = "",
    warnings: tuple[str, ...] = (),
    **fields,
) -> HyperfineSourceRow:
    return _source_row(
        key=key,
        status="completed",
        isotropic="-324.21",
        contact_field="-1.1946",
        dipolar="-137.61, 68.80, 68.81",
        result_id=result_id,
        handoff_reason=handoff_reason,
        warnings=warnings,
        **fields,
    )


def test_unified_table_has_the_documented_columns_and_inline_results(qapp) -> None:
    widget = HyperfineCouplingWidget()
    assert not hasattr(widget, "_results_table")

    headers = [
        widget._sources_table.horizontalHeaderItem(column).text()
        for column in range(widget._sources_table.columnCount())
    ]

    assert headers == [
        "Site",
        "Charge",
        "Status",
        "A_iso (MHz)",
        "B_c (T)",
        "Dipolar (MHz)",
        "Parameters",
        "",
    ]
    assert headers == [title for title, _tip in HYPERFINE_COLUMNS]

    widget.set_sources([_completed_row("a"), _source_row("b", label="Site B")])
    assert [widget._sources_table.item(0, col).text() for col in range(6)] == [
        "Site A",
        "positive muon",
        "completed",
        "-324.21",
        "-1.1946",
        "-137.61, 68.80, 68.81",
    ]
    assert [widget._sources_table.item(1, col).text() for col in range(6)] == [
        "Site B",
        "positive muon",
        "ready",
        NO_VALUE_TEXT,
        NO_VALUE_TEXT,
        NO_VALUE_TEXT,
    ]
    assert "Source job: relax-a" in widget._sources_table.item(0, 0).toolTip()


def test_warnings_mark_a_completed_row_and_appear_in_its_tooltip(qapp) -> None:
    widget = HyperfineCouplingWidget()
    warning = "The source relaxation has no Mulliken spins."
    widget.set_sources(
        [
            _completed_row(
                "warned",
                handoff_reason=warning,
                warnings=(warning,),
                notes=("Custom note.",),
            )
        ]
    )

    assert widget._sources_table.item(0, 3).text() == f"-324.21 {WARNING_MARK}"
    tooltip = widget._sources_table.item(0, 3).toolTip()
    assert f"{WARNING_MARK} {warning}" in tooltip
    assert "Custom note." in tooltip
    assert "Source job: relax-a" in tooltip


def test_use_in_magnetic_fields_needs_one_completed_row_that_can_be_handed_over(qapp) -> None:
    widget = HyperfineCouplingWidget()
    emitted: list[str] = []
    widget.use_in_magnetic_fields_requested.connect(emitted.append)
    button = widget._use_in_magnetic_fields_button
    widget.set_sources(
        [
            _completed_row("ok", result_id="res-ok"),
            _completed_row(
                "no-spins", result_id="res-no-spins", handoff_reason="No Mulliken spins."
            ),
            _source_row("pending"),
        ]
    )

    assert button.text() == USE_IN_MAGNETIC_FIELDS_TEXT
    assert not button.isEnabled()
    assert button.toolTip() == "Select one completed result."

    widget._sources_table.selectRow(2)
    assert not button.isEnabled()
    assert button.toolTip() == "Select one completed result."

    widget._sources_table.selectRow(1)
    assert not button.isEnabled()
    assert button.toolTip() == "No Mulliken spins."

    widget._sources_table.selectRow(0)
    assert button.isEnabled()
    button.click()
    assert emitted == ["res-ok"]

    widget._sources_table.selectAll()
    assert not button.isEnabled()
    assert button.toolTip() == "Select one completed result."


def test_source_rows_are_named_read_only(qapp) -> None:
    # A site is renamed in the Site catalogue, so the Site cell does not edit.
    widget = HyperfineCouplingWidget()
    widget.set_sources([_source_row("a"), _source_row("b")])

    assert widget._sources_table.rowCount() == 2
    assert widget._sources_table.item(1, 0).text() == "Site A"
    assert not widget._sources_table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable
    assert "Site catalogue" in widget._sources_table.horizontalHeaderItem(0).toolTip()


def test_read_only_orphan_row_disables_configure_and_stays_usable_and_removable(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    widget = HyperfineCouplingWidget()
    emitted: list[str] = []
    removed: list[list[str]] = []
    widget.use_in_magnetic_fields_requested.connect(emitted.append)
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: (
                removed.append(list(keys)),
                widget.set_sources([r for r in widget._source_rows if r.key not in keys]),
            )
        )
    )
    widget.set_sources(
        [
            _completed_row(
                "result:orphan-1",
                result_id="orphan-1",
                read_only=True,
                notes=("No eligible site stands behind this result (read-only).",),
            )
        ]
    )

    configure_btn = widget._sources_table.cellWidget(0, widget._SOURCE_CONFIGURE_COLUMN)
    remove_btn = widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN)
    assert not configure_btn.isEnabled()
    assert configure_btn.toolTip() == READ_ONLY_NOT_CONFIGURABLE_TEXT
    assert remove_btn.isEnabled()

    widget._sources_table.selectRow(0)
    assert not widget._batch_configure_button.isEnabled()
    assert widget._use_in_magnetic_fields_button.isEnabled()
    widget._use_in_magnetic_fields_button.click()
    assert emitted == ["orphan-1"]

    install_fake_menu(monkeypatch)
    menu = open_row_menu(widget._sources_table, row=0)
    assert menu.action("Configure…").enabled is False
    assert menu.action("Configure…").tooltip == READ_ONLY_NOT_CONFIGURABLE_TEXT
    assert menu.action("Remove").enabled is True

    remove_btn.click()
    assert len(confirmed_destructive_actions) == 1
    assert removed == [["result:orphan-1"]]
    assert widget._sources_table.rowCount() == 0


def test_the_page_has_no_reset_button(qapp) -> None:
    widget = HyperfineCouplingWidget()
    widget.set_sources([_source_row("a", status="failed")])

    texts = [button.text() for button in widget.findChildren(QPushButton)]

    assert not [text for text in texts if "reset" in text.casefold()]


@pytest.mark.parametrize("status", ENDED_ROW_STATUSES)
def test_an_ended_row_menu_runs_configures_and_removes_without_reset(
    qapp, monkeypatch, status
) -> None:
    widget = HyperfineCouplingWidget()
    widget.set_sources([_source_row("a", status=status), _source_row("b")])
    submitted: list[object] = []
    configured: list[object] = []
    widget.submit_cluster_requested.connect(submitted.append)
    widget.configure_requested.connect(configured.append)
    install_fake_menu(monkeypatch)

    menu = open_row_menu(widget._sources_table, row=0)

    assert_offers_no_reset(menu)
    assert menu.action("Remove").enabled is True
    trigger(menu, "Run on cluster")
    trigger(menu, "Configure…")
    assert submitted == [["a"]]
    assert configured == [["a"]]


def test_row_configure_opens_its_row_only(qapp, monkeypatch) -> None:
    # A row's Configure asks for that row alone, without asking about the
    # selection; Configure Selected and the row menu ask for the selection.
    widget = HyperfineCouplingWidget()
    widget.set_sources([_source_row(key) for key in ("a", "b", "c")])
    opened: list[set] = []
    widget.configure_requested.connect(lambda keys: opened.append(set(keys)))
    widget.show()

    check_row_configure_targets(
        monkeypatch,
        widget._sources_table,
        configure_column=widget._SOURCE_CONFIGURE_COLUMN,
        batch_button=widget._batch_configure_button,
        opened=opened,
        key_at_row=lambda row: "abc"[row],
    )
    widget.close()


def test_hyperfine_blank_source_row_controls_are_named_row_n(qapp) -> None:
    widget = HyperfineCouplingWidget()
    widget.set_sources(
        [
            HyperfineSourceRow("a", "Site A", "positive muon", "relax-a", "ready"),
            HyperfineSourceRow("b", "", "positive muon", "relax-b", "ready"),
        ]
    )

    assert (
        widget._sources_table.cellWidget(0, widget._SOURCE_CONFIGURE_COLUMN).accessibleName()
        == "Configure Site A"
    )
    assert (
        widget._sources_table.cellWidget(1, widget._SOURCE_CONFIGURE_COLUMN).accessibleName()
        == "Configure row 2"
    )
    assert (
        widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN).accessibleName()
        == "Remove Site A"
    )
    assert (
        widget._sources_table.cellWidget(1, widget._SOURCE_REMOVE_COLUMN).accessibleName()
        == "Remove row 2"
    )


@pytest.mark.parametrize("via", ["row_x", "remove_selected", "Delete", "Backspace", "menu"])
def test_every_removal_entry_point_confirms_and_delegates_to_row_remover(
    qapp, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions, via: str
) -> None:
    widget = HyperfineCouplingWidget()
    removed: list[list[str]] = []

    def _drop(keys) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.set_row_remover(
        StubRowRemover(
            _drop,
            cancelling=lambda keys: int("a" in keys),
            note=lambda keys: "Its output may still be on SCARF." if "a" in keys else "",
        )
    )
    widget.set_sources([_source_row("a", status="running"), _completed_row("b")])
    open_and_take_focus(widget)
    try:
        widget._sources_table.selectRow(0)
        QApplication.processEvents()
        if via == "row_x":
            widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN).click()
        elif via == "remove_selected":
            assert widget._remove_selected_button.text() == REMOVE_SELECTED_TEXT
            widget._remove_selected_button.click()
        elif via in ("Delete", "Backspace"):
            widget._sources_table.setFocus()
            QApplication.processEvents()
            QTest.keyClick(
                widget._sources_table,
                Qt.Key.Key_Delete if via == "Delete" else Qt.Key.Key_Backspace,
            )
        else:
            install_fake_menu(monkeypatch)
            trigger(open_row_menu(widget._sources_table, row=0), "Remove")

        assert len(confirmed_destructive_actions) == 1
        detail = confirmed_destructive_actions[0]["detail"]
        assert "queued or running and will be cancelled" in detail
        # The remover's note (its unretrieved output) ends the confirmation.
        assert detail.endswith(" Its output may still be on SCARF.")
        assert removed == [["a"]]
        assert [row.key for row in widget._source_rows] == ["b"]
    finally:
        widget.close()


def test_declining_removal_via_row_x_changes_nothing(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    widget = HyperfineCouplingWidget()
    removed: list[list[str]] = []
    widget.set_row_remover(StubRowRemover(lambda keys: removed.append(list(keys))))
    widget.set_sources([_completed_row("a")])
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN).click()

    assert removed == []
    assert [row.key for row in widget._source_rows] == ["a"]


def test_run_all_and_mixed_selection_exclude_read_only_rows(qapp) -> None:
    widget = HyperfineCouplingWidget()
    submitted: list[list[str]] = []
    widget.submit_local_requested.connect(submitted.append)
    widget.set_sources(
        [
            _source_row("ready_site", status="ready"),
            _completed_row("result:old-1", read_only=True),
        ]
    )

    # Run All (nothing selected) submits only the non-read-only row.
    widget._sources_table.clearSelection()
    widget._submit_local_button.click()
    assert submitted == [["ready_site"]]

    # Mixed selection of a ready row and a read-only historical result submits only the ready row.
    widget._sources_table.selectAll()
    widget._submit_local_button.click()
    assert submitted == [["ready_site"], ["ready_site"]]


def test_removing_read_only_row_leaving_catalogue_warns_by_name(
    qapp, confirmed_destructive_actions
) -> None:
    widget = HyperfineCouplingWidget()
    removed: list[list[str]] = []
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)),
            submitted=lambda keys: len(keys),
        )
    )
    widget.set_sources(
        [
            HyperfineSourceRow(
                key="result:stale-1",
                label="Preferred site",
                charge_state="positive muon",
                source_job="",
                status="completed",
                isotropic="-120.00",
                contact_field="-0.4400",
                dipolar="-10.00, 5.00, 5.00",
                result_id="stale-1",
                read_only=True,
                removable=True,
                leaves_catalogue=True,
                has_job=True,
            )
        ]
    )

    widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN).click()

    assert len(confirmed_destructive_actions) == 1
    assert (
        "'Preferred site' leaves the Site catalogue with its name and notes: "
        "it is stale and no other page uses it."
    ) in confirmed_destructive_actions[0]["detail"]
    assert removed == [["result:stale-1"]]


def test_removing_standalone_result_reports_actual_job_counts(
    qapp, confirmed_destructive_actions
) -> None:
    widget = HyperfineCouplingWidget()
    removed: list[list[str]] = []
    widget.set_row_remover(
        StubRowRemover(
            lambda keys: removed.append(list(keys)),
            submitted=lambda keys: sum(key == "failed_site" for key in keys),
        )
    )
    standalone = HyperfineSourceRow(
        key="result:standalone-1",
        label="Standalone",
        charge_state="positive muon",
        source_job="",
        status="completed",
        isotropic="-100.00",
        contact_field="-0.3600",
        dipolar="-10.00, 5.00, 5.00",
        result_id="standalone-1",
        read_only=True,
        removable=True,
        has_job=False,
    )
    failed = HyperfineSourceRow(
        key="failed_site",
        label="Failed site",
        charge_state="positive muon",
        source_job="relax-failed",
        status="failed",
        has_job=True,
    )
    widget.set_sources([standalone, failed])

    # Standalone jobless result alone reports no submitted job.
    widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN).click()
    assert len(confirmed_destructive_actions) == 1
    assert "submitted job" not in confirmed_destructive_actions[0]["detail"]

    # Mixed selection (1 standalone + 1 failed job) counts only the 1 real job.
    widget._sources_table.selectAll()
    widget._remove_selected_button.click()
    assert len(confirmed_destructive_actions) == 2
    assert "1 site already has a submitted job." in confirmed_destructive_actions[1]["detail"]


def test_multi_row_x_scope_prompt_discloses_submitted_jobs(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app import selection_snapshot

    widget = HyperfineCouplingWidget()
    widget.set_row_remover(
        StubRowRemover(
            lambda _keys: None,
            submitted=lambda keys: len(keys),
            note=lambda keys: f"The output of 1 of these {len(keys)} jobs may still be on SCARF.",
        )
    )
    widget.set_sources(
        [
            _completed_row("a"),
            HyperfineSourceRow(
                key="b",
                label="Site B",
                charge_state="positive muon",
                source_job="relax-b",
                status="failed",
                has_job=True,
            ),
        ]
    )
    details: list[str] = []

    def _capture_scope(_parent, _title, _body, *_args, detail: str = "", **_kwargs):
        details.append(detail)
        return selection_snapshot.SelectionScope.CANCEL

    monkeypatch.setattr(selection_snapshot, "ask_selection_scope", _capture_scope)
    widget._sources_table.selectAll()
    button = widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN)
    button.selection_snapshot_rows = (0, 1)
    button.click()

    assert len(details) == 1
    assert "2 submitted jobs will be removed." in details[0]
    assert "1 submitted job will be removed." in details[0]
    # The remover's note ends what each choice does, for that choice's own rows.
    assert [line.rsplit(". ", 1)[1] for line in details[0].splitlines()] == [
        "The output of 1 of these 2 jobs may still be on SCARF.",
        "The output of 1 of these 1 jobs may still be on SCARF.",
    ]


def test_set_sources_preserves_keyboard_focus_on_row_button_across_rebuild(qapp) -> None:
    widget = HyperfineCouplingWidget()
    widget.set_sources([_source_row("a"), _source_row("b")])
    open_and_take_focus(widget)
    try:
        configure_button = widget._sources_table.cellWidget(0, widget._SOURCE_CONFIGURE_COLUMN)
        configure_button.setFocus()
        QApplication.processEvents()
        assert QApplication.focusWidget() is configure_button

        # Adding a new historical result rebuilds the table: focus stays on row "a"'s Configure button.
        widget.set_sources(
            [_source_row("a"), _source_row("b"), _completed_row("result:new-1", read_only=True)]
        )
        QApplication.processEvents()
        rebuilt_configure = widget._sources_table.cellWidget(0, widget._SOURCE_CONFIGURE_COLUMN)
        assert rebuilt_configure is not configure_button
        assert QApplication.focusWidget() is rebuilt_configure

        # Moving row "a" down to row 1 while its remove button has focus keeps focus on row "a"'s remove button.
        remove_button = widget._sources_table.cellWidget(0, widget._SOURCE_REMOVE_COLUMN)
        remove_button.setFocus()
        QApplication.processEvents()
        assert QApplication.focusWidget() is remove_button

        widget.set_sources(
            [
                _source_row("z"),
                _source_row("a"),
                _source_row("b"),
                _completed_row("result:new-1", read_only=True),
            ]
        )
        QApplication.processEvents()
        moved_remove = widget._sources_table.cellWidget(1, widget._SOURCE_REMOVE_COLUMN)
        assert QApplication.focusWidget() is moved_remove
    finally:
        widget.close()


def test_tab_order_follows_visual_layout(qapp) -> None:
    widget = HyperfineCouplingWidget()
    expected = [
        widget._sources_table,
        widget._add_sites_button,
        widget._use_in_magnetic_fields_button,
        widget._remove_selected_button,
        widget._batch_configure_button,
        widget._submit_local_button,
        widget._submit_cluster_button,
    ]
    seen: list[object] = []
    node = widget._sources_table
    for _ in range(100):
        if node in expected and node not in seen:
            seen.append(node)
        node = node.nextInFocusChain()
        if node is None or node is widget._sources_table:
            break
    assert seen == expected
    widget.close()
