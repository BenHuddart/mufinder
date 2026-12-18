"""Tests for the Journal widget."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSize, Qt
from PySide6.QtGui import QIcon, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCheckBox,
    QFrame,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QWidget,
)

from mufinder.app.icons import IconLabel, disclosure_icon
from mufinder.app.journal_widget import JournalWidget
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from tests.support.journal import (
    barrier_record,
    generation_record,
    hyperfine_record,
    pristine_record,
)
from tests.support.qt import assert_tab_leaves_table, open_and_take_focus, press_key


def _local(hour: int, day: int = 21) -> datetime:
    """``hour``:00 on ``day`` April 2026 in local time, so its day header does not hang on the zone."""

    return datetime(2026, 4, day, hour).astimezone()


def _record(hour: int, *, day: int = 21, count: int = 2) -> ProvenanceRecord:
    """A muon-site generation record at ``hour``:00 local time on ``day`` April 2026."""

    return dataclasses.replace(
        generation_record(hour, day=day, count=count), timestamp=_local(hour, day)
    )


def _on_page(widget: JournalWidget, object_name: str) -> list[QWidget]:
    """The shown widgets named ``object_name``, top of the page first, once laid out."""

    QCoreApplication.processEvents()
    shown = [
        child
        for child in widget.findChildren(QWidget, object_name)
        if child.isVisibleTo(widget) and child.parentWidget().objectName() == "journalContent"
    ]
    return sorted(shown, key=lambda child: child.mapTo(widget, QPoint(0, 0)).y())


def _cards(widget: JournalWidget) -> list[QFrame]:
    """The cards in page order, top first."""

    return _on_page(widget, "journalEntryCard")


def _day_headers(widget: JournalWidget) -> list[str]:
    """The day headers in page order, top first."""

    return [label.text() for label in _on_page(widget, "journalDayHeader")]


def _layout_order(widget: JournalWidget) -> list[str]:
    layout = widget._content_layout
    order = []
    for index in range(layout.count()):
        item_widget = layout.itemAt(index).widget()
        if item_widget is None:
            order.append("stretch")
        elif item_widget.objectName() == "journalDayHeader":
            order.append(item_widget.text())
        else:
            title = item_widget.findChild(QLabel, "journalEntryTitle")
            body = item_widget.findChild(QLabel, "journalEntryBody")
            order.append(f"card:{title.text() if title else ''}:{body.text() if body else ''}")
    return order


def test_journal_widget_shows_empty_state(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("EmptyProject", [])

    labels = [label.text() for label in widget.findChildren(type(widget._empty_label))]
    assert "No journal entries have been recorded for this project yet." in labels
    widget.close()


def test_journal_widget_survives_repeated_refreshes_after_deferred_deletes(qapp) -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="generate_candidates",
        workflow_stage=WorkflowStage.MUON_GENERATION,
        parameters={"method": "random", "count": 2},
    )
    empty_text = "No journal entries have been recorded for this project yet."
    widget = JournalWidget()
    widget.show()

    for records in ([], [], [record], [], []):
        widget.set_records("RefreshProject", records)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        shown = [label.text() for label in widget.findChildren(QLabel) if not label.isHidden()]
        if records:
            assert "Muon sites generated" in shown
            assert empty_text not in shown
        else:
            assert empty_text in shown
            assert "Muon sites generated" not in shown

    widget.close()


def test_journal_widget_renders_day_headers_and_entries(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records(
        "JournalProject",
        [
            ProvenanceRecord(
                timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
                action="generate_candidates",
                workflow_stage=WorkflowStage.MUON_GENERATION,
                parameters={"method": "random", "count": 2},
            )
        ],
    )

    texts = [label.text() for label in widget.findChildren(type(widget._empty_label))]
    assert "Tuesday 21 April 2026" in texts
    assert "Muon sites generated" in texts
    time_text = datetime(2026, 4, 21, 9, 0, tzinfo=UTC).astimezone().strftime("%H:%M")
    assert f"Muon Sites > Generation · {time_text}" in texts
    widget.close()


def test_export_offers_both_file_types_and_writes_the_one_chosen(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records(
        "Export Project",
        [
            ProvenanceRecord(
                timestamp=datetime(2026, 4, 21, 12, 0, tzinfo=UTC),
                action="submit_jobs",
                workflow_stage=WorkflowStage.UEP,
                parameters={
                    "execution_target": "local",
                    "job_count": 1,
                    "job_labels": ["uep_row_1"],
                },
            )
        ],
    )
    assert widget.findChildren(QComboBox) == []
    asked: list[tuple[str, str]] = []
    chosen = iter(
        [
            # A name without a suffix takes the file type picked in the dialog.
            (str(tmp_path / "export"), "Markdown files (*.md)"),
            # A typed suffix decides, whichever filter is picked.
            (str(tmp_path / "typed.txt"), "Markdown files (*.md)"),
        ]
    )

    def _get_save_file_name(_parent, _title, suggested, filters):
        asked.append((suggested, filters))
        return next(chosen)

    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName", _get_save_file_name
    )
    notices: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QMessageBox.information",
        lambda _parent, title, text: notices.append((title, text)),
    )

    widget._export_button.click()
    widget._export_button.click()

    both = "Text files (*.txt);;Markdown files (*.md)"
    assert asked == [("Export_Project-journal.txt", both)] * 2
    markdown = (tmp_path / "export.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Export Project Journal")
    assert "UEP calculation launched" in markdown
    text = (tmp_path / "typed.txt").read_text(encoding="utf-8")
    assert text.startswith("Export Project Journal\n")
    assert notices == [
        ("Export complete", f"Saved to:\n{tmp_path / 'export.md'}"),
        ("Export complete", f"Saved to:\n{tmp_path / 'typed.txt'}"),
    ]
    widget.close()


def test_export_is_offered_only_with_something_to_export(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    assert not widget._export_button.isEnabled()

    widget.set_records("Empty", [])
    assert not widget._export_button.isEnabled()

    widget.set_records("Some", [_record(9)])
    assert widget._export_button.isEnabled()
    assert widget._export_button.accessibleName() == "Export journal"

    widget._findings_only.setChecked(True)
    assert not widget._export_button.isEnabled()

    widget.set_records("", [])
    widget._findings_only.setChecked(False)
    assert not widget._export_button.isEnabled()
    widget.close()


def test_journal_export_into_a_missing_folder_creates_it_and_saves(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = JournalWidget()
    widget.set_records("New Folder", [_record(9)])
    target = tmp_path / "new" / "deeper" / "export.txt"
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
        lambda *_args: (str(target), "Text files (*.txt)"),
    )
    shown: list[tuple[str, str]] = []
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            f"mufinder.app.export_dialogs.QMessageBox.{kind}",
            lambda _parent, title, text: shown.append((title, text)),
        )

    widget._export_journal()

    assert shown == [("Export complete", f"Saved to:\n{target}")]
    assert "New Folder" in target.read_text(encoding="utf-8")
    widget.close()


def test_export_saves_what_the_page_shows_when_the_dialog_closes(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [_finding_record(9)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Late", records)
    target = tmp_path / "late.txt"

    def _get_save_file_name(*_args):
        # A finding comes in while the dialog is open.
        records.append(barrier_record(_local(10), end="T_late"))
        widget.set_records("Late", records)
        return str(target), "Text files (*.txt)"

    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName", _get_save_file_name
    )
    monkeypatch.setattr("mufinder.app.export_dialogs.QMessageBox.information", lambda *_a: None)

    widget._export_button.click()

    assert "T_late" in target.read_text(encoding="utf-8")
    widget.close()


def test_journal_export_reports_a_failed_write(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = JournalWidget()
    widget.set_records("Failing Export", [_record(9)])
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
        lambda *_args: (str(blocker / "export.txt"), "Text files (*.txt)"),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QMessageBox.warning",
        lambda _parent, title, _text: warnings.append(title),
    )

    widget._export_journal()

    assert warnings == ["Export failed"]
    widget.close()


def test_journal_widget_skips_the_rebuild_when_the_stream_has_not_grown(qapp) -> None:
    records = [_record(9), _record(10)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    cards = _cards(widget)

    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert _cards(widget) == cards
    widget.close()


def test_journal_widget_shows_the_newest_day_and_entry_first(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records(
        "Order", [_record(9, day=21), _record(10, day=21, count=3), _record(9, day=22, count=4)]
    )

    assert _day_headers(widget) == ["Wednesday 22 April 2026", "Tuesday 21 April 2026"]
    assert [(card.entry.timestamp.day, card.entry.timestamp.hour) for card in _cards(widget)] == [
        (22, 9),
        (21, 10),
        (21, 9),
    ]
    assert _layout_order(widget)[0] == "Wednesday 22 April 2026"
    assert _layout_order(widget)[2] == "Tuesday 21 April 2026"
    widget.close()


def test_journal_widget_inserts_a_new_record_at_the_top_of_its_day(qapp) -> None:
    records = [_record(9), _record(10)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    cards = _cards(widget)

    records.append(_record(11, count=5))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    after = _cards(widget)
    assert after[1:] == cards
    assert len(after) == 3
    assert _day_headers(widget) == ["Tuesday 21 April 2026"]
    # The updated view matches a fresh build of the same stream.
    fresh = JournalWidget()
    fresh.show()
    fresh.set_records("Stream", list(records))
    assert _layout_order(widget) == _layout_order(fresh)
    assert after[0].entry.timestamp.hour == 11
    assert _layout_order(widget)[-1] == "stretch"
    fresh.close()
    widget.close()


def test_journal_widget_puts_a_new_day_above_the_others(qapp) -> None:
    records = [_record(9)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    first_card = _cards(widget)[0]

    records.extend([_record(12, day=22), _record(13, day=22, count=3)])
    widget.set_records("Stream", records)

    assert _cards(widget)[-1] is first_card
    assert _day_headers(widget) == ["Wednesday 22 April 2026", "Tuesday 21 April 2026"]
    fresh = JournalWidget()
    fresh.show()
    fresh.set_records("Stream", list(records))
    assert _layout_order(widget) == _layout_order(fresh)
    fresh.close()
    widget.close()


def _scrolled_reader(widget: JournalWidget) -> tuple[QWidget, int]:
    """Scroll half-way down; return the first card in view and its place in the viewport."""

    bar = widget._scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    QCoreApplication.processEvents()
    viewport = widget._scroll.viewport()
    card = next(card for card in _cards(widget) if card.mapTo(viewport, QPoint(0, 0)).y() >= 0)
    return card, card.mapTo(viewport, QPoint(0, 0)).y()


@pytest.mark.parametrize("day", [21, 22], ids=["same day", "new day"])
def test_a_reader_scrolled_down_keeps_their_place_when_a_card_is_added(qapp, day) -> None:
    records = [_record(hour, count=hour) for hour in range(1, 20)]
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Reader", records)
    QCoreApplication.processEvents()
    card, place = _scrolled_reader(widget)
    value = widget._scroll.verticalScrollBar().value()

    records.append(_record(21, day=day, count=40))
    widget.set_records("Reader", records)
    QCoreApplication.processEvents()

    assert card.mapTo(widget._scroll.viewport(), QPoint(0, 0)).y() == place
    assert widget._scroll.verticalScrollBar().value() > value
    widget.close()


def test_a_reader_keeps_their_place_when_a_batch_card_above_changes_too(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_record(hour, count=hour) for hour in range(1, 9)]
    records.append(_job_submission(job_ids))
    records.append(_job_outcome("job_completed", job_ids[0], hour=10))
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Reader", records)
    QCoreApplication.processEvents()
    batch = next(card for card in _cards(widget) if card.entry.job_rows)
    batch.set_expanded(True)
    QCoreApplication.processEvents()
    card, place = _scrolled_reader(widget)
    assert batch.y() + batch.height() < widget._scroll.verticalScrollBar().value()

    # The failure updates the batch card above the reader and adds a card on top.
    records.append(_job_outcome("job_failed", job_ids[1], hour=11))
    widget.set_records("Reader", records)
    for _ in range(3):
        QCoreApplication.processEvents()

    assert card.mapTo(widget._scroll.viewport(), QPoint(0, 0)).y() == place
    widget.close()


def test_a_reader_keeps_their_place_when_a_record_sorts_into_the_day(qapp) -> None:
    records = [_record(hour, count=hour) for hour in range(1, 20)]
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Reader", records)
    card, place = _scrolled_reader(widget)
    key = (card.entry.timestamp, card.entry.title)

    # A record that came in late sorts among the older entries, below the reader.
    records.append(dataclasses.replace(_record(2), timestamp=_local(2).replace(minute=30)))
    widget.set_records("Reader", records)

    same = next(c for c in _cards(widget) if (c.entry.timestamp, c.entry.title) == key)
    assert same.mapTo(widget._scroll.viewport(), QPoint(0, 0)).y() == place
    widget.close()


def test_a_reader_at_the_top_sees_the_new_card(qapp) -> None:
    records = [_record(hour, count=hour) for hour in range(1, 20)]
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Reader", records)
    QCoreApplication.processEvents()

    records.append(_record(21, count=40))
    widget.set_records("Reader", records)
    QCoreApplication.processEvents()

    assert widget._scroll.verticalScrollBar().value() == 0
    newest = _cards(widget)[0]
    assert newest.entry.timestamp.hour == 21
    assert newest.visibleRegion().boundingRect().height() > 0
    widget.close()


def test_journal_widget_rebuilds_for_an_older_record_or_another_stream(qapp) -> None:
    records = [_record(9, day=22)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    first_card = _cards(widget)[0]

    # A record that sorts before the last entry cannot be appended at the end.
    records.append(_record(9, day=21))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert first_card not in _cards(widget)
    assert _day_headers(widget) == ["Wednesday 22 April 2026", "Tuesday 21 April 2026"]

    # Another project's stream of the same length is a different stream.
    cards = _cards(widget)
    widget.set_records("Other", [_record(8), _record(9)])
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert not set(_cards(widget)) & set(cards)
    assert _day_headers(widget) == ["Tuesday 21 April 2026"]
    widget.close()


def test_hidden_journal_page_builds_when_it_is_shown(qapp, monkeypatch) -> None:
    # The journal is one page of the main stack; while another page is shown,
    # set_records only marks it stale.
    stack = QStackedWidget()
    stack.addWidget(QWidget())
    widget = JournalWidget()
    stack.addWidget(widget)
    stack.show()
    builds: list[str] = []
    original = JournalWidget._rebuild_view

    def _counting_rebuild(self: JournalWidget) -> None:
        builds.append(self._journal.project_name)
        original(self)

    monkeypatch.setattr(JournalWidget, "_rebuild_view", _counting_rebuild)
    records = [_record(9)]

    widget.set_records("Hidden", records)
    records.append(_record(10))
    widget.set_records("Hidden", records)

    assert builds == []
    assert _cards(widget) == []

    stack.setCurrentWidget(widget)

    assert builds == ["Hidden"]
    assert len(_cards(widget)) == 2
    stack.close()


def test_hidden_journal_exports_the_current_stream(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = JournalWidget()
    widget.set_records("Hidden Export", [_record(9)])
    output_path = tmp_path / "export.txt"
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (str(output_path), "Text files (*.txt)"),
    )
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QMessageBox.information", lambda *args, **kwargs: None
    )

    widget._export_journal()

    assert "Hidden Export Journal" in output_path.read_text(encoding="utf-8")
    widget.close()


def test_journal_widget_ignores_new_records_the_journal_does_not_show(qapp, monkeypatch) -> None:
    unshown = ProvenanceRecord(timestamp=datetime(2026, 4, 21, 8, 0, tzinfo=UTC), action="x")
    records = [unshown]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    builds: list[str] = []
    original = JournalWidget._rebuild_view

    def _counting_rebuild(self: JournalWidget) -> None:
        builds.append("rebuild")
        original(self)

    monkeypatch.setattr(JournalWidget, "_rebuild_view", _counting_rebuild)

    records.append(ProvenanceRecord(timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC), action="y"))
    widget.set_records("Stream", records)

    assert builds == []
    widget.close()


def test_journal_widget_rebuilds_when_the_last_record_was_replaced(qapp) -> None:
    records = [_record(9), _record(10)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)

    records[-1] = dataclasses.replace(records[-1], parameters={"method": "near_element"})
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    newest = _cards(widget)[0].findChild(QLabel, "journalEntryBody")
    assert newest.text() == "Generated 0 muon sites with 'Attach muon to element'."
    widget.close()


def _job_submission(job_ids: list) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=_local(9),
        action="submit_jobs",
        workflow_stage=WorkflowStage.UEP,
        parameters={
            "execution_target": "local",
            "job_count": len(job_ids),
            "jobs": [
                {"job_id": str(job_id), "label": f"uep_{n}"} for n, job_id in enumerate(job_ids)
            ],
        },
    )


def _job_outcome(action: str, job_id, *, hour: int, day: int = 21) -> ProvenanceRecord:
    return ProvenanceRecord(
        timestamp=_local(hour, day),
        action=action,
        workflow_stage=WorkflowStage.UEP,
        parameters={"job_label": "uep", "execution_target": "local"},
        job_id=job_id,
    )


def test_a_completion_updates_only_its_batch_card(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_record(8), _job_submission(job_ids), _record(10)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    first, batch_card, last = _cards(widget)

    records.append(_job_outcome("job_completed", job_ids[0], hour=11))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    after = _cards(widget)
    assert len(after) == 3
    assert first in after
    assert last in after
    assert batch_card not in after
    assert _layout_order(widget)[2].endswith(" · 1 of 2 completed")

    fresh = JournalWidget()
    fresh.show()
    fresh.set_records("Stream", list(records))
    assert _layout_order(widget) == _layout_order(fresh)
    fresh.close()
    widget.close()


def test_a_failure_and_a_finished_line_append_after_updating_the_batch_card(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_job_submission(job_ids)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)

    records.append(_job_outcome("job_failed", job_ids[0], hour=10))
    records.append(_job_outcome("job_completed", job_ids[1], hour=9, day=22))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert _day_headers(widget) == ["Wednesday 22 April 2026", "Tuesday 21 April 2026"]
    titles = [label.text() for label in widget.findChildren(QLabel, "journalEntryTitle")]
    assert sorted(titles) == [
        "Calculation failed",
        "Finished: 1 completed, 1 failed",
        "UEP calculations launched",
    ]

    fresh = JournalWidget()
    fresh.show()
    fresh.set_records("Stream", list(records))
    assert _layout_order(widget) == _layout_order(fresh)
    assert _layout_order(widget)[-1] == "stretch"
    fresh.close()
    widget.close()


def test_a_batch_card_updated_later_keeps_its_place_on_its_launch_day(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_record(8), _job_submission(job_ids), _record(10), _record(9, day=22)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    before = _layout_order(widget)

    records.append(_job_outcome("job_completed", job_ids[0], hour=11, day=22))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    after = _layout_order(widget)
    batch = next(index for index, text in enumerate(before) if "UEP calculations launched" in text)
    assert after[batch].endswith(" · 1 of 2 completed")
    assert after[:batch] == before[:batch]
    assert after[batch + 1 :] == before[batch + 1 :]
    fresh = JournalWidget()
    fresh.show()
    fresh.set_records("Stream", list(records))
    assert after == _layout_order(fresh)
    fresh.close()
    widget.close()


def _finding_record(hour: int, *, day: int = 21) -> ProvenanceRecord:
    return barrier_record(_local(hour, day))


def test_findings_only_shows_the_findings_and_hides_days_without_one(qapp) -> None:
    records = [_record(9, day=20), _record(9), _finding_record(10), _record(11)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Findings", records)
    assert widget._findings_only.text() == "Findings only"
    assert widget._findings_only.accessibleName() == "Findings only"
    assert not widget._findings_only.isChecked()
    assert len(_cards(widget)) == 4

    widget._findings_only.setChecked(True)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert _day_headers(widget) == ["Tuesday 21 April 2026"]
    assert [card.entry.title for card in _cards(widget)] == ["Energy barrier calculated"]

    widget._findings_only.setChecked(False)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert len(_cards(widget)) == 4
    assert _day_headers(widget) == ["Tuesday 21 April 2026", "Monday 20 April 2026"]
    widget.close()


def test_findings_only_shows_a_hyperfine_coupling(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Hyperfine", [_record(9), hyperfine_record(_local(10))])

    (switch,) = [box for box in widget.findChildren(QCheckBox) if box.text() == "Findings only"]
    switch.click()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert [card.entry.title for card in _cards(widget)] == ["Hyperfine coupling calculated"]
    widget.close()


def test_findings_only_shows_a_pristine_relaxation(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Pristine", [_record(9), pristine_record(_local(10))])

    (switch,) = [box for box in widget.findChildren(QCheckBox) if box.text() == "Findings only"]
    switch.click()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert [card.entry.title for card in _cards(widget)] == ["Pristine relaxation finished"]
    widget.close()


def test_findings_only_with_no_finding_says_so(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Routine", [_record(9)])

    widget._findings_only.setChecked(True)

    shown = [label.text() for label in widget.findChildren(QLabel) if not label.isHidden()]
    assert "No findings have been recorded for this project yet." in shown
    assert "No journal entries have been recorded for this project yet." not in shown
    assert _cards(widget) == []

    widget._findings_only.setChecked(False)
    shown = [label.text() for label in widget.findChildren(QLabel) if not label.isHidden()]
    assert "No findings have been recorded for this project yet." not in shown
    widget.close()


def test_findings_only_updates_in_place(qapp) -> None:
    records = [_finding_record(9)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    widget._findings_only.setChecked(True)
    first = _cards(widget)[0]

    # A routine record adds nothing; a new finding goes on top.
    records.append(_record(10))
    widget.set_records("Stream", records)
    assert _cards(widget) == [first]
    records.append(_finding_record(11))
    widget.set_records("Stream", records)
    assert _cards(widget)[1] is first
    assert _cards(widget)[0].entry.timestamp.hour == 11

    widget.close()


def test_toggling_findings_only_goes_to_the_top_of_the_page(qapp) -> None:
    records = [_record(hour, count=hour) for hour in range(1, 20)]
    records.insert(10, _finding_record(10))
    records.extend(_finding_record(hour, day=22) for hour in range(1, 12))
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Toggle", records)
    bar = widget._scroll.verticalScrollBar()

    for checked in (True, False):
        QCoreApplication.processEvents()
        bar.setValue(bar.maximum())
        QCoreApplication.processEvents()
        assert bar.value() > 0

        widget._findings_only.setChecked(checked)
        QCoreApplication.processEvents()

        assert bar.value() == 0, checked
    widget.close()


def test_another_project_unticks_findings_only_and_a_refresh_keeps_it(qapp) -> None:
    records = [_record(9), _finding_record(10)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("First", records)
    widget._findings_only.setChecked(True)

    records.append(_record(11))
    widget.set_records("First", records)
    assert widget._findings_only.isChecked()
    assert len(_cards(widget)) == 1

    widget.set_records("Second", [_record(9)])
    assert not widget._findings_only.isChecked()
    assert len(_cards(widget)) == 1
    shown = [label.text() for label in widget.findChildren(QLabel) if not label.isHidden()]
    assert "No findings have been recorded for this project yet." not in shown
    widget.close()


def test_findings_only_sits_before_export_in_the_tab_order(qapp) -> None:
    widget = JournalWidget()
    widget.set_records("Tab", [_finding_record(9)])
    open_and_take_focus(widget)
    widget._findings_only.setFocus()
    QCoreApplication.processEvents()

    assert press_key(Qt.Key.Key_Tab) is widget._export_button
    widget.close()


def test_export_follows_findings_only(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Findings Export", [_record(9), _finding_record(10)])
    widget._findings_only.setChecked(True)
    target = tmp_path / "findings.txt"
    monkeypatch.setattr(
        "mufinder.app.export_dialogs.QFileDialog.getSaveFileName",
        lambda *_args: (str(target), "Text files (*.txt)"),
    )
    monkeypatch.setattr("mufinder.app.export_dialogs.QMessageBox.information", lambda *_args: None)

    widget._export_button.click()

    exported = target.read_text(encoding="utf-8")
    assert "Energy barrier calculated" in exported
    assert "Muon sites generated" not in exported
    widget.close()


def test_a_second_dismissal_folds_into_the_card_of_the_first(qapp) -> None:
    def dismissal(minute: int) -> ProvenanceRecord:
        return ProvenanceRecord(
            timestamp=datetime(2026, 4, 21, 9, minute, tzinfo=UTC),
            action="job_dismissed",
            workflow_stage=WorkflowStage.UEP,
            parameters={"job_label": f"uep_{minute}"},
            job_id=uuid4(),
        )

    records = [dismissal(1)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)

    records.append(dismissal(2))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    cards = _cards(widget)
    assert len(cards) == 1
    assert cards[0].findChild(QLabel, "journalEntryTitle").text() == "Calculations dismissed"
    widget.close()


def _batch_records() -> tuple[list[ProvenanceRecord], list]:
    job_ids = [uuid4(), uuid4()]
    completed = [
        dataclasses.replace(
            _job_outcome("job_completed", job_id, hour=10 + n),
            parameters={"job_label": f"uep_{n}", "result_total_energy": -100.0 - n},
        )
        for n, job_id in enumerate(job_ids)
    ]
    return [_job_submission(job_ids), *completed], job_ids


def _details(card: QFrame) -> QWidget | None:
    return card.findChild(QWidget, "journalEntryDetails")


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        ("generate_candidates", "milestone"),
        ("job_completed", "success"),
        ("job_stopped", "warning"),
        ("job_failed", "danger"),
    ],
)
def test_a_card_and_its_stamp_carry_the_stamp_kind(qapp, action: str, kind: str) -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action=action,
        parameters={"job_label": "uep"},
    )
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stamps", [record])

    card = _cards(widget)[0]
    assert card.property("stampKind") == kind
    assert card.findChild(QLabel, "journalStamp").property("stampKind") == kind
    widget.close()


def test_the_theme_keeps_red_for_failed_entries_only(qapp) -> None:
    from mufinder.app.theme import _build_stylesheet, dark_palette, light_palette

    for palette in (light_palette(), dark_palette()):
        stylesheet = _build_stylesheet(palette)
        for selector, color in (
            ('QLabel#journalStamp[stampKind="milestone"]', palette.text_muted),
            ('QLabel#journalStamp[stampKind="success"]', palette.seal_gold),
            ('QLabel#journalStamp[stampKind="warning"]', palette.warning),
            ('QLabel#journalStamp[stampKind="danger"]', palette.danger),
            ('QFrame#journalEntryCard[stampKind="milestone"]', palette.border),
            ("QFrame#journalEntryCard:focus", palette.text_primary),
        ):
            rule = stylesheet.split(selector, 1)[1].split("}", 1)[0]
            assert color in rule, selector


def test_a_collapsed_card_is_compact_even_with_a_long_summary(qapp) -> None:
    from mufinder.app.theme import apply_theme

    apply_theme(qapp, "light")
    long_text = "A symmetry failure with a very long explanation. " * 20
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="symmetry_unavailable",
        workflow_stage=WorkflowStage.MUON_GENERATION,
        description=long_text,
    )
    widget = JournalWidget()
    widget.resize(700, 600)
    widget.show()
    widget.set_records("Compact", [record])
    QCoreApplication.processEvents()

    card = _cards(widget)[0]
    assert card.height() < 60
    assert widget._content.minimumSizeHint().width() < 700
    # The label keeps the whole text, so expanding shows it.
    body = card.findChild(QLabel, "journalEntryBody")
    assert body.text() == long_text

    card.set_expanded(True)
    QCoreApplication.processEvents()
    assert card.height() > 60
    assert body.wordWrap()
    widget.close()


def _same_icon(first: QIcon, second: QIcon) -> bool:
    size = QSize(16, 16)
    return first.pixmap(size, 2.0).toImage() == second.pixmap(size, 2.0).toImage()


def test_details_are_built_on_first_expansion_only(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Lazy", [_record(9)])
    card = _cards(widget)[0]
    assert _details(card) is None
    # The chevron is the family's, muted, and says the card's state.
    chevron = card.findChild(IconLabel, "journalChevron")
    assert chevron.accessibleName() == "Collapsed"

    card.set_expanded(True)
    details = _details(card)
    assert details is not None and not details.isHidden()
    assert chevron.accessibleName() == "Expanded"
    assert _same_icon(chevron.shown_icon(), disclosure_icon(True, quiet=True))

    card.set_expanded(False)
    assert details.isHidden()
    assert _same_icon(chevron.shown_icon(), disclosure_icon(False, quiet=True))
    card.set_expanded(True)
    assert _details(card) is details
    widget.close()


def test_clicking_the_header_toggles_a_card_and_clicking_details_does_not(qapp) -> None:
    widget = JournalWidget()
    widget.resize(800, 600)
    widget.show()
    widget.set_records("Click", [_record(9)])
    QCoreApplication.processEvents()
    card = _cards(widget)[0]
    header = card.findChild(QWidget, "journalCardHeader")

    QTest.mouseClick(header, Qt.MouseButton.LeftButton, pos=QPoint(40, 5))
    assert card.is_expanded()

    QCoreApplication.processEvents()
    QTest.mouseClick(_details(card), Qt.MouseButton.LeftButton, pos=QPoint(5, 5))
    assert card.is_expanded()

    QTest.mouseClick(header, Qt.MouseButton.LeftButton, pos=QPoint(40, 5))
    assert not card.is_expanded()
    widget.close()


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space])
def test_enter_and_space_toggle_a_focused_card(qapp, key: Qt.Key) -> None:
    widget = JournalWidget()
    widget.show()
    widget.set_records("Keys", [_record(9)])
    card = _cards(widget)[0]
    assert card.focusPolicy() == Qt.FocusPolicy.StrongFocus

    QTest.keyClick(card, key)
    assert card.is_expanded()
    QTest.keyClick(card, key)
    assert not card.is_expanded()
    widget.close()


def test_keys_do_not_toggle_with_a_modifier_on_repeat_or_from_a_child(qapp) -> None:
    widget = JournalWidget()
    widget.set_route_checker(lambda route: True)
    widget.show()
    widget.set_records("Keys", [_record(9)])
    QCoreApplication.processEvents()
    card = _cards(widget)[0]
    card.setFocus()

    QTest.keyClick(card, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert not card.is_expanded()
    # A held key arrives as repeats after the first press.
    repeat = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, "", True
    )
    QCoreApplication.sendEvent(card, repeat)
    assert not card.is_expanded()
    QTest.keyClick(card, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
    assert card.is_expanded()
    QCoreApplication.processEvents()

    table_records, _job_ids = _batch_records()
    widget.set_records("Keys", table_records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()
    batch_card = _cards(widget)[0]
    batch_card.set_expanded(True)
    QCoreApplication.processEvents()
    table = batch_card.findChild(QTableWidget)
    table.setFocus()
    QCoreApplication.sendEvent(
        table, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert batch_card.is_expanded()
    widget.close()


def test_return_on_open_in_opens_the_page_and_leaves_the_card_open(qapp) -> None:
    widget = JournalWidget()
    widget.set_route_checker(lambda route: True)
    widget.show()
    widget.set_records("Keys", [_record(9)])
    QCoreApplication.processEvents()
    card = _cards(widget)[0]
    card.set_expanded(True)
    QCoreApplication.processEvents()
    opened: list[str] = []
    widget.open_route_requested.connect(opened.append)

    QTest.keyClick(card.findChild(QPushButton), Qt.Key.Key_Return)

    assert opened == ["muon_candidates"]
    assert card.is_expanded()
    widget.close()


def test_the_title_stays_plain_text_when_a_card_expands(qapp) -> None:
    record = ProvenanceRecord(
        timestamp=datetime(2026, 4, 21, 9, 0, tzinfo=UTC),
        action="create_comparison_table",
        parameters={"table_label": "<b>x</b>", "dft_structure_count": 1},
    )
    widget = JournalWidget()
    widget.show()
    widget.set_records("Plain", [record])
    card = _cards(widget)[0]

    card.set_expanded(True)

    assert card.findChild(QLabel, "journalEntryBody").textFormat() == Qt.TextFormat.PlainText
    assert card.findChild(QLabel, "journalEntryTitle").textFormat() == Qt.TextFormat.PlainText
    widget.close()


def test_a_narrow_page_scrolls_rather_than_clipping_the_job_table(qapp) -> None:
    records, _job_ids = _batch_records()
    widget = JournalWidget()
    widget.resize(800, 500)
    widget.show()
    widget.set_records("Narrow", records)
    card = _cards(widget)[0]
    card.set_expanded(True)
    QCoreApplication.processEvents()

    table = card.findChild(QTableWidget)
    columns = sum(table.columnWidth(column) for column in range(1, table.columnCount()))
    assert table.minimumWidth() > columns
    assert widget._content.minimumSizeHint().width() >= table.minimumWidth()
    widget.close()


def test_an_expanded_batch_card_shows_its_job_table(qapp) -> None:
    records, _job_ids = _batch_records()
    widget = JournalWidget()
    widget.show()
    widget.set_records("Batch", records)

    card = _cards(widget)[0]
    card.set_expanded(True)

    table = card.findChild(QTableWidget)
    assert table.accessibleName() == "Calculations in this batch"
    # A UEP batch's energies compare nothing, so its table has no ΔE or force column.
    assert [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())] == [
        "Calculation",
        "Status",
        "Warnings",
    ]
    assert [table.item(row, 1).text() for row in range(2)] == ["Completed", "Completed"]
    assert table.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    widget.close()


def test_a_card_stays_expanded_when_a_completion_replaces_it(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_job_submission(job_ids)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    _cards(widget)[0].set_expanded(True)

    records.append(_job_outcome("job_completed", job_ids[0], hour=11))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    card = _cards(widget)[0]
    assert card.is_expanded()
    assert card.findChild(QTableWidget).item(0, 1).text() == "Completed"
    # Coming back open does not pull the page back to the card.
    assert not widget._reveal_timer.isActive() or widget._card_to_reveal is None
    widget.close()


def test_expansion_follows_the_entry_through_a_rebuild_and_not_to_another_project(qapp) -> None:
    records = [_record(9, day=22), _record(10, day=22)]
    widget = JournalWidget()
    widget.show()
    widget.set_records("Stream", records)
    _cards(widget)[0].set_expanded(True)

    # An older record changes the days and rebuilds the view.
    records.append(_record(8, day=21))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert [card.is_expanded() for card in _cards(widget)] == [True, False, False]

    widget.set_records("Other", [_record(10, day=22)])
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert [card.is_expanded() for card in _cards(widget)] == [False]
    widget.close()


def test_focus_inside_a_replaced_card_stays_on_the_card(qapp) -> None:
    job_ids = [uuid4(), uuid4()]
    records = [_job_submission(job_ids)]
    widget = JournalWidget()
    widget.show()
    widget.activateWindow()
    widget.set_records("Stream", records)
    QCoreApplication.processEvents()
    card = _cards(widget)[0]
    card.set_expanded(True)
    QCoreApplication.processEvents()
    table = card.findChild(QTableWidget)
    table.setFocus()
    QCoreApplication.processEvents()
    if QApplication.focusWidget() is not table:
        widget.close()
        pytest.skip("this platform gives the window no keyboard focus")

    records.append(_job_outcome("job_completed", job_ids[0], hour=11))
    widget.set_records("Stream", records)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()

    assert QApplication.focusWidget() is _cards(widget)[0]
    widget.close()


def test_a_card_above_which_one_is_added_stays_expanded_and_focused(qapp) -> None:
    records = [_record(9), _record(10)]
    widget = JournalWidget()
    widget.set_records("Stream", records)
    open_and_take_focus(widget)
    card = _cards(widget)[1]
    card.set_expanded(True)
    card.setFocus()
    QCoreApplication.processEvents()
    assert QApplication.focusWidget() is card

    records.append(_record(11))
    widget.set_records("Stream", records)
    QCoreApplication.processEvents()

    assert _cards(widget)[2] is card
    assert card.is_expanded()
    assert QApplication.focusWidget() is card
    widget.close()


def test_expanding_the_last_card_scrolls_it_into_view(qapp) -> None:
    records = [_record(9), *(_record(hour, count=hour) for hour in range(10, 22))]
    records.extend(_batch_records()[0])
    widget = JournalWidget()
    widget.resize(800, 300)
    widget.show()
    widget.set_records("Reveal", sorted(records, key=lambda record: record.timestamp))
    QCoreApplication.processEvents()
    bar = widget._scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    last = _cards(widget)[-1]
    before = bar.value()

    last.set_expanded(True)
    for _ in range(5):
        QCoreApplication.processEvents()

    assert bar.value() > before
    widget.close()


def test_open_in_emits_the_route_and_hides_for_a_missing_page(qapp) -> None:
    pages = {"muon_candidates"}
    widget = JournalWidget()
    widget.set_route_checker(lambda route: route in pages)
    widget.show()
    widget.set_records("Open", [_record(9)])
    card = _cards(widget)[0]
    card.set_expanded(True)
    button = card.findChild(QPushButton)
    assert button.text() == "Open in Muon Sites > Generation"
    assert not button.isHidden()
    opened: list[str] = []
    widget.open_route_requested.connect(opened.append)

    button.click()
    assert opened == ["muon_candidates"]

    # The page goes while the Journal is hidden; the link is gone when it comes back.
    widget.hide()
    pages.clear()
    widget.show()
    assert button.isHidden()
    widget.close()


def test_open_in_is_hidden_without_a_route_checker_or_a_workflow(qapp) -> None:
    no_workflow = ProvenanceRecord(
        timestamp=_local(9),
        action="set_active_host_structure",
        parameters={"new_host_structure_label": "CoF2 relaxed"},
    )
    widget = JournalWidget()
    widget.show()
    widget.set_records("Open", [_record(8), no_workflow])
    without, with_workflow = _cards(widget)

    with_workflow.set_expanded(True)
    without.set_expanded(True)

    assert with_workflow.findChild(QPushButton).isHidden()
    assert without.findChild(QPushButton) is None
    widget.close()


_COMPARED_SITE = {
    "site_label": "4c",
    "relative_energy_eV": 0.0,
    "zpe_eV": 0.68,
    "corrected_energy_eV": 0.0,
}


@pytest.mark.parametrize(
    ("action", "parameters", "name", "first_number_column"),
    [
        (
            "uep_minima_found",
            {
                "job_label": "uep",
                "minima": [
                    {"size": 1, "fractional_position": [0, 0, 0], "minimum_energy_eV": -1.0}
                ],
            },
            "Sites of this batch search",
            2,
        ),
        (
            "sites_grouped",
            {"sites": [{"cluster_index": 1, "fractional_position": [0, 0, 0]}]},
            "Distinct sites of this grouping",
            2,
        ),
        (
            "field_calculated",
            {"kind": "commensurate", "owner_title": "AFM", "results": [{"magnitude_T": 0.1}]},
            "Field at each site",
            2,
        ),
        (
            "quantum_corrected",
            {"muon_zpe_total_eV": 0.68, "comparison": [_COMPARED_SITE, _COMPARED_SITE]},
            "Sites compared with their zero-point energies",
            1,
        ),
    ],
    ids=["uep", "sites", "field", "quantum"],
)
def test_a_finding_table_says_what_it_holds_and_aligns_its_numbers_right(
    qapp, action: str, parameters: dict, name: str, first_number_column: int
) -> None:
    record = ProvenanceRecord(
        action=action, workflow_stage=WorkflowStage.SITE_ANALYSIS, parameters=parameters
    )
    widget = JournalWidget()
    widget.show()
    widget.set_records("Findings", [record])

    card = _cards(widget)[0]
    card.set_expanded(True)

    table = card.findChild(QTableWidget)
    assert table.accessibleName() == name
    for column in range(table.columnCount()):
        aligned_right = bool(table.item(0, column).textAlignment() & Qt.AlignmentFlag.AlignRight)
        assert aligned_right == (column >= first_number_column), table.horizontalHeaderItem(
            column
        ).text()
    widget.close()


def test_the_journal_stays_a_tab_stop_so_the_keyboard_can_scroll_it(qapp) -> None:
    widget = JournalWidget()

    assert widget._scroll.focusPolicy() & Qt.FocusPolicy.TabFocus

    widget.deleteLater()


def test_a_saved_project_with_a_reset_milestone_opens_and_shows_it(main_window, tmp_path) -> None:
    """Past resets stay in the journal; running a job again still records them."""

    from mufinder.domain.enums import EndReason
    from mufinder.services.project_service import ProjectService

    service = ProjectService()
    document = service.create_project(tmp_path / "with_reset.mufinder", "WithReset")
    job = service.add_job(
        document,
        label="pristine_relax_relax_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    service.submit_job(job)
    service.end_job(job, EndReason.UNKNOWN, "CASTEP stopped with an error")
    service.reset_failed_job(job)
    service.record_job_reset(document, job=job, cleaned_output_directory=True)
    service.save_project(document)

    assert main_window.open_project(document.project_root)
    main_window._main_stack.setCurrentWidget(main_window._journal_view)

    titles = [
        label.text()
        for label in main_window._journal_view.findChildren(QLabel, "journalEntryTitle")
    ]
    bodies = [
        label.text() for label in main_window._journal_view.findChildren(QLabel, "journalEntryBody")
    ]
    assert "Calculation reset" in titles
    assert any("back to the ready-to-submit state" in body for body in bodies)
    assert [record.action for record in main_window._document.provenance].count("job_reset") == 1


def test_tab_leaves_a_cards_job_table(qapp) -> None:
    widget = JournalWidget()
    widget.show()
    records, _job_ids = _batch_records()
    widget.set_records("Tab", records)
    card = _cards(widget)[0]
    card.set_expanded(True)
    QCoreApplication.processEvents()
    try:
        assert_tab_leaves_table(card.findChild(QTableWidget))
    finally:
        widget.close()
