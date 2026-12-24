"""The Photo mode text panel on its own: what it shows and what it changes."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QColorDialog

from mufinder.app.photo_text_panel import MarkupEdit, PhotoTextPanel
from mufinder.domain.photos import PhotoLabel, PhotoScene
from mufinder.services.photo_editing import PhotoEditor
from tests.support.photo_fakes import photo_atom

_FE, _O = photo_atom("Fe", (1.0, 1.0, 1.0)), photo_atom("O", (3.0, 1.0, 1.0))
_SCENE = PhotoScene((_FE, _O), ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)))


@pytest.fixture
def panel(qapp):
    panel = PhotoTextPanel(PhotoEditor(_SCENE))
    panel.edited.connect(panel.refresh)
    panel.labels_wanted.connect(lambda numbers: panel.set_selection(frozenset(numbers)))
    panel.show()
    panel.activateWindow()
    qapp.processEvents()
    yield panel
    panel.close()


def _type(line, text: str) -> None:
    line.setFocus()
    line.selectAll()
    QTest.keyClicks(line, text)
    QTest.keyClick(line, Qt.Key.Key_Return)


def _entries(panel) -> list[tuple[str, bool]]:
    items = [panel.kinds.item(row) for row in range(panel.kinds.count())]
    return [(item.text(), item.checkState() == Qt.CheckState.Checked) for item in items]


def test_the_legend_is_shown_named_ordered_and_cut_down(panel) -> None:
    legend = lambda: panel._editor.edits.notes.legend  # noqa: E731
    assert not panel.legend_layout.isEnabled()
    panel.show_legend.click()
    assert legend().shown and panel.legend_layout.isEnabled()

    panel.kinds.setCurrentRow(1)
    _type(panel.kind_name.line, "O^{2-}")
    assert _entries(panel) == [("Fe", True), ("O2-", True)]
    assert panel.kinds.currentRow() == 1
    assert not panel.move_down.isEnabled()
    panel.move_up.click()
    assert _entries(panel) == [("O2-", True), ("Fe", True)]
    assert panel.kind_name.line.text() == "O^{2-}"

    panel.kinds.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert legend().left_out == {"Fe"}
    assert [entry.kind for entry in panel._editor.drawn_notes().legend] == ["O"]
    panel.kinds.item(1).setCheckState(Qt.CheckState.Checked)
    assert legend().left_out == frozenset()


def test_the_font_and_size_are_the_whole_figure_s(panel) -> None:
    family = next(
        panel.font_family.itemText(row)
        for row in range(panel.font_family.count())
        if panel.font_family.itemText(row) != panel.font_family.currentText()
    )
    panel.font_family.setCurrentText(family)
    panel.font_family.textActivated.emit(family)
    _type(panel.text_size, "10")
    notes = panel._editor.edits.notes
    assert (notes.font, notes.size_pt) == (family, 10.0)


def test_a_line_of_text_is_added_typed_and_styled(panel, monkeypatch) -> None:
    label = lambda: panel._editor.edits.notes.labels[1]  # noqa: E731
    assert not panel.label_text.isEnabled()
    panel.add_text.click()
    assert panel.label_text.line.selectedText() == "Text"
    _type(panel.label_text.line, "*T*_N")
    _type(panel.label_size, "12")
    panel.bold.click()
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("red"))
    panel.label_colour.click()
    assert label() == PhotoLabel("*T*_N", size_pt=12.0, bold=True, color=(1.0, 0.0, 0.0))
    assert panel.labels.item(0).text() == "TN"
    # What only an atom's label has.
    for control in (panel.like_legend, panel.like_atom, panel.arrow):
        assert not control.isEnabled()


def test_a_label_of_an_atom_has_the_legend_s_name_until_it_gets_its_own(panel) -> None:
    editor = panel._editor
    panel.labels_wanted.emit(editor.add_labels([PhotoLabel(None, (3.0, 3.0), _FE.key)]))
    assert panel.like_legend.isChecked()
    panel.kinds.setCurrentRow(0)
    _type(panel.kind_name.line, "Fe^{3+}")
    assert panel.label_text.line.text() == "Fe^{3+}"
    panel.arrow.click()
    panel.like_atom.click()
    assert not panel.label_colour.isEnabled()
    panel.like_legend.click()
    assert editor.edits.notes.labels[1].text == "Fe^{3+}"
    panel.like_legend.click()
    assert editor.edits.notes.labels[1] == PhotoLabel(
        None, (3.0, 3.0), _FE.key, like_atom=True, arrow=True
    )
    editor.hide([_FE.key])
    panel.refresh()
    assert panel.labels.item(0).text().endswith("(atom not shown)")


@pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
def test_labels_chosen_in_the_list_are_removed_once_confirmed(panel, monkeypatch, key) -> None:
    editor = panel._editor
    editor.add_labels([PhotoLabel("a"), PhotoLabel("b"), PhotoLabel("c")])
    panel.refresh()
    panel.labels.item(0).setSelected(True)
    panel.labels.item(2).setSelected(True)
    answers = iter((False, True))
    monkeypatch.setattr(
        "mufinder.app.workflow_table_utils.confirm_destructive",
        lambda *_args, **_kwargs: next(answers),
    )
    panel.labels.setFocus()
    QTest.keyClick(panel.labels, key)
    assert len(editor.edits.notes.labels) == 3
    QTest.keyClick(panel.labels, key)
    assert list(editor.edits.notes.labels) == [2]


def test_buttons_mark_the_characters_selected(qapp) -> None:
    edit = MarkupEdit("Text of the label")
    texts: list[str] = []
    edit.edited.connect(texts.append)
    edit.show()
    edit.set_markup("Ru2 P")
    edit.line.setSelection(2, 1)
    edit.lowered.click()
    assert texts == ["Ru_{2} P"]
    edit.line.setSelection(7, 1)
    edit.italic.click()
    assert texts[-1] == "Ru_{2} *P*"

    # With none, the marks go in and the cursor between them.
    edit.set_markup("μ")
    edit.raised.click()
    assert (edit.line.text(), edit.line.cursorPosition()) == ("μ^{}", 3)
    edit.close()
