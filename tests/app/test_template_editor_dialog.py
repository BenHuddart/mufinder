"""Tests for the job script template editor dialog."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QDeadlineTimer, QEvent, QSettings, Qt
from PySide6.QtGui import QColor, QHelpEvent, QTextCharFormat
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QPushButton, QToolTip

import mufinder.app.template_editor_dialog as editor_module
from mufinder.app import theme as theme_module
from mufinder.app.template_editor_dialog import TemplateEditorDialog
from mufinder.domain.cluster import ClusterQueue
from tests.support.cluster_profiles import template_profile
from mufinder.services.script_template import (
    TemplateEdit,
    builtin_template_text,
    validate_template_text,
)

_SLURM_START = builtin_template_text("builtin:slurm-basic", cluster_name="Cluster")
_PLAIN = "#!/bin/bash\n#SBATCH -t {{walltime}}\n\n{{castep_command}}\n"


@pytest.fixture
def make_dialog(qapp, tmp_path: Path):  # noqa: ANN001, ANN201
    dialogs: list[TemplateEditorDialog] = []

    def make(text: str = "", starting_text: str = _SLURM_START, **kwargs) -> TemplateEditorDialog:  # noqa: ANN003
        settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
        kwargs.setdefault("config", template_profile(default_mem_per_cpu_gb=None))
        dialog = TemplateEditorDialog(
            text=text, starting_text=starting_text, settings=settings, **kwargs
        )
        dialogs.append(dialog)
        return dialog

    yield make
    for dialog in dialogs:
        dialog.hide()
        dialog.deleteLater()
    QApplication.processEvents()


def _formats(view, line: int) -> list[tuple[int, int, object]]:  # noqa: ANN001
    block = view.document().findBlockByNumber(line - 1)
    return [(r.start, r.length, QTextCharFormat(r.format)) for r in block.layout().formats()]


def _button(dialog: TemplateEditorDialog, text: str) -> QPushButton:
    matches = [
        b for b in dialog.findChildren(QPushButton) if b.text() == text and b.isVisibleTo(dialog)
    ]
    assert len(matches) == 1, [b.text() for b in dialog.findChildren(QPushButton)]
    return matches[0]


def _ok(dialog: TemplateEditorDialog) -> QPushButton:
    return dialog._button_box.button(QDialogButtonBox.StandardButton.Ok)


# --------------------------------------------------------------------- opening


def test_editor_starts_from_the_starting_text_and_stores_nothing_untouched(make_dialog) -> None:
    dialog = make_dialog()

    assert dialog.windowTitle() == "Job script template"
    assert dialog.template_text() == _SLURM_START
    assert dialog.stored_text() == ""
    assert _ok(dialog).isEnabled()
    assert dialog.width() <= 1366

    dialog.editor().replace_text(_PLAIN)
    assert dialog.stored_text() == _PLAIN


@pytest.mark.parametrize("size", [(1100, 640), (1000, 560), (800, 480)])
def test_the_buttons_keep_the_dialog_margin_at_every_size(make_dialog, size) -> None:  # noqa: ANN001
    dialog = make_dialog()
    dialog.resize(*size)
    dialog.show()
    QApplication.processEvents()

    # No size grip sits under Cancel, and Cancel keeps the left margin on the right.
    assert not dialog.isSizeGripEnabled()
    cancel = dialog._button_box.button(QDialogButtonBox.StandardButton.Cancel)
    right = dialog.width() - cancel.mapTo(dialog, cancel.rect().bottomRight()).x() - 1
    left = dialog._load_button.mapTo(dialog, dialog._load_button.rect().topLeft()).x()
    assert right == left > 0
    assert cancel.mapTo(dialog, cancel.rect().bottomRight()).y() < dialog.height()


def test_editor_keeps_stored_text_even_when_it_is_the_starting_text(make_dialog) -> None:
    dialog = make_dialog(text=_SLURM_START)

    assert dialog.stored_text() == _SLURM_START


def test_editor_names_its_controls_and_sets_the_queue_caption(make_dialog) -> None:
    dialog = make_dialog()

    assert [dialog._load_button.text(), dialog._reset_button.text()] == [
        "Load from file…",
        "Reset to built-in",
    ]
    assert dialog.editor().accessibleName() == "Template"
    assert dialog.preview().accessibleName() == "Preview"
    assert dialog._variables_list.accessibleName() == "Variables"
    assert dialog._preview_caption.text() == (
        "Rendered with this profile's defaults on the queue compute, for the seed Si_relax."
    )
    assert make_dialog(config=template_profile(default_queue_name=""))._preview_caption.text() == (
        "Rendered with this profile's defaults and no queue, for the seed Si_relax."
    )


# -------------------------------------------------------------- highlighting


def test_editor_tints_known_and_underlines_unknown_variables(make_dialog) -> None:
    dialog = make_dialog(
        text="#!/bin/bash\n# note\necho {{walltime}} {{wall}}\n{{castep_command}}\n"
    )
    colours = theme_module.template_editor_colours()

    (comment,) = _formats(dialog.editor(), 2)
    assert comment[2].foreground().color() == QColor(colours.comment)
    known, unknown = _formats(dialog.editor(), 3)
    assert known[:2] == (5, 12)
    assert known[2].background().color() == QColor(colours.variable_fill)
    assert unknown[:2] == (18, 8)
    assert unknown[2].underlineStyle() != unknown[2].UnderlineStyle.NoUnderline
    assert unknown[2].underlineColor() == QColor(colours.unknown)
    # A directive is not a comment.
    assert all(
        fmt.foreground().color() != QColor(colours.comment)
        for _start, _length, fmt in _formats(dialog.editor(), 1)
    )


def test_editor_places_highlights_and_fixes_after_wide_characters(make_dialog) -> None:
    # An emoji is one Python character but two UTF-16 units in Qt.
    dialog = make_dialog(text="#!/bin/bash\necho \U0001f600 {{walltime}}\n{{castep_command}}\n")

    ((start, length, _fmt),) = _formats(dialog.editor(), 2)
    assert (start, length) == (8, 12)
    dialog.apply_edits([TemplateEdit(2, 7, 19, "{{queue}}")])
    assert dialog.template_text().split("\n")[1] == "echo \U0001f600 {{queue}}"
    assert dialog.editor().tooltip_at(2, 8).startswith("Queue ({{queue}})")


def test_editor_keeps_no_break_spaces_as_written(make_dialog) -> None:
    text = "#!/bin/bash\ncd '/work/my\u00a0jobs'\n{{castep_command}}\n"
    dialog = make_dialog(text=text)

    assert dialog.template_text() == text
    assert dialog.stored_text() == text


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_editor_builds_in_both_themes(make_dialog, restore_app_theme, mode: str) -> None:  # noqa: ANN001
    theme_module.apply_theme(restore_app_theme, mode)
    dialog = make_dialog()
    dialog.show()
    assert not dialog.grab().isNull()
    colours = theme_module.template_editor_colours()
    (fmt,) = [f for _s, _l, f in _formats(dialog.preview(), 3)]
    assert fmt.background().color() == QColor(colours.value_fill)
    light = theme_module.template_editor_colours(theme_module.light_palette())
    dark = theme_module.template_editor_colours(theme_module.dark_palette())
    assert light.variable_fill != dark.variable_fill


# ---------------------------------------------------------- tooltips, completion


def test_hovering_a_variable_describes_it_and_its_preview_value(make_dialog) -> None:
    dialog = make_dialog(
        text="#!/bin/bash\n#SBATCH -t {{walltime}} {{bad}}\n{{mem_per_cpu}} {{ x\n"
    )
    editor = dialog.editor()

    assert editor.tooltip_at(2, 12) == (
        "Walltime ({{walltime}})\nThe requested walltime.\nIn the preview: 12:00:00"
    )
    assert editor.tooltip_at(2, 24) == "{{bad}} is not a template variable."
    assert editor.tooltip_at(3, 3).endswith("In the preview: no value, so its line is left out.")
    assert editor.tooltip_at(3, 17) == "{{ is not closed with }} on this line."
    assert editor.tooltip_at(2, 2) == ""
    assert editor.tooltip_at(9, 0) == ""

    dialog.show()
    QApplication.processEvents()
    block = editor.document().findBlockByNumber(1)
    cursor = editor.textCursor()
    cursor.setPosition(block.position() + 14)
    point = editor.cursorRect(cursor).center()
    QApplication.sendEvent(
        editor.viewport(),
        QHelpEvent(QEvent.Type.ToolTip, point, editor.viewport().mapToGlobal(point)),
    )
    assert QToolTip.text().startswith("Walltime ({{walltime}})")
    QToolTip.hideText()


def test_typing_double_braces_offers_completion(make_dialog) -> None:
    dialog = make_dialog(text="#!/bin/bash\n")
    dialog.show()
    editor = dialog.editor()
    editor.setFocus()
    editor.moveCursor(editor.textCursor().MoveOperation.End)

    QTest.keyClicks(editor, "#SBATCH -t {{wall")

    completer = editor.completer()
    assert completer.popup().isVisible()
    assert completer.currentCompletion() == "walltime"
    QTest.keyClick(completer.popup(), Qt.Key.Key_Return)
    assert dialog.template_text().endswith("#SBATCH -t {{walltime}}")

    # A name already closed is not closed twice; nothing to complete hides the popup.
    editor.replace_text("{{mem}}")
    cursor = editor.textCursor()
    cursor.setPosition(5)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "_")
    assert completer.popup().isVisible()
    editor.insert_completion("mem_per_cpu")
    assert dialog.template_text() == "{{mem_per_cpu}}"
    QTest.keyClicks(editor, " {{zzz")
    assert not completer.popup().isVisible()

    # Completing inside an existing name replaces the whole name.
    editor.replace_text("#SBATCH -t {{walltime}}")
    cursor = editor.textCursor()
    cursor.setPosition(len("#SBATCH -t {{wall"))
    editor.setTextCursor(cursor)
    editor.insert_completion("walltime")
    assert dialog.template_text() == "#SBATCH -t {{walltime}}"


def test_completion_is_dropped_once_the_caret_leaves_the_braces(make_dialog) -> None:
    dialog = make_dialog(text="#!/bin/bash\n")
    dialog.show()
    editor = dialog.editor()
    editor.setFocus()
    editor.moveCursor(editor.textCursor().MoveOperation.End)
    QTest.keyClicks(editor, "echo {{wall")
    popup = editor.completer().popup()
    assert popup.isVisible()
    assert popup.accessibleName() == "Template variables"

    editor.moveCursor(editor.textCursor().MoveOperation.StartOfBlock)

    assert not popup.isVisible()
    editor.insert_completion("walltime")
    assert dialog.template_text() == "#!/bin/bash\necho {{wall"


# ------------------------------------------------------------ variables list


def test_variables_list_marks_optional_and_used_variables(make_dialog) -> None:
    dialog = make_dialog(text=_PLAIN)
    texts = {
        dialog._variables_list.item(row).data(
            Qt.ItemDataRole.UserRole
        ): dialog._variables_list.item(row).text()
        for row in range(dialog._variables_list.count())
    }

    assert texts["walltime"] == "Walltime (used)\n{{walltime}}"
    assert texts["queue"] == "Queue (optional)\n{{queue}}"
    assert texts["job_name"] == "Job name\n{{job_name}}"
    assert "Example: 24:00:00" in dialog._variables_list.item(5).toolTip()


def _select_variable(dialog: TemplateEditorDialog, name: str) -> None:
    for row in range(dialog._variables_list.count()):
        if dialog._variables_list.item(row).data(Qt.ItemDataRole.UserRole) == name:
            dialog._variables_list.setCurrentRow(row)
            return
    raise AssertionError(name)


def test_variables_insert_at_the_cursor_or_replace_the_selection(make_dialog) -> None:
    dialog = make_dialog(text="#!/bin/bash\necho X\n{{castep_command}}\n")
    dialog.show()
    editor = dialog.editor()
    assert not dialog._insert_button.isEnabled()

    cursor = editor.textCursor()
    cursor.setPosition(len("#!/bin/bash\necho "))
    cursor.setPosition(len("#!/bin/bash\necho X"), cursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)
    _select_variable(dialog, "seed_name")
    dialog._insert_button.click()
    assert dialog.template_text().split("\n")[1] == "echo {{seed_name}}"

    # Enter in the list inserts too, and does not press OK.
    accepted: list[bool] = []
    dialog.accepted.connect(lambda: accepted.append(True))
    _select_variable(dialog, "walltime")
    dialog._variables_list.setFocus()
    QTest.keyClick(dialog._variables_list, Qt.Key.Key_Return)
    assert dialog.template_text().split("\n")[1] == "echo {{seed_name}}{{walltime}}"
    assert accepted == []

    # Double-click inserts as well.
    dialog._variables_list.itemDoubleClicked.emit(dialog._variables_list.currentItem())
    assert dialog.template_text().count("{{walltime}}") == 2

    editor.undo()
    assert dialog.template_text().count("{{walltime}}") == 1


def test_selecting_a_variable_highlights_its_uses(make_dialog) -> None:
    dialog = make_dialog(text="#!/bin/bash\n{{seed_name}} {{seed_name}}\n{{castep_command}}\n")

    _select_variable(dialog, "seed_name")
    selections = dialog.editor().extraSelections()

    assert [(s.cursor.selectionStart(), s.cursor.selectionEnd()) for s in selections] == [
        (12, 25),
        (26, 39),
    ]
    assert selections[0].format.background().color() == QColor(
        theme_module.template_editor_colours().use_fill
    )
    _select_variable(dialog, "walltime")
    assert dialog.editor().extraSelections() == []


def test_the_variables_column_can_be_hidden(make_dialog) -> None:
    dialog = make_dialog()
    dialog.show()

    toggle = dialog._variables_toggle
    assert (toggle.text(), toggle.accessibleName()) == ("Hide variables", "Hide variables")
    toggle.click()
    assert not dialog._variables_column.isVisible()
    assert (toggle.text(), toggle.accessibleName()) == ("Show variables", "Show variables")
    toggle.click()
    assert dialog._variables_column.isVisible()
    assert toggle.text() == "Hide variables"


# -------------------------------------------------------------------- preview


def test_preview_lines_align_with_the_template_and_strike_out_left_out_lines(make_dialog) -> None:
    dialog = make_dialog(config=template_profile(default_mem_per_cpu_gb=None))
    preview = dialog.preview().toPlainText().split("\n")
    template = dialog.template_text().split("\n")

    assert len(preview) == len(template)
    assert preview[2] == "#SBATCH -J Si_relax"
    assert preview[7] == "#SBATCH -p compute"
    # No memory request: the line stays, as written, struck through.
    assert preview[8] == template[8] == "#SBATCH --mem-per-cpu={{mem_per_cpu}}"
    ((start, length, fmt),) = _formats(dialog.preview(), 9)
    assert (start, length) == (0, len(template[8]))
    assert fmt.fontStrikeOut()
    assert fmt.foreground().color() == QColor(theme_module.template_editor_colours().omitted)
    assert preview[10] == "cd /work/alice/Si_relax"
    assert preview[12] == "srun -n 32 castep.mpi Si_relax"
    assert "Note: Line 9: Left out of the script: no memory request." in dialog.messages()


def test_preview_follows_typing_after_a_pause_and_marks_unknown_variables(
    make_dialog, qapp
) -> None:  # noqa: ANN001
    dialog = make_dialog(text=_PLAIN)
    dialog.editor().replace_text(_PLAIN + "echo {{nope}}\n")

    assert dialog.preview().toPlainText() != dialog.template_text()
    assert dialog._refresh_timer.isActive()
    deadline = QDeadlineTimer(5000)
    while dialog._refresh_timer.isActive() and not deadline.hasExpired():
        QTest.qWait(20)
    assert not dialog._refresh_timer.isActive()
    assert dialog.preview().toPlainText().split("\n")[4] == "echo {{nope}}"
    ((start, length, fmt),) = _formats(dialog.preview(), 5)
    assert (start, length) == (5, 8)
    assert fmt.underlineColor() == QColor(theme_module.template_editor_colours().unknown)


def test_template_and_preview_scroll_together(make_dialog) -> None:
    text = "#!/bin/bash\n" + "".join(f"echo {{{{seed_name}}}} {n}\n" for n in range(200))
    dialog = make_dialog(text=text)
    dialog.show()
    QApplication.processEvents()

    dialog.editor().verticalScrollBar().setValue(60)
    assert dialog.preview().verticalScrollBar().value() == 60
    dialog.preview().verticalScrollBar().setValue(25)
    assert dialog.editor().verticalScrollBar().value() == 25


@pytest.mark.parametrize("size", [(1100, 640), (800, 480)])
def test_the_panes_stay_level_when_one_caption_wraps(make_dialog, size) -> None:  # noqa: ANN001
    dialog = make_dialog()
    dialog.resize(*size)
    dialog.show()
    QApplication.processEvents()

    assert dialog._template_hint.height() == dialog._preview_caption.height()
    assert dialog.editor().height() == dialog.preview().height()


def test_a_wide_line_in_one_pane_gives_both_a_horizontal_bar(make_dialog) -> None:
    text = "#!/bin/bash\n" + "".join(f"echo {n}\n" for n in range(200))
    dialog = make_dialog(text=text)
    dialog.resize(1100, 640)
    dialog.show()
    QApplication.processEvents()
    editor, preview = dialog.editor(), dialog.preview()
    assert not editor.horizontalScrollBar().isVisible()

    # Only the preview is too wide: the filled-in value is far longer.
    dialog._values = {**dialog._values, "seed_name": "x" * 400}
    editor.replace_text(text + "echo {{seed_name}}\n")
    dialog.refresh()
    QApplication.processEvents()

    assert editor.horizontalScrollBar().isVisible()
    assert preview.horizontalScrollBar().isVisible()
    assert editor.verticalScrollBar().maximum() == preview.verticalScrollBar().maximum()


def test_refreshing_the_preview_keeps_the_editor_where_it_is(make_dialog) -> None:
    dialog = make_dialog(text=_PLAIN + "".join(f"echo a{n}\n" for n in range(100)))
    dialog.resize(1100, 640)
    dialog.show()
    QApplication.processEvents()
    editor = dialog.editor()
    editor.moveCursor(editor.textCursor().MoveOperation.End)
    editor.ensureCursorVisible()
    QApplication.processEvents()
    assert dialog.preview().verticalScrollBar().value() > 0
    editor.insertPlainText("".join(f"echo {n}\n" for n in range(200)))
    QApplication.processEvents()
    editor.ensureCursorVisible()
    position = editor.verticalScrollBar().value()
    assert position > 0

    dialog.refresh()

    assert editor.verticalScrollBar().value() == position
    assert dialog.preview().verticalScrollBar().value() == position


# ------------------------------------------------------------------- messages


def test_errors_are_listed_and_refuse_ok(make_dialog) -> None:
    dialog = make_dialog()
    dialog.show()
    dialog.editor().replace_text("echo {{bad}}\n")
    dialog.refresh()

    assert dialog.messages()[:3] == [
        "Error: Line 1: A job script must start with #! and its shell, such as #!/bin/bash.",
        "Error: Line 1: {{bad}} is not a template variable.",
        "Error: The template does not run CASTEP. Use {{castep_command}}, or {{seed_name}} "
        "on a line that is not a comment.",
    ]
    assert not _ok(dialog).isEnabled()
    dialog.accept()
    assert dialog.isVisible()
    assert dialog.result() != dialog.DialogCode.Accepted


def test_the_add_queue_line_button_inserts_a_line_undo_takes_back(make_dialog) -> None:
    dialog = make_dialog(text=_PLAIN)
    dialog.show()

    assert "Warning: The template does not use {{queue}}, so the chosen queue is not written " in (
        "\n".join(dialog.messages())
    )
    _button(dialog, "Add queue line").click()
    assert dialog.template_text().split("\n")[:3] == [
        "#!/bin/bash",
        "#SBATCH -t {{walltime}}",
        "#SBATCH -p {{queue}}",
    ]
    assert dialog.editor().textCursor().blockNumber() == 2
    QApplication.processEvents()
    _button(dialog, "Add memory line").click()
    assert dialog.template_text().split("\n")[3] == "#SBATCH --mem-per-cpu={{mem_per_cpu}}"
    assert not any(message.startswith("Warning") for message in dialog.messages())

    dialog.editor().undo()
    dialog.editor().undo()
    assert dialog.template_text() == _PLAIN
    dialog.editor().redo()
    assert "#SBATCH -p {{queue}}" in dialog.template_text()


def test_a_hard_coded_partition_gets_a_use_queue_button(make_dialog) -> None:
    start = builtin_template_text("builtin:scarf-slurm", cluster_name="SCARF")
    dialog = make_dialog(starting_text=start)
    dialog.show()

    assert dialog.messages()[0].startswith("Warning: Line 5: The template does not use {{queue}}")
    _button(dialog, "Use {{queue}}").click()
    assert dialog.template_text().split("\n")[4] == "#SBATCH -p {{queue}}"


def test_a_fix_clicked_before_the_refresh_uses_the_text_as_it_is(make_dialog) -> None:
    start = builtin_template_text("builtin:scarf-slurm", cluster_name="SCARF")
    dialog = make_dialog(starting_text=start)
    dialog.show()
    fix = _button(dialog, "Use {{queue}}")
    cursor = dialog.editor().textCursor()
    cursor.setPosition(dialog.editor().document().findBlockByNumber(1).position())
    cursor.insertText("#SBATCH --comment=extra\n")
    assert dialog._refresh_timer.isActive()

    fix.click()

    lines = dialog.template_text().split("\n")
    assert lines[1] == "#SBATCH --comment=extra"
    assert lines[5] == "#SBATCH -p {{queue}}"


def test_a_mistyped_variable_gets_a_use_button_for_its_close_name(make_dialog) -> None:
    text = (
        "#!/bin/bash\n#SBATCH -t {{walltme}}\n#SBATCH -J {{walltme}}\n#SBATCH -N {{nodes}}\n"
        "{{castep_comand}}\n"
    )
    dialog = make_dialog(text=text)
    dialog.show()
    QApplication.processEvents()

    walltime = [
        b
        for b in dialog._messages_widget.findChildren(QPushButton)
        if b.text() == "Use {{walltime}}"
    ]
    assert len(walltime) == 2
    assert walltime[0].toolTip() == "Change the template as this error suggests."
    # {{nodes}} is not close to one name, so its error has no button.
    assert not [b for b in dialog._messages_widget.findChildren(QPushButton) if "nodes" in b.text()]

    # Each button changes its own occurrence and only that {{…}}.
    walltime[1].click()
    assert dialog.template_text().split("\n")[1:3] == [
        "#SBATCH -t {{walltme}}",
        "#SBATCH -J {{walltime}}",
    ]
    QApplication.processEvents()
    _button(dialog, "Use {{castep_command}}").click()
    assert dialog.template_text().split("\n")[4] == "{{castep_command}}"
    QApplication.processEvents()
    _button(dialog, "Use {{walltime}}").click()
    assert dialog.template_text().split("\n")[1] == "#SBATCH -t {{walltime}}"
    assert [m for m in dialog.messages() if m.startswith("Error")] == [
        "Error: Line 4: {{nodes}} is not a template variable."
    ]

    # One undo step a fix.
    dialog.editor().undo()
    assert dialog.template_text().split("\n")[1] == "#SBATCH -t {{walltme}}"
    assert dialog.template_text().split("\n")[4] == "{{castep_command}}"


def test_a_typo_fixed_by_hand_leaves_the_other_typos_button_alone(make_dialog) -> None:
    text = "#!/bin/bash\n#SBATCH -t {{walltme}}\n#SBATCH -t {{walltme}}\n{{castep_command}}\n"
    dialog = make_dialog(text=text)
    dialog.show()
    QApplication.processEvents()
    first, _second = [
        b
        for b in dialog._messages_widget.findChildren(QPushButton)
        if b.text() == "Use {{walltime}}"
    ]
    # Fix line 2 by hand; the buttons still show until the refresh.
    cursor = dialog.editor().textCursor()
    block = dialog.editor().document().findBlockByNumber(1)
    cursor.setPosition(block.position() + block.text().index("walltme") + len("wallt"))
    cursor.insertText("i")
    assert dialog._refresh_timer.isActive()

    first.click()

    assert dialog.template_text().split("\n")[1:3] == [
        "#SBATCH -t {{walltime}}",
        "#SBATCH -t {{walltme}}",
    ]


def test_two_typos_on_one_line_each_fix_their_own(make_dialog) -> None:
    dialog = make_dialog(
        text="#!/bin/bash\n#SBATCH -t {{walltme}} {{walltim}}\n{{castep_command}}\n"
    )
    dialog.show()
    QApplication.processEvents()

    buttons = [
        b
        for b in dialog._messages_widget.findChildren(QPushButton)
        if b.text() == "Use {{walltime}}"
    ]
    assert len(buttons) == 2
    buttons[1].click()
    assert dialog.template_text().split("\n")[1] == "#SBATCH -t {{walltme}} {{walltime}}"


def test_closing_the_editor_stops_a_pending_refresh(make_dialog) -> None:
    dialog = make_dialog(text=_PLAIN)
    dialog.editor().replace_text(_PLAIN + "echo\n")
    assert dialog._refresh_timer.isActive()

    dialog.done(0)

    assert not dialog._refresh_timer.isActive()


def test_an_optional_variable_off_an_sbatch_line_is_warned_about(make_dialog) -> None:
    dialog = make_dialog(text=_SLURM_START + "echo {{queue}}\n")

    assert (
        "Warning: Line 14: {{queue}} is not on an #SBATCH line; the whole line is left out "
        "when it has no value."
    ) in dialog.messages()


def test_a_line_button_moves_the_cursor_to_its_line(make_dialog) -> None:
    dialog = make_dialog(config=template_profile(default_mem_per_cpu_gb=None))
    dialog.show()

    _button(dialog, "Line 9").click()

    assert dialog.editor().textCursor().blockNumber() == 8


def test_a_clean_template_says_no_problems_found(make_dialog) -> None:
    dialog = make_dialog(config=template_profile(default_mem_per_cpu_gb=4.0))

    assert dialog.messages() == []
    assert any(
        label.text() == "No problems found."
        for label in dialog._messages_widget.findChildren(editor_module.QLabel)
    )


# ------------------------------------------------------- reset, load, cancel


def _confirm(monkeypatch: pytest.MonkeyPatch, answer: bool) -> list[tuple[str, str]]:
    asked: list[tuple[str, str]] = []

    def confirm(_parent, title, text, *_args, **_kwargs) -> bool:  # noqa: ANN001
        asked.append((title, text))
        return answer

    monkeypatch.setattr(editor_module.workflow_table_utils, "confirm_destructive", confirm)
    return asked


def test_reset_puts_the_starting_text_back_once_confirmed(make_dialog, monkeypatch) -> None:  # noqa: ANN001
    dialog = make_dialog(text=_PLAIN)
    asked = _confirm(monkeypatch, False)

    dialog._reset_button.click()
    assert dialog.template_text() == _PLAIN
    assert asked == [("Reset to built-in", "Discard the template text?")]

    _confirm(monkeypatch, True)
    dialog._reset_button.click()
    assert dialog.template_text() == _SLURM_START
    dialog.editor().undo()
    assert dialog.template_text() == _PLAIN

    # Nothing of its own to discard: no question.
    asked = _confirm(monkeypatch, False)
    dialog.editor().replace_text(_SLURM_START)
    dialog._reset_button.click()
    assert asked == []


def test_load_from_file_replaces_the_text(make_dialog, monkeypatch, tmp_path) -> None:  # noqa: ANN001
    script = tmp_path / "site.sh"
    script.write_bytes(b"#!/bin/bash\r\n$castep_command\r\n")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(script), "Shell scripts (*.sh)")
    )
    dialog = make_dialog(text=_PLAIN)
    asked = _confirm(monkeypatch, True)

    dialog._load_button.click()

    assert asked == [("Load from file", "Discard the template text?")]
    # A $name template is loaded as written.
    assert dialog.template_text() == "#!/bin/bash\n$castep_command\n"
    assert dialog._settings.value(
        f"ui/last_dialog_dir_by_context/{editor_module.TEMPLATE_FILE_CONTEXT}"
    ) == str(tmp_path)
    assert not _ok(dialog).isEnabled()


def test_load_from_file_asks_first_and_reports_an_unreadable_file(
    make_dialog, monkeypatch, tmp_path
) -> None:  # noqa: ANN001
    missing = tmp_path / "missing.sh"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(missing), ""))
    warnings: list[str] = []
    monkeypatch.setattr(
        editor_module.QMessageBox, "warning", lambda _p, title, _m: warnings.append(title)
    )
    dialog = make_dialog(text=_PLAIN)

    _confirm(monkeypatch, False)
    dialog._load_button.click()
    assert warnings == []

    _confirm(monkeypatch, True)
    dialog._load_button.click()
    assert warnings == ["Template not loaded"]
    assert dialog.template_text() == _PLAIN


def test_cancel_with_changes_asks_with_keep_editing_as_the_safe_choice(
    make_dialog, monkeypatch
) -> None:  # noqa: ANN001
    dialog = make_dialog()
    dialog.show()
    labels: list[tuple[str, str]] = []

    def confirm(_parent, title, _text, *_args, **kwargs) -> bool:  # noqa: ANN001
        labels.append((kwargs["accept_label"], kwargs["reject_label"]))
        return False

    monkeypatch.setattr(editor_module.workflow_table_utils, "confirm_destructive", confirm)
    dialog.reject()
    assert labels == []
    assert dialog.result() == dialog.DialogCode.Rejected

    dialog = make_dialog()
    dialog.show()
    dialog.editor().replace_text(_PLAIN)
    dialog.reject()
    assert labels == [("Discard changes", "Keep editing")]
    assert dialog.isVisible()

    monkeypatch.setattr(
        editor_module.workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True
    )
    dialog.reject()
    assert not dialog.isVisible()


# ----------------------------------------------------------------- extending


def test_a_toolbar_button_can_be_added_and_apply_edits_is_one_undo_step(make_dialog) -> None:
    dialog = make_dialog(text="#!/bin/bash\n#SBATCH -J job\n#SBATCH -t 1:00:00\nrun\n")
    extra = QPushButton("Extra")

    dialog.add_toolbar_button(extra)
    dialog.apply_edits(
        [
            TemplateEdit(2, 11, 14, "{{job_name}}"),
            TemplateEdit(3, 11, 18, "{{walltime}}"),
            TemplateEdit(4, 0, 3, "{{castep_command}}"),
        ]
    )

    assert dialog._toolbar.indexOf(extra) == dialog._toolbar.indexOf(dialog._reset_button) + 1
    assert dialog.template_text() == (
        "#!/bin/bash\n#SBATCH -J {{job_name}}\n#SBATCH -t {{walltime}}\n{{castep_command}}\n"
    )
    assert "Si_relax" in dialog.preview().toPlainText()
    dialog.editor().undo()
    assert dialog.template_text() == "#!/bin/bash\n#SBATCH -J job\n#SBATCH -t 1:00:00\nrun\n"


def test_a_queue_previews_with_its_overrides(make_dialog) -> None:
    config = template_profile(
        queues=(
            ClusterQueue(name="compute"),
            ClusterQueue(name="big", cores_per_node=128, default_mem_per_cpu_gb=7.5),
        )
    )
    dialog = make_dialog(config=config, queue_name="big", reset_label="Reset to profile template")

    preview = dialog.preview().toPlainText()
    assert "#SBATCH -p big" in preview
    assert "#SBATCH --mem-per-cpu=7680M" in preview
    assert "srun -n 128 castep.mpi Si_relax" in preview
    assert dialog._reset_button.text() == "Reset to profile template"


# ----------------------------------------------------------- detecting variables

_PASTED = (
    "#!/bin/bash\n"
    "#SBATCH --job-name=quartz_relax\n"
    "#SBATCH --ntasks=64 --time=24:00:00\n"
    "#SBATCH --account=demo\n"
    "\n"
    "module load castep\n"
    "cd /work/demo/quartz_relax\n"
    "srun -n 64 castep.mpi quartz_relax\n"
    'echo "quartz_relax done"\n'
)


def _review_with(monkeypatch: pytest.MonkeyPatch, tick=None, accept: bool = True) -> list:  # noqa: ANN001
    """Answer the review dialog: tick boxes with ``tick(dialog)``, then click Apply or Cancel."""

    shown: list = []

    def exec_(review) -> int:  # noqa: ANN001
        shown.append(review)
        review.show()
        if tick is not None:
            tick(review)
        if accept:
            review.apply_button().click()
        else:
            review._button_box.button(QDialogButtonBox.StandardButton.Cancel).click()
        return review.result()

    monkeypatch.setattr(editor_module.DetectVariablesDialog, "exec", exec_)
    return shown


def test_detect_variables_lists_each_suggestion_with_its_preselection(
    make_dialog, monkeypatch
) -> None:  # noqa: ANN001
    dialog = make_dialog(text=_PASTED)
    shown = _review_with(monkeypatch, accept=False)

    dialog._detect_button.click()

    (review,) = shown
    rows = [
        (s.line, s.original, s.variable, box.isChecked())
        for s, box in zip(review.suggestions(), review.check_boxes(), strict=True)
    ]
    assert rows == [
        (2, "quartz_relax", "job_name", True),
        (3, "64", "num_processes", True),
        (3, "24:00:00", "walltime", True),
        (7, "/work/demo/quartz_relax", "working_directory", True),
        (8, "64", "num_processes", True),
        (8, "castep.mpi", "castep_executable", True),
        (8, "quartz_relax", "seed_name", True),
        (9, "quartz_relax", "seed_name", False),
    ]
    # Cancel changes nothing.
    assert dialog.template_text() == _PASTED


def test_applying_a_subset_is_one_undo_step(make_dialog, monkeypatch) -> None:  # noqa: ANN001
    dialog = make_dialog(text=_PASTED)

    def tick(review) -> None:  # noqa: ANN001
        review._select_none.click()
        for s, box in zip(review.suggestions(), review.check_boxes(), strict=True):
            box.setChecked(s.variable in {"walltime", "seed_name"} and s.preselected)

    _review_with(monkeypatch, tick)
    dialog._detect_button.click()

    assert dialog.template_text() == _PASTED.replace("24:00:00", "{{walltime}}").replace(
        "castep.mpi quartz_relax", "castep.mpi {{seed_name}}"
    )
    assert not any(m.startswith("Error") for m in dialog.messages())
    dialog.editor().undo()
    assert dialog.template_text() == _PASTED


def test_detect_variables_with_nothing_found_says_so(make_dialog, monkeypatch) -> None:  # noqa: ANN001
    told: list[tuple[str, str]] = []
    monkeypatch.setattr(
        editor_module.QMessageBox,
        "information",
        lambda _parent, title, text: told.append((title, text)),
    )
    shown = _review_with(monkeypatch)
    dialog = make_dialog(text=_PLAIN)

    dialog._detect_button.click()

    assert told == [("Detect variables", "No values to replace were found.")]
    assert shown == []
    assert dialog.template_text() == _PLAIN


def test_a_loaded_name_template_offers_detection_and_converts_to_a_valid_template(
    make_dialog, monkeypatch, tmp_path
) -> None:  # noqa: ANN001
    script = tmp_path / "old.sh"
    script.write_text(
        "#!/bin/bash\n#SBATCH -J $job_name\n#SBATCH -n $num_processes\n"
        "#SBATCH -t ${walltime}\n\ncd $working_directory\n$castep_command\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(script), ""))
    _confirm(monkeypatch, True)
    dialog = make_dialog(text=_PLAIN)
    shown = _review_with(monkeypatch)

    dialog._load_button.click()

    # The review list does not open by itself; a note leads to it, first in the list.
    assert shown == []
    assert dialog.messages()[0] == "Note: This script has values MuFinder can fill in."
    assert any(m.startswith("Error") for m in dialog.messages()[1:])
    (offer,) = [
        b
        for b in dialog._messages_widget.findChildren(QPushButton)
        if b.text() == "Detect variables…"
    ]
    offer.click()

    assert len(shown) == 1
    assert validate_template_text(dialog.template_text()) == []
    assert dialog.template_text() == (
        "#!/bin/bash\n#SBATCH -J {{job_name}}\n#SBATCH -n {{num_processes}}\n"
        "#SBATCH -t {{walltime}}\n\ncd {{working_directory}}\n{{castep_command}}\n"
    )
    assert _ok(dialog).isEnabled()
    assert not any("can fill in" in m for m in dialog.messages())


def test_a_loaded_file_with_nothing_to_detect_gets_no_note(
    make_dialog, monkeypatch, tmp_path
) -> None:  # noqa: ANN001
    script = tmp_path / "done.sh"
    script.write_text(_PLAIN, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(script), ""))
    _confirm(monkeypatch, True)
    dialog = make_dialog(text="#!/bin/bash\n{{castep_command}}\n")

    dialog._load_button.click()

    assert dialog.template_text() == _PLAIN
    assert not any("can fill in" in m for m in dialog.messages())


def test_message_texts_start_in_one_column_with_or_without_a_line_button(make_dialog) -> None:
    # An error with a line, a warning without one, and one with a line and a fix.
    dialog = make_dialog(text="#!/bin/bash\n#SBATCH -p {{queue}} -t 1:00\necho {{oops}}\n")
    dialog.resize(1100, 640)
    dialog.show()
    QApplication.processEvents()

    labels = [
        label
        for label in dialog._messages_widget.findChildren(editor_module.QLabel)
        if label.isVisibleTo(dialog) and label.wordWrap()
    ]
    lines = {
        b.text()
        for b in dialog._messages_widget.findChildren(QPushButton)
        if b.text().startswith("Line")
    }
    assert len(labels) >= 2 and lines and len(lines) < len(labels)
    assert len({label.mapTo(dialog, label.rect().topLeft()).x() for label in labels}) == 1


@pytest.mark.parametrize("width", [1100, 800])
def test_a_message_button_follows_its_text(make_dialog, width: int) -> None:
    # A hard-coded partition (Use {{queue}}) and no memory line (Add memory line).
    dialog = make_dialog(text="#!/bin/bash\n#SBATCH -p compute\n{{castep_command}}\n")
    dialog.resize(width, 640)
    dialog.show()
    QApplication.processEvents()

    rows = 0
    for label in ("Use {{queue}}", "Add memory line"):
        (button,) = [
            b for b in dialog._messages_widget.findChildren(QPushButton) if b.text() == label
        ]
        (text,) = [
            t
            for t in dialog._messages_widget.findChildren(editor_module.QLabel)
            if t.wordWrap()
            and t.isVisibleTo(dialog)
            and abs(t.geometry().center().y() - button.geometry().center().y()) < t.height()
        ]
        left = button.mapTo(dialog, button.rect().topLeft()).x()
        right = text.mapTo(dialog, text.rect().topRight()).x()
        if width == 1100:
            assert 0 <= left - right <= 3 * theme_module.SPACING.md
        assert left > right
        assert button.mapTo(dialog, button.rect().topRight()).x() < dialog.width()
        rows += 1
    assert rows == 2
