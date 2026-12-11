"""Tests for the review list of detected template variables."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QFontDatabase, QTextDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mufinder.app import theme as theme_module
from mufinder.app.detect_variables_dialog import DetectVariablesDialog
from mufinder.services.script_template_detect import detect_template_variables

_SCRIPT = (
    "#!/bin/bash\n#SBATCH -n 8 -t 1:00:00\nsrun -n 8 castep.mpi quartz\ncp quartz.castep /tmp/\n"
)


@pytest.fixture
def make_review(qapp):  # noqa: ANN001, ANN201
    dialogs: list[DetectVariablesDialog] = []

    def make(script: str = _SCRIPT) -> DetectVariablesDialog:
        dialog = DetectVariablesDialog(detect_template_variables(script))
        dialogs.append(dialog)
        return dialog

    yield make
    for dialog in dialogs:
        dialog.hide()
        dialog.deleteLater()
    QApplication.processEvents()


def _plain(rich: str) -> str:
    document = QTextDocument()
    document.setHtml(rich)
    return document.toPlainText()


def test_each_suggestion_is_a_row_ticked_from_its_preselection(make_review) -> None:  # noqa: ANN001
    dialog = make_review()

    assert dialog.windowTitle() == "Detect variables"
    assert [box.isChecked() for box in dialog.check_boxes()] == [
        s.preselected for s in dialog.suggestions()
    ]
    assert [box.isChecked() for box in dialog.check_boxes()] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert dialog.check_boxes()[0].accessibleName() == "Line 2: 8 → {{num_processes}}"
    assert dialog.check_boxes()[0].toolTip() == "-n sets the number of processes."


def test_two_changes_on_one_line_are_separate_rows_each_showing_its_own(make_review) -> None:  # noqa: ANN001
    dialog = make_review()

    first, second = [_plain(label.text()) for label in dialog._changes[:2]]
    assert first == "#SBATCH -n 8 -t 1:00:00\n#SBATCH -n {{num_processes}} -t 1:00:00"
    assert second == "#SBATCH -n 8 -t 1:00:00\n#SBATCH -n 8 -t {{walltime}}"


def test_the_line_before_sits_above_the_line_after_with_the_value_over_its_name(
    make_review,  # noqa: ANN001
) -> None:
    dialog = make_review()
    dialog.show()
    QApplication.processEvents()

    fixed = QFontDatabase.SystemFont.FixedFont
    for suggestion, label in zip(dialog.suggestions(), dialog._changes, strict=True):
        before, after = _plain(label.text()).split("\n")
        assert before.index(suggestion.original, suggestion.start) == suggestion.start
        assert after.index(suggestion.replacement) == suggestion.start
        assert "→" not in label.text()
        assert label.font().family() == QFontDatabase.systemFont(fixed).family()
        # Two lines high, both starting at the label's left edge.
        assert label.sizeHint().height() >= 2 * label.fontMetrics().lineSpacing()


class _Screen:
    """A screen of a set size, for how wide the dialog opens."""

    def __init__(self, width: int, height: int = 1000) -> None:
        self._geometry = QRect(0, 0, width, height)

    def availableGeometry(self) -> QRect:  # noqa: N802 - Qt API naming.
        return self._geometry


@pytest.fixture
def screen_of(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    def set_width(width: int) -> None:
        monkeypatch.setattr(DetectVariablesDialog, "screen", lambda _self: _Screen(width))

    return set_width


_RUN = (
    "srun --cpu-bind=cores --distribution=block:block --hint=nomultithread "
    "-n 64 castep.mpi quartz_relax_"
)


def test_a_100_character_run_line_opens_without_a_sideways_scroll(make_review, screen_of) -> None:  # noqa: ANN001
    assert len(_RUN) == 100
    screen_of(1600)
    dialog = make_review(f"#!/bin/bash\n#SBATCH -n 64\n{_RUN}\n")
    dialog.show()
    QApplication.processEvents()

    assert dialog.width() <= 1600
    assert dialog._area.horizontalScrollBar().maximum() == 0


def test_the_dialog_opens_no_wider_than_the_screen(make_review, screen_of) -> None:  # noqa: ANN001
    screen_of(700)
    dialog = make_review(f"#!/bin/bash\n#SBATCH -n 64\n{_RUN}\n")
    dialog.show()
    QApplication.processEvents()

    assert dialog.width() <= 700
    assert dialog._area.horizontalScrollBar().maximum() > 0


def test_a_line_past_the_widest_shown_scrolls_sideways_rather_than_widening(
    make_review,  # noqa: ANN001
    screen_of,  # noqa: ANN001
) -> None:
    screen_of(4000)
    dialog = make_review(f"#!/bin/bash\n#SBATCH -J {'x' * 300}\n")
    dialog.show()
    QApplication.processEvents()

    assert dialog.width() < 2000
    assert dialog._area.horizontalScrollBar().maximum() > 0


def test_the_changed_parts_take_the_editor_tints(make_review) -> None:  # noqa: ANN001
    dialog = make_review()
    colours = theme_module.template_editor_colours()

    text = dialog._changes[0].text()
    assert f'background-color:{colours.value_fill}">8<' in text
    assert f'background-color:{colours.variable_fill}">{{{{num_processes}}}}<' in text


def test_select_all_none_and_the_apply_count(make_review) -> None:  # noqa: ANN001
    dialog = make_review()
    apply = dialog.apply_button()

    assert apply.text() == "Apply 5 changes"
    assert apply.isDefault()
    dialog._select_all.click()
    assert apply.text() == "Apply 6 changes"
    assert len(dialog.chosen_suggestions()) == 6

    dialog._select_none.click()
    assert apply.text() == "Apply"
    assert not apply.isEnabled()
    dialog.accept()
    assert dialog.result() != dialog.DialogCode.Accepted

    dialog.check_boxes()[1].setChecked(True)
    assert apply.text() == "Apply 1 change"
    assert [s.variable for s in dialog.chosen_suggestions()] == ["walltime"]


def test_a_long_list_scrolls(make_review) -> None:  # noqa: ANN001
    script = "#!/bin/bash\n" + "".join(f"#SBATCH -J job{n}\n" for n in range(40))
    dialog = make_review(script)
    dialog.show()
    QApplication.processEvents()

    assert len(dialog.check_boxes()) == 40
    assert dialog._area.verticalScrollBar().maximum() > 0
    assert dialog.height() < 800


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_the_review_builds_in_both_themes(make_review, restore_app_theme, mode: str) -> None:  # noqa: ANN001
    theme_module.apply_theme(restore_app_theme, mode)
    dialog = make_review()
    dialog.show()

    assert not dialog.grab().isNull()
    colours = theme_module.template_editor_colours()
    assert colours.variable_fill in dialog._changes[0].text()


def test_the_review_opens_on_apply_so_enter_applies(make_review) -> None:  # noqa: ANN001
    dialog = make_review()
    dialog.show()
    QApplication.processEvents()

    # Some desktop themes let Enter toggle a focused tick box, so focus starts on Apply.
    assert dialog.focusWidget() is dialog.apply_button()
    QTest.keyClick(dialog.focusWidget(), Qt.Key.Key_Return)
    assert dialog.result() == dialog.DialogCode.Accepted
    assert len(dialog.chosen_suggestions()) == 5


def test_with_nothing_ticked_the_review_opens_on_cancel(make_review) -> None:  # noqa: ANN001
    # Run lines that disagree: every row starts unticked.
    dialog = make_review("srun -n 1 castep.serial prep\nsrun -n 64 castep.mpi quartz\n")
    dialog.show()
    QApplication.processEvents()

    assert not dialog.apply_button().isEnabled()
    assert dialog.focusWidget().text() == "Cancel"
