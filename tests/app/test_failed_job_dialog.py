"""The failed-job dialog shows why jobs failed and offers what to do next."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractScrollArea, QLabel, QToolButton

from mufinder.app import failed_job_dialog as failed_job_dialog_module
from mufinder.app.failed_job_dialog import (
    CAUSES_SHOWN,
    JOB_LINES_IN_ALL,
    JOB_LINES_PER_CAUSE,
    FailedJobAction,
    FailedJobDialog,
    failure_title,
)
from mufinder.app.theme import THEME_LIGHT, apply_theme
from mufinder.domain.cluster import SLURM_MEMORY_FIELD
from mufinder.domain.text import quote_control
from mufinder.services.failure_diagnosis import FailedJobReport, out_of_memory_steps


def _report(
    label: str = "Muon_relax_0008",
    *,
    headline: str = "CASTEP exited with status 1: SCF cycles did not converge",
    status: str = "failed",
    facts: tuple[tuple[str, str], ...] = (),
    next_steps_lead: str = "",
    next_steps: tuple[str, ...] = (),
    details: tuple[tuple[str, str], ...] = (),
    output_directory: Path | None = None,
) -> FailedJobReport:
    return FailedJobReport(
        job_id=uuid4(),
        label=label,
        status=status,
        headline=headline,
        facts=facts,
        next_steps_lead=next_steps_lead,
        next_steps=next_steps,
        details=details,
        output_directory=output_directory,
    )


def _dialog(reports, *, can_resubmit=True, can_continue=False, opened=None) -> FailedJobDialog:
    return FailedJobDialog(
        reports,
        can_resubmit=can_resubmit,
        can_continue=can_continue,
        open_folder=(opened.append if opened is not None else lambda _path: None),
    )


def _texts(dialog: FailedJobDialog) -> list[str]:
    return [label.text() for label in dialog.findChildren(QLabel)]


_OOM_FACTS = (
    ("CASTEP's estimate", "3128.4 MB per process (real use is often higher)"),
    ("Run", "4 k-points on 32 MPI processes"),
)


def test_one_job_shows_headline_facts_and_next_steps_in_order(qapp) -> None:
    lead, steps = out_of_memory_steps(SLURM_MEMORY_FIELD)
    dialog = _dialog(
        [
            _report(
                "mu_site_4",
                headline="Ran out of memory",
                facts=_OOM_FACTS,
                next_steps_lead=lead,
                next_steps=steps,
            )
        ]
    )

    assert dialog.windowTitle() == "Failed job"
    assert _texts(dialog) == [
        "mu_site_4 failed",
        "Ran out of memory",
        "CASTEP's estimate",
        "3128.4 MB per process (real use is often higher)",
        "Run",
        "4 k-points on 32 MPI processes",
        "To run it again, request either:",
        f"• more {quote_control(SLURM_MEMORY_FIELD)}\n• more cores per job, so each process holds less",
    ]
    # Nothing to put under Details, so there is no Details.
    assert dialog.details_toggle is None
    assert dialog.open_folder_button is None
    dialog.close()


def test_a_report_with_only_a_headline_shows_only_the_headline(qapp) -> None:
    dialog = _dialog([_report()])

    assert _texts(dialog) == [
        "Muon_relax_0008 failed",
        "CASTEP exited with status 1: SCF cycles did not converge",
    ]
    dialog.close()


@pytest.mark.parametrize(
    ("can_resubmit", "can_continue", "expected"),
    [
        (True, False, ["Resubmit…", "Close"]),
        (True, True, ["Resubmit…", "Continue relaxation…", "Close"]),
        (False, False, ["Close"]),
    ],
)
def test_buttons_follow_what_the_job_allows(qapp, can_resubmit, can_continue, expected) -> None:
    dialog = _dialog([_report()], can_resubmit=can_resubmit, can_continue=can_continue)

    buttons = [
        button
        for button in (dialog.resubmit_button, dialog.continue_button, dialog.close_button)
        if button is not None
    ]
    assert [button.text() for button in buttons] == expected
    assert all(button.accessibleName() for button in buttons)
    assert dialog.close_button.isDefault()
    dialog.close()


def test_open_folder_opens_the_existing_folder_and_keeps_the_dialog(qapp, tmp_path: Path) -> None:
    opened: list[Path] = []
    dialog = _dialog([_report(output_directory=tmp_path)], opened=opened)
    dialog.show()

    assert dialog.open_folder_button is not None
    dialog.open_folder_button.click()

    assert opened == [tmp_path]
    assert dialog.isVisible()
    assert dialog.action() is None
    dialog.close()


@pytest.mark.parametrize(
    ("button", "action"),
    [
        ("resubmit_button", FailedJobAction.RESUBMIT),
        ("continue_button", FailedJobAction.CONTINUE_RELAXATION),
    ],
)
def test_an_action_button_closes_with_that_action(qapp, button, action) -> None:
    dialog = _dialog([_report()], can_continue=True)

    getattr(dialog, button).click()

    assert dialog.result() == FailedJobDialog.DialogCode.Accepted
    assert dialog.action() == action


def test_close_answers_no_action(qapp) -> None:
    dialog = _dialog([_report()])

    dialog.close_button.click()

    assert dialog.result() == FailedJobDialog.DialogCode.Rejected
    assert dialog.action() is None


_DETAILS = (
    ("Recorded message", "process failed\nwith more lines"),
    ("From job.err", "fatal error"),
    ("Log excerpt", "[job.err]\n2: fatal error"),
)


def test_details_are_collapsed_until_asked_for(qapp) -> None:
    dialog = _dialog([_report(details=_DETAILS)])
    dialog.show()

    assert dialog.details_toggle is not None
    assert dialog.details_toggle.text() == "Details"
    assert not dialog.details_view.isVisible()
    assert dialog.details_view.isReadOnly()
    assert dialog.details_view.toPlainText() == (
        "Recorded message\nprocess failed\nwith more lines\n\n"
        "From job.err\nfatal error\n\n"
        "Log excerpt\n[job.err]\n2: fatal error"
    )
    # The recorded message is in Details only, never under the headline.
    assert "process failed" not in "\n".join(_texts(dialog))

    dialog.details_toggle.click()
    assert dialog.details_view.isVisible()
    dialog.details_toggle.click()
    assert not dialog.details_view.isVisible()
    dialog.close()


def test_several_jobs_are_listed_one_per_line_under_their_cause(qapp) -> None:
    walltime = "The scheduler stopped the job when it reached its walltime limit."
    reports = [
        _report(
            "a",
            headline=walltime,
            status="stopped",
            facts=(("Output folder", "Not found"),),
            next_steps_lead="To run it again:",
            next_steps=("'Resubmit…' with a longer 'Maximum runtime'",),
        ),
        _report("b", headline="exit 137", details=(("Log excerpt", "[b.err]\n1: error"),)),
        _report("c", headline=walltime, status="stopped"),
    ]
    dialog = _dialog(reports, can_continue=False)

    assert dialog.windowTitle() == "Failed jobs"
    assert _texts(dialog) == ["3 jobs failed or stopped", walltime, "• a\n• c", "exit 137", "• b"]
    assert dialog.open_folder_button is None
    # Each job's whole report is in Details under its name.
    assert dialog.details_view.toPlainText() == (
        f"=== a ===\n{walltime}\nOutput folder: Not found\nTo run it again:\n"
        "• 'Resubmit…' with a longer 'Maximum runtime'\n\n"
        "=== b ===\nexit 137\n\nLog excerpt\n[b.err]\n1: error\n\n"
        f"=== c ===\n{walltime}"
    )
    dialog.close()


def test_a_long_cause_group_is_cut_with_a_count(qapp) -> None:
    reports = [_report(f"job{index}", headline="same") for index in range(JOB_LINES_PER_CAUSE + 3)]

    dialog = _dialog(reports)

    lines = _texts(dialog)[2].splitlines()
    assert len(lines) == JOB_LINES_PER_CAUSE + 1
    assert lines[-1] == "…and 3 more jobs"
    dialog.close()


def test_many_jobs_with_different_causes_list_a_few_and_count_the_rest(qapp) -> None:
    long_error = "Error in keyword block: a_keyword_name not recognised by this build of CASTEP"
    reports = [_report(f"job{index}", headline=f"{long_error} {index % 10}") for index in range(30)]

    dialog = _dialog(reports)
    texts = _texts(dialog)

    causes = [text for text in texts[1:-1] if not text.startswith("•")]
    jobs = [line for text in texts if text.startswith("•") for line in text.splitlines()]
    # Three jobs per cause use up the job lines after four causes.
    assert len(causes) == 4 <= CAUSES_SHOWN
    # A cause is cut to one short line; its whole text is in Details.
    assert all(len(cause) <= 70 and cause.endswith("…") for cause in causes)
    assert len([line for line in jobs if line.startswith("• job")]) <= JOB_LINES_IN_ALL
    assert texts[-1] == "…and 18 more jobs with other causes, listed under 'Details'"
    assert f"{long_error} 9" in dialog.details_view.toPlainText()
    dialog.close()


def test_title_names_the_status() -> None:
    assert failure_title([_report(status="stopped")]) == "Muon_relax_0008 stopped"
    assert failure_title([_report(), _report()]) == "2 jobs failed"
    assert failure_title([_report(status="stopped")] * 2) == "2 jobs stopped"


def test_needs_a_report(qapp) -> None:
    with pytest.raises(ValueError, match="at least one report"):
        _dialog([])


_LONG_FACTS = (
    *_OOM_FACTS,
    ("Cluster folder", "/work4/scarf/user/a_long_project_name/muon_relaxation/mu_site_4 on SCARF"),
    ("Reason", "sbatch: error: Batch job submission failed: Invalid account or partition " * 2),
)


def _long_report(**fields) -> FailedJobReport:
    lead, steps = out_of_memory_steps(SLURM_MEMORY_FIELD)
    return _report(
        headline="Error in keyword block: a_keyword_name not recognised by this build " * 2,
        facts=_LONG_FACTS,
        next_steps_lead=lead,
        next_steps=steps,
        **fields,
    )


def _assert_text_fits(dialog: FailedJobDialog) -> None:
    def box(label: QLabel) -> QRect:
        # Labels in the list of jobs sit in a scroll area, so compare in the dialog's terms.
        return QRect(label.mapTo(dialog, QPoint(0, 0)), label.size())

    labels = sorted(
        (label for label in dialog.findChildren(QLabel) if label.isVisible()),
        key=lambda label: box(label).y(),
    )
    for label in labels:
        assert label.height() >= label.heightForWidth(label.width()), label.text()
    # A fact's label and value share a row; text in the same column never overlaps.
    for index, upper in enumerate(labels):
        for lower in labels[index + 1 :]:
            a, b = box(upper), box(lower)
            if a.right() < b.left() or b.right() < a.left():
                continue
            assert a.bottom() < b.top(), (upper.text(), lower.text())


@pytest.mark.parametrize(
    "reports",
    [
        [_long_report()],
        [
            _report(f"job{index}", headline=f"A long headline for cause {index} " * 4)
            for index in range(4)
        ],
    ],
    ids=["one job", "several jobs"],
)
def test_wrapped_text_never_overlaps_at_the_minimum_size(qapp, reports) -> None:
    dialog = _dialog(reports)
    dialog.show()
    qapp.processEvents()

    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()

    assert dialog.width() == dialog.minimumWidth()
    assert dialog.height() >= dialog.layout().totalHeightForWidth(dialog.width())
    _assert_text_fits(dialog)
    dialog.close()


def test_collapsing_the_details_lets_the_dialog_shrink_again(qapp) -> None:
    dialog = _dialog([_long_report(details=_DETAILS)])
    dialog.show()
    qapp.processEvents()
    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()
    collapsed = dialog.minimumHeight()

    dialog.details_toggle.click()
    qapp.processEvents()
    assert dialog.minimumHeight() > collapsed

    dialog.details_toggle.click()
    qapp.processEvents()
    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()
    assert dialog.minimumHeight() == collapsed
    _assert_text_fits(dialog)
    dialog.close()


def test_the_minimum_height_never_exceeds_the_screen(qapp) -> None:
    dialog = _dialog([_report(facts=_LONG_FACTS * 40)])
    dialog.show()
    qapp.processEvents()
    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()

    screen_height = dialog.screen().availableGeometry().height()
    assert dialog.layout().totalHeightForWidth(dialog.width()) > screen_height
    # The title bar and frame take their share of the screen too.
    frame = dialog.frameGeometry().height() - dialog.height()
    assert dialog.minimumHeight() == screen_height - frame
    dialog.close()


def test_open_details_wrap_and_keep_the_dialog_on_screen(qapp) -> None:
    sentence = (
        "CASTEP stopped in /work4/scarf/user/" + "a_long_folder_name_" * 8 + " and wrote no more."
    )
    dialog = _dialog([_long_report(details=(("Log excerpt", "\n".join([sentence] * 60)),))])
    dialog.show()
    qapp.processEvents()
    # Low on the screen, so opening the details would take it past the bottom.
    area = dialog.screen().availableGeometry()
    dialog.move(dialog.x(), area.bottom() - dialog.frameGeometry().height())
    qapp.processEvents()

    QTest.keyClick(dialog.details_toggle, Qt.Key.Key_Space)
    qapp.processEvents()

    assert dialog.details_view.isVisible()
    assert area.contains(dialog.frameGeometry())
    # Long lines wrap, a long path anywhere, so nothing scrolls sideways.
    assert dialog.details_view.horizontalScrollBar().maximum() == 0
    dialog.close()


class _ShortScreen:
    """A screen whose available height is that of a laptop at a large text scale."""

    height = 400

    def availableGeometry(self) -> QRect:  # noqa: N802 - Qt's name
        return QRect(0, 0, 1200, self.height)


def _many_causes() -> list[FailedJobReport]:
    error = "Error in keyword block: keyword_{} not recognised by the parameter reader"
    return [
        _report(f"mu_site_{index}", headline=error.format(index % 12), details=(("Log", "x"),))
        for index in range(24)
    ]


def _job_list(dialog: FailedJobDialog) -> QAbstractScrollArea:
    (area,) = (
        child
        for child in dialog.findChildren(QAbstractScrollArea)
        if child is not dialog.details_view
    )
    return area


@pytest.mark.parametrize("details_open", [False, True], ids=["details-closed", "details-open"])
def test_many_jobs_fit_a_short_screen_with_the_buttons_clear_of_the_text(
    qapp, monkeypatch: pytest.MonkeyPatch, details_open: bool
) -> None:
    monkeypatch.setattr(FailedJobDialog, "screen", lambda _self: _ShortScreen())
    dialog = _dialog(_many_causes())
    dialog.show()
    if details_open:
        dialog.details_toggle.click()
    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()

    # The list gives way, so everything fits the screen and nothing overlaps.
    assert dialog.minimumHeight() <= _ShortScreen.height
    assert dialog.layout().minimumSize().height() <= _ShortScreen.height
    dialog.resize(dialog.minimumWidth(), _ShortScreen.height)
    qapp.processEvents()
    buttons_top = dialog.close_button.mapTo(dialog, dialog.close_button.rect().topLeft()).y()
    job_list = _job_list(dialog)
    assert job_list.geometry().bottom() < dialog.details_toggle.geometry().top()
    assert dialog.details_toggle.geometry().bottom() < buttons_top
    if details_open:
        assert dialog.details_view.geometry().bottom() < buttons_top
    else:
        assert job_list.verticalScrollBar().isVisible()
    dialog.close()


class _TallScreen(_ShortScreen):
    height = 2000


def test_many_jobs_on_a_tall_screen_show_the_whole_list_without_scrolling(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FailedJobDialog, "screen", lambda _self: _TallScreen())
    dialog = _dialog(_many_causes())
    dialog.show()
    dialog.resize(dialog.sizeHint())
    qapp.processEvents()

    job_list = _job_list(dialog)
    assert not job_list.verticalScrollBar().isVisible()
    assert not job_list.horizontalScrollBar().isVisible()
    dialog.details_toggle.click()
    qapp.processEvents()
    assert not job_list.verticalScrollBar().isVisible()
    dialog.close()


def test_a_fact_label_is_level_with_the_first_line_of_a_wrapped_value(qapp) -> None:
    dialog = _dialog([_long_report()])
    dialog.show()
    dialog.resize(dialog.minimumWidth(), 1)
    qapp.processEvents()

    labels = {label.text(): label for label in dialog.findChildren(QLabel)}
    name = labels["Reason"]
    (value,) = (label for text, label in labels.items() if text.startswith("sbatch: error"))
    assert value.height() > 2 * value.fontMetrics().lineSpacing()  # The value wraps.
    assert name.y() == value.y()
    # Its text is drawn at its top: the label is not stretched to the row with its text centred.
    assert name.height() == name.sizeHint().height() or (
        name.alignment() & Qt.AlignmentFlag.AlignTop
    )
    dialog.close()


class _GnomeToolButton(QToolButton):
    """A tool button that, as under the GTK platform theme, clicks itself on Enter."""

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)


def test_enter_on_details_toggle_presses_close_even_under_gtk_button_keys(
    restore_app_theme, monkeypatch: pytest.MonkeyPatch
) -> None:
    apply_theme(restore_app_theme, THEME_LIGHT)
    monkeypatch.setattr(failed_job_dialog_module, "QToolButton", _GnomeToolButton)

    dialog = _dialog([_report(details=_DETAILS)])
    dialog.show()
    restore_app_theme.processEvents()
    try:
        assert dialog.details_toggle is not None
        dialog.details_toggle.setFocus()
        QTest.keyClick(dialog.details_toggle, Qt.Key.Key_Space)
        restore_app_theme.processEvents()
        assert dialog.details_toggle.isChecked()
        assert dialog.details_view.isVisible()

        QTest.keyClick(dialog.details_toggle, Qt.Key.Key_Return)
        restore_app_theme.processEvents()
        assert not dialog.isVisible()
        assert dialog.result() == FailedJobDialog.DialogCode.Rejected
        # Enter pressed Close rather than toggling Details back closed.
        assert dialog.details_toggle.isChecked()
    finally:
        dialog.close()


@pytest.mark.parametrize(
    ("reports", "screen_height"),
    [
        ([_report(facts=_LONG_FACTS * 40, details=_DETAILS)], 400),
        (_many_causes(), 320),
    ],
    ids=["tall-single-job", "many-jobs-short-screen"],
)
def test_a_tall_dialog_opens_no_taller_than_the_screen(
    qapp, monkeypatch: pytest.MonkeyPatch, reports, screen_height: int
) -> None:
    screen = _ShortScreen()
    screen.height = screen_height
    monkeypatch.setattr(FailedJobDialog, "screen", lambda _self: screen)

    dialog = _dialog(reports)
    dialog.show()
    qapp.processEvents()
    try:
        assert dialog.frameGeometry().height() <= screen_height
        close_rect = QRect(
            dialog.close_button.mapTo(dialog, QPoint(0, 0)), dialog.close_button.size()
        )
        assert dialog.rect().contains(close_rect)
    finally:
        dialog.close()


def test_toggling_details_keeps_a_user_chosen_width(qapp) -> None:
    dialog = _dialog([_long_report(details=_DETAILS)])
    dialog.show()
    qapp.processEvents()
    try:
        wider = dialog.width() + 180
        dialog.resize(wider, dialog.height())
        qapp.processEvents()

        assert dialog.details_toggle is not None
        dialog.details_toggle.click()
        qapp.processEvents()
        assert dialog.width() == wider

        dialog.details_toggle.click()
        qapp.processEvents()
        assert dialog.width() == wider
    finally:
        dialog.close()
