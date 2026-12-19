"""Main-window wiring for the CASTEP keyword-catalog indicator and warnings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import mufinder.app.main_window as main_window_module
import mufinder.app.jobs_controller as jobs_controller_module
from mufinder.app.main_window import MainWindow
from mufinder.castep_setup import CastepSetup
from mufinder.domain.enums import JobStatus
from mufinder.services.project_service import ProjectService


def _window_with_job(tmp_path: Path):
    window = MainWindow()
    service = ProjectService()
    doc = service.create_project(tmp_path / "catalog.mufinder", "Catalog")
    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    window._document = doc
    return window, job


def test_status_bar_shows_the_catalog_indicator(qapp) -> None:
    window = MainWindow()

    button = window._keyword_catalog_guard.status_button
    assert button.parent() is not None
    assert button in window.statusBar().children()
    assert button.text().endswith("CASTEP keywords: limited built-in set")
    window.close()


def test_the_longest_submission_summary_fits_the_status_bar_at_minimum_width(
    designed_text_scale, monkeypatch: pytest.MonkeyPatch
) -> None:
    del designed_text_scale
    # Every clause a cluster submission's summary can have, with two-digit counts,
    # beside an installed catalog's indicator and a connected cluster's widgets.
    from PySide6.QtWidgets import QApplication

    import mufinder.app.keyword_catalog_guard as guard_module
    from mufinder.app.adapter_common import kpoint_adjustment_status
    from mufinder.app.workflow_controllers.base import _success_message
    from mufinder.castep_io.schema import KeywordCatalogStatus

    installed = KeywordCatalogStatus("setup", None, False, "26.11", 118, 449)
    monkeypatch.setattr(guard_module, "keyword_catalog_status", lambda: installed)
    window = MainWindow()
    window.show()
    queue = window._cluster_queue_status
    queue.connection_label.setText("Connected to SCARF")
    queue.queue_checked_label.setText("Queue last checked: 12:34:56")
    for widget in queue.widgets():
        widget.setVisible(True)
    window.resize(window.minimumSize())
    QApplication.processEvents()
    rescaled = kpoint_adjustment_status([SimpleNamespace(row_key=str(n)) for n in range(12)])
    summary = f"{_success_message(12)(12, 'A cluster with a long name')}; cancelling 12"
    summary = f"{summary}; {rescaled}"
    bar = window.statusBar()
    free = min(
        child.x() for child in bar.children() if hasattr(child, "isVisible") and child.isVisible()
    )

    assert window._keyword_catalog_guard.status_button.text() == "CASTEP keywords: 26.11"
    assert summary == "Submitted 12 jobs; skipped 12 rows; cancelling 12; rescaled 12 k-point grids"
    assert bar.fontMetrics().horizontalAdvance(summary) < free
    window.close()


@pytest.mark.parametrize("changed", [False, True])
def test_closing_castep_setup_refreshes_the_indicator_and_reports_a_save(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
) -> None:
    """The dialog only closes; it saves as it goes, and the status bar says so."""

    window = MainWindow()
    refreshed: list[bool] = []
    monkeypatch.setattr(window._keyword_catalog_guard, "refresh", lambda: refreshed.append(True))

    deleted: list[bool] = []

    class _ClosedDialog:
        def __init__(self, *args, **kwargs) -> None:
            self.changes_saved = changed

        def exec(self) -> int:
            return 0

        def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
            deleted.append(True)

    monkeypatch.setattr(main_window_module, "CastepSetupDialog", _ClosedDialog)
    window.statusBar().showMessage("before")

    window._keyword_catalog_guard.status_button.click()

    assert refreshed == [True]
    assert deleted == [True]
    assert window.statusBar().currentMessage() == ("CASTEP setup saved" if changed else "before")
    window.close()


def test_castep_setup_saves_without_ok_and_reports_it(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path typed into the real dialog is saved on close, and nothing says 'keywords JSON'."""

    window = MainWindow()
    seen: list[object] = []

    def close_after_typing(dialog) -> int:
        seen.append(dialog)
        dialog._executable_edit.setText("/opt/castep/bin/castep")
        dialog.reject()
        return 0

    monkeypatch.setattr(main_window_module.CastepSetupDialog, "exec", close_after_typing)

    window._open_castep_setup_dialog()

    assert len(seen) == 1
    assert window._settings.value("castep/executable_path", "", str) == "/opt/castep/bin/castep"
    assert window.statusBar().currentMessage() == "CASTEP setup saved"
    window.close()


def test_startup_prompt_delegates_to_the_guard(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow()
    prompted: list[bool] = []
    monkeypatch.setattr(
        window._keyword_catalog_guard, "prompt_at_startup_if_needed", lambda: prompted.append(True)
    )

    window.prompt_for_keyword_catalog_if_needed()

    assert prompted == [True]
    window.close()


@pytest.mark.parametrize("allowed", [False, True])
def test_local_submission_respects_the_catalog_warning(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: bool,
) -> None:
    window, job = _window_with_job(tmp_path)
    monkeypatch.setattr(
        jobs_controller_module,
        "load_castep_setup",
        lambda _settings: CastepSetup(executable_path="/usr/bin/castep"),
    )
    monkeypatch.setattr(window._keyword_catalog_guard, "confirm_submission", lambda: allowed)
    dialogs: list[bool] = []

    class _Dialog:
        DialogCode = SimpleNamespace(Accepted=1)

        def __init__(self, **_kwargs) -> None:
            dialogs.append(True)

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _Dialog)

    window._jobs.submit_jobs_locally([job])

    # Declining the warning stops before the submission dialog; accepting it
    # carries on exactly as before.
    assert dialogs == ([True] if allowed else [])
    assert job.status == JobStatus.DEFINED
    window.close()


@pytest.mark.parametrize("allowed", [False, True])
def test_cluster_submission_respects_the_catalog_warning(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: bool,
) -> None:
    window, job = _window_with_job(tmp_path)
    monkeypatch.setattr(window._keyword_catalog_guard, "confirm_submission", lambda: allowed)
    dialogs: list[bool] = []

    class _Dialog:
        DialogCode = SimpleNamespace(Accepted=1)

        def __init__(self, **_kwargs) -> None:
            dialogs.append(True)

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(jobs_controller_module, "ClusterSubmissionDialog", _Dialog)

    window._jobs.submit_jobs_on_cluster([job])

    assert dialogs == ([True] if allowed else [])
    assert job.status == JobStatus.DEFINED
    window.close()
