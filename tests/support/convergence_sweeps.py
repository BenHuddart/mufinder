"""A convergence sweep that has run, on a standalone page or in a ``MainWindow``.

:func:`finish_sweep` configures a sweep through its page, as the Run buttons do,
and binds a completed job with a total energy, a maximum force and a maximum
stress to each sweep value, so the page shows finished rows. :func:`click_remove`
presses a row's ``x`` and :func:`run_row` runs one row and returns its
``.param``. :func:`save_supercell` saves a supercell for a page's stage and
:func:`change_host` makes another structure the host.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton, QVBoxLayout

from mufinder.app import workflow_table_utils
from mufinder.app.convergence_examiner import ConvergenceExaminerDialog
from mufinder.app.convergence_widget import CutoffConvergenceWidget
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.main_window import MainWindow
from mufinder.app.convergence_pages import bind_sweep_page
from mufinder.domain.text import folder_outcome_status
from mufinder.services.job_file_cleanup import JobFileCleanup
from mufinder.services.job_results import (
    max_force_for_job,
    total_energy_for_job,
)
from mufinder.services.project_service import ProjectDocument
from tests.support.controllers import RecordingBackend, RecordingSweepWindow, make_context
from tests.support.jobs_controller import StandaloneJobsHarness, standalone_jobs_controller
from mufinder.app.sweep_convergence_widget import SweepConvergenceWidget
from mufinder.app.workflow_controllers import job_folder, job_seed
from mufinder.app.workflow_controllers.sweep_convergence import SweepConvergenceController
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationRun, Job, Result, Structure
from mufinder.services.job_paths import definition_output_directory
from mufinder.services.source_candidates import quantum_seed_name_for_key

from tests.support.main_window import fake_local_submission, project_with_host
from tests.support.structures import host_structure


@dataclass(frozen=True)
class SweepPage:
    """One sweep page: its widget, its controller and the sweep values a test uses.

    ``finished`` are the values :func:`finish_sweep` runs, in the sweep's
    order; ``extra`` and ``another`` are two values above them, in the order a
    user would add them; ``below`` comes before every finished value and
    ``between`` between the first two. ``client`` is the
    :class:`~tests.support.controllers.RecordingSweepWindow` when built via
    :func:`standalone_sweep`, else ``None``.
    """

    kind: str
    view: SweepConvergenceWidget
    controller: SweepConvergenceController
    remove_signal: str
    finished: tuple[Any, ...]
    extra: Any
    another: Any
    below: Any
    between: Any
    client: Any = None
    statuses: list[str] | None = None
    infos: list[tuple[str, str]] | None = None
    persisted: list[str] | None = None
    local_backend: RecordingBackend | None = None
    cluster_backend: RecordingBackend | None = None
    _reopen_fn: Callable[[], None] | None = None

    @property
    def document(self) -> ProjectDocument:
        document = self.controller._context.document()
        assert document is not None, "a sweep needs an open project"
        return document

    @property
    def service(self):
        return self.controller._context.project_service

    def reopen(self) -> None:
        """Save the standalone project and reload it into this sweep page."""
        assert self._reopen_fn is not None, "reopen() is only available on standalone_sweep pages"
        self._reopen_fn()


def sweep_page(window: MainWindow, kind: str) -> SweepPage:
    """Return the ``"cutoff"`` or ``"kpoint"`` sweep page of ``window``."""

    if kind == "cutoff":
        return _page(kind, window._convergence_view, window._convergence_controller)
    return _page(kind, window._kpoint_convergence_view, window._kpoint_convergence_controller)


def standalone_sweep(
    tmp_path: Path,
    kind: str,
    *,
    client: Any = None,
    persist_saves: bool = False,
    real_examiner: bool = False,
    real_warnings: bool = False,
) -> SweepPage:
    """Build one real controller and page, recording requests to the surrounding window."""
    service, document, _host = project_with_host(tmp_path, "Sweep", host=host_structure())
    doc_box: list[ProjectDocument] = [document]
    client = client if client is not None else RecordingSweepWindow()
    statuses: list[str] = []
    infos: list[tuple[str, str]] = []
    persisted: list[str] = []
    local_backend = RecordingBackend()
    cluster_backend = RecordingBackend()
    controllers: list[SweepConvergenceController] = []

    def _doc() -> ProjectDocument:
        return doc_box[0]

    def _job_output_dir(job: Job) -> Path | None:
        return job_folder(
            controllers,
            _doc(),
            job,
            quantum_seed_name=quantum_seed_name_for_key,
        )

    def _job_seed_name(job: Job) -> str:
        return job_seed(controllers, job, _job_output_dir)

    def _persist_ui_state(*, failure_message: str) -> bool | None:
        persisted.append(failure_message)
        if not persist_saves:
            return None
        try:
            service.save_project(_doc())
        except (OSError, ValueError):
            statuses.append(failure_message)
            return False
        return None

    context = make_context(
        window=client,
        document=document,
        project_service=service,
        local_backend=local_backend,
        cluster_backend=cluster_backend,
        infos=infos,
        statuses=statuses,
        persisted=persisted,
        definition_output_directory=lambda definition: definition_output_directory(
            _doc(), definition
        ),
        job_output_directory=_job_output_dir,
        job_seed_name=_job_seed_name,
        total_energy_for_job=lambda job_id: total_energy_for_job(_doc(), job_id),
        max_force_for_job=lambda job_id: max_force_for_job(_doc(), job_id),
    )

    def _report_cleanup_outcome(done: str, outcome: Any) -> None:
        client.report_cleanup_outcome(done, outcome)
        statuses.append(
            folder_outcome_status(
                done,
                deleted=len(outcome.deleted),
                archived=len(outcome.archived),
                kept=len(outcome.kept_folders),
            )
        )

    view = CutoffConvergenceWidget() if kind == "cutoff" else KPointConvergenceWidget()
    context = replace(
        context,
        document=_doc,
        persist_ui_state=_persist_ui_state,
        report_cleanup_outcome=_report_cleanup_outcome,
        job_file_cleanup=JobFileCleanup(
            document_getter=_doc,
            job_output_directory=_job_output_dir,
            job_seed_name=_job_seed_name,
        ),
        show_warning=(
            (lambda title, text: QMessageBox.warning(view, title, text))
            if real_warnings
            else context.show_warning
        ),
    )
    deps = client.deps()
    if real_examiner:

        def _real_examiner(points, *, on_adopted, on_state_changed, **options):
            dialog = ConvergenceExaminerDialog(points, parent=view, **options)
            dialog.default_adopted.connect(on_adopted)
            dialog.state_changed.connect(on_state_changed)
            dialog.exec()
            return dialog.state_snapshot()

        deps["run_examiner"] = _real_examiner

    controller = bind_sweep_page(view, context, shutting_down=lambda: False, **deps)
    controllers.append(controller)
    controller.restore_view()
    controller.refresh_simulation_cell()
    controller.refresh_view()

    def _reopen() -> None:
        current = _doc()
        service.save_project(current)
        doc_box[0] = service.load_project(current.project_root)
        controller.restore_view()
        controller.refresh_simulation_cell()
        controller.refresh_view()

    return _page(
        kind,
        view,
        controller,
        client=client,
        statuses=statuses,
        infos=infos,
        persisted=persisted,
        local_backend=local_backend,
        cluster_backend=cluster_backend,
        reopen_fn=_reopen,
    )


def standalone_sweep_harness(tmp_path: Path, kind: str) -> tuple[StandaloneJobsHarness, SweepPage]:
    """Mount one real convergence sweep page inside a :class:`StandaloneJobsHarness`.

    Provides real ``JobsController`` file-disposition prompts, ``JobFileCleanup``,
    autosave status reporting, and a focusable host widget for keyboard tests,
    without building ``MainWindow``.
    """

    harness = standalone_jobs_controller(tmp_path, name="Sweep")
    document = harness.document
    assert document is not None
    host = host_structure()
    harness.service.add_structure(document, host)
    document.project.host_structure_id = host.id
    client = RecordingSweepWindow()
    view = CutoffConvergenceWidget() if kind == "cutoff" else KPointConvergenceWidget()
    layout = QVBoxLayout(harness)
    layout.addWidget(view)
    ctx = harness.workflow_context()
    controller = bind_sweep_page(view, ctx, shutting_down=lambda: False, **client.deps())
    harness._workflow_controllers.append(controller)
    controller.restore_view()
    controller.refresh_simulation_cell()
    controller.refresh_view()
    return harness, _page(kind, view, controller, client=client)


def _page(
    kind: str,
    view: SweepConvergenceWidget,
    controller: SweepConvergenceController,
    *,
    client: Any = None,
    statuses: list[str] | None = None,
    infos: list[tuple[str, str]] | None = None,
    persisted: list[str] | None = None,
    local_backend: RecordingBackend | None = None,
    cluster_backend: RecordingBackend | None = None,
    reopen_fn: Callable[[], None] | None = None,
) -> SweepPage:
    if kind == "cutoff":
        return SweepPage(
            kind=kind,
            view=view,
            controller=controller,
            remove_signal="remove_cutoff_requested",
            finished=(300.0, 400.0, 500.0),
            extra=600.0,
            another=650.0,
            below=200.0,
            between=350.0,
            client=client,
            statuses=statuses,
            infos=infos,
            persisted=persisted,
            local_backend=local_backend,
            cluster_backend=cluster_backend,
            _reopen_fn=reopen_fn,
        )
    if kind == "kpoint":
        return SweepPage(
            kind=kind,
            view=view,
            controller=controller,
            remove_signal="remove_grid_requested",
            finished=((2, 2, 2), (3, 3, 3), (4, 4, 4)),
            extra=(5, 5, 5),
            another=(6, 6, 6),
            below=(1, 1, 1),
            # 12 k-points, between 2 x 2 x 2 (8) and 3 x 3 x 3 (27).
            between=(3, 2, 2),
            client=client,
            statuses=statuses,
            infos=infos,
            persisted=persisted,
            local_backend=local_backend,
            cluster_backend=cluster_backend,
            _reopen_fn=reopen_fn,
        )
    raise ValueError(f"Unknown sweep page {kind!r}")


def finish_sweep(
    page: SweepPage,
    *,
    keys: Sequence[Any] | None = None,
    name_prefix: str = "sweep",
    row_parameters: Mapping[Any, Mapping[str, Any]] | None = None,
) -> dict[Any, Job]:
    """Run ``keys`` (default ``page.finished``) on ``page``; return each value's job.

    The page lists ``keys``, its configuration is stored through the page's
    configure signal, and each value gets a completed job with results bound in
    the active definition's job mapping. ``row_parameters`` gives rows their own
    values over the page's defaults, as a row's Configure does, so they run with
    them. The project must be open with a host.
    """

    document = page.document
    keys = tuple(page.finished if keys is None else keys)
    view, controller = page.view, page.controller
    view.set_form_state(
        {
            "name_prefix": name_prefix,
            controller.keys_state_field: [view._CODEC.to_state(key) for key in keys],
            controller.rows_state_field: [
                {
                    controller.row_key_field: view._CODEC.to_state(key),
                    "params": {**view._default_params, **own},
                    "added_advanced": sorted(set(own) - set(view._default_params)),
                }
                for key, own in (row_parameters or {}).items()
            ],
        }
    )
    config = view.build_config()
    assert config is not None
    view.configure_requested.emit(config)
    definition = controller.active_definition()
    assert definition is not None

    mapping = definition.parameters.setdefault(controller.mapping_name, {})
    jobs: dict[Any, Job] = {}
    for index, key in enumerate(keys):
        job = controller._context.project_service.add_job(
            document,
            label=controller.job_name(name_prefix, key),
            workflow_stage=controller.stage,
            calc_type=controller.job_calc_type,
        )
        job.status = JobStatus.COMPLETED
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, run_index=1)
        result = Result(
            calculation_run_id=run.id,
            result_type="castep_singlepoint",
            data={
                "total_energy": -100.0 - 0.1 / (index + 1),
                "max_force": 0.2 / (index + 1),
                "max_stress": 0.5 / (index + 1),
            },
        )
        run.result_id = result.id
        document.runs[run.id] = run
        document.results[result.id] = result
        mapping[controller.mapping_key(key)] = str(job.id)
        jobs[key] = job
    controller.refresh_view()
    return jobs


def click_remove(page: SweepPage, key: Any) -> None:
    """Click the ``x`` of the row holding ``key``; the autouse confirmation fixture accepts."""

    view = page.view
    view._table.clearSelection()
    (row,) = view._rows_for_keys((key,))
    view._table.cellWidget(row, view._REMOVE_COLUMN).click()


def run_row(
    window: MainWindow, page: SweepPage, key: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Job, str]:
    """Run the row holding ``key`` with Run Selected Locally; return its job and ``.param``.

    The local runner is faked by :func:`~tests.support.main_window.fake_local_submission`.
    """

    submitted = fake_local_submission(window, monkeypatch)
    assert window.show_page(f"convergence_{page.kind}")
    view = page.view
    assert view.select_rows_for_keys((key,))
    (run,) = [
        button
        for button in view.findChildren(QPushButton)
        if button.text() == workflow_table_utils.RUN_SELECTED_LOCAL_TEXT
    ]
    run.click()
    ((job,),) = submitted
    folder = window._job_output_directory(job)
    assert folder is not None
    return job, (folder / f"{job.label}.param").read_text()


def save_supercell(target: MainWindow | SweepPage, page: SweepPage | None = None) -> Structure:
    """Save a 2 x 1 x 1 supercell of the host for ``page``'s stage and return it.

    Accepts either ``save_supercell(page)`` (works on both standalone and
    main-window pages) or ``save_supercell(window, page)``.
    """

    resolved_page = target if isinstance(target, SweepPage) else page
    assert resolved_page is not None
    document = resolved_page.document
    assert document.project.host_structure_id is not None
    asset = resolved_page.service.create_workflow_supercell_asset(
        document,
        workflow_stage=resolved_page.controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )
    if isinstance(target, SweepPage):
        resolved_page.controller.refresh_simulation_cell()
    return asset


def change_host(target: MainWindow | SweepPage) -> Structure:
    """Make a new structure, of the same lattice, the project's host, and return it.

    Accepts either a :class:`SweepPage` (refreshes its controller's simulation
    cell) or a :class:`MainWindow` (refreshes every supercell selector).
    """

    if isinstance(target, SweepPage):
        document = target.document
        host = host_structure(label="Second host")
        target.service.add_structure(document, host)
        document.project.host_structure_id = host.id
        target.controller.refresh_simulation_cell()
        return host
    document = target._document
    assert document is not None
    host = host_structure(label="Second host")
    target._project_service.add_structure(document, host)
    document.project.host_structure_id = host.id
    target._refresh_all_supercell_options()
    return host
