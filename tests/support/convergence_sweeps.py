"""A convergence sweep that has run, on a standalone page or in a ``MainWindow``.

:func:`finish_sweep` configures a sweep through its page, as the Run buttons do,
and binds a completed job with a total energy, a maximum force and a maximum
stress to each sweep value, so the page shows finished rows. :func:`click_remove`
presses a row's ``x`` and :func:`run_row` runs one row and returns its
``.param``. :func:`save_supercell` saves a supercell for a page's stage and
:func:`change_host` makes another structure the host.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QPushButton

from mufinder.app import workflow_table_utils
from mufinder.app.convergence_widget import CutoffConvergenceWidget
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.main_window import MainWindow
from mufinder.app.convergence_pages import bind_sweep_page
from mufinder.services.job_results import (
    max_force_for_job,
    total_energy_for_job,
)
from mufinder.services.project_service import ProjectDocument
from tests.support.controllers import RecordingSweepWindow, make_context
from mufinder.app.sweep_convergence_widget import SweepConvergenceWidget
from mufinder.app.workflow_controllers.sweep_convergence import SweepConvergenceController
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationRun, Job, Result, Structure

from tests.support.main_window import fake_local_submission, project_with_host
from tests.support.structures import host_structure


@dataclass(frozen=True)
class SweepPage:
    """One sweep page: its widget, its controller and the sweep values a test uses.

    ``finished`` are the values :func:`finish_sweep` runs, in the sweep's
    order; ``extra`` and ``another`` are two values above them, in the order a
    user would add them; ``below`` comes before every finished value and
    ``between`` between the first two.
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

    @property
    def document(self) -> ProjectDocument:
        document = self.controller._context.document()
        assert document is not None, "a sweep needs an open project"
        return document


def sweep_page(window: MainWindow, kind: str) -> SweepPage:
    """Return the ``"cutoff"`` or ``"kpoint"`` sweep page of ``window``."""

    if kind == "cutoff":
        return _page(kind, window._convergence_view, window._convergence_controller)
    return _page(kind, window._kpoint_convergence_view, window._kpoint_convergence_controller)


def standalone_sweep(tmp_path: Path, kind: str) -> SweepPage:
    """Build one real controller and page, recording requests to the surrounding window."""
    service, document, _host = project_with_host(tmp_path, "Sweep", host=host_structure())
    client = RecordingSweepWindow()
    context = make_context(
        window=client,
        document=document,
        project_service=service,
        total_energy_for_job=partial(total_energy_for_job, document),
        max_force_for_job=partial(max_force_for_job, document),
    )
    view = CutoffConvergenceWidget() if kind == "cutoff" else KPointConvergenceWidget()
    controller = bind_sweep_page(view, context, shutting_down=lambda: False, **client.deps())
    controller.restore_view()
    controller.refresh_simulation_cell()
    controller.refresh_view()
    return _page(kind, view, controller)


def _page(
    kind: str, view: SweepConvergenceWidget, controller: SweepConvergenceController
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


def save_supercell(window: MainWindow, page: SweepPage) -> Structure:
    """Save a 2 x 1 x 1 supercell of the host for ``page``'s stage and return it."""

    document = window._document
    assert document is not None and document.project.host_structure_id is not None
    return window._project_service.create_workflow_supercell_asset(
        document,
        workflow_stage=page.controller.stage,
        host_structure_id=document.project.host_structure_id,
        matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        reuse_existing=False,
    )


def change_host(window: MainWindow) -> Structure:
    """Make a new structure, of the same lattice, the project's host, and return it."""

    document = window._document
    assert document is not None
    host = host_structure(label="Second host")
    window._project_service.add_structure(document, host)
    document.project.host_structure_id = host.id
    window._refresh_all_supercell_options()
    return host
