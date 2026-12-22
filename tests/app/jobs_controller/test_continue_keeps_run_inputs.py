"""A continued relaxation keeps the inputs its run used.

Through the real ``Continue relaxation…`` dialog and through ``Run`` or the Job
Dashboard's ``Resubmit…`` answered ``Continue``: an untouched continuation
writes the job's own ``.cell`` and ``.param`` again, whatever the project's
defaults are now; only an edit in the dialog, or a setting the row itself
stores, changes what is written. Changes outside MuFinder's continuation
policy require a fresh run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sys

import pytest

from PySide6.QtWidgets import QDialog, QDialogButtonBox

import mufinder.app.jobs_controller as jobs_controller_module
import mufinder.app.workflow_row_widget as workflow_row_widget_module
import mufinder.app.workflow_table_utils as workflow_table_utils
from mufinder.app.eliding_label import ZERO_WIDTH_SPACE
from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
from mufinder.app.relaxation_types import (
    MuonRelaxationConfig,
    MuonRelaxationRow,
    PristineRelaxationConfig,
    PristineRelaxationRow,
)
from mufinder.app.relaxation_widget import PristineRelaxationWidget
from mufinder.app.workflow_controllers.muon_relaxation import MuonRelaxationController
from mufinder.app.workflow_controllers.pristine_relaxation import PristineRelaxationController
from mufinder.app.workflow_dialogs import RowParameterResult
from mufinder.app.workflow_config_codecs import (
    deserialize_muon_relaxation_config,
    serialize_muon_relaxation_config,
    serialize_pristine_relaxation_config,
)
from mufinder.app.workflow_parameters import structure_species_options
from mufinder.castep_io.input_diff import JobInputTexts, diff_job_inputs, read_job_inputs
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.charge_states import muon_relaxation_calc_type
from mufinder.domain.text import quote_control
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, MuonSite, Structure, utc_now
from mufinder.services.job_monitoring import CANCEL_NOT_SENT_SOURCE
from mufinder.services.cluster_runner import CheckpointProbeResult
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import job_charge_states
from mufinder.app.workflow_submission import job_confirmation_label, job_display_label
from tests.support.controllers import stub_muon_deps, stub_relaxation_deps
from tests.support.jobs_controller import StandaloneJobsHarness, standalone_jobs_controller
from tests.support.main_window import fake_local_submission
from tests.support.qt import record_warnings

_SUPERCELL_2X2X2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
_CHARGE_PREFIX = {"positive_muon": "positivemuon", "muonium": "muonium"}


@dataclass
class _Ran:
    """One relaxation row whose job ran and ended with a checkpoint."""

    window: StandaloneJobsHarness
    service: ProjectService
    doc: object
    workflow: str
    key: str
    job: Job
    job_dir: Path
    seed: str

    def inputs(self) -> JobInputTexts:
        inputs = read_job_inputs(self.job_dir, self.seed)
        assert inputs is not None
        return inputs

    def stored(self) -> tuple[dict[str, object], tuple[str, ...]]:
        settings = self.controller().row_settings(self.key)
        assert settings is not None
        return settings

    def controller(self):
        if self.workflow == "pristine":
            return self.window._pristine_relaxation_controller
        return self.window._muon_relaxation_controller


def _host() -> Structure:
    return Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def _adopt_defaults(
    window: StandaloneJobsHarness, service: ProjectService, doc, cutoff: float, grid
) -> None:
    host = doc.structures[doc.project.host_structure_id]
    service.set_recommended_cutoff(doc, cutoff, cell_id=str(host.id))
    service.set_recommended_kpoint_grid(
        doc, grid, lattice_vectors=host.lattice_vectors, cell_id=str(host.id)
    )
    window._refresh_ui_after_project_change()  # type: ignore[attr-defined]


def _end_with_checkpoint(service: ProjectService, job: Job, job_dir: Path, seed: str) -> None:
    service.submit_job(job)
    service.end_job(job, EndReason.WALLTIME, "walltime reached")
    (job_dir / f"{seed}.castep").write_text("previous run\n", encoding="utf-8")
    (job_dir / f"{seed}.check").write_bytes(b"checkpoint")


def _make_continue_harness(
    tmp_path: Path, workflow: str
) -> tuple[StandaloneJobsHarness, ProjectService, object]:
    """Build a standalone ``JobsController`` harness wired with one relaxation page+controller."""

    harness = standalone_jobs_controller(tmp_path, name=workflow)
    service = harness.service
    doc = harness.document
    assert doc is not None
    ctx = harness.workflow_context()
    if workflow == "pristine":
        view = PristineRelaxationWidget()
        controller = PristineRelaxationController(
            view=view, context=ctx, deps=stub_relaxation_deps()
        )
        harness._pristine_relaxation_view = view  # type: ignore[attr-defined]
        harness._pristine_relaxation_controller = controller  # type: ignore[attr-defined]
        harness._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY = (  # type: ignore[attr-defined]
            PristineRelaxationController.active_key
        )
    else:
        view = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            view=view,
            context=ctx,
            deps=stub_muon_deps(dialog_parent=lambda: harness),
        )
        harness._muon_relaxation_view = view  # type: ignore[attr-defined]
        harness._muon_relaxation_controller = controller  # type: ignore[attr-defined]
        harness._ACTIVE_MUON_RELAXATION_DEFINITION_KEY = (  # type: ignore[attr-defined]
            MuonRelaxationController.active_key
        )
    view.set_row_remover(controller)
    view.configure_requested.connect(controller.configure)
    view.form_state_changed.connect(controller.store_form_state)
    view.submit_local_requested.connect(lambda keys: controller.submit(list(keys), target="local"))
    view.submit_cluster_requested.connect(
        lambda keys: controller.submit(list(keys), target="cluster")
    )
    harness._workflow_controllers.append(controller)

    def _refresh_ui_after_project_change() -> None:
        current = harness._document
        if current is None:
            return
        structure = service.active_host_structure(current)
        view.set_parameter_species_options(structure_species_options(structure))
        view.set_host_lattice(
            None if structure is None else [list(row) for row in structure.lattice_vectors]
        )
        if hasattr(view, "set_host_structure"):
            view.set_host_structure(structure)
        project = current.project
        view.set_project_defaults(
            cutoff_energy=project.recommended_cutoff_energy,
            kpoint_grid=project.recommended_kpoint_grid,
            kpoint_reference_lattice=project.recommended_kpoint_lattice,
            xc_functional=project.recommended_xc_functional,
        )
        view.set_form_state(current.ui_state.get(controller.form_state_key, {}))
        controller.refresh_view()
        harness._refresh_jobs_table()

    harness._refresh_ui_after_project_change = _refresh_ui_after_project_change  # type: ignore[attr-defined]
    return harness, service, doc


def _run_rows(
    tmp_path: Path,
    workflow: str,
    *,
    parameter_values: dict[str, object] | None = None,
    added_advanced: tuple[str, ...] = (),
    defaults: tuple[float, tuple[int, int, int]] | None = None,
) -> dict[str, _Ran]:
    """Build a project, write each row's inputs as its first run did, and end the run.

    ``workflow`` is ``pristine`` (one row) or ``muon`` (one site as a positive
    muon and as muonium, in a 2x2x2 supercell). ``defaults`` adopts a cutoff and
    a k-point grid on the project before the run; without it nothing is adopted.
    """

    values = dict(parameter_values or {})
    window, service, doc = _make_continue_harness(tmp_path, workflow)
    host = _host()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    if defaults is not None:
        _adopt_defaults(window, service, doc, *defaults)

    ran: dict[str, _Ran] = {}
    if workflow == "pristine":
        row = PristineRelaxationRow(
            label="row_1", parameter_values=values, added_advanced=added_advanced
        )
        output_root = doc.project_root / "files" / "pristine_relaxation"
        config = PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        definition = service.register_pristine_relaxation_definition(
            doc,
            input_structure_id=host.id,
            parameters=serialize_pristine_relaxation_config(config),
            output_directory=output_root,
        )
        job = service.add_job(
            doc,
            label="pristine_relax_row_1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        definition.parameters["job_ids_by_label"] = {"row_1": str(job.id)}
        doc.ui_state[window._ACTIVE_PRISTINE_RELAXATION_DEFINITION_KEY] = str(definition.id)
        doc.ui_state["pristine_relaxation_form"] = {
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row_1",
                    "fix_all_cell": False,
                    "params": serialize_pristine_relaxation_config(config)["rows"][0][
                        "parameter_values"
                    ],
                    "added_advanced": list(added_advanced),
                }
            ],
        }
        window._refresh_ui_after_project_change()
        assert window._pristine_relaxation_controller.materialize(["row_1"]) == [job]
        job_dir = output_root / job.label
        _end_with_checkpoint(service, job, job_dir, job.label)
        ran["row_1"] = _Ran(window, service, doc, workflow, "row_1", job, job_dir, job.label)
    else:
        site = MuonSite(
            label="Site 1",
            initial_fractional_position=[0.1, 0.2, 0.3],
            status="staged",
            source_structure_id=host.id,
        )
        doc.sites[site.id] = site
        rows = tuple(
            MuonRelaxationRow(
                site_id=site.id,
                label="Site 1",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state=charge_state,
                supercell_matrix=_SUPERCELL_2X2X2,
                # A muonium row always stores its spin polarisation, as the page does.
                parameter_values=(
                    {**values, "spin_polarized": True}
                    if charge_state == "muonium"
                    else dict(values)
                ),
                added_advanced=added_advanced,
            )
            for charge_state in ("positive_muon", "muonium")
        )
        output_root = doc.project_root / "files" / "muon_relaxation"
        config = MuonRelaxationConfig(rows=rows)
        definition = service.register_muon_relaxation_definition(
            doc,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(config),
            output_directory=output_root,
        )
        jobs = {}
        for row in rows:
            key = f"{_CHARGE_PREFIX[row.charge_state]}:Site 1"
            jobs[key] = service.add_job(
                doc,
                label="Site 1",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=muon_relaxation_calc_type(row.charge_state),
            )
        definition.parameters["job_ids_by_label"] = {key: str(job.id) for key, job in jobs.items()}
        doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
        form = serialize_muon_relaxation_config(config)
        # The page's form names a row's position as the page does.
        for row_state in form["rows"]:
            row_state["fractional_position"] = row_state["initial_fractional_position"]
        doc.ui_state["muon_relaxation_form"] = form
        window._refresh_ui_after_project_change()
        materialized = window._muon_relaxation_controller.materialize(list(jobs))
        assert {job.id for job in materialized} == {job.id for job in jobs.values()}
        for key, job in jobs.items():
            seed = definition.parameters["job_seed_names_by_label"][key]
            job_dir = output_root / key.split(":")[0] / seed
            _end_with_checkpoint(service, job, job_dir, seed)
            ran[key] = _Ran(window, service, doc, workflow, key, job, job_dir, seed)
    window._refresh_ui_after_project_change()
    return ran


def _continue_through_dialog(
    monkeypatch: pytest.MonkeyPatch,
    ran: _Ran,
    edit: Callable[[object], None] = lambda _dialog: None,
    *,
    accept: bool = True,
) -> dict[str, object]:
    """Open the real ``Continue relaxation…`` dialog, apply ``edit``, and accept it.

    Returns the table's rows and what the dialog showed. Submission is recorded,
    not run, so the files on disk are exactly what continuing wrote.
    """

    seen: dict[str, object] = {"submitted": []}

    def exec_dialog(dialog) -> int:
        edit(dialog)
        table = dialog._diff_table
        seen["table"] = (
            []
            if table.isHidden()
            else [
                tuple(table.item(row, column).text() for column in range(table.columnCount()))
                for row in range(table.rowCount())
            ]
        )
        seen["label"] = dialog._diff_no_changes_label.text()
        seen["dialog"] = dialog
        seen["values"] = dict(dialog.collect_values())
        continue_button = dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        )
        seen["can_continue"] = continue_button.isEnabled()
        seen["blocked"] = (
            ""
            if dialog._blocked_label.isHidden()
            else dialog._blocked_label.text().replace(ZERO_WIDTH_SPACE, "")
        )
        return (
            QDialog.DialogCode.Accepted
            if accept and continue_button.isEnabled()
            else QDialog.DialogCode.Rejected
        )

    monkeypatch.setattr(jobs_controller_module.ContinueRelaxationDialog, "exec", exec_dialog)
    monkeypatch.setattr(
        ran.window._jobs,
        "submit_jobs_locally",
        lambda jobs, **_kwargs: seen["submitted"].append(list(jobs)),
    )
    stage = (
        WorkflowStage.PRISTINE_RELAXATION
        if ran.workflow == "pristine"
        else WorkflowStage.MUON_RELAXATION
    )
    ran.window._jobs.on_continue_relaxation_requested(stage, ran.key)
    return seen


def _continue_through_run(monkeypatch: pytest.MonkeyPatch, ran: _Ran, entry: str) -> list:
    """Run the ended row again from the row (``Run``) or the dashboard, answering ``Continue``."""

    asked: list[dict[str, object]] = []

    def answer(_parent, _title, _text, _choices, **kwargs) -> str:
        asked.append(kwargs)
        return "continue"

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)
    submitted = fake_local_submission(ran.window, monkeypatch)
    rebuilt: list[object] = []
    render_row_inputs = ran.controller().render_row_inputs
    monkeypatch.setattr(
        ran.controller(),
        "render_row_inputs",
        lambda *args, **kwargs: rebuilt.append(args[0]) or render_row_inputs(*args, **kwargs),
    )
    if entry == "row":
        ran.controller().submit([ran.key], target="local")
    else:
        ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])
    (question,) = asked
    # The comparison uses the inputs the submission planned rather than
    # expanding the whole configuration again for each job.
    assert rebuilt == []
    # A continuation with only permitted changes asks the ordinary question.
    assert question["default"] == "continue"
    assert "cannot continue" not in str(question["detail"])
    return submitted


def _page(ran: _Ran):
    if ran.workflow == "pristine":
        return ran.window._pristine_relaxation_view
    return ran.window._muon_relaxation_view


def _configure_on_page(
    monkeypatch: pytest.MonkeyPatch,
    ran: _Ran,
    change: dict[str, object],
    *,
    remove: tuple[str, ...] = (),
    add_advanced: tuple[str, ...] = (),
) -> None:
    """Accept the row's own ``Configure…`` dialog with ``change`` made and ``remove`` removed.

    ``add_advanced`` names advanced parameters ``change`` adds to the row.
    """

    def accept(request, parent=None) -> RowParameterResult:
        return RowParameterResult(
            values=dict(change),
            advanced_names=frozenset(),
            row_values={
                row_id: {
                    name: value
                    for name, value in {**values, **change}.items()
                    if name not in remove
                }
                for row_id, values in request.row_values.items()
            },
            row_advanced={
                row_id: (set(names) | set(add_advanced)) - set(remove)
                for row_id, names in request.row_advanced.items()
            },
        )

    monkeypatch.setattr(workflow_row_widget_module, "run_row_parameter_dialog", accept)
    assert _page(ran).configure_row(ran.key)


def _run_on_page(*rans: _Ran) -> None:
    """Run the rows from their page, as its ``Run`` does with them selected.

    The page first stores its rows' configuration, so an edited row gets a new
    definition, then asks for the rows to run. (A muon page's ``Run`` covers
    the charge state on show; this runs rows of both.)
    """

    page = _page(rans[0])
    keys = [ran.key for ran in rans]
    config = page.submission_config(keys)
    assert config is not None
    page.configure_requested.emit(config)
    page.submit_local_requested.emit(keys)


def _folder_jobs(ran: _Ran) -> list[Job]:
    """Return the jobs whose output folder is ``ran``'s, oldest first."""

    return [
        job for job in ran.doc.jobs.values() if ran.window._job_output_directory(job) == ran.job_dir
    ]


def _names(ran: _Ran) -> tuple[str, str]:
    """How a question names the row's job: badged as its subject, in plain words in its lines.

    A muon relaxation's charge state is named whenever it is known.
    """

    charges = job_charge_states(ran.doc, [ran.job])
    return job_confirmation_label(ran.job, charges), job_display_label(ran.job, charges)


def _changes(before: JobInputTexts, after: JobInputTexts) -> list[tuple[str, str, str]]:
    return [
        (change.file, change.keyword, change.change) for change in diff_job_inputs(before, after)
    ]


def _table_changes(seen: dict[str, object]) -> list[tuple[str, str, str]]:
    files = {".cell": "cell", ".param": "param"}
    return [(files[row[0]], row[1], row[2]) for row in seen["table"]]


_PRISTINE_KEYS = ("row_1",)
_MUON_KEYS = ("positivemuon:Site 1", "muonium:Site 1")
_CUTOFF_AND_SPACING = {
    "cut_off_energy": ValueWithUnit(500.0, "eV"),
    "kpoint_mp_spacing": ValueWithUnit(0.04, "1/ang"),
}


def _case(name: str) -> dict[str, object]:
    """The findings' cases: how the run's row and project were set up."""

    return {
        # a, d, h: nothing adopted, row never configured.
        "nothing-adopted": {},
        # b: cutoff and grid adopted on the project.
        "defaults-adopted": {"defaults": (600.0, (4, 4, 6))},
        # c: explicit cutoff and spacing on the row.
        "cutoff-and-spacing": {"parameter_values": dict(_CUTOFF_AND_SPACING)},
        # e: an advanced parameter added on the row.
        "advanced-added": {
            "parameter_values": {"smearing_width": ValueWithUnit(0.15, "eV")},
            "added_advanced": ("smearing_width",),
        },
    }[name]


_CASES = ("nothing-adopted", "defaults-adopted", "cutoff-and-spacing", "advanced-added")
_WORKFLOWS = [("pristine", key) for key in _PRISTINE_KEYS] + [("muon", key) for key in _MUON_KEYS]


def _choose_cutoff(dialog) -> None:
    row = dialog._rows["cut_off_energy"]
    row.radio.setChecked(True)
    row.editor.set_value(ValueWithUnit(700.0, "eV"))


def _set_max_iterations(dialog) -> None:
    dialog._rows["geom_max_iter"].editor.set_value(250)


def _choose_spacing(dialog) -> None:
    row = dialog._rows["kpoint_mp_spacing"]
    row.radio.setChecked(True)
    row.editor.set_value(ValueWithUnit(0.05, "1/ang"))


def _edit_on_page(monkeypatch: pytest.MonkeyPatch, ran: _Ran, field: str) -> None:
    """Change one of the row's own fields on its page, and do not run it.

    ``fix-cell`` ticks a pristine row's ``Fix cell``; ``supercell`` sets a 3x3x3
    supercell; ``constraint`` fixes the muon with the row's ``Configure…``.
    """

    page = _page(ran)
    row_id = page._row_id_for_key(ran.key)
    if field == "fix-cell":
        page._table.cellWidget(0, page._FIX_CELL_COLUMN).setChecked(True)
    elif field == "supercell":
        page.set_row_supercell(row_id, ((3, 0, 0), (0, 3, 0), (0, 0, 3)))
    else:
        assert field == "constraint"

        def accept(request, parent=None) -> RowParameterResult:
            return RowParameterResult(
                values={},
                advanced_names=frozenset(),
                row_values=dict(request.row_values),
                row_advanced=dict(request.row_advanced),
                extras="fixed",
            )

        monkeypatch.setattr(workflow_row_widget_module, "run_row_parameter_dialog", accept)
        assert page.configure_row(ran.key)


_GEOMETRY = "lattice, atomic positions and initial spins"


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        jobs_controller_module,
        "show_detailed_warning",
        lambda _parent, title, text, *_args, **_kwargs: warnings.append((title, text)),
    )
    return warnings


def _capture_start_again(
    monkeypatch: pytest.MonkeyPatch, answer: bool
) -> list[tuple[tuple, dict[str, object]]]:
    asked: list[tuple[tuple, dict[str, object]]] = []

    def confirm(_parent, *prompt, **kwargs) -> bool:
        asked.append((prompt, kwargs))
        return answer

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", confirm)
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_choice",
        lambda *_a, **_k: pytest.fail("a job that cannot continue is not offered Continue"),
    )
    return asked


def _capture_warnings_shown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []
    monkeypatch.setattr(
        jobs_controller_module,
        "show_detailed_warning",
        lambda _parent, title, *_args, **_kwargs: shown.append(title),
    )
    return shown


_EDITS = {
    # A change outside the allowed list.
    "cutoff": ({}, {"cut_off_energy": ValueWithUnit(700.0, "eV")}, (), "cutoff energy"),
    # Removing a setting requires a fresh run even when changing its value is allowed.
    "smearing-removed": (_case("advanced-added"), {}, ("smearing_width",), "smearing width"),
}


_DEFAULT_EDITS = {
    # Set on the row for the run, then returned to the project default.
    "cutoff-to-default": ({"cut_off_energy": ValueWithUnit(700.0, "eV")}, {}, "cutoff energy"),
    "grid-to-default": ({"kpoint_mp_grid": (5, 5, 5)}, {}, "k-point grid"),
    "spacing-to-default": ({"kpoint_mp_spacing": ValueWithUnit(0.04, "1/ang")}, {}, "k-point grid"),
    "functional-to-default": ({"xc_functional": "PBESOL"}, {}, "functional"),
    # Inherited for the run, then set on the row.
    "cutoff-from-default": ({}, {"cut_off_energy": ValueWithUnit(700.0, "eV")}, "cutoff energy"),
    "functional-from-default": ({}, {"xc_functional": "PBESOL"}, "functional"),
}


def _ran_again_on_a_cluster(ran: _Ran) -> None:
    """The row's job ran again on a cluster, which was sent only its ``.cell`` and ``.param``."""

    ran.job.execution_target = "Cluster A"
    ran.job.remote_directory = "/scratch/pristine_relax_row_1"
    ran.job.submitted_at = utc_now()
    run = CalculationRun(job_id=ran.job.id)
    ran.doc.runs[run.id] = run


def _earlier_job_still_out(job: Job, state: str) -> None:
    """Leave the row's earlier job running, or ended with its cluster still to answer."""

    if state == "active":
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        job.end_reason = None
        return
    job.execution_target = "Cluster A"
    job.remote_directory = "/scratch/pristine_relax_row_1"
    job.submitted_at = utc_now()
    if state == "output-not-retrieved":
        job.end_reason = EndReason.OUTPUT_UNAVAILABLE
    else:
        job.end_reason = EndReason.CANCELLED
        job.last_status_source = CANCEL_NOT_SENT_SOURCE


def _start_again_after(
    ran: _Ran, monkeypatch: pytest.MonkeyPatch, submitted: list, *, asked_once: bool = True
) -> Job:
    """Run the row from its page, answer Start again, and end the job it ran with a checkpoint.

    Without a checkpoint in the folder (``asked_once`` false) nothing is asked.
    """

    asked: list[str] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *_a, **_k: asked.append("start again or cancel") or True,
    )
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_choice",
        lambda *_a, **_k: asked.append("continue or start again") or "start_again",
    )
    _run_on_page(ran)
    assert len(asked) == int(asked_once)
    (job,) = submitted[-1]
    _end_with_checkpoint(ran.service, job, ran.job_dir, ran.seed)
    return job


_RETURNED_EDITS = {
    # Inherited for the first run, set for the second, inherited again.
    "cutoff": (
        {"cut_off_energy": ValueWithUnit(700.0, "eV")},
        ("cut_off_energy",),
        (),
        "cutoff energy",
    ),
    "functional": ({"xc_functional": "PBESOL"}, ("xc_functional",), (), "functional"),
    # Not set for the first run, added for the second, removed again.
    "smearing": (
        {"smearing_width": ValueWithUnit(0.15, "eV")},
        ("smearing_width",),
        ("smearing_width",),
        "smearing width",
    ),
}


class TestContinueDialogUntouched:
    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    @pytest.mark.parametrize("case", _CASES)
    @pytest.mark.parametrize("page", ["lists-the-row", "does-not-list-the-row"])
    def test_an_untouched_continue_dialog_writes_the_runs_inputs_again(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        case: str,
        page: str,
    ) -> None:
        """Byte for byte, whether the row is read from the page or, when it lists none, as stored."""

        ran = _run_rows(tmp_path, workflow, **_case(case))[key]
        before = ran.inputs()
        stored_before = ran.stored()
        if page == "does-not-list-the-row":
            monkeypatch.setattr(_page(ran), "shown_config_row", lambda _key: None)
            monkeypatch.setattr(ran.controller(), "shown_row_settings", lambda _key: None)
        else:
            assert ran.controller().shown_row(key) is not None

        seen = _continue_through_dialog(monkeypatch, ran)

        assert seen["table"] == []
        assert seen["label"] == "No parameter changes."
        assert seen["submitted"] == [[ran.job]]
        after = ran.inputs()
        assert _changes(before, after) == []
        assert after == before
        # The row stores what it stored before.
        assert ran.stored() == stored_before
        # A second untouched Continue still shows no changes.
        ran.job.status = JobStatus.ENDED
        ran.job.end_reason = EndReason.UNKNOWN
        second = _continue_through_dialog(monkeypatch, ran, accept=False)
        assert second["table"] == []
        ran.window.close()

    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    def test_a_continuation_keeps_the_runs_values_after_the_project_defaults_change(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, key: str
    ) -> None:
        """Case f: run with 600 eV and 4 4 6, then the project adopts 900 eV and 7 7 9."""

        ran = _run_rows(tmp_path, workflow, defaults=(600.0, (4, 4, 6)))[key]
        before = ran.inputs()
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))

        seen = _continue_through_dialog(monkeypatch, ran)

        assert seen["table"] == []
        # The editors show the values the run used, not the new defaults.
        assert seen["values"]["cut_off_energy"] == ValueWithUnit(600.0, "eV")
        assert ran.inputs() == before
        ran.window.close()

    @pytest.mark.parametrize(
        ("workflow", "key", "saved"),
        [
            ("pristine", "row_1", False),
            ("muon", "positivemuon:Site 1", True),
        ],
    )
    def test_continue_preview_recovers_from_a_short_iteration_limit(
        self, qapp, tmp_path, monkeypatch, workflow, key, saved
    ) -> None:
        ran = _run_rows(tmp_path, workflow)[key]
        if saved:
            # A saved limit may need correcting after project defaults change.
            assert ran.controller().update_row_parameters(key, {"geom_max_iter": 1})
            _adopt_defaults(ran.window, ran.service, ran.doc, 650.0, (4, 4, 6))
        before = ran.inputs()
        original = ran.stored()
        unexpected = []
        monkeypatch.setattr(sys, "excepthook", lambda _type, exc, _tb: unexpected.append(exc))
        monkeypatch.setattr(
            "mufinder.app.action_errors.report_unexpected_action_error",
            lambda _action, exc, **kwargs: unexpected.append(exc),
        )
        warnings = record_warnings(monkeypatch)

        def edit(dialog):
            editor = dialog._rows["geom_max_iter"].editor
            if not saved:
                editor.set_value(1)
            assert editor.value() == 1
            assert dialog.continuation_inputs() is None
            dialog._accept_if_valid()
            assert dialog.result() != QDialog.DialogCode.Accepted
            editor.set_value(100)

        seen = _continue_through_dialog(monkeypatch, ran, edit, accept=False)
        assert not unexpected
        assert len(warnings) == 1 and "GEOM_MAX_ITER" in warnings[0][1]
        assert seen["can_continue"]
        assert seen["table"] == [(".param", "GEOM_MAX_ITER", "Changed", "300 → 100")]
        assert seen["submitted"] == []
        assert ran.stored() == original
        assert ran.inputs() == before
        assert ran.job.status == JobStatus.ENDED

        if saved:
            corrected = _continue_through_dialog(
                monkeypatch, ran, lambda dialog: dialog._rows["geom_max_iter"].editor.set_value(100)
            )
            assert not unexpected
            assert corrected["submitted"] == [[ran.job]]
            assert ran.stored()[0]["geom_max_iter"] == 100
            assert _changes(before, ran.inputs()) == [("param", "GEOM_MAX_ITER", "Changed")]
            assert "GEOM_MAX_ITER : 100\n" in ran.inputs().param
        ran.window.close()

    def test_continue_without_a_checkpoint_can_repair_a_stored_negative_window(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        from tests.support.keyword_catalogs import catalog_entry, refresh_from_catalog

        refresh_from_catalog(
            tmp_path,
            monkeypatch,
            cell={},
            param={
                "geom_convergence_win": catalog_entry("Integer"),
                "write_cell_structure": catalog_entry("Boolean (Logical)"),
            },
        )
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        assert ran.controller().update_row_parameters(
            ran.key, {"geom_convergence_win": -1}, ("geom_convergence_win",)
        )
        (ran.job_dir / f"{ran.seed}.check").unlink()
        warnings = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, _title, text, *args, **kwargs: warnings.append(text),
        )

        def edit(dialog):
            editor = dialog._rows["geom_convergence_win"].editor
            assert editor.isEnabled() and editor.value() == -1
            assert dialog.continuation_inputs() is None
            editor.set_value(2)

        seen = _continue_through_dialog(monkeypatch, ran, edit, accept=False)
        assert not warnings
        assert seen["can_continue"]
        assert seen["table"] == [(".param", "GEOM_CONVERGENCE_WIN", "Added", "2")]
        assert ran.stored()[0]["geom_convergence_win"] == -1
        ran.window.close()


class TestRunAnsweredContinue:
    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    @pytest.mark.parametrize("case", _CASES)
    @pytest.mark.parametrize("entry", ["row", "dashboard"])
    def test_run_or_resubmit_answered_continue_writes_the_runs_inputs_again(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        case: str,
        entry: str,
    ) -> None:
        ran = _run_rows(tmp_path, workflow, **_case(case))[key]
        before = ran.inputs()

        submitted = _continue_through_run(monkeypatch, ran, entry)

        assert [ran.job] in submitted
        assert ran.job.status is JobStatus.DEFINED
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        after = ran.inputs()
        assert _changes(before, after) == []
        assert after == before
        ran.window.close()

    @pytest.mark.parametrize("entry", ["row", "dashboard"])
    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    def test_run_answered_continue_keeps_the_runs_values_after_the_project_defaults_change(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        entry: str,
    ) -> None:
        ran = _run_rows(tmp_path, workflow, defaults=(600.0, (4, 4, 6)))[key]
        before = ran.inputs()
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))

        _continue_through_run(monkeypatch, ran, entry)

        after = ran.inputs()
        assert _changes(before, after) == []
        assert "600" in after.param.split("CUT_OFF_ENERGY", 1)[1].splitlines()[0]
        ran.window.close()

    def test_starting_again_after_a_continuation_picks_up_the_current_defaults(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Continue leaves the row as it was, so start again uses today's defaults."""

        ran = _run_rows(tmp_path, "pristine", defaults=(600.0, (4, 4, 6)))["row_1"]
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))
        _continue_through_dialog(monkeypatch, ran)
        # Back to the real submission path, which runs the run-again plan.
        monkeypatch.delattr(ran.window._jobs, "submit_jobs_locally")
        ran.service.submit_job(ran.job)
        ran.service.end_job(ran.job, EndReason.WALLTIME, "walltime reached")
        ran.window._refresh_ui_after_project_change()
        before = ran.inputs()
        monkeypatch.setattr(
            workflow_table_utils, "confirm_choice", lambda *_args, **_kwargs: "start_again"
        )
        fake_local_submission(ran.window, monkeypatch)

        ran.controller().submit([ran.key], target="local")

        assert ("param", "CUT_OFF_ENERGY", "Changed") in _changes(before, ran.inputs())
        assert ("cell", "KPOINT_MP_GRID", "Changed") in _changes(before, ran.inputs())
        ran.window.close()


class TestContinueEditsAndLocks:
    @pytest.mark.parametrize(
        ("workflow", "key", "where"),
        [
            (workflow, key, where)
            for workflow, key in _WORKFLOWS
            for where in ("dialog", "configure")
        ]
        # MuFinder allows a change to Fix cell on continuation.
        + [("pristine", "row_1", "fix-cell")],
    )
    def test_an_edit_in_the_continue_dialog_is_written_and_only_that_edit(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        where: str,
    ) -> None:
        """An edit made in the dialog, or on the row and not run since, and the row stores it."""

        ran = _run_rows(tmp_path, workflow)[key]
        before = ran.inputs()
        if where == "configure":
            _configure_on_page(monkeypatch, ran, {"geom_max_iter": 250})
        elif where == "fix-cell":
            _edit_on_page(monkeypatch, ran, where)

        seen = _continue_through_dialog(
            monkeypatch, ran, _set_max_iterations if where == "dialog" else lambda _dialog: None
        )

        expected = (
            [("cell", "FIX_ALL_CELL", "Changed")]
            if where == "fix-cell"
            else [("param", "GEOM_MAX_ITER", "Changed")]
        )
        assert _changes(before, ran.inputs()) == expected
        assert _table_changes(seen) == expected
        assert seen["submitted"] == [[ran.job]]
        definition = ran.controller().active_definition()
        config = ran.controller().deserialize_config(definition.parameters["configuration"])
        (row,) = [row for row in config.rows if ran.controller().config_row_key(row) == key]
        if where == "fix-cell":
            assert row.fix_all_cell
        else:
            assert row.parameter_values == {"geom_max_iter": 250} | (
                {"spin_polarized": True} if key.startswith("muonium") else {}
            )
        ran.window.close()

    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    @pytest.mark.parametrize(
        ("case", "edit", "named"),
        [
            # Choosing the cutoff over the basis precision, or a spacing over the grid.
            ("nothing-adopted", _choose_cutoff, "cutoff energy"),
            ("defaults-adopted", _choose_spacing, "k-point spacing"),
        ],
        ids=["cutoff-over-basis", "spacing-over-grid"],
    )
    def test_the_continue_dialog_locks_settings_that_require_a_fresh_run(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        case: str,
        edit,
        named: str,
    ) -> None:
        ran = _run_rows(tmp_path, workflow, **_case(case))[key]
        before = ran.inputs()
        stored = ran.stored()

        def locked_then_forced(dialog) -> None:
            name = "cut_off_energy" if edit is _choose_cutoff else "kpoint_mp_spacing"
            assert not dialog._rows[name].editor.isEnabled()
            assert not dialog._rows[name].radio.isEnabled()
            # Set anyway, as only code can: Continue is disabled and says why.
            edit(dialog)

        seen = _continue_through_dialog(monkeypatch, ran, locked_then_forced)

        assert not seen["can_continue"]
        assert seen["blocked"] == (
            f"MuFinder requires a fresh run for changes to the {named}. "
            f"Cancel, make the change on the row, then run it and choose {quote_control('Start again')}."
        )
        assert seen["submitted"] == []
        assert ran.inputs() == before
        assert ran.stored() == stored
        ran.window.close()

    @pytest.mark.parametrize(
        ("workflow", "key", "status", "edited", "named"),
        [
            ("pristine", "row_1", JobStatus.ENDED, "stored", "cutoff energy"),
            ("pristine", "row_1", JobStatus.COMPLETED, "stored", "cutoff energy"),
            # Edited with the row's own Configure… and not run since.
            ("pristine", "row_1", JobStatus.ENDED, "configured", "cutoff energy"),
            # The row's own cutoff removed with Configure…: it would now take the project default.
            ("pristine", "row_1", JobStatus.ENDED, "configured-to-default", "cutoff energy"),
            # The row's own fields, changed on the page and not run since.
            ("pristine", "row_1", JobStatus.ENDED, "supercell", _GEOMETRY),
        ]
        + [
            ("muon", key, JobStatus.ENDED, edited, named)
            for key in _MUON_KEYS
            for edited, named in (
                ("supercell", _GEOMETRY),
                ("constraint", "centre-of-mass constraint"),
            )
        ],
    )
    def test_continue_relaxation_will_not_continue_a_row_edited_since_its_run(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        status: JobStatus,
        edited: str,
        named: str,
    ) -> None:
        """The dialog names what changed, and gives advice only where the row can start again."""

        cutoff = {"cut_off_energy": ValueWithUnit(700.0, "eV")}
        if edited == "configured-to-default":
            ran = _run_rows(
                tmp_path, workflow, parameter_values=cutoff, defaults=(600.0, (4, 4, 6))
            )[key]
        else:
            ran = _run_rows(tmp_path, workflow)[key]
        before = ran.inputs()
        stored = ran.controller().active_definition().parameters["configuration"]
        if edited == "configured-to-default":
            _configure_on_page(monkeypatch, ran, {}, remove=tuple(cutoff))
        elif edited == "configured":
            _configure_on_page(monkeypatch, ran, cutoff)
        elif edited == "stored":
            ran.controller().update_row_parameters(key, cutoff, ())
            stored = ran.controller().active_definition().parameters["configuration"]
        else:
            _edit_on_page(monkeypatch, ran, edited)
        if status is JobStatus.COMPLETED:
            ran.job.status = JobStatus.COMPLETED

        seen = _continue_through_dialog(monkeypatch, ran)

        assert not seen["can_continue"]
        advice = (
            f" Run the row and choose {quote_control('Start again')}."
            if status is JobStatus.ENDED
            else ""
        )
        assert (
            seen["blocked"] == f"MuFinder requires a fresh run for changes to the {named}.{advice}"
        )
        assert seen["submitted"] == []
        assert ran.inputs() == before
        assert ran.controller().active_definition().parameters["configuration"] == stored
        ran.window.close()

    def test_an_edit_in_the_continue_dialog_is_stored_on_the_row(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]

        _continue_through_dialog(monkeypatch, ran, _set_max_iterations)

        values, _advanced = ran.stored()
        assert values == {"geom_max_iter": 250}
        ran.window.close()

    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    def test_resetting_an_edit_returns_to_the_runs_value(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, key: str
    ) -> None:
        ran = _run_rows(tmp_path, workflow, defaults=(600.0, (4, 4, 6)))[key]
        before = ran.inputs()
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))

        def edit_then_reset(dialog) -> None:
            dialog._rows["cut_off_energy"].editor.set_value(ValueWithUnit(700.0, "eV"))
            dialog._reset_parameter("cut_off_energy")

        seen = _continue_through_dialog(monkeypatch, ran, edit_then_reset)

        assert seen["values"]["cut_off_energy"] == ValueWithUnit(600.0, "eV")
        assert seen["table"] == []
        assert ran.inputs() == before
        ran.window.close()

    def test_a_continuation_whose_inputs_cannot_be_written_is_not_submitted(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        warnings = _capture_warnings(monkeypatch)

        def refuse(*_args, **_kwargs) -> None:
            raise OSError("read-only folder")

        monkeypatch.setattr(jobs_controller_module, "write_job_inputs", refuse)

        seen = _continue_through_dialog(monkeypatch, ran)

        assert seen["submitted"] == []
        assert [title for title, _text in warnings] == ["Relaxation not continued"]
        ran.window.close()

    def test_run_answered_continue_reports_inputs_it_could_not_write_back(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        warnings = _capture_warnings(monkeypatch)

        def refuse(*_args, **_kwargs) -> None:
            raise OSError("read-only folder")

        monkeypatch.setattr(jobs_controller_module, "write_job_inputs", refuse)

        _continue_through_run(monkeypatch, ran, "row")

        assert [title for title, _text in warnings] == ["Relaxation inputs not kept"]
        ran.window.close()

    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    def test_continue_is_refused_when_the_jobs_inputs_are_missing(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, key: str
    ) -> None:
        ran = _run_rows(tmp_path, workflow)[key]
        (ran.job_dir / f"{ran.seed}.param").unlink()
        warnings = _capture_warnings(monkeypatch)
        monkeypatch.setattr(
            jobs_controller_module.ContinueRelaxationDialog,
            "exec",
            lambda _dialog: pytest.fail("the dialog must not open without the run's inputs"),
        )
        monkeypatch.setattr(
            ran.window._jobs,
            "submit_jobs_locally",
            lambda *_a, **_k: pytest.fail("must not submit"),
        )

        handler = ran.window._jobs.continue_relaxation_for_job(ran.job)
        assert handler is not None
        handler()

        assert warnings == [
            (
                "Relaxation not continued",
                f"'{ran.job.label}' was not continued because its input files could not be read. "
                "A continued relaxation keeps the inputs its run used, so it needs the job's .cell "
                "and .param. Nothing was submitted or changed.",
            )
        ]
        assert ran.job.status is JobStatus.ENDED
        assert not (ran.job_dir / f"{ran.seed}.param").exists()
        ran.window.close()

    @pytest.mark.parametrize("entry", ["row", "dashboard"])
    def test_run_does_not_offer_continue_when_the_jobs_inputs_are_missing(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        (ran.job_dir / f"{ran.seed}.cell").unlink()
        asked = _capture_start_again(monkeypatch, False)
        submitted = fake_local_submission(ran.window, monkeypatch)

        if entry == "row":
            ran.controller().submit([ran.key], target="local")
        else:
            ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])

        ((prompt, _kwargs),) = asked
        assert prompt[:2] == ("Run again", "Start 'pristine_relax_row_1' again?")
        assert prompt[2].startswith(
            "'pristine_relax_row_1' cannot continue: the input files of its run could not be read "
            "or its new ones built, so they cannot be compared.\n\n"
            f"{quote_control('Start again')} deletes the previous output, including the checkpoint, "
            "and rebuilds the inputs from the row."
        )
        assert submitted == []
        assert ran.job.status is JobStatus.ENDED
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        ran.window.close()

    @pytest.mark.parametrize("entry", ["row", "dashboard"])
    @pytest.mark.parametrize("workflow", ["pristine", "muon"])
    @pytest.mark.parametrize("edit", list(_EDITS))
    @pytest.mark.parametrize("start_again", [False, True])
    def test_run_after_configure_starts_the_row_again_or_not_at_all(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entry: str,
        workflow: str,
        edit: str,
        start_again: bool,
    ) -> None:
        """A row edited with its own Configure… runs in the folder holding its run's checkpoint.

        From its ``Run`` or from ``Resubmit…`` on the Job Dashboard, which runs the row as shown.

        The edit gives the row a new job in the same folder, which would resume from
        that checkpoint. Neither edit is allowed on continuation.
        """

        setup, change, remove, named = _EDITS[edit]
        ran = _run_rows(tmp_path, workflow, **setup)[
            "row_1" if workflow == "pristine" else "positivemuon:Site 1"
        ]
        before = ran.inputs()
        _configure_on_page(monkeypatch, ran, change, remove=remove)
        asked = _capture_start_again(monkeypatch, start_again)
        shown = _capture_warnings_shown(monkeypatch)
        submitted = fake_local_submission(ran.window, monkeypatch)

        if entry == "row":
            _run_on_page(ran)
        else:
            ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])

        subject, label = _names(ran)
        if workflow == "muon":
            assert label == "Site 1 (positive muon)"
        ((prompt, kwargs),) = asked
        assert prompt == (
            "Run again",
            f"Start '{subject}' again?",
            f"'{label}' cannot continue. MuFinder requires a fresh run for changes to the {named}.\n\n"
            f"{quote_control('Start again')} deletes the previous output, including the checkpoint, "
            "and rebuilds the inputs from the row.",
            "Start again",
        )
        assert kwargs == {"detailed_text": ""}
        # The earlier job keeps its record whatever the answer.
        assert ran.job.status is JobStatus.ENDED
        if start_again:
            ((job,),) = submitted
            assert job.id != ran.job.id
            assert [other.id for other in _folder_jobs(ran)] == [ran.job.id, job.id]
            assert sorted(path.name for path in ran.job_dir.iterdir()) == [
                f"{ran.seed}.cell",
                f"{ran.seed}.param",
            ]
            assert _changes(before, ran.inputs()) != []
            # Not refused because the row's own earlier job used the folder.
            assert shown == []
        else:
            assert submitted == []
            assert [other.id for other in _folder_jobs(ran)] == [ran.job.id]
            assert (ran.job_dir / f"{ran.seed}.check").is_file()
            assert ran.inputs() == before
        ran.window.close()

    @pytest.mark.parametrize("workflow", ["pristine", "muon"])
    @pytest.mark.parametrize("edit", list(_DEFAULT_EDITS))
    def test_run_after_configure_between_a_row_setting_and_the_project_default_starts_again(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, edit: str
    ) -> None:
        """A setting the row set for its run and no longer sets, or the reverse, is a row edit.

        MuFinder compares the row with the run's inputs and names the setting
        that requires a fresh run.
        """

        ran_values, change, named = _DEFAULT_EDITS[edit]
        ran = _run_rows(
            tmp_path, workflow, parameter_values=ran_values, defaults=(600.0, (4, 4, 6))
        )["row_1" if workflow == "pristine" else "positivemuon:Site 1"]
        ran.service.set_recommended_xc_functional(ran.doc, "PBE")
        ran.window._refresh_ui_after_project_change()
        before = ran.inputs()
        _configure_on_page(monkeypatch, ran, change, remove=tuple(ran_values))
        asked = _capture_start_again(monkeypatch, False)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert prompt[2].startswith(
            f"'{_names(ran)[1]}' cannot continue. MuFinder requires a fresh run for changes to the {named}."
        )
        assert submitted == []
        assert ran.inputs() == before
        ran.window.close()

    def test_a_row_edited_again_after_starting_again_starts_again_in_its_folder(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Three jobs of one row in one folder: the earlier two never refuse the clean-up."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        asked = _capture_start_again(monkeypatch, True)
        shown = _capture_warnings_shown(monkeypatch)
        submitted = fake_local_submission(ran.window, monkeypatch)
        for cutoff in (700.0, 800.0):
            _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(cutoff, "eV")})
            _run_on_page(ran)
            (job,) = submitted[-1]
            _end_with_checkpoint(ran.service, job, ran.job_dir, ran.seed)

        assert len(asked) == 2
        assert shown == []
        assert len(_folder_jobs(ran)) == 3
        assert "CUT_OFF_ENERGY : 800" in ran.inputs().param

        # Edited again and its Run cancelled: only the last run is offered Resubmit….
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(900.0, "eV")})
        fake_local_submission(ran.window, monkeypatch, accept=False)
        _run_on_page(ran)
        assert [ran.window._jobs.can_resubmit(job) for job in _folder_jobs(ran)] == [
            False,
            False,
            True,
        ]
        ran.window.close()

    @pytest.mark.parametrize(("workflow", "key"), _WORKFLOWS)
    @pytest.mark.parametrize("cancelled", [None, "run", "resubmit"])
    def test_run_after_configure_continues_with_an_allowed_change(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        workflow: str,
        key: str,
        cancelled: str | None,
    ) -> None:
        """The ordinary question, and Continue keeps the run's inherited defaults, as for an ended job.

        After a ``Run`` or ``Resubmit…`` cancelled at the question, the edit is stored
        on the row and the job is still offered ``Resubmit…``, which asks the same
        question about the same run and writes the same files; ``Continue
        relaxation…`` is not offered until the row runs.
        """

        ran = _run_rows(tmp_path, workflow, defaults=(600.0, (4, 4, 6)))[key]
        before = ran.inputs()
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))
        _configure_on_page(monkeypatch, ran, {"geom_max_iter": 250})
        asked: list[dict[str, object]] = []
        answers = ["cancel", "continue"] if cancelled else ["continue"]

        def answer(_parent, _title, text, _choices, **kwargs) -> str:
            asked.append({"text": text, **kwargs})
            return answers.pop(0)

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)
        submitted = fake_local_submission(ran.window, monkeypatch)

        if cancelled == "run":
            _run_on_page(ran)
        elif cancelled == "resubmit":
            ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])
        if cancelled:
            assert submitted == []
            assert ran.inputs() == before
            assert ran.stored()[0] == {"geom_max_iter": 250} | (
                {"spin_polarized": True} if key.startswith("muonium") else {}
            )
            assert ran.window._jobs.can_resubmit(ran.job)
            assert not ran.controller().row_is_continuable(key)
            ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])
        else:
            _run_on_page(ran)

        question = asked[-1]
        assert all(earlier == question for earlier in asked)
        assert question["default"] == "continue"
        assert "cannot continue" not in str(question["detail"])
        ((job,),) = submitted
        assert job.id != ran.job.id
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        assert _changes(before, ran.inputs()) == [("param", "GEOM_MAX_ITER", "Changed")]
        ran.window.close()

    def test_a_job_left_ready_to_continue_continues_without_a_second_question(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Continue relaxation… made it ready to continue; running it later asks nothing more."""

        ran = _run_rows(tmp_path, "pristine", defaults=(600.0, (4, 4, 6)))["row_1"]
        before = ran.inputs()
        _continue_through_dialog(monkeypatch, ran)
        assert ran.job.status is JobStatus.DEFINED
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))
        monkeypatch.undo()
        monkeypatch.setattr(
            workflow_table_utils, "confirm_choice", lambda *_a, **_k: pytest.fail("asked again")
        )
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda *_a, **_k: pytest.fail("asked again"),
        )
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        assert submitted == [[ran.job]]
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        # The project defaults changed since are not written over the run's.
        assert ran.inputs() == before
        ran.window.close()

    @pytest.mark.parametrize("start_again", [False, True])
    def test_a_job_left_ready_to_continue_and_then_edited_starts_again_or_not_at_all(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_again: bool
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        before = ran.inputs()
        _continue_through_dialog(monkeypatch, ran)
        monkeypatch.undo()
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        asked = _capture_start_again(monkeypatch, start_again)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert prompt[2].startswith(
            "'pristine_relax_row_1' cannot continue. MuFinder requires a fresh run for changes to the cutoff energy."
        )
        if start_again:
            assert len(submitted) == 1
            assert not (ran.job_dir / f"{ran.seed}.check").exists()
        else:
            assert submitted == []
            assert (ran.job_dir / f"{ran.seed}.check").is_file()
            assert ran.inputs() == before
        ran.window.close()


class TestCrossTargetAndMultiRunHistory:
    @pytest.mark.parametrize("route", ["ended", "edited", "left-ready"])
    @pytest.mark.parametrize("start_again", [False, True])
    def test_a_local_run_after_a_cluster_run_cannot_continue_from_the_older_checkpoint(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, start_again: bool
    ) -> None:
        """The checkpoint in the folder is the earlier local run's, beside the cluster run's inputs.

        Run locally, the job itself (or an edited row's new job) would resume from
        it, so the inputs cannot be compared with the checkpoint's.
        """

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        _ran_again_on_a_cluster(ran)
        if route == "edited":
            # An allowed change. Only the older checkpoint blocks it.
            _configure_on_page(monkeypatch, ran, {"geom_max_iter": 250})
        elif route == "left-ready":
            # Continue relaxation… made it ready to continue on its cluster; that submission was cancelled.
            ran.service.prepare_job_continuation(ran.job)
        asked = _capture_start_again(monkeypatch, start_again)
        shown = _capture_warnings_shown(monkeypatch)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert prompt[2].startswith(
            "'pristine_relax_row_1' cannot continue: the checkpoint in its folder is from a local "
            "run before its last cluster run, so it does not match the folder's input files.\n\n"
        )
        assert shown == []
        assert (ran.job_dir / f"{ran.seed}.check").is_file() is not start_again
        assert len(submitted) == int(start_again)
        ran.window.close()

    @pytest.mark.parametrize("start_again", [False, True])
    def test_a_cluster_job_run_locally_without_a_local_checkpoint_asks_before_clearing_its_output(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_again: bool
    ) -> None:
        """The cluster's checkpoint never reaches the local folder, but its retrieved output did."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        _ran_again_on_a_cluster(ran)
        (ran.job_dir / f"{ran.seed}.check").unlink()
        asked = _capture_start_again(monkeypatch, start_again)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert prompt == (
            "Run again",
            "Start 'pristine_relax_row_1' again?",
            f"{quote_control('Start again')} deletes the previous output and rebuilds the inputs from the row.",
            "Start again",
        )
        if start_again:
            assert submitted == [[ran.job]]
            assert sorted(path.name for path in ran.job_dir.iterdir()) == [
                f"{ran.seed}.cell",
                f"{ran.seed}.param",
            ]
        else:
            assert submitted == []
            assert (ran.job_dir / f"{ran.seed}.castep").is_file()
        ran.window.close()

    @pytest.mark.parametrize("state", ["active", "output-not-retrieved", "cancel-not-sent"])
    def test_start_again_keeps_a_folder_the_rows_earlier_job_may_still_write(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        """An edited row's new job does not clear the folder while the earlier job may still use it."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        _earlier_job_still_out(ran.job, state)
        if state == "active":
            monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
        else:
            monkeypatch.setattr(
                workflow_table_utils, "confirm_destructive", lambda *_a, **_k: pytest.fail("asked")
            )
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "start_again")
        shown = _capture_warnings_shown(monkeypatch)
        told: list[str] = []
        monkeypatch.setattr(
            jobs_controller_module.QMessageBox,
            "information",
            lambda _parent, title, *_args, **_kwargs: told.append(title),
        )
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        assert submitted == []
        if state == "active":
            # The row runs its running job, which cannot be submitted again.
            assert (told, shown) == (["No eligible jobs"], [])
        else:
            # Said before any question, with what to do.
            assert (told, shown) == ([], ["Jobs not started"])
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        assert (ran.job_dir / f"{ran.seed}.castep").is_file()
        ran.window.close()

    @pytest.mark.parametrize("state", ["output-not-retrieved", "cancel-not-sent"])
    def test_a_dismissed_earlier_job_no_longer_holds_its_row_back(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        """Its cluster may never answer; dismissing it, the user gave up its output."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        earlier = ran.job
        _earlier_job_still_out(earlier, state)
        # Dismissed from the Job Dashboard, its confirmation accepted.
        ran.window._job_dashboard.action_requested.emit("dismiss", [earlier.id])
        assert earlier.dismissed_at is not None
        asked: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda *_a, **_k: asked.append("start again or cancel") or True,
        )
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda *_a, **_k: asked.append("continue or start again") or "start_again",
        )
        shown = _capture_warnings_shown(monkeypatch)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        # The ordinary question, then a fresh start: no "Previous output not cleared".
        assert (len(asked), shown) == (1, [])
        ((job,),) = submitted
        assert job is not earlier
        assert sorted(path.name for path in ran.job_dir.iterdir()) == [
            f"{ran.seed}.cell",
            f"{ran.seed}.param",
        ]
        # Shown again and checked, the earlier job does not retrieve over the new
        # run: the folder's inputs are the later submission's.
        job.submitted_at = utc_now()
        target = ran.window._job_execution.check_target(earlier, on_request=True)
        assert target is not None and target.read_output is False
        ran.window.close()

    def test_a_row_whose_earlier_job_may_still_write_its_folder_is_left_out_and_named(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One message before any question: which row, which earlier job, what to do; the rest run."""

        ran = _run_rows(tmp_path, "muon")
        positive, muonium = ran["positivemuon:Site 1"], ran["muonium:Site 1"]
        _configure_on_page(monkeypatch, positive, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        _earlier_job_still_out(positive.job, "output-not-retrieved")
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "continue")
        shown: list[tuple] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, *warning, **kwargs: shown.append((*warning, kwargs.get("details"))),
        )
        submitted = fake_local_submission(positive.window, monkeypatch)

        _run_on_page(positive, muonium)

        assert shown == [
            (
                "Jobs not started",
                "'Site 1 (positive muon)' was not started: an earlier job of its row may still have "
                "output on Cluster A that has not been retrieved into its folder. No files were "
                "changed.",
                (
                    f"On the Job Dashboard, select the earlier job and choose "
                    f"{quote_control('Check now')}, then run the row again.",
                    "If its cluster can no longer be checked, select the earlier job and choose "
                    "'Dismiss', then run the row again.",
                ),
                "Site 1 (positive muon): earlier job on Cluster A",
            )
        ]
        assert submitted == [[muonium.job]]
        assert (positive.job_dir / f"{positive.seed}.check").is_file()
        positive.window.close()

    def test_a_row_whose_earlier_job_result_was_not_recorded_says_result_not_recorded(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Distinguish retrieved-but-unrecorded output from output not yet retrieved."""

        from mufinder.services.job_monitoring import RESULT_NOT_RECORDED_PREFIX

        ran = _run_rows(tmp_path, "muon")
        positive, muonium = ran["positivemuon:Site 1"], ran["muonium:Site 1"]
        _configure_on_page(monkeypatch, positive, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        positive.job.execution_target = "Cluster A"
        positive.job.remote_directory = "/remote/site_1"
        positive.job.status = JobStatus.ENDED
        positive.job.end_reason = EndReason.UNKNOWN
        positive.job.error_message = f"{RESULT_NOT_RECORDED_PREFIX}: disk full"
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "continue")
        shown: list[tuple] = []
        monkeypatch.setattr(
            jobs_controller_module,
            "show_detailed_warning",
            lambda _parent, *warning, **kwargs: shown.append((*warning, kwargs.get("details"))),
        )
        submitted = fake_local_submission(positive.window, monkeypatch)

        _run_on_page(positive, muonium)

        assert shown == [
            (
                "Jobs not started",
                "'Site 1 (positive muon)' was not started: an earlier job of its row finished on "
                "Cluster A, and its result has not been recorded yet. No files were changed.",
                (
                    f"On the Job Dashboard, select the earlier job and choose "
                    f"{quote_control('Check now')} to record its result, then run the row again.",
                    "If you do not want to keep that result, or its cluster can no longer be "
                    "checked, select the earlier job and choose 'Dismiss', then run the row again.",
                ),
                "Site 1 (positive muon): earlier job on Cluster A (result not recorded)",
            )
        ]
        assert "has not been retrieved into its folder" not in shown[0][1]
        assert submitted == [[muonium.job]]
        positive.window.close()

    def test_a_row_whose_earlier_job_may_write_another_folder_still_runs(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only an earlier job that would retrieve into this job's own folder holds it back."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        _earlier_job_still_out(ran.job, "output-not-retrieved")
        _page(ran)._name_prefix.setText("other")
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        shown = _capture_warnings_shown(monkeypatch)
        submitted = fake_local_submission(ran.window, monkeypatch)

        _run_on_page(ran)

        assert shown == []
        ((job,),) = submitted
        assert job.label == "other_row_1"
        ran.window.close()

    @pytest.mark.parametrize("workflow", ["pristine", "muon"])
    @pytest.mark.parametrize("edit", list(_RETURNED_EDITS))
    def test_a_row_returned_to_its_first_runs_settings_is_compared_with_the_last_run(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, edit: str
    ) -> None:
        """600, then 700 started again in the same folder, then back to 600.

        The row is bound to its first job again, but the folder's files and
        checkpoint are the second job's: the setting is named, not taken from them.
        """

        change, remove, advanced, named = _RETURNED_EDITS[edit]
        ran = _run_rows(tmp_path, workflow, defaults=(600.0, (4, 4, 6)))[
            "row_1" if workflow == "pristine" else "positivemuon:Site 1"
        ]
        ran.service.set_recommended_xc_functional(ran.doc, "PBE")
        ran.window._refresh_ui_after_project_change()
        submitted = fake_local_submission(ran.window, monkeypatch)
        _configure_on_page(monkeypatch, ran, change, add_advanced=advanced)
        _start_again_after(ran, monkeypatch, submitted)
        last_run = ran.inputs()
        _configure_on_page(monkeypatch, ran, {}, remove=remove)
        asked = _capture_start_again(monkeypatch, False)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert prompt[2].startswith(
            f"'{_names(ran)[1]}' cannot continue. MuFinder requires a fresh run for changes to the {named}."
        )
        assert ran.inputs() == last_run
        ran.window.close()

    def test_a_row_run_again_at_its_first_settings_then_edited_keeps_that_runs_defaults(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first job, run again after the second, is the last run in the folder."""

        ran = _run_rows(tmp_path, "pristine", defaults=(600.0, (4, 4, 6)))["row_1"]
        submitted = fake_local_submission(ran.window, monkeypatch)
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        _start_again_after(ran, monkeypatch, submitted)
        _configure_on_page(monkeypatch, ran, {}, remove=("cut_off_energy",))
        assert _start_again_after(ran, monkeypatch, submitted) is ran.job
        before = ran.inputs()
        _adopt_defaults(ran.window, ran.service, ran.doc, 900.0, (7, 7, 9))
        _configure_on_page(monkeypatch, ran, {"geom_max_iter": 250})
        asked: list[dict[str, object]] = []

        def answer(_parent, _title, text, _choices, **kwargs) -> str:
            asked.append({"text": text, **kwargs})
            return "continue"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda *_a, **_k: asked.append({"detail": "cannot continue"}) or False,
        )

        _run_on_page(ran)

        (question,) = asked
        assert "cannot continue" not in str(question["detail"])
        assert _changes(before, ran.inputs()) == [("param", "GEOM_MAX_ITER", "Changed")]
        ran.window.close()

    @pytest.mark.parametrize("start_again", [False, True])
    def test_a_row_bound_again_to_a_local_job_asks_before_clearing_a_later_cluster_runs_output(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_again: bool
    ) -> None:
        """The folder holds output retrieved from the second job's cluster run, not the first's."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        (ran.job_dir / f"{ran.seed}.check").unlink()
        submitted = fake_local_submission(ran.window, monkeypatch)
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        second = _start_again_after(ran, monkeypatch, submitted, asked_once=False)
        # The second job ran on a cluster instead, and its output was retrieved here.
        second.execution_target = "Cluster A"
        second.remote_directory = "/scratch/pristine_relax_row_1"
        second.submitted_at = utc_now()
        (ran.job_dir / f"{ran.seed}.check").unlink()
        _configure_on_page(monkeypatch, ran, {}, remove=("cut_off_energy",))
        asked = _capture_start_again(monkeypatch, start_again)

        _run_on_page(ran)

        ((prompt, _kwargs),) = asked
        assert (
            prompt[2]
            == f"{quote_control('Start again')} deletes the previous output and rebuilds the inputs from the row."
        )
        assert (ran.job_dir / f"{ran.seed}.castep").is_file() is not start_again
        ran.window.close()

    def test_a_row_run_locally_on_a_cluster_and_locally_again_continues_its_last_local_run(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Local, cluster, then the first job bound again: blocked once, then its own run continues."""

        ran = _run_rows(tmp_path, "pristine")["row_1"]
        submitted = fake_local_submission(ran.window, monkeypatch)
        _configure_on_page(monkeypatch, ran, {"cut_off_energy": ValueWithUnit(700.0, "eV")})
        second = _start_again_after(ran, monkeypatch, submitted)
        # The second job ran on a cluster instead: only its inputs were written here,
        # beside the first run's checkpoint.
        second.execution_target = "Cluster A"
        second.remote_directory = "/scratch/pristine_relax_row_1"
        second.submitted_at = utc_now()
        for name in (f"{ran.seed}.castep",):
            (ran.job_dir / name).unlink()
        _configure_on_page(monkeypatch, ran, {}, remove=("cut_off_energy",))
        asked = _capture_start_again(monkeypatch, True)
        _run_on_page(ran)
        ((prompt, _kwargs),) = asked
        assert "from a local run before its last cluster run" in prompt[2]
        (job,) = submitted[-1]
        assert job is ran.job
        _end_with_checkpoint(ran.service, job, ran.job_dir, ran.seed)
        questions: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _parent, _title, _text, _choices, **kwargs: (
                questions.append(kwargs["detail"]) or "continue"
            ),
        )

        _run_on_page(ran)

        (detail,) = questions
        assert "cannot continue" not in detail
        assert submitted[-1] == [ran.job]
        assert (ran.job_dir / f"{ran.seed}.check").is_file()
        ran.window.close()

    @pytest.mark.parametrize("answer", ["continue", "cancel"])
    def test_run_continues_the_jobs_that_can_and_says_which_start_again(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
    ) -> None:
        """Of two muon relaxations, the one whose functional changed on its row starts again."""

        ran = _run_rows(tmp_path, "muon")
        positive, muonium = ran["positivemuon:Site 1"], ran["muonium:Site 1"]
        positive_before, muonium_before = positive.inputs(), muonium.inputs()
        _configure_on_page(monkeypatch, muonium, {"xc_functional": "PBESOL"})
        asked: list[dict[str, object]] = []

        def respond(_parent, _title, text, _choices, **kwargs) -> str:
            asked.append({"text": text, **kwargs})
            return answer

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", respond)
        submitted = fake_local_submission(positive.window, monkeypatch)

        _run_on_page(positive, muonium)

        (question,) = asked
        # Both jobs are labelled 'Site 1'; the question names their charge states.
        subject, label = _names(positive)
        assert (subject.endswith(" Site 1 (positive muon)"), label) == (
            True,
            "Site 1 (positive muon)",
        )
        assert question["text"] == (
            f"'{subject}' did not finish. Continue from the previous run's files, or start again?"
        )
        assert (
            "'Site 1 (muonium)' cannot continue. MuFinder requires a fresh run for changes to the "
            f"functional. 'Continue' and {quote_control('Start again')} both start it "
            "again, deleting its checkpoint."
        ) in str(question["detail"])
        # A checkpoint would be deleted, so Cancel is the default.
        assert question["default"] == "cancel"
        if answer == "cancel":
            assert submitted == []
            assert positive.inputs() == positive_before
            assert muonium.inputs() == muonium_before
            assert (muonium.job_dir / f"{muonium.seed}.check").is_file()
        else:
            # The edited muonium row runs as a new job in the folder its run used.
            (restarted,) = [job for job in _folder_jobs(muonium) if job.id != muonium.job.id]
            assert {job.id for group in submitted for job in group} == {
                positive.job.id,
                restarted.id,
            }
            assert (positive.job_dir / f"{positive.seed}.check").is_file()
            assert positive.inputs() == positive_before
            assert not (muonium.job_dir / f"{muonium.seed}.check").exists()
            assert ("param", "XC_FUNCTIONAL", "Added") in _changes(muonium_before, muonium.inputs())
        positive.window.close()

    @pytest.mark.parametrize(
        "key, charge", [("positivemuon:Site 1", "positive muon"), ("muonium:Site 1", "muonium")]
    )
    def test_dashboard_resubmission_names_the_charge_in_both_questions(
        self, qapp, tmp_path, monkeypatch, key, charge
    ):
        from mufinder.app.submission_dialog import LocalSubmissionDialog

        ran = _run_rows(tmp_path, "muon")[key]
        questions = []

        def answer(_parent, _title, text, _choices, **kwargs):
            questions.append(text)
            return "start_again"

        def decline(dialog):
            questions.append(dialog._heading.text())
            return dialog.DialogCode.Rejected

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)
        monkeypatch.setattr(LocalSubmissionDialog, "exec", decline)
        monkeypatch.setattr(ran.window._jobs, "_castep_executable_ready", lambda: True)
        ran.window._jobs._on_resubmit_from_dashboard([ran.job.id])
        assert len(questions) == 2
        symbol = "μ⁺" if charge == "positive muon" else "Mu"
        assert all(symbol in text and f"Site 1 ({charge})" in text for text in questions)
        assert ran.job.label == "Site 1"
        assert ran.job.status == JobStatus.ENDED
        ran.window.close()

    def test_the_run_again_question_counts_each_groups_charge_states(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The jobs that continue, those that cannot and the others are each counted by charge.

        The lines name a job in plain words, a label's ``<`` and ``&`` included.
        """

        window = _run_rows(tmp_path, "pristine")["row_1"].window

        def job(label: str, charge: str | None) -> Job:
            if charge is None:
                return Job(
                    label=label,
                    workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
                    calc_type="castep_pristine_relaxation",
                )
            return Job(
                label=label,
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=muon_relaxation_calc_type(charge),
            )

        going = [job("A", "positive_muon"), job("B", "muonium")]
        blocked = [job("C <1> & co", "positive_muon"), job("D", "muonium")]
        others = [job("E", "muonium"), job("F", None)]
        asked: list[dict[str, object]] = []

        def answer(_parent, _title, text, _choices, **kwargs) -> str:
            asked.append({"text": text, **kwargs})
            return "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)

        assert (
            window._jobs._ask_continue_or_start_again(
                going,
                {item.id: CheckpointProbeResult.found() for item in going},
                [*going, *blocked, *others],
                blocked=[(blocked[0], ("cutoff energy",)), (blocked[1], ("functional",))],
            )
            is None
        )

        ((question,),) = [asked]
        detail = str(question["detail"]).split("\n\n")
        assert detail[0] == "1 μ⁺, 1 Mu"
        assert detail[3] == (
            "2 jobs cannot continue. MuFinder requires a fresh run for changes to the cutoff energy "
            "and functional. 'Continue' and "
            f"{quote_control('Start again')} both start them "
            "again, deleting their checkpoints. 1 μ⁺, 1 Mu"
        )
        assert detail[4] == "2 other jobs have no checkpoint and start again. 1 Mu, 1 other"
        assert question["detailed_text"] == (
            "C <1> & co (positive muon): cutoff energy\nD (muonium): functional"
        )
        window.close()

    def test_the_run_again_question_says_a_continued_relaxation_keeps_its_inputs(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = _run_rows(tmp_path, "pristine")["row_1"]
        details: list[str] = []

        def answer(_parent, _title, _text, _choices, **kwargs) -> str:
            details.append(str(kwargs.get("detail", "")))
            return "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", answer)
        fake_local_submission(ran.window, monkeypatch)
        ran.controller().submit([ran.key], target="local")

        (detail,) = details
        assert "'Continue' keeps the previous run's files and inputs" in detail
        assert (
            "The inputs include permitted row edits and keep the original project defaults."
            in detail
        )
        ran.window.close()

    def test_row_settings_reads_the_rows_own_values(self, qapp, tmp_path: Path) -> None:
        ran = _run_rows(tmp_path, "muon", parameter_values={"geom_max_iter": 80})["muonium:Site 1"]

        assert ran.stored() == ({"geom_max_iter": 80, "spin_polarized": True}, ())
        assert ran.controller().row_settings("muonium:Nowhere") is None
        config = deserialize_muon_relaxation_config(
            ran.controller().active_definition().parameters["configuration"]
        )
        assert {row.charge_state for row in config.rows} == {"positive_muon", "muonium"}
        ran.window.close()

    def test_continuing_muonium_cannot_turn_spin_polarisation_off(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = _run_rows(tmp_path, "muon")["muonium:Site 1"]
        before = ran.inputs()
        assert "SPIN_POLARIZED : TRUE" in before.param

        def _choose_unspecified(dialog) -> None:
            editor = dialog._rows["spin_polarized"].editor
            assert editor.value() is True
            assert not editor.isEnabled()
            editor._combo.setCurrentIndex(0)

        seen = _continue_through_dialog(monkeypatch, ran, _choose_unspecified)

        assert seen["table"] == [(".param", "SPIN_POLARIZED", "Removed", "TRUE")]
        assert not seen["can_continue"]
        assert "spin polarisation" in seen["blocked"]
        assert seen["submitted"] == []
        assert ran.inputs() == before
        ran.window.close()
