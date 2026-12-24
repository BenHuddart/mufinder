"""Tests for :class:`UepController`.

Covers submission, the ``density_available`` result flag, ``validate_artifacts``
and definition maintenance, including how UEP ranks a defined job against a
failed one compared with Pristine Relaxation; the UEP page's source structures,
form state, Configure and row removal; and the analysis windows' guards,
flushing and closing.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import copy
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from PySide6.QtWidgets import QDialog, QWidget

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, Result, Structure
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.uep_results import UEP_ANALYSIS_STATES_KEY, uep_batch_search

from mufinder.app.workflow_controllers import uep as uep_module
from mufinder.app.workflow_controllers.pristine_relaxation import PristineRelaxationController
from mufinder.app.uep_types import UepConfig, UepRunState, UepSourceRow
from mufinder.app.workflow_controllers.uep import UepController, UepDeps
from mufinder.app.workflow_config_codecs import (
    serialize_uep_config,
)

from tests.support.controllers import (
    FakeRelaxationView,
    FakeRowState,
    RecordingBackend,
    RecordingSweepWindow,
    job_with_status,
    make_context,
    muon_host_document,
    no_artifacts,
    pristine_sync_definition,
    stub_relaxation_deps,
)
from tests.support.jobs import set_job_state
from tests.support.structures import attach_pristine_relaxation_result
from tests.support.uep_results import fake_optimization, store_search


# --------------------------------------------------------------------------- #
# UepController
# --------------------------------------------------------------------------- #
#
# One of the simpler migrations: no pre_submit_check, no submission_groups
# override (single group, normalize=str, base-default is_ready), and a small
# build_result contributing only the ``density_available`` boolean flag — no
# derived structures and no document mutation. The tests drive it with narrow
# fakes (no MainWindow) and a real ``.den_fmt`` file on disk to exercise the
# present-vs-absent flag branches.


class _FakeUepView(FakeRelaxationView):
    """Minimal UEPWidget stand-in for controller tests: a row table with a source picker."""

    def __init__(self, form_state: dict | None = None) -> None:
        super().__init__(form_state)
        self.source_options: list[tuple[list[dict], str | None, str]] = []
        self.species_options: list[tuple[str, ...]] = []
        #: What the page's checks return for its ``Run``: the rows as shown.
        self.config: UepConfig | None = None

    def submission_config(self, keys) -> UepConfig | None:
        return self.config

    def set_source_structure_options(self, options, *, selected_id, summary) -> None:
        self.source_options.append((list(options), selected_id, summary))

    def set_parameter_species_options(self, species) -> None:
        self.species_options.append(tuple(species))


def _stub_uep_deps(**overrides) -> UepDeps:
    base = dict(
        dialog_parent=lambda: None,
        refresh_workflow_defaults=lambda: None,
        note_kpoint_adjustments=lambda _expansion: None,
        refresh_journal_view=lambda: None,
        refresh_generation_table=lambda: None,
        shutting_down=lambda: False,
    )
    base.update(overrides)
    return UepDeps(**base)


def _uep_job(service: ProjectService, document: ProjectDocument, label: str) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
    )


def test_uep_controller_handles_only_its_calc_type(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    controller = UepController(make_context(document=document), _stub_uep_deps(), _FakeUepView())
    handled = _uep_job(service, document, "uep_row1")
    other = service.add_job(
        document,
        label="row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    assert controller.handles_job(handled) is True
    assert controller.handles_job(other) is False


def test_uep_controller_uses_workflow_row_ready_predicate() -> None:
    controller = UepController(make_context(), _stub_uep_deps(), _FakeUepView())
    # The base-default workflow-row predicate: rows with nothing run yet and
    # rows whose job ended are ready; active and completed rows are not.
    assert controller.is_ready({"r": FakeRowState("not generated")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("ready")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("failed")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("running")}, "r") is False


def test_uep_controller_refresh_view_without_document_clears_rows() -> None:
    view = _FakeUepView()
    controller = UepController(make_context(document=None), _stub_uep_deps(), view)
    controller.refresh_view()
    assert view.runtime_states == [{}]


def test_uep_controller_build_result_flag_true_when_den_fmt_present(tmp_path: Path) -> None:
    """build_result reports ``density_available: True`` when the completed job's
    ``{seed}.den_fmt`` output exists on disk, as it always does on the success
    path (``validate_artifacts`` has already guaranteed the file)."""

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _uep_job(service, document, "uep_row1")
    run = CalculationRun(job_id=job.id)
    document.runs[run.id] = run

    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    (output_dir / f"{job.label}.den_fmt").write_text("density", encoding="utf-8")

    deps = _stub_uep_deps()
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = UepController(context, deps, _FakeUepView())

    parsed = CastepResult(completed=True, total_energy=-20.5, warnings=())
    result = controller.build_result(job, parsed, run, no_artifacts())

    assert result.payload == {"density_available": True}
    # No output_files contributed — the call site already passes them generically.
    assert result.output_files == []
    assert result.derived_structure_ids == []


def test_uep_controller_build_result_flag_false_when_den_fmt_absent(tmp_path: Path) -> None:
    """With no ``{seed}.den_fmt`` on disk, build_result reports
    ``density_available: False``. In production ``validate_artifacts`` fails the
    job before build_result is ever reached, so this branch is only exercised by a
    direct unit call — mirroring the pristine missing-out.cell unit test."""

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _uep_job(service, document, "uep_row1")
    run = CalculationRun(job_id=job.id)
    document.runs[run.id] = run

    output_dir = tmp_path / "job_out"
    output_dir.mkdir()  # deliberately empty — no den_fmt written

    deps = _stub_uep_deps()
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = UepController(context, deps, _FakeUepView())

    parsed = CastepResult(completed=True, total_energy=-20.5, warnings=())
    result = controller.build_result(job, parsed, run, no_artifacts())

    assert result.payload == {"density_available": False}


def test_uep_controller_materialize_writes_job_ids_by_label(tmp_path: Path) -> None:
    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")

    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    output_root = document.project_root / "files" / "uep"
    definition = service.register_uep_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "uep", "rows": [{"label": "row1"}]},
        output_directory=output_root,
    )

    deps = _stub_uep_deps()
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: output_root,
    )
    controller = UepController(context, deps, _FakeUepView())

    jobs = controller.materialize(["row1"])

    assert len(jobs) == 1
    job = jobs[0]
    assert job.calc_type == "castep_uep_source"
    mapping = definition.parameters["job_ids_by_label"]
    assert mapping["row1"] == str(job.id)
    # Rendered inputs were written under the output root.
    job_dir = output_root / job.label
    assert (job_dir / f"{job.label}.cell").exists()
    assert (job_dir / f"{job.label}.param").exists()

    # Re-materializing an existing DEFINED job returns the same job (no dup).
    again = controller.materialize(["row1"])
    assert len(again) == 1
    assert again[0].id == job.id


@pytest.mark.parametrize(
    "refused_on",
    [None, "page", "resubmit"],
    ids=["configured", "refused_on_page", "refused_on_resubmit"],
)
def test_uep_controller_submit_local_reaches_local_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused_on: str | None
) -> None:
    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    output_root = document.project_root / "files" / "uep"
    service.register_uep_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "uep", "rows": [{"label": "row1"}]},
        output_directory=output_root,
    )

    deps = _stub_uep_deps()

    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(
        document=document,
        project_service=service,
        local_backend=local,
        cluster_backend=cluster,
        definition_output_directory=lambda _defn: output_root,
    )
    view = _FakeUepView()
    view.config = UepConfig(rows=(UepSourceRow(label="row1"),))
    controller = UepController(context, deps, view)
    if refused_on is not None:
        # The page's Run (configure, then submit) or the Job Dashboard's
        # Resubmit… (run_rows): the configuration is refused with its warning,
        # and nothing is submitted (#413).
        shown = _messages(monkeypatch)

        def _refuse(**_kwargs):
            raise ValueError("bad row")

        with monkeypatch.context() as patched:
            patched.setattr(uep_module, "expand_uep_jobs", _refuse)
            if refused_on == "page":
                controller.configure(view.config)
            else:
                assert controller.run_rows(["row1"], target="local") is False
        assert shown == [("warning", "UEP setup invalid", "bad row")]
        if refused_on == "page":
            controller.submit(["row1"], target="local")
        assert local.calls == []
        assert not output_root.exists()

    # The refusal holds for that run only: the next Run of the page goes ahead,
    # and so does a later Resubmit….
    controller.submit(["row1"], target="local")
    if refused_on == "resubmit":
        controller.run_rows(["row1"], target="local")
        assert len(local.calls) == 2

    assert cluster.calls == []
    assert local.calls
    submitted, extras = local.calls[0]
    # The new rows' jobs are created once the backend accepts the submission.
    assert list(extras) == ["on_accepted"]
    assert len(submitted) == 1
    assert submitted[0].calc_type == "castep_uep_source"


def test_uep_controller_submit_cluster_reaches_cluster_backend(tmp_path: Path) -> None:
    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    output_root = document.project_root / "files" / "uep"
    service.register_uep_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "uep", "rows": [{"label": "row1"}]},
        output_directory=output_root,
    )

    deps = _stub_uep_deps()

    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(
        document=document,
        project_service=service,
        local_backend=local,
        cluster_backend=cluster,
        definition_output_directory=lambda _defn: output_root,
    )
    controller = UepController(context, deps, _FakeUepView())

    controller.submit(["row1"], target="cluster")

    assert local.calls == []
    assert len(cluster.calls) == 1
    submitted, extras = cluster.calls[0]
    # The new rows' jobs are created once the backend accepts the submission.
    assert list(extras) == ["on_accepted"]
    assert len(submitted) == 1
    assert submitted[0].calc_type == "castep_uep_source"


def test_uep_controller_validate_artifacts_requires_den_fmt(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _uep_job(service, document, "uep_row1")
    run = CalculationRun(job_id=job.id)
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    parsed = CastepResult(completed=True, total_energy=-1.0)
    missing = "Expected formatted density output was not found: uep_row1.den_fmt"

    def _controller(directory):
        context = make_context(document=document, job_output_directory=lambda _job: directory)
        return UepController(context, _stub_uep_deps(), _FakeUepView())

    assert _controller(output_dir).validate_artifacts(job, parsed, run, no_artifacts()) == missing
    assert _controller(None).validate_artifacts(job, parsed, run, no_artifacts()) == missing
    (output_dir / "uep_row1.den_fmt").write_text("density", encoding="utf-8")
    assert _controller(output_dir).validate_artifacts(job, parsed, run, no_artifacts()) is None


def _uep_sync_definition(service, document, host, job_ids_by_label=None):
    return service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="row_1"),))),
        output_directory=document.project_root / "files" / "uep",
        job_ids_by_label=job_ids_by_label,
    )


def test_uep_and_pristine_sync_rank_a_defined_job_against_a_failed_one(tmp_path: Path) -> None:
    """UEP keeps the convergence order (failed beats defined); the relaxations prefer defined."""

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    def jobs(stage: WorkflowStage, calc_type: str) -> tuple[str, str]:
        return (
            job_with_status(service, document, "failed", stage=stage, calc_type=calc_type),
            job_with_status(service, document, JobStatus.DEFINED, stage=stage, calc_type=calc_type),
        )

    uep_failed, uep_defined = jobs(WorkflowStage.UEP, "castep_uep_source")
    _uep_sync_definition(service, document, host, {"row_1": uep_failed})
    _uep_sync_definition(service, document, host, {"row_1": uep_defined})
    uep_target = _uep_sync_definition(service, document, host)
    relax_failed, relax_defined = jobs(
        WorkflowStage.PRISTINE_RELAXATION, "castep_pristine_relaxation"
    )
    pristine_sync_definition(service, document, host, job_ids_by_label={"row_1": relax_failed})
    pristine_sync_definition(service, document, host, job_ids_by_label={"row_1": relax_defined})
    pristine_target = pristine_sync_definition(service, document, host)
    context = make_context(document=document)
    uep = UepController(context, _stub_uep_deps(), _FakeUepView())
    pristine = PristineRelaxationController(
        context,
        stub_relaxation_deps(),
        FakeRelaxationView(),
    )

    uep.sync_mappings(uep_target)
    pristine.sync_mappings(pristine_target)

    assert uep_target.parameters["job_ids_by_label"] == {"row_1": uep_failed}
    assert pristine_target.parameters["job_ids_by_label"] == {"row_1": relax_defined}


def test_uep_controller_remove_rows_drops_the_row_binding(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    definition = _uep_sync_definition(service, document, host, {"row_1": "1"})
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(),
        _FakeUepView(),
    )

    assert controller.remove_rows(["row_1"]) == (definition.id,)
    assert definition.id not in document.calculations


def test_uep_controller_materialize_gives_a_row_its_own_folder_when_another_job_has_that_name(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    output_root = document.project_root / "files" / "uep"
    service.register_uep_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "uep", "rows": [{"label": "row1"}]},
        output_directory=output_root,
    )
    other = _uep_job(service, document, "uep_row1")
    taken = output_root / other.label
    taken.mkdir(parents=True)
    (taken / "uep_row1.cell").write_text("another job's cell", encoding="utf-8")
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: output_root,
        job_output_directory=lambda job: output_root / job.label,
    )
    deps = _stub_uep_deps()
    controller = UepController(context, deps, _FakeUepView())

    (job,) = controller.materialize(["row1"])

    assert job.label == "uep_row1_2"
    assert (output_root / job.label / f"{job.label}.cell").is_file()
    assert (taken / "uep_row1.cell").read_text(encoding="utf-8") == "another job's cell"


# --------------------------------------------------------------------------- #
# The UEP page: source structures, form state, Configure and row removal
# --------------------------------------------------------------------------- #


def _messages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    shown: list[tuple[str, str, str]] = []
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            uep_module.QMessageBox,
            kind,
            lambda _parent, title, text, *_args, kind=kind: shown.append((kind, title, text)),
        )
    return shown


def test_refresh_source_structures_offers_the_host_and_its_relaxations(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = Structure(
        label="Relaxed",
        lattice_vectors=host.lattice_vectors,
        species=["Ge"],
        fractional_positions=host.fractional_positions,
        origin="pristine_relaxation",
        parent_structure_id=host.id,
    )
    service.add_structure(document, relaxed)
    attach_pristine_relaxation_result(document, relaxed)
    view = _FakeUepView()
    controller = UepController(make_context(document=document), _stub_uep_deps(), view)

    controller.refresh_source_structures()
    controller.select_source_structure(f"  {relaxed.id}  ")

    host_option = {"id": str(host.id), "label": "Host"}
    relaxed_option = {"id": str(relaxed.id), "label": "Relaxed"}
    assert view.source_options == [
        ([host_option, relaxed_option], str(host.id), "Using source structure: Host"),
        ([host_option, relaxed_option], str(relaxed.id), "Using source structure: Relaxed"),
    ]
    assert view.species_options == [("Si",), ("Ge",)]
    assert controller.selected_source_structure() is relaxed
    assert document.ui_state["uep_form"] == {"selected_source_structure_id": str(relaxed.id)}


def test_refresh_source_structures_without_a_project_or_host(tmp_path: Path) -> None:
    view = _FakeUepView()
    UepController(make_context(document=None), _stub_uep_deps(), view).refresh_source_structures()

    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    document.project.host_structure_id = None
    UepController(
        make_context(document=document), _stub_uep_deps(), view
    ).refresh_source_structures()

    assert view.source_options == [
        ([], None, "Create or open a project first."),
        ([], None, "Load a host structure before configuring the UEP workflow."),
    ]
    assert view.species_options == [(), ()]


def test_select_source_structure_refreshes_the_page_defaults(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    document.ui_state["uep_form"] = {"selected_source_structure_id": str(host.id)}
    refreshes: list[str] = []
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(refresh_workflow_defaults=lambda: refreshes.append("defaults")),
        _FakeUepView(),
    )

    controller.select_source_structure("")

    assert document.ui_state["uep_form"] == {}
    assert refreshes == ["defaults"]
    # Without a project nothing is selected or refreshed.
    UepController(
        make_context(document=None),
        _stub_uep_deps(refresh_workflow_defaults=lambda: refreshes.append("defaults")),
        _FakeUepView(),
    ).select_source_structure(str(host.id))
    assert refreshes == ["defaults"]


def test_store_form_state_refreshes_the_defaults_once_when_they_change_the_form(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    refreshes: list[str] = []
    controller: UepController

    def _refresh() -> None:
        refreshes.append("defaults")
        # Pushing the defaults changes the form, which stores it again.
        controller.store_form_state({"name_prefix": "again"})

    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(refresh_workflow_defaults=_refresh),
        _FakeUepView(),
    )

    controller.store_form_state({"name_prefix": "uep"})

    assert refreshes == ["defaults"]
    assert document.ui_state["uep_form"] == {"name_prefix": "again"}


def test_store_form_state_does_nothing_while_the_window_closes(tmp_path: Path) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    refreshes: list[str] = []
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(
            refresh_workflow_defaults=lambda: refreshes.append("defaults"),
            shutting_down=lambda: True,
        ),
        _FakeUepView(),
    )

    controller.store_form_state({"name_prefix": "uep"})

    assert "uep_form" not in document.ui_state
    assert refreshes == []


def test_configure_registers_the_active_definition_on_the_selected_structure(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    calls: list[str] = []
    statuses: list[str] = []
    view = _FakeUepView()
    controller = UepController(
        make_context(document=document, project_service=service, statuses=statuses),
        _stub_uep_deps(
            note_kpoint_adjustments=lambda _expansion: calls.append("kpoints"),
            refresh_journal_view=lambda: calls.append("journal"),
        ),
        view,
    )

    controller.configure(
        UepConfig(name_prefix="uep", rows=(UepSourceRow(label="a"), UepSourceRow(label="b")))
    )

    definition = controller.active_definition()
    assert definition is not None
    assert definition.input_structure_ids == [host.id]
    assert [row["label"] for row in definition.parameters["configuration"]["rows"]] == ["a", "b"]
    assert document.ui_state[UepController.active_key] == str(definition.id)
    assert calls == ["kpoints", "journal"]
    assert view.runtime_states[-1] == {
        "a": UepRunState(status="ready"),
        "b": UepRunState(status="ready"),
    }
    assert statuses == ["Configured 2 UEP source jobs; input files will be generated on submission"]


def test_configure_refuses_without_a_project_or_a_source_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _messages(monkeypatch)
    config = UepConfig(rows=(UepSourceRow(label="a"),))
    UepController(make_context(document=None), _stub_uep_deps(), _FakeUepView()).configure(config)

    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    document.project.host_structure_id = None
    UepController(
        make_context(document=document, project_service=service), _stub_uep_deps(), _FakeUepView()
    ).configure(config)

    assert shown == [
        ("information", "No project", "Create or open a project first."),
        (
            "warning",
            "No source structure",
            "Load a host structure or select a pristine-relaxed structure first.",
        ),
    ]
    assert not document.calculations


def test_configure_reports_a_configuration_the_adapter_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _messages(monkeypatch)
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)

    def _refuse(**_kwargs):
        raise ValueError("bad row")

    monkeypatch.setattr(uep_module, "expand_uep_jobs", _refuse)
    UepController(
        make_context(document=document, project_service=service), _stub_uep_deps(), _FakeUepView()
    ).configure(UepConfig(rows=(UepSourceRow(label="a"),)))

    assert shown == [("warning", "UEP setup invalid", "bad row")]
    assert not document.calculations


# --------------------------------------------------------------------------- #
# Row removal (the base's remove_keys with LabelledRowController's hooks)
# --------------------------------------------------------------------------- #


class _RemovalDialog:
    """An open analysis window, recording ``close``.

    Like the real window, it hands on its layout as it closes (``on_close``).
    """

    def __init__(self, on_close: Callable[[], None] = lambda: None) -> None:
        self.closed = 0
        self.on_close = on_close

    def close(self) -> None:
        self.closed += 1
        self.on_close()


def _removal_page(tmp_path: Path, *, file_answer: str | None = "delete", save: bool = False):
    """Rows ``row_1`` (completed) and ``row_2`` (running), each with a job folder holding files.

    Returns ``(controller, view, window, document, root, jobs, persisted, refreshes)``;
    ``refreshes`` records the Generation page's and the Journal's refreshes (a removal
    rebuilds Generation; the Journal's cards come from provenance, which stays).
    """

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    root = document.project_root / "files" / "uep"
    jobs = {label: _uep_job(service, document, f"uep_{label}") for label in ("row_1", "row_2")}
    set_job_state(jobs["row_1"], JobStatus.COMPLETED)
    set_job_state(jobs["row_2"], "running")
    definition = service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(
            UepConfig(rows=(UepSourceRow(label="row_1"), UepSourceRow(label="row_2")))
        ),
        output_directory=root,
        job_ids_by_label={label: str(job.id) for label, job in jobs.items()},
    )
    document.ui_state[UepController.active_key] = str(definition.id)
    for job in jobs.values():
        (root / job.label).mkdir(parents=True)
        (root / job.label / f"{job.label}.cell").write_text("cell")
    form = {"name_prefix": "uep", "rows": [{"label": "row_1"}, {"label": "row_2"}]}
    document.ui_state["uep_form"] = copy.deepcopy(form)
    if save:
        service.save_project(document)
    window = RecordingSweepWindow(file_answer=file_answer)
    persisted: list[str] = []
    refreshes: list[str] = []
    context = make_context(
        document=document,
        project_service=service,
        window=window,
        persisted=persisted,
        job_output_directory=lambda job: root / job.label,
        definition_output_directory=lambda _definition: root,
    )
    view = _FakeUepView(form)
    controller = UepController(
        context,
        _stub_uep_deps(
            refresh_generation_table=lambda: refreshes.append("generation"),
            refresh_journal_view=lambda: refreshes.append("journal"),
        ),
        view,
    )
    return controller, view, window, document, root, jobs, persisted, refreshes


def test_a_removed_uep_row_asks_about_its_files_and_takes_its_job(tmp_path: Path) -> None:
    controller, view, window, document, root, jobs, persisted, refreshes = _removal_page(
        tmp_path, save=True
    )

    controller.remove_keys(["row_1"])

    assert [question["title"] for question in window.file_questions] == ["Remove row with files"]
    assert window.file_questions[0]["text"] == "Row row_1 has associated files in uep_row_1."
    assert window.file_questions[0]["keep_text"] == "or 'Cancel' to keep the row entry."
    assert window.cancelled == []
    assert jobs["row_1"].id not in document.jobs
    assert not (root / "uep_row_1").exists()
    assert view.dropped == [["row_1"]]
    assert [row["label"] for row in document.ui_state["uep_form"]["rows"]] == ["row_2"]
    assert window.cleanup_reports == ["Removed 1 UEP row"]
    assert window.window_refreshes == ["jobs_table"]
    assert persisted == ["UEP rows were removed, but autosave failed."]
    # The Generation page lists the searches of the jobs that are left.
    assert refreshes == ["generation"]


def test_a_removed_running_uep_row_cancels_its_job_first(tmp_path: Path) -> None:
    controller, view, window, document, root, jobs, _persisted, _refreshes = _removal_page(tmp_path)

    assert controller.cancelled_job_count(["row_1", "row_2"]) == 1
    controller.remove_keys(["row_1", "row_2"])

    assert window.cancelled == [[jobs["row_2"].id]]
    assert [question["text"] for question in window.file_questions] == [
        "Row row_1 (1 of 2 being removed) has associated files in uep_row_1.",
        "Row row_2 (2 of 2 being removed) has associated files in uep_row_2.",
    ]
    assert all(job.id not in document.jobs for job in jobs.values())
    assert not (root / "uep_row_1").exists() and not (root / "uep_row_2").exists()
    assert view.dropped == [["row_1", "row_2"]]
    assert window.cleanup_reports == ["Removed 2 UEP rows"]


def test_cancel_at_a_uep_file_question_leaves_everything(tmp_path: Path) -> None:
    controller, view, window, document, root, jobs, persisted, refreshes = _removal_page(
        tmp_path, file_answer=None, save=True
    )
    dialog = _RemovalDialog()
    controller.analysis_dialogs[jobs["row_1"].id] = dialog  # type: ignore[assignment]

    controller.remove_keys(["row_1", "row_2"])

    assert len(window.file_questions) == 1
    assert window.cancelled == []
    assert all(job.id in document.jobs for job in jobs.values())
    assert all((root / job.label).is_dir() for job in jobs.values())
    assert view.dropped == []
    assert len(document.ui_state["uep_form"]["rows"]) == 2
    assert (window.cleanup_reports, window.window_refreshes, persisted, refreshes) == (
        [],
        [],
        [],
        [],
    )
    assert dialog.closed == 0


def test_a_removed_uep_rows_analysis_window_closes_and_its_layout_goes(tmp_path: Path) -> None:
    controller, _view, _window, document, _root, jobs, _persisted, _refreshes = _removal_page(
        tmp_path
    )
    removed = _RemovalDialog(
        # The window hands on its layout as it closes, after its job went.
        lambda: controller.analysis_state_changed(jobs["row_1"].id, {"current_tab": 2})
    )
    kept = _RemovalDialog()
    controller.analysis_dialogs[jobs["row_1"].id] = removed  # type: ignore[assignment]
    controller.analysis_dialogs[jobs["row_2"].id] = kept  # type: ignore[assignment]
    document.ui_state[UEP_ANALYSIS_STATES_KEY] = {
        str(jobs["row_1"].id): {"current_tab": 1},
        str(jobs["row_2"].id): {"current_tab": 0},
    }
    # Stored while the job had no run, so not among the job's own results.
    store_search(
        document, jobs["row_1"].id, results=[fake_optimization((0.1, 0.2, 0.3), total=-1.0)]
    )

    controller.remove_keys(["row_1"])

    assert uep_batch_search(document, jobs["row_1"].id) is None
    assert (removed.closed, kept.closed) == (1, 0)
    assert list(controller.analysis_dialogs) == [jobs["row_2"].id]
    assert document.ui_state[UEP_ANALYSIS_STATES_KEY] == {str(jobs["row_2"].id): {"current_tab": 0}}


def test_a_uep_row_whose_folder_cannot_be_updated_keeps_its_job_and_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, window, document, root, jobs, _persisted, refreshes = _removal_page(tmp_path)
    dialog = _RemovalDialog()
    controller.analysis_dialogs[jobs["row_1"].id] = dialog  # type: ignore[assignment]

    def fail(_path: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(controller._context.job_file_cleanup, "delete_path", fail)

    controller.remove_keys(["row_1"])

    assert [title for title, _text in window.warnings] == ["File cleanup failed"]
    assert window.warnings[0][1].startswith("Could not update files for row row_1:")
    assert jobs["row_1"].id in document.jobs and (root / "uep_row_1").is_dir()
    assert view.dropped == []
    assert dialog.closed == 0
    assert refreshes == []


def _bind_row_1_elsewhere(
    service,
    document,
    root,
    *,
    structure: Structure | None = None,
    status: object = JobStatus.COMPLETED,
    activate: bool = False,
) -> Job:
    """Bind ``row_1`` to another job, with files, in another definition.

    On ``structure`` when given (another source structure), else on the active
    definition's own structure. The new definition is active with ``activate``,
    as when its structure is the one on show.
    """

    active = document.calculations[UUID(document.ui_state[UepController.active_key])]
    job = _uep_job(service, document, "uep_row_1_other")
    set_job_state(job, status)
    other = service.register_uep_definition(
        document,
        input_structure_id=structure.id if structure is not None else active.input_structure_ids[0],
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="row_1"),))),
        output_directory=root,
        job_ids_by_label={"row_1": str(job.id)},
    )
    document.ui_state[UepController.active_key] = str((other if activate else active).id)
    (root / job.label).mkdir(parents=True)
    (root / job.label / f"{job.label}.cell").write_text("cell")
    return job


def test_a_uep_row_is_removed_with_its_jobs_on_every_source_structure(tmp_path: Path) -> None:
    # A UEP row is one row: removing it while the relaxed structure is on show
    # also takes its job on the host, asking about each folder.
    controller, _view, window, document, root, jobs, _persisted, _refreshes = _removal_page(
        tmp_path
    )
    host_definition_id = UUID(document.ui_state[UepController.active_key])
    service = controller._context.project_service
    relaxed = Structure(
        label="Relaxed host",
        lattice_vectors=[[4.1, 0.0, 0.0], [0.0, 4.1, 0.0], [0.0, 0.0, 4.1]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, relaxed)
    other = _bind_row_1_elsewhere(
        service, document, root, structure=relaxed, status="running", activate=True
    )

    assert controller.cancelled_job_count(["row_1"]) == 1
    controller.remove_keys(["row_1"])

    assert sorted(question["text"] for question in window.file_questions) == [
        "Row row_1 has associated files in uep_row_1.",
        "Row row_1 has associated files in uep_row_1_other.",
    ]
    assert window.cancelled == [[other.id]]
    assert jobs["row_1"].id not in document.jobs and other.id not in document.jobs
    assert not (root / "uep_row_1").exists() and not (root / other.label).exists()
    # Back on the host, no definition binds the label.
    document.ui_state[UepController.active_key] = str(host_definition_id)
    assert all(
        "row_1" not in definition.parameters.get("job_ids_by_label", {})
        for definition in document.calculations.values()
    )
    assert "row_1" not in controller.build_states()


def test_a_uep_row_that_keeps_one_of_its_jobs_lets_go_of_the_other_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, _window, document, root, jobs, _persisted, refreshes = _removal_page(tmp_path)
    service = controller._context.project_service
    other = _bind_row_1_elsewhere(service, document, root)
    service.save_project(document)
    document.ui_state[UEP_ANALYSIS_STATES_KEY] = {str(other.id): {"current_tab": 1}}
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_row_1(path: Path) -> None:
        if path.name == "uep_row_1":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_row_1)
    saved_layouts: list[dict] = []
    monkeypatch.setattr(
        controller,
        "autosave_after_removal",
        lambda: saved_layouts.append(dict(document.ui_state[UEP_ANALYSIS_STATES_KEY])),
    )

    controller.remove_keys(["row_1"])

    # The row stays with the job whose folder could not go; the other job went.
    assert jobs["row_1"].id in document.jobs and other.id not in document.jobs
    assert view.dropped == []
    assert saved_layouts == [{}]
    assert refreshes == ["generation"]


def test_generation_is_rebuilt_once_the_removed_rows_left_their_definition(
    tmp_path: Path,
) -> None:
    controller, _view, _window, document, _root, _jobs, _persisted, _refreshes = _removal_page(
        tmp_path
    )
    definition_id = UUID(document.ui_state[UepController.active_key])
    seen: list[bool] = []
    controller._deps = dataclasses.replace(
        controller._deps,
        refresh_generation_table=lambda: seen.append(definition_id in document.calculations),
    )

    controller.remove_keys(["row_1", "row_2"])

    # The emptied definition is gone, so Generation reads the definition left active.
    assert seen == [False]


def test_without_a_project_uep_rows_just_leave_the_page() -> None:
    view = _FakeUepView({"rows": [{"label": "row_1"}]})
    controller = UepController(make_context(document=None), _stub_uep_deps(), view)

    controller.remove_keys(["row_1"])

    assert view.dropped == [["row_1"]]


def test_active_job_ids_reads_the_active_definitions_bindings(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    controller = UepController(make_context(document=document), _stub_uep_deps(), _FakeUepView())
    assert controller.active_job_ids() == set()

    job_id = uuid4()
    definition = _uep_sync_definition(service, document, host, {"row_1": str(job_id)})
    definition.parameters["job_ids_by_label"]["row_2"] = "not an id"
    document.ui_state[UepController.active_key] = str(definition.id)

    assert controller.active_job_ids() == {job_id}


def test_active_job_ids_spans_all_source_structures_and_excludes_superseded_definitions(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed A")
    service.add_structure(document, relaxed)
    controller = UepController(make_context(document=document), _stub_uep_deps(), _FakeUepView())

    # Superseded host definition (older) vs active host definition (newer), plus relaxed definition.
    stale_host_job = uuid4()
    active_host_job = uuid4()
    relaxed_job = uuid4()
    _uep_sync_definition(service, document, host, {"row_1": str(stale_host_job)})
    _uep_sync_definition(service, document, host, {"row_1": str(active_host_job)})
    relaxed_def = _uep_sync_definition(service, document, relaxed, {"row_1": str(relaxed_job)})
    document.ui_state[UepController.active_key] = str(relaxed_def.id)

    # Generation sees both structures' active jobs, never the superseded host job, regardless of selection.
    assert controller.active_job_ids() == {active_host_job, relaxed_job}
    controller.select_source_structure(str(relaxed.id))
    assert controller.active_job_ids() == {active_host_job, relaxed_job}
    controller.select_source_structure(str(host.id))
    assert controller.active_job_ids() == {active_host_job, relaxed_job}


def _relaxed_source(
    host: Structure,
    label: str,
    *,
    lattice: float = 4.2,
    document: ProjectDocument | None = None,
) -> Structure:
    relaxed = Structure(
        label=label,
        lattice_vectors=[[lattice, 0.0, 0.0], [0.0, lattice, 0.0], [0.0, 0.0, lattice]],
        species=list(host.species),
        fractional_positions=[list(pos) for pos in host.fractional_positions],
        origin="pristine_relaxation",
        parent_structure_id=host.id,
    )
    if document is not None:
        attach_pristine_relaxation_result(document, relaxed)
    return relaxed


def test_switching_source_structure_shows_each_structures_own_row_states(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed A", document=document)
    relaxed_empty = _relaxed_source(host, "Relaxed Empty", lattice=4.3, document=document)
    service.add_structure(document, relaxed)
    service.add_structure(document, relaxed_empty)
    root = document.project_root / "files" / "uep"

    host_completed = _uep_job(service, document, "uep_source_02")
    set_job_state(host_completed, JobStatus.COMPLETED)
    host_run = CalculationRun(job_id=host_completed.id, status=JobStatus.COMPLETED)
    host_result = Result(
        calculation_run_id=host_run.id,
        data={"total_energy": -12.5, "density_available": True},
    )
    host_run.result_id = host_result.id
    document.runs[host_run.id] = host_run
    document.results[host_result.id] = host_result

    host_running = _uep_job(service, document, "uep_source_03")
    set_job_state(host_running, "running")

    host_def = service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(
            UepConfig(rows=(UepSourceRow(label="source_02"), UepSourceRow(label="source_03")))
        ),
        output_directory=root,
        job_ids_by_label={
            "source_02": str(host_completed.id),
            "source_03": str(host_running.id),
        },
    )

    relaxed_failed = _uep_job(service, document, "uep_source_02_2")
    set_job_state(relaxed_failed, "failed")
    relaxed_def = service.register_uep_definition(
        document,
        input_structure_id=relaxed.id,
        parameters=serialize_uep_config(
            UepConfig(rows=(UepSourceRow(label="source_02"), UepSourceRow(label="source_03")))
        ),
        output_directory=root,
        job_ids_by_label={"source_02": str(relaxed_failed.id)},
    )
    # Start on relaxed (the most recently configured definition).
    document.ui_state[UepController.active_key] = str(relaxed_def.id)
    document.ui_state["uep_form"] = {"selected_source_structure_id": str(relaxed.id)}

    view = _FakeUepView()
    window = RecordingSweepWindow()
    refreshes: list[str] = []
    context = make_context(
        document=document,
        project_service=service,
        window=window,
        run_for_job=lambda job_id: host_run if job_id == host_completed.id else None,
        definition_output_directory=lambda _defn: root,
    )
    controller = UepController(
        context,
        _stub_uep_deps(
            refresh_workflow_defaults=lambda: refreshes.append("defaults"),
            refresh_generation_table=lambda: refreshes.append("generation"),
        ),
        view,
    )

    # On relaxed: source_02 is failed and source_03 is ready; active_job_ids spans all structures.
    all_active_jobs = {host_completed.id, host_running.id, relaxed_failed.id}
    assert controller.active_definition() is relaxed_def
    assert controller.build_states()["source_02"].status == "failed"
    assert controller.build_states()["source_03"].status == "ready"
    assert controller.jobs_for_keys(["source_02", "source_03"]) == [relaxed_failed]
    assert controller.active_job_ids() == all_active_jobs

    # Switch back to host: source_02 is completed and source_03 is running.
    controller.select_source_structure(str(host.id))
    assert controller.active_definition() is host_def
    assert view.runtime_states[-1]["source_02"] == UepRunState(
        status="completed",
        total_energy=-12.5,
        job_id=host_completed.id,
        job_label=host_completed.label,
        density_available=True,
        ran_supercell_matrix=None,
        ran_parameters={},
        ran_added_advanced=(),
    )
    assert view.runtime_states[-1]["source_03"].status == "running"
    assert view.runtime_states[-1]["source_03"].job_id == host_running.id
    assert controller.jobs_for_keys(["source_02", "source_03"]) == [host_completed, host_running]
    assert controller.active_job_ids() == all_active_jobs
    assert refreshes == ["defaults"]
    assert window.window_refreshes == ["jobs_table"]

    # Switch to a relaxed structure with no UEP definition yet: empty states (all rows ready),
    # while Generation still sees active UEP jobs across the other structures.
    controller.select_source_structure(str(relaxed_empty.id))
    assert controller.active_definition() is None
    assert controller.build_states() == {}
    assert view.runtime_states[-1] == {}
    assert controller.jobs_for_keys(["source_02", "source_03"]) == []
    assert controller.active_job_ids() == all_active_jobs
    assert UepController.active_key not in document.ui_state


def test_sync_mappings_never_copies_jobs_across_different_source_structures(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed")
    service.add_structure(document, relaxed)
    root = document.project_root / "files" / "uep"

    host_job = _uep_job(service, document, "uep_row_1")
    set_job_state(host_job, JobStatus.COMPLETED)
    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="row_1"),))),
        output_directory=root,
        job_ids_by_label={"row_1": str(host_job.id)},
    )
    relaxed_def = service.register_uep_definition(
        document,
        input_structure_id=relaxed.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="row_1"),))),
        output_directory=root,
    )
    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: root,
        ),
        _stub_uep_deps(),
        _FakeUepView(),
    )

    controller.sync_mappings(relaxed_def)

    assert relaxed_def.parameters.get("job_ids_by_label", {}) == {}


def test_same_row_on_second_source_structure_uses_its_own_folder_and_removal_takes_both(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed", document=document)
    service.add_structure(document, relaxed)
    root = document.project_root / "files" / "uep"

    window = RecordingSweepWindow(file_answer="delete")
    view = _FakeUepView({"name_prefix": "uep", "rows": [{"label": "source_02"}]})
    context = make_context(
        document=document,
        project_service=service,
        window=window,
        definition_output_directory=lambda _defn: root,
        job_output_directory=lambda job: root / job.label,
    )
    controller = UepController(context, _stub_uep_deps(), view)

    config = UepConfig(name_prefix="uep", rows=(UepSourceRow(label="source_02"),))
    controller.configure(config)
    (host_job,) = controller.materialize(["source_02"])
    set_job_state(host_job, JobStatus.COMPLETED)
    host_dir = root / host_job.label
    (host_dir / f"{host_job.label}.den_fmt").write_text("host density", encoding="utf-8")

    # Switch to relaxed, configure, and materialize the same label: must not overwrite host files.
    controller.select_source_structure(str(relaxed.id))
    assert controller.build_states() == {}
    controller.configure(config)
    (relaxed_job,) = controller.materialize(["source_02"])

    assert relaxed_job.id != host_job.id
    assert relaxed_job.label != host_job.label
    assert (host_dir / f"{host_job.label}.den_fmt").read_text(encoding="utf-8") == "host density"
    assert (root / relaxed_job.label / f"{relaxed_job.label}.cell").is_file()

    # Switching back to host still resolves host's completed job.
    controller.select_source_structure(str(host.id))
    assert controller.build_states()["source_02"].job_id == host_job.id
    assert controller.build_states()["source_02"].status == "completed"

    # Removing the row still removes its jobs on BOTH source structures (Q7 rule).
    controller.select_source_structure(str(relaxed.id))
    controller.remove_keys(["source_02"])
    assert host_job.id not in document.jobs
    assert relaxed_job.id not in document.jobs
    assert not host_dir.exists()
    assert not (root / relaxed_job.label).exists()


def test_reveal_job_switches_to_the_source_structure_holding_the_job(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed", document=document)
    service.add_structure(document, relaxed)
    root = document.project_root / "files" / "uep"

    host_job = _uep_job(service, document, "uep_source_02")
    set_job_state(host_job, JobStatus.COMPLETED)
    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(host_job.id)},
    )
    document.ui_state["uep_form"] = {"selected_source_structure_id": str(relaxed.id)}

    view = _FakeUepView()
    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: root,
        ),
        _stub_uep_deps(),
        view,
    )
    assert controller.key_for_job(host_job.id) is None

    controller.reveal_job(host_job.id)

    assert controller.selected_source_structure() is host
    assert controller.key_for_job(host_job.id) == "source_02"


def test_open_analysis_blocks_legacy_folder_shared_across_source_structures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _messages(monkeypatch)
    opened: list[object] = []
    monkeypatch.setattr(
        uep_module, "UepAnalysisDialog", lambda **kwargs: opened.append(kwargs) or object()
    )
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed")
    service.add_structure(document, relaxed)
    root = document.project_root / "files" / "uep"

    # Legacy state: both host and relaxed jobs point to the same folder on disk.
    host_job = _uep_job(service, document, "uep_source_02")
    relaxed_job = _uep_job(service, document, "uep_source_02")
    set_job_state(host_job, JobStatus.COMPLETED)
    set_job_state(relaxed_job, JobStatus.COMPLETED)
    shared_dir = root / "uep_source_02"
    shared_dir.mkdir(parents=True)
    (shared_dir / "uep_source_02.den_fmt").write_text("relaxed density", encoding="utf-8")
    (shared_dir / "uep_source_02.castep").write_text("castep", encoding="utf-8")

    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(host_job.id)},
    )
    service.register_uep_definition(
        document,
        input_structure_id=relaxed.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(relaxed_job.id)},
    )

    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: root,
            job_output_directory=lambda job: root / job.label,
        ),
        _stub_uep_deps(),
        _FakeUepView(),
    )

    controller.select_source_structure(str(host.id))
    controller.open_analysis("source_02")
    controller.select_source_structure(str(relaxed.id))
    controller.open_analysis("source_02")

    assert opened == []
    assert [title for _kind, title, _text in shown] == [
        "UEP files unavailable",
        "UEP files unavailable",
    ]
    assert all("Another job shares this output folder" in text for _kind, _title, text in shown)


def test_open_analysis_allows_completed_same_structure_retry_sharing_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _messages(monkeypatch)
    opened: list[dict[str, object]] = []

    class _FakeSignal:
        def connect(self, _slot) -> None:
            pass

    class _FakeDialog:
        def __init__(self, **kwargs: object) -> None:
            opened.append(dict(kwargs))
            self.state_changed = _FakeSignal()
            self.search_changed = _FakeSignal()
            self.destroyed = _FakeSignal()
            self.shown = False

        def setModal(self, _modal: bool) -> None:
            pass

        def setProperty(self, _name: str, _value: object) -> None:
            pass

        def show(self) -> None:
            self.shown = True

        def raise_(self) -> None:
            pass

        def activateWindow(self) -> None:
            pass

    monkeypatch.setattr(uep_module, "UepAnalysisDialog", _FakeDialog)
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    root = document.project_root / "files" / "uep"

    # Earlier failed run and newer completed retry on the same source structure share one folder.
    failed_job = _uep_job(service, document, "uep_source_02")
    completed_job = _uep_job(service, document, "uep_source_02")
    set_job_state(failed_job, "failed")
    set_job_state(completed_job, JobStatus.COMPLETED)
    shared_dir = root / "uep_source_02"
    shared_dir.mkdir(parents=True)
    den_fmt = shared_dir / "uep_source_02.den_fmt"
    castep = shared_dir / "uep_source_02.castep"
    den_fmt.write_text("host density", encoding="utf-8")
    castep.write_text("castep", encoding="utf-8")

    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(failed_job.id)},
    )
    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(completed_job.id)},
    )

    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: root,
            job_output_directory=lambda job: root / job.label,
        ),
        _stub_uep_deps(),
        _FakeUepView(),
    )

    controller.select_source_structure(str(host.id))
    controller.open_analysis("source_02")

    assert shown == []
    assert len(opened) == 1
    assert opened[0]["source_job_label"] == "uep_source_02"
    assert opened[0]["source_structure_id"] == host.id
    assert opened[0]["den_fmt_path"] == den_fmt
    assert opened[0]["castep_path"] == castep
    assert completed_job.id in controller.analysis_dialogs


def test_plan_new_job_avoids_other_structures_claimed_folders_even_when_missing_on_disk(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed_a = _relaxed_source(host, "Relaxed A", document=document)
    relaxed_b = _relaxed_source(host, "Relaxed B", lattice=4.3, document=document)
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)
    root = document.project_root / "files" / "uep"

    # Both earlier structures hold job records whose folders are absent on disk.
    host_job = _uep_job(service, document, "uep_source_02")
    set_job_state(host_job, JobStatus.COMPLETED)
    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(host_job.id)},
    )
    relaxed_a_job = _uep_job(service, document, "uep_source_02_2")
    set_job_state(relaxed_a_job, "failed")
    service.register_uep_definition(
        document,
        input_structure_id=relaxed_a.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_02"),))),
        output_directory=root,
        job_ids_by_label={"source_02": str(relaxed_a_job.id)},
    )
    assert not (root / "uep_source_02").exists()
    assert not (root / "uep_source_02_2").exists()

    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: root,
        job_output_directory=lambda job: root / job.label,
    )
    controller = UepController(context, _stub_uep_deps(), _FakeUepView())
    controller.select_source_structure(str(relaxed_b.id))
    controller.configure(UepConfig(name_prefix="uep", rows=(UepSourceRow(label="source_02"),)))

    (relaxed_b_job,) = controller.materialize(["source_02"])

    assert relaxed_b_job.label == "uep_source_02_3"
    assert (
        context.job_file_cleanup.jobs_in_another_jobs_folder(
            [relaxed_b_job], together=controller.folder_sharers
        )
        == []
    )


def test_same_structure_retry_and_reconfigure_do_not_overwrite_other_structure_job(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed_source(host, "Relaxed", document=document)
    service.add_structure(document, relaxed)
    root = document.project_root / "files" / "uep"

    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: root,
        job_output_directory=lambda job: root / job.label,
    )
    controller = UepController(context, _stub_uep_deps(), _FakeUepView())

    base_config = UepConfig(name_prefix="uep", rows=(UepSourceRow(label="source_02"),))
    controller.configure(base_config)
    (host_job,) = controller.materialize(["source_02"])
    set_job_state(host_job, JobStatus.COMPLETED)
    host_den = root / host_job.label / f"{host_job.label}.den_fmt"
    host_den.write_text("host density", encoding="utf-8")

    # Run and fail source_02 on relaxed; re-running on relaxed stays in relaxed's own folder.
    controller.select_source_structure(str(relaxed.id))
    controller.configure(base_config)
    (relaxed_job,) = controller.materialize(["source_02"])
    assert relaxed_job.label == "uep_source_02_2"
    set_job_state(relaxed_job, "failed")
    assert controller.folder_sharers(relaxed_job) == {relaxed_job.id}
    assert host_job.id not in controller.folder_sharers(relaxed_job)

    # Reconfiguring source_02 on relaxed creates a new job without touching host's folder.
    reconfigured = UepConfig(
        name_prefix="uep",
        rows=(UepSourceRow(label="source_02", parameter_values={"cut_off_energy": 600.0}),),
    )
    controller.configure(reconfigured)
    (retried_job,) = controller.materialize(["source_02"])
    assert retried_job.label != host_job.label
    assert host_den.read_text(encoding="utf-8") == "host density"


def test_reveal_job_ignores_removed_or_former_host_source_structures(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    old_host = _relaxed_source(host, "Old host", lattice=3.9)
    old_host.origin = "imported"
    old_host.parent_structure_id = None
    service.add_structure(document, old_host)
    root = document.project_root / "files" / "uep"

    orphan_job = _uep_job(service, document, "uep_old")
    service.register_uep_definition(
        document,
        input_structure_id=old_host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="old"),))),
        output_directory=root,
        job_ids_by_label={"old": str(orphan_job.id)},
    )
    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: root,
        ),
        _stub_uep_deps(),
        _FakeUepView(),
    )

    controller.reveal_job(orphan_job.id)

    assert controller.selected_source_structure() is host
    assert controller.key_for_job(orphan_job.id) is None


def test_removing_row_from_unconfigured_structure_counts_and_cancels_hidden_host_job(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed_empty = _relaxed_source(host, "Relaxed Empty", document=document)
    service.add_structure(document, relaxed_empty)
    root = document.project_root / "files" / "uep"

    host_running = _uep_job(service, document, "uep_source_03")
    set_job_state(host_running, "running")
    service.register_uep_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_uep_config(UepConfig(rows=(UepSourceRow(label="source_03"),))),
        output_directory=root,
        job_ids_by_label={"source_03": str(host_running.id)},
    )
    document.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed_empty.id),
        "rows": [{"label": "source_03"}],
    }
    window = RecordingSweepWindow(file_answer="delete")
    view = _FakeUepView(document.ui_state["uep_form"])
    controller = UepController(
        make_context(
            document=document,
            project_service=service,
            window=window,
            definition_output_directory=lambda _defn: root,
            job_output_directory=lambda job: root / job.label,
        ),
        _stub_uep_deps(),
        view,
    )

    assert controller.build_states() == {}
    assert controller.cancelled_job_count(["source_03"]) == 1
    assert controller.submitted_job_count(["source_03"]) == 1

    controller.remove_keys(["source_03"])

    assert window.cancelled == [[host_running.id]]
    assert host_running.id not in document.jobs
    assert view.dropped == [["source_03"]]


# --------------------------------------------------------------------------- #
# The analysis windows
# --------------------------------------------------------------------------- #


def _completed_uep_row(service, document, host, *, status=JobStatus.COMPLETED):
    job = _uep_job(service, document, "uep_row_1")
    set_job_state(job, status)
    definition = _uep_sync_definition(service, document, host, {"row_1": str(job.id)})
    document.ui_state[UepController.active_key] = str(definition.id)
    return job


def test_open_analysis_refuses_rows_without_a_completed_job_or_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = _messages(monkeypatch)
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    def _controller(directory):
        context = make_context(document=document, job_output_directory=lambda _job: directory)
        return UepController(context, _stub_uep_deps(), _FakeUepView())

    _controller(output_dir).open_analysis("row_1")
    _completed_uep_row(service, document, host, status="failed")
    _controller(output_dir).open_analysis("row_1")
    _completed_uep_row(service, document, host)
    _controller(None).open_analysis("row_1")
    _controller(output_dir).open_analysis("row_1")
    _controller(output_dir).open_analysis("   ")

    missing_files = (
        "UEP analysis requires both `.den_fmt` and `.castep` files from the completed source job."
    )
    assert shown == [
        ("information", "No UEP workflow", "Configure and complete a UEP source job first."),
        ("information", "UEP source incomplete", "Only completed UEP source jobs can be analysed."),
        ("warning", "UEP files unavailable", "Could not locate the UEP job output directory."),
        ("warning", "UEP files unavailable", missing_files),
    ]


def test_analysis_state_and_search_are_not_kept_while_the_window_closes(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    job = _completed_uep_row(service, document, host)
    calls: list[str] = []
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(
            refresh_journal_view=lambda: calls.append("journal"),
            shutting_down=lambda: True,
        ),
        _FakeUepView(),
    )

    controller.analysis_state_changed(job.id, {"current_tab": 1})
    controller.search_changed(job.id, None)

    assert UEP_ANALYSIS_STATES_KEY not in document.ui_state
    assert calls == []


def test_flush_and_close_reach_every_analysis_window(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Dialog:
        def __init__(self, *, deleted: bool = False) -> None:
            self.deleted = deleted
            self.calls: list[str] = []

        def flush_pending_state(self) -> None:
            if self.deleted:
                raise RuntimeError("Internal C++ object already deleted.")
            self.calls.append("flush")

        def close(self) -> None:
            if self.deleted:
                raise RuntimeError("Internal C++ object already deleted.")
            self.calls.append("close")

    class _ChildDialog(QDialog):
        closes = 0

        def close(self) -> bool:
            type(self).closes += 1
            return super().close()

    monkeypatch.setattr(uep_module, "UepAnalysisDialog", _ChildDialog)
    parent = QWidget()
    child = _ChildDialog(parent)
    controller = UepController(
        make_context(), _stub_uep_deps(dialog_parent=lambda: parent), _FakeUepView()
    )
    live, deleted = _Dialog(), _Dialog(deleted=True)
    controller.analysis_dialogs.update({uuid4(): deleted, uuid4(): live})

    controller.flush_analysis_dialogs()
    controller.close_analysis_dialogs()

    assert live.calls == ["flush", "close"]
    assert _ChildDialog.closes == 1
    assert controller.analysis_dialogs == {}
    child.deleteLater()
    parent.deleteLater()


def test_sync_to_source_structures_normalizes_selection_active_key_defaults_and_rows(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host_a = muon_host_document(service, tmp_path)
    relaxed_a = _relaxed_source(host_a, "Relaxed A", document=document)
    service.add_structure(document, relaxed_a)

    job_a = _uep_job(service, document, "uep_row_1")
    set_job_state(job_a, JobStatus.COMPLETED)
    def_a = _uep_sync_definition(service, document, relaxed_a, {"row_1": str(job_a.id)})
    document.ui_state[UepController.active_key] = str(def_a.id)
    document.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed_a.id),
    }

    host_b = Structure(
        label="Host B",
        lattice_vectors=[[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 4.2]],
        species=["Mg", "O"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        origin="imported",
    )
    service.add_structure(document, host_b)
    document.project.host_structure_id = host_b.id

    refreshes: list[str] = []
    view = _FakeUepView()
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(refresh_workflow_defaults=lambda: refreshes.append("defaults")),
        view,
    )

    controller.sync_to_source_structures()

    assert document.ui_state["uep_form"] == {"name_prefix": "uep"}
    assert UepController.active_key not in document.ui_state
    assert view.source_options[-1] == (
        [{"id": str(host_b.id), "label": "Host B"}],
        str(host_b.id),
        "Using source structure: Host B",
    )
    assert view.species_options[-1] == ("Mg", "O")
    assert refreshes == ["defaults"]
    assert view.runtime_states[-1] == {}

    # When the active host DOES have a UEP definition, sync_to_source_structures binds it.
    job_b = _uep_job(service, document, "uep_row_1_2")
    set_job_state(job_b, "failed")
    def_b = _uep_sync_definition(service, document, host_b, {"row_1": str(job_b.id)})
    document.ui_state.pop(UepController.active_key, None)

    controller.sync_to_source_structures()

    assert document.ui_state[UepController.active_key] == str(def_b.id)
    assert view.runtime_states[-1]["row_1"].status == "failed"
    assert refreshes == ["defaults", "defaults"]

    # Without an open document, sync clears options, defaults and rows cleanly.
    no_doc_view = _FakeUepView()
    no_doc_refreshes: list[str] = []
    UepController(
        make_context(document=None),
        _stub_uep_deps(refresh_workflow_defaults=lambda: no_doc_refreshes.append("defaults")),
        no_doc_view,
    ).sync_to_source_structures()
    assert no_doc_view.source_options == [([], None, "Create or open a project first.")]
    assert no_doc_refreshes == ["defaults"]
    assert no_doc_view.runtime_states == [{}]


def test_sync_to_source_structures_only_if_changed_skips_redundant_rebuilds(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    refreshes: list[str] = []
    view = _FakeUepView()
    controller = UepController(
        make_context(document=document),
        _stub_uep_deps(refresh_workflow_defaults=lambda: refreshes.append("defaults")),
        view,
    )

    # First sync populates options and defaults; refresh_rows=False skips runtime state refresh.
    controller.sync_to_source_structures(refresh_rows=False, only_if_changed=True)
    assert len(view.source_options) == 1
    assert refreshes == ["defaults"]
    assert view.runtime_states == []

    # Repeated unchanged sync with only_if_changed=True is a no-op for picker and defaults.
    controller.sync_to_source_structures(refresh_rows=False, only_if_changed=True)
    assert len(view.source_options) == 1
    assert refreshes == ["defaults"]

    # Adding a completed pristine relaxation changes the signature and rebuilds options/defaults.
    relaxed = _relaxed_source(host, "Relaxed A", document=document)
    service.add_structure(document, relaxed)
    controller.sync_to_source_structures(refresh_rows=False, only_if_changed=True)
    assert len(view.source_options) == 2
    assert refreshes == ["defaults", "defaults"]

    # In-place lattice update (continued relaxation) also invalidates the signature.
    relaxed.lattice_vectors = [[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]]
    controller.sync_to_source_structures(refresh_rows=False, only_if_changed=True)
    assert len(view.source_options) == 3
    assert refreshes == ["defaults", "defaults", "defaults"]

    # Direct refresh_source_structures or clear_runtime_state invalidates the cache.
    controller.clear_runtime_state()
    controller.sync_to_source_structures(refresh_rows=False, only_if_changed=True)
    assert len(view.source_options) == 4
    assert refreshes == ["defaults", "defaults", "defaults", "defaults"]
