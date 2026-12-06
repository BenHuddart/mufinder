"""Tests for :class:`PristineRelaxationController`.

Covers submission, ``build_result`` on a real ``-out.cell``, derived-structure
lookups, row parameter edits, continuation, ``validate_artifacts`` and
definition maintenance.
"""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
import copy
import dataclasses
import os
from pathlib import Path

import pytest

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, Result, Structure
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.project_service import ProjectDocument, ProjectService

from mufinder.app.workflow_controllers.pristine_relaxation import PristineRelaxationController
from mufinder.app.workflow_config_codecs import (
    deserialize_pristine_relaxation_config,
    serialize_pristine_relaxation_config,
)

from tests.support.jobs import set_job_state
from tests.support.structures import host_structure
from tests.support.controllers import (
    FakeRelaxationView,
    FakeRowState,
    RecordingBackend,
    RecordingSweepWindow,
    make_context,
    muon_host_document,
    pristine_sync_definition,
    stub_relaxation_deps,
)


# --------------------------------------------------------------------------- #
# PristineRelaxationController
# --------------------------------------------------------------------------- #
#
# This is the first migration whose ``build_result`` does real work: it parses
# the relaxed ``-out.cell``, contributes the ``lattice_a/b/c`` payload, and
# creates the derived relaxed Structure on the document. The tests below drive
# it with narrow fakes (no MainWindow) and a REAL ``-out.cell`` fixture.


_OUT_CELL_TEXT = """
%BLOCK LATTICE_CART
ang
5.1 0.0 0.0
0.0 5.2 0.0
0.0 0.0 5.3
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
%ENDBLOCK POSITIONS_FRAC
"""


def _pristine_job(service: ProjectService, document: ProjectDocument, label: str) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )


def test_pristine_controller_handles_only_its_calc_type(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    controller = PristineRelaxationController(
        make_context(document=document), stub_relaxation_deps(), FakeRelaxationView()
    )
    handled = _pristine_job(service, document, "pristine_relax_row1")
    muon = service.add_job(
        document,
        label="site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muonium_relaxation",
    )
    # The still-inline muon-relaxation branch must NOT be claimed by this
    # controller — it is dispatched by the inline code, not build_result.
    assert controller.handles_job(handled) is True
    assert controller.handles_job(muon) is False


def test_pristine_controller_uses_workflow_row_ready_predicate() -> None:
    controller = PristineRelaxationController(
        make_context(), stub_relaxation_deps(), FakeRelaxationView()
    )
    # The base-default workflow-row predicate: rows with nothing run yet and
    # rows whose job ended are ready; active and completed rows are not.
    assert controller.is_ready({"r": FakeRowState("not generated")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("ready")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("failed")}, "r") is True
    assert controller.is_ready({"r": FakeRowState("running")}, "r") is False


def test_pristine_controller_refresh_view_without_document_clears_rows() -> None:
    view = FakeRelaxationView()
    controller = PristineRelaxationController(
        make_context(document=None), stub_relaxation_deps(), view
    )
    controller.refresh_view()
    assert view.runtime_states == [{}]


def test_pristine_controller_build_result_parses_lattice_and_creates_structure(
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

    service.register_pristine_relaxation_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "pristine_relax", "rows": []},
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )

    job = _pristine_job(service, document, "pristine_relax_row1")
    run = CalculationRun(job_id=job.id)
    document.runs[run.id] = run

    # A REAL -out.cell fixture on disk, fed through the controller's parse helper.
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    (output_dir / f"{job.label}-out.cell").write_text(_OUT_CELL_TEXT, encoding="utf-8")

    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    parsed = CastepResult(completed=True, total_energy=-11.0, warnings=())
    artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
    result = controller.build_result(job, parsed, run, artifacts)

    # Payload gains the first three lattice parameters from the relaxed cell.
    assert result.payload["lattice_a"] == pytest.approx(5.1)
    assert result.payload["lattice_b"] == pytest.approx(5.2)
    assert result.payload["lattice_c"] == pytest.approx(5.3)

    # No output_files contributed — the call site already passes them generically.
    assert result.output_files == []

    # Exactly one derived structure created on the document, with the right
    # origin and parentage.
    assert len(result.derived_structure_ids) == 1
    derived_id = result.derived_structure_ids[0]
    derived = document.structures[derived_id]
    assert derived.origin == "pristine_relaxation"
    assert derived.parent_structure_id == host.id
    assert derived.properties["source_job_id"] == str(job.id)
    assert derived.properties["source_workflow_stage"] == WorkflowStage.PRISTINE_RELAXATION.value
    assert derived.label == "pristine_relax_row1 relaxed"


def test_pristine_controller_build_result_missing_out_cell_is_empty(tmp_path: Path) -> None:
    """build_result no longer parses or raises on a missing ``-out.cell``: it now
    consumes the pre-parsed carrier and returns an empty ControllerResult when
    ``artifacts.relaxed_cell`` is ``None``. In production the missing-file failure
    is detected by ``validate_artifacts`` from the carrier (the ``cell_missing``
    flag surfaced on :class:`ParsedJobArtifacts`), not by build_result — so
    build_result is never reached with a missing file, and its own contract when
    handed an empty carrier is simply to contribute nothing."""

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _pristine_job(service, document, "pristine_relax_row1")
    run = CalculationRun(job_id=job.id)
    document.runs[run.id] = run

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: empty_dir,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    parsed = CastepResult(completed=True, total_energy=-11.0, warnings=())
    result = controller.build_result(job, parsed, run, ParsedJobArtifacts())
    assert result.payload == {}
    assert result.derived_structure_ids == []
    # No derived structure was created.
    assert document.structures == {} or all(
        s.origin != "pristine_relaxation" for s in document.structures.values()
    )


_OUT_CELL_TEXT_CONTINUED = """
%BLOCK LATTICE_CART
ang
5.4 0.0 0.0
0.0 5.5 0.0
0.0 0.0 5.6
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.01 0.02 0.03
%ENDBLOCK POSITIONS_FRAC
"""


def test_pristine_controller_recompletion_updates_derived_structure_in_place(
    tmp_path: Path,
) -> None:
    """A continued pristine job completes twice. The second completion must
    refresh the SAME derived structure rather than mint a duplicate: a
    comparison table holds ``dft_structure_ids``, so a replacement structure
    would strand that reference on a superseded geometry."""

    from mufinder.domain.models import ComparisonTable, Result, Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    service.register_pristine_relaxation_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "pristine_relax", "rows": []},
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )

    job = _pristine_job(service, document, "pristine_relax_row1")
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    out_cell = output_dir / f"{job.label}-out.cell"

    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = PristineRelaxationController(
        context,
        stub_relaxation_deps(),
        FakeRelaxationView(),
    )
    parsed = CastepResult(completed=True, total_energy=-11.0, warnings=())

    def complete(run_index: int, cell_text: str):
        run = CalculationRun(job_id=job.id, run_index=run_index)
        document.runs[run.id] = run
        out_cell.write_text(cell_text, encoding="utf-8")
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        controller_result = controller.build_result(job, parsed, run, artifacts)
        result = Result(
            calculation_run_id=run.id,
            result_type=job.calc_type,
            derived_structure_ids=list(controller_result.derived_structure_ids),
        )
        document.results[result.id] = result
        run.result_id = result.id
        return run, result

    _first_run, first_result = complete(1, _OUT_CELL_TEXT)
    first_id = first_result.derived_structure_ids[0]
    structure_count = len(document.structures)

    # A comparison table built from the first completion — the reference the
    # update-in-place behaviour exists to protect.
    table = ComparisonTable(
        label="Comparison 1",
        experimental_structure_id=host.id,
        dft_structure_ids=[first_id],
        dft_labels=[job.label],
    )
    service.add_comparison_table(document, table)

    _second_run, second_result = complete(2, _OUT_CELL_TEXT_CONTINUED)

    # Same structure id, no duplicate structure, both Results converge on it.
    assert second_result.derived_structure_ids == [first_id]
    assert len(document.structures) == structure_count
    assert first_result.derived_structure_ids == second_result.derived_structure_ids

    # The structure now carries the SECOND run's geometry.
    derived = document.structures[first_id]
    assert derived.lattice_vectors == [[5.4, 0.0, 0.0], [0.0, 5.5, 0.0], [0.0, 0.0, 5.6]]
    assert derived.fractional_positions == [pytest.approx([0.01, 0.02, 0.03])]
    assert len(derived.species) == len(derived.fractional_positions)
    assert derived.label == "pristine_relax_row1 relaxed"
    assert derived.properties["source_job_id"] == str(job.id)
    assert derived.parent_structure_id == host.id

    # Every reference — the comparison table's and both Results' — still resolves.
    assert table.dft_structure_ids == [first_id]
    assert service.validate_document(document) == []


_SPIN_OUT_CELL_TEXT = """
%BLOCK LATTICE_CART
ang
2.87 0.0 0.0
0.0 2.87 0.0
0.0 0.0 2.87
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Fe 0.0 0.0 0.0 SPIN= 2.000
Fe 0.5 0.5 0.5 SPIN= 2.000
%ENDBLOCK POSITIONS_FRAC
"""


def _fe_completion_fixture(tmp_path: Path):
    """Return ``complete(run_index, cell_text)`` for a spin-polarised bcc Fe relaxation."""

    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Fe",
        lattice_vectors=[[2.86, 0.0, 0.0], [0.0, 2.86, 0.0], [0.0, 0.0, 2.86]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        properties={"atomic_spins": [2.0, 2.0]},
    )
    service.add_structure(document, host)
    service.register_pristine_relaxation_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "pristine_relax", "rows": []},
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )
    job = _pristine_job(service, document, "pristine_relax_fe")
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    def complete(run_index: int, cell_text: str):
        run = CalculationRun(job_id=job.id, run_index=run_index)
        document.runs[run.id] = run
        (output_dir / f"{job.label}-out.cell").write_text(cell_text, encoding="utf-8")
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        parsed = CastepResult(completed=True, total_energy=-11.0, warnings=())
        result = controller.build_result(job, parsed, run, artifacts)
        return document.structures[result.derived_structure_ids[0]]

    return complete


def test_pristine_controller_keeps_the_runs_spins_on_the_relaxed_structure(
    tmp_path: Path,
) -> None:
    complete = _fe_completion_fixture(tmp_path)

    derived = complete(1, _SPIN_OUT_CELL_TEXT)

    assert derived.properties["atomic_spins"] == [2.0, 2.0]


def test_relaxed_structure_cell_export_carries_the_runs_spins(tmp_path: Path) -> None:
    from mufinder.castep_io.cell_parser import parse_cell_file
    from mufinder.science.structure_io import export_structure

    derived = _fe_completion_fixture(tmp_path)(1, _SPIN_OUT_CELL_TEXT)
    destination = tmp_path / "exported.cell"

    export_structure(derived, destination)

    assert "SPIN=2" in destination.read_text(encoding="utf-8")
    assert parse_cell_file(destination).atomic_spins == (2.0, 2.0)


def test_pristine_controller_continuation_refreshes_the_relaxed_structures_spins(
    tmp_path: Path,
) -> None:
    complete = _fe_completion_fixture(tmp_path)
    first = complete(1, _SPIN_OUT_CELL_TEXT)

    second = complete(2, _SPIN_OUT_CELL_TEXT.replace("SPIN= 2.000", "SPIN= 2.500"))
    assert second.id == first.id
    assert second.properties["atomic_spins"] == [2.5, 2.5]

    # A continuation whose ``-out.cell`` has no SPIN= values leaves no stale spins.
    third = complete(3, _SPIN_OUT_CELL_TEXT.replace(" SPIN= 2.000", ""))
    assert third.id == first.id
    assert "atomic_spins" not in third.properties


def test_pristine_controller_recompletion_refreshes_result_payload(
    tmp_path: Path,
) -> None:
    """The re-completion's payload comes from the new ``-out.cell``, so the
    workflow row reports the continued run's lattice, not the first run's."""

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

    job = _pristine_job(service, document, "pristine_relax_row1")
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    out_cell = output_dir / f"{job.label}-out.cell"
    context = make_context(
        document=document,
        project_service=service,
        job_output_directory=lambda _job: output_dir,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())
    parsed = CastepResult(completed=True, total_energy=-11.0, warnings=())

    out_cell.write_text(_OUT_CELL_TEXT, encoding="utf-8")
    run_one = CalculationRun(job_id=job.id, run_index=1)
    document.runs[run_one.id] = run_one
    controller.build_result(
        job, parsed, run_one, collect_job_artifacts(output_dir, job.label, want_out_cell=True)
    )

    out_cell.write_text(_OUT_CELL_TEXT_CONTINUED, encoding="utf-8")
    run_two = CalculationRun(job_id=job.id, run_index=2)
    document.runs[run_two.id] = run_two
    second = controller.build_result(
        job, parsed, run_two, collect_job_artifacts(output_dir, job.label, want_out_cell=True)
    )

    assert second.payload["lattice_a"] == pytest.approx(5.4)
    assert second.payload["lattice_b"] == pytest.approx(5.5)
    assert second.payload["lattice_c"] == pytest.approx(5.6)


def test_find_job_derived_structure_falls_back_to_earlier_run_results(
    tmp_path: Path,
) -> None:
    """A derived structure written before ``properties["source_job_id"]`` existed
    is still found — through the ``derived_structure_ids`` of a Result reachable
    from one of the job's own runs — so it is refreshed rather than duplicated."""

    from mufinder.services.job_results import find_job_derived_structure
    from mufinder.domain.models import Result, Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _pristine_job(service, document, "pristine_relax_row1")

    legacy = Structure(
        label="pristine_relax_row1 relaxed",
        origin="pristine_relaxation",
        lattice_vectors=[[5.1, 0.0, 0.0], [0.0, 5.2, 0.0], [0.0, 0.0, 5.3]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, legacy)
    assert "source_job_id" not in legacy.properties

    run = CalculationRun(job_id=job.id, run_index=1)
    document.runs[run.id] = run
    result = Result(calculation_run_id=run.id, derived_structure_ids=[legacy.id])
    document.results[result.id] = result
    run.result_id = result.id

    found = find_job_derived_structure(document, job, origin="pristine_relaxation")
    assert found is legacy

    # A structure belonging to a DIFFERENT job is never reached by the fallback.
    other_job = _pristine_job(service, document, "pristine_relax_row2")
    assert find_job_derived_structure(document, other_job, origin="pristine_relaxation") is None


def test_find_job_derived_structure_prefers_the_first_of_a_duplicate_pair(
    tmp_path: Path,
) -> None:
    """A job that completed twice before update-in-place existed left a duplicate
    pair. The lookup resolves to the FIRST in document order — the one any
    comparison table built in the meantime already references."""

    from mufinder.services.job_results import find_job_derived_structure
    from mufinder.domain.models import Structure

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _pristine_job(service, document, "pristine_relax_row1")

    first = Structure(
        label="pristine_relax_row1 relaxed",
        origin="pristine_relaxation",
        properties={"source_job_id": str(job.id)},
    )
    second = Structure(
        label="pristine_relax_row1 relaxed",
        origin="pristine_relaxation",
        properties={"source_job_id": str(job.id)},
    )
    service.add_structure(document, first)
    service.add_structure(document, second)

    assert find_job_derived_structure(document, job, origin="pristine_relaxation") is first
    # Origin is part of the key: a muon-origin structure is never returned for a
    # pristine lookup even when it names the same job.
    assert find_job_derived_structure(document, job, origin="muon_relaxation") is None


def test_pristine_controller_materialize_writes_job_ids_by_label(tmp_path: Path) -> None:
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

    output_root = document.project_root / "files" / "pristine_relaxation"
    definition = service.register_pristine_relaxation_definition(
        document,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "pristine_relax",
            "rows": [{"label": "row1", "parameter_values": {}}],
        },
        output_directory=output_root,
    )

    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: output_root,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    jobs = controller.materialize(["row1"])

    assert len(jobs) == 1
    job = jobs[0]
    assert job.calc_type == "castep_pristine_relaxation"
    mapping = definition.parameters["job_ids_by_label"]
    assert mapping["row1"] == str(job.id)
    # Rendered inputs were written under the output root.
    job_dir = output_root / job.label
    assert (job_dir / f"{job.label}.cell").exists()
    assert (job_dir / f"{job.label}.param").exists()


def test_pristine_controller_submit_local_reaches_local_backend(tmp_path: Path) -> None:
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

    output_root = document.project_root / "files" / "pristine_relaxation"
    service.register_pristine_relaxation_definition(
        document,
        host_structure_id=host.id,
        parameters={"name_prefix": "pristine_relax", "rows": [{"label": "row1"}]},
        output_directory=output_root,
    )

    local = RecordingBackend()
    cluster = RecordingBackend()
    context = make_context(
        document=document,
        project_service=service,
        local_backend=local,
        cluster_backend=cluster,
        definition_output_directory=lambda _defn: output_root,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    controller.submit(["row1"], target="local")

    assert cluster.calls == []
    assert len(local.calls) == 1
    submitted, extras = local.calls[0]
    # The new row's job is planned, and created only once the backend accepts it.
    assert list(extras) == ["on_accepted"]
    assert len(submitted) == 1
    assert submitted[0].calc_type == "castep_pristine_relaxation"
    assert document.jobs[submitted[0].id] is submitted[0]
    assert controller.planned_jobs() == ()


def _pristine_parameter_edit_fixture(service: ProjectService, tmp_path: Path):
    """Definition with two rows, ``row1`` bound to a job, and a matching form.

    This is the Continue-relaxation precondition: a submitted row whose
    ``job_ids_by_label`` entry must survive a parameter edit.
    """

    from mufinder.app.relaxation_types import (
        PristineRelaxationConfig,
        PristineRelaxationRow,
    )
    from mufinder.domain.models import Structure

    document = service.create_project(tmp_path / "p.mufinder", "P")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 120}),
            PristineRelaxationRow(label="row2", parameter_values={"geom_max_iter": 400}),
        ),
    )
    output_root = document.project_root / "files" / "pristine_relaxation"
    definition = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(config),
        output_directory=output_root,
    )
    job = _pristine_job(service, document, "pristine_relax_row1")
    definition.parameters["job_ids_by_label"] = {"row1": str(job.id)}

    view = FakeRelaxationView(
        {
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "supercell_matrix": None,
                    "params": {"geom_max_iter": 120},
                    "added_advanced": [],
                },
                {
                    "label": "row2",
                    "fix_all_cell": False,
                    "supercell_matrix": None,
                    "params": {"geom_max_iter": 400},
                    "added_advanced": [],
                },
            ],
        }
    )

    return document, definition, job, view, output_root


def _pristine_edit_controller(service, document, view, output_root, persists):
    import dataclasses

    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: output_root,
        ),
        persist_ui_state=lambda **kwargs: persists.append(dict(kwargs)),
    )
    return PristineRelaxationController(context, stub_relaxation_deps(), view)


def test_pristine_controller_update_row_parameters_preserves_row_job_binding(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    definitions_before = set(document.calculations)
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is True

    # No new definition was registered: the binding lives on this very object.
    assert set(document.calculations) == definitions_before
    assert document.calculations[definition.id] is definition
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    assert controller.jobs_for_keys(["row1"]) == [job]

    config = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    rows = {row.label: row for row in config.rows}
    assert rows["row1"].parameter_values == {"geom_max_iter": 500}
    assert rows["row2"].parameter_values == {"geom_max_iter": 400}

    # The form state was mirrored so the row signatures still match.
    form_rows = {row["label"]: row for row in view.form_state["rows"]}
    assert form_rows["row1"]["params"] == {"geom_max_iter": 500}
    assert form_rows["row2"]["params"] == {"geom_max_iter": 400}
    assert document.ui_state["pristine_relaxation_form"] == view.form_state
    assert persists == [
        {"failure_message": ("Pristine relaxation parameters were updated, but autosave failed.")}
    ]


def test_pristine_controller_update_row_parameters_rejects_unknown_row(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    before = copy.deepcopy(definition.parameters["configuration"])
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.update_row_parameters("row9", {"geom_max_iter": 500}) is False

    assert definition.parameters["configuration"] == before
    assert persists == []


def test_pristine_controller_update_row_parameters_edits_a_later_unbound_row(
    tmp_path: Path,
) -> None:
    """Editing the second (jobless) row leaves the first row — and its job
    binding — alone in both the definition and the form."""

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.update_row_parameters("row2", {"geom_max_iter": 700}) is True

    config = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    rows = {row.label: row for row in config.rows}
    assert rows["row1"].parameter_values == {"geom_max_iter": 120}
    assert rows["row2"].parameter_values == {"geom_max_iter": 700}
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    form_rows = {row["label"]: row for row in view.form_state["rows"]}
    assert form_rows["row1"]["params"] == {"geom_max_iter": 120}
    assert form_rows["row2"]["params"] == {"geom_max_iter": 700}


def test_pristine_controller_update_row_parameters_without_definition_or_config(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []

    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    configuration = definition.parameters["configuration"]
    definition.parameters["configuration"] = "unreadable"
    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is False

    definition.parameters["configuration"] = configuration
    del document.calculations[definition.id]
    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is False
    assert persists == []


def test_pristine_controller_update_row_parameters_without_the_row_in_the_form(
    tmp_path: Path,
) -> None:
    """With no form row to mirror into, the caller's own values are stored: the
    row is not projected from the form either, so no signature can desync."""

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    view.form_state = {"name_prefix": "pristine_relax", "rows": []}
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is True

    config = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    rows = {row.label: row for row in config.rows}
    assert rows["row1"].parameter_values == {"geom_max_iter": 500}
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    assert view.form_state["rows"] == []
    assert "pristine_relaxation_form" not in document.ui_state


def test_pristine_controller_materialize_after_edit_rewrites_same_directory(
    tmp_path: Path,
) -> None:
    """The Continue cycle: render, finish, edit parameters, return to DEFINED,
    re-materialize. The row keeps its job and its directory; only the rendered
    ``.param`` changes."""

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.materialize(["row1"]) == [job]
    param_path = output_root / job.label / f"{job.label}.param"
    assert "GEOM_MAX_ITER : 120" in param_path.read_text(encoding="utf-8")

    job.status = JobStatus.COMPLETED
    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is True
    # WP1's prepare_job_continuation returns the job to DEFINED (with its
    # remote_directory preserved) before the directory is rewritten.
    job.status = JobStatus.DEFINED

    assert controller.materialize(["row1"]) == [job]

    assert list(document.jobs) == [job.id]
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    rendered = param_path.read_text(encoding="utf-8")
    assert "GEOM_MAX_ITER : 500" in rendered
    assert "GEOM_MAX_ITER : 120" not in rendered


def test_pristine_controller_build_states_keeps_job_after_parameter_edit(
    tmp_path: Path,
) -> None:
    """For a completed job, a form/definition signature mismatch drops the row
    to a jobless "ready", so ``update_row_parameters`` must keep both in sync."""

    service = ProjectService()
    document, _definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    job.status = JobStatus.COMPLETED
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)
    before = controller.build_states()
    assert before["row1"].job_id == job.id

    assert controller.update_row_parameters("row1", {"geom_max_iter": 500}) is True

    after = controller.build_states()
    assert after["row1"].job_id == job.id
    assert after["row1"].status == JobStatus.COMPLETED.value


def test_pristine_controller_build_states_keeps_active_job_visible_on_unconfigured_form_edit(
    tmp_path: Path,
) -> None:
    """Editing a form row whose bound job is ACTIVE keeps the live active status visible."""

    service = ProjectService()
    document, _definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    controller = _pristine_edit_controller(service, document, view, output_root, [])

    # Edit the live form without re-configuring the definition so signatures differ.
    view.form_state["rows"][0]["params"] = {"geom_max_iter": 500}

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    running_states = controller.build_states()
    assert running_states["row1"].job_id == job.id
    assert running_states["row1"].status == "running"

    job.activity = JobActivity.QUEUED
    queued_states = controller.build_states()
    assert queued_states["row1"].job_id == job.id
    assert queued_states["row1"].status == "queued"

    # Non-active jobs still fall back to ready when the form diverges from the definition.
    job.status = JobStatus.COMPLETED
    job.activity = None
    completed_states = controller.build_states()
    assert completed_states["row1"].job_id is None
    assert completed_states["row1"].status == "ready"


def test_pristine_controller_row_is_continuable_reflects_raw_job_status(
    tmp_path: Path,
) -> None:
    """Finding 8: gating reads the job's real status, never displayed text —
    a dismissed FAILED job (which *displays* "ready") is still continuable."""

    from mufinder.domain.models import utc_now

    service = ProjectService()
    document, _definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    assert controller.row_is_continuable("row1") is False

    for status in (
        JobStatus.COMPLETED,
        "failed",
        "stopped",
        "cancelled",
    ):
        set_job_state(job, status)
        assert controller.row_is_continuable("row1") is True

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    job.dismissed_at = utc_now()
    assert controller.row_is_continuable("row1") is True

    # row2 has no bound job; an unknown key resolves to no job either.
    assert controller.row_is_continuable("row2") is False
    assert controller.row_is_continuable("unknown") is False


def test_pristine_controller_relaxed_structure_export_follows_the_rows_job(
    tmp_path: Path,
) -> None:
    """The row menu's export resolves the row's job and its derived structure."""

    from mufinder.domain.models import Structure
    from mufinder.services.structure_export import NO_STRUCTURE_REASON, NOT_COMPLETED_REASON

    service = ProjectService()
    document, _definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    controller = _pristine_edit_controller(service, document, view, output_root, [])

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    assert controller.relaxed_structure_export("row1").unavailable_reason == NOT_COMPLETED_REASON

    job.status = JobStatus.COMPLETED
    assert controller.relaxed_structure_export("row1").unavailable_reason == NO_STRUCTURE_REASON

    relaxed = Structure(
        label="row1 relaxed",
        origin="pristine_relaxation",
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        properties={"source_job_id": str(job.id)},
    )
    service.add_structure(document, relaxed)
    export = controller.relaxed_structure_export("row1")
    assert export.structure is relaxed
    assert export.default_stem == f"{job.label}_relaxed".lower()

    # A row with no bound job has nothing to export.
    assert controller.relaxed_structure_export("row2").structure is None


def test_pristine_controller_job_files_exports_lists_the_rows_job_files(tmp_path: Path) -> None:
    """Open Containing Folder / Export Inputs/Outputs resolve the row's job folder."""

    import dataclasses

    from mufinder.services.job_file_export import NO_FOLDER_REASON

    service = ProjectService()
    document, _definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    job_dir = tmp_path / "jobs" / job.label
    controller = _pristine_edit_controller(service, document, view, output_root, [])
    controller._context = dataclasses.replace(
        controller._context, job_output_directory=lambda _job: job_dir
    )

    [missing] = controller.job_files_exports(["row1"])
    assert missing.job is job
    assert missing.unavailable_reason == NO_FOLDER_REASON

    job_dir.mkdir(parents=True)
    for suffix in (".cell", ".castep", ".check"):
        (job_dir / f"{job.label}{suffix}").write_text(suffix, encoding="utf-8")
    [export] = controller.job_files_exports(["row1"])
    assert export.directory == job_dir
    assert [path.name for path in export.files] == [f"{job.label}.castep", f"{job.label}.cell"]

    # A row with no bound job contributes nothing.
    assert controller.job_files_exports(["row2"]) == []


def test_pristine_controller_render_row_inputs_previews_without_persisting(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)
    before = copy.deepcopy(definition.parameters["configuration"])

    inputs = controller.render_row_inputs(
        "row1", {"geom_max_iter": 777, "kpoint_mp_grid": (3, 3, 3)}, ()
    )

    assert inputs is not None
    assert "GEOM_MAX_ITER : 777" in inputs.param
    assert "KPOINT_MP_GRID 3 3 3" in inputs.cell
    # Nothing was persisted: this is a pure preview.
    assert definition.parameters["configuration"] == before

    assert controller.render_row_inputs("unknown", {}, ()) is None


def test_pristine_controller_continue_job_returns_to_defined_and_rewrites_directory(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import utc_now

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)
    controller.materialize(["row1"])
    param_path = output_root / job.label / f"{job.label}.param"
    assert "GEOM_MAX_ITER : 120" in param_path.read_text(encoding="utf-8")

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    job.execution_target = "myhpc"
    job.remote_directory = "/scratch/user/row1"
    job.remote_job_id = "12345"
    job.error_message = "boom"
    job.dismissed_at = utc_now()

    continued = controller.continue_job("row1", {"geom_max_iter": 500})

    assert continued is job
    assert job.status == JobStatus.DEFINED
    # remote_directory is deliberately preserved; everything else the previous
    # run stamped is cleared.
    assert job.remote_directory == "/scratch/user/row1"
    assert job.remote_job_id is None
    assert job.error_message is None
    assert job.dismissed_at is None

    # Same directory rewritten, no duplicate job minted.
    assert list(document.jobs) == [job.id]
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    rendered = param_path.read_text(encoding="utf-8")
    assert "GEOM_MAX_ITER : 500" in rendered
    assert "GEOM_MAX_ITER : 120" not in rendered

    continuation = next(
        record for record in document.provenance if record.action == "job_continuation"
    )
    assert continuation.job_id == job.id
    assert continuation.parameters["remote_directory"] == "/scratch/user/row1"
    assert continuation.parameters["preserved_remote_directory"] is True


def test_pristine_controller_continue_job_rejects_non_continuable_job_without_mutating(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)
    before = copy.deepcopy(definition.parameters["configuration"])

    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    assert controller.continue_job("row1", {"geom_max_iter": 500}) is None

    # Untouched: the row's parameters were never mutated, since the job wasn't
    # continuable in the first place.
    assert job_status_word(job) == "running"
    assert definition.parameters["configuration"] == before
    assert not any(record.action == "job_continuation" for record in document.provenance)


def test_pristine_controller_continue_job_unknown_row_returns_none(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _definition, _job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)

    assert controller.continue_job("unknown", {"geom_max_iter": 500}) is None


def test_pristine_controller_continue_job_returns_none_when_materialize_fails(
    tmp_path: Path,
) -> None:
    """Audit finding 1: materialize() can swallow an expansion error and return
    ``[]`` without raising. If continue_job ignored that, the job would be left
    DEFINED with a preserved remote_directory while the on-disk .param still
    held the PREVIOUS run's parameters -- and the caller (which only checks
    "is the return value truthy") would submit that stale directory as if the
    new parameters had been written."""

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    persists: list[dict] = []
    controller = _pristine_edit_controller(service, document, view, output_root, persists)
    controller.materialize(["row1"])  # write the real initial directory contents
    param_path = output_root / job.label / f"{job.label}.param"
    original_rendered = param_path.read_text(encoding="utf-8")

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    job.remote_directory = "/scratch/user/row1"

    # Force the continuation's own materialize call to fail exactly the way
    # the real one does on a caught ValueError/StructureBridgeError: return []
    # without raising.
    controller.materialize = lambda keys: []

    result = controller.continue_job("row1", {"geom_max_iter": 500})

    assert result is None
    # The row's stored parameters were still mutated (update_row_parameters ran
    # before the failed materialize) and the job was still moved to DEFINED
    # (prepare_job_continuation ran) -- it stays recoverable -- but the ON-DISK
    # .param is untouched: this is exactly why the caller must not submit.
    config = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    assert {row.label: row.parameter_values for row in config.rows}["row1"] == {
        "geom_max_iter": 500
    }
    assert job.status == JobStatus.DEFINED
    assert job.remote_directory == "/scratch/user/row1"
    assert param_path.read_text(encoding="utf-8") == original_rendered
    # No provenance milestone either: the journal must not claim a continuation
    # that was never rendered and (because continue_job returned None) is never
    # submitted. record_job_continuation therefore runs only after materialize.
    assert not any(record.action == "job_continuation" for record in document.provenance)


def test_pristine_controller_continue_job_leaves_row_untouched_when_document_disappears(
    tmp_path: Path,
) -> None:
    """Audit finding 5: the document lookup must run BEFORE
    update_row_parameters. ``jobs_for_keys`` reads the document once to resolve
    the job (call #1, succeeds); this context then returns ``None`` on the
    NEXT call (call #2), simulating the document disappearing between menu-open
    and dialog-accept (e.g. the project was closed/switched). If
    update_row_parameters ran first, the row's stored parameters would be
    mutated before continue_job discovered there was no document to record
    provenance against."""

    import dataclasses

    service = ProjectService()
    document, definition, job, view, output_root = _pristine_parameter_edit_fixture(
        service, tmp_path
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    before_config = copy.deepcopy(definition.parameters["configuration"])

    calls = {"n": 0}

    def flaky_document():
        calls["n"] += 1
        return document if calls["n"] == 1 else None

    persists: list[dict] = []
    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: output_root,
        ),
        document=flaky_document,
        persist_ui_state=lambda **kwargs: persists.append(dict(kwargs)),
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), view)

    result = controller.continue_job("row1", {"geom_max_iter": 500})

    assert result is None
    assert calls["n"] >= 2
    assert definition.parameters["configuration"] == before_config
    assert job_status_word(job) == "failed"


# --------------------------------------------------------------------------- #
# validate_artifacts: per-controller completion failures
# --------------------------------------------------------------------------- #
#
# Each controller rejects a completion whose outputs cannot carry a result
# before build_result runs. The checks read the pre-parsed carrier; these tests
# pin every failure message the job-finished handler records.


def test_pristine_controller_validate_artifacts_messages(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    job = _pristine_job(service, document, "pristine_relax_row1")
    run = CalculationRun(job_id=job.id)
    controller = PristineRelaxationController(
        make_context(document=document), stub_relaxation_deps(), FakeRelaxationView()
    )
    converged = CastepResult(completed=True, total_energy=-1.0, geom_converged=True)
    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    (output_dir / f"{job.label}-out.cell").write_text(_OUT_CELL_TEXT, encoding="utf-8")
    fresh = collect_job_artifacts(output_dir, job.label, want_out_cell=True)

    # Geometry did not converge: CASTEP's own message, else the generic one.
    assert (
        controller.validate_artifacts(
            job,
            CastepResult(completed=True, geom_converged=False, error_message="BFGS gave up"),
            run,
            fresh,
        )
        == "BFGS gave up"
    )
    assert (
        controller.validate_artifacts(
            job, CastepResult(completed=True, geom_converged=False), run, fresh
        )
        == "Geometry optimization did not satisfy CASTEP convergence criteria."
    )
    assert (
        controller.validate_artifacts(job, converged, run, ParsedJobArtifacts(cell_missing=True))
        == "Expected relaxed structure output was not found: pristine_relax_row1-out.cell"
    )
    assert (
        controller.validate_artifacts(
            job, converged, run, ParsedJobArtifacts(cell_error="bad block")
        )
        == "Failed to parse relaxed CELL output: bad block"
    )

    # Fails open with no start time; a file a whole run older than the start is stale.
    assert controller.validate_artifacts(job, converged, run, fresh) is None
    run.started_at = datetime.now(UTC) + timedelta(minutes=5)
    assert controller.validate_artifacts(job, converged, run, fresh) == (
        "pristine_relax_row1-out.cell predates this run: no relaxed structure "
        "was written, so the previous run's geometry is still in place."
    )


def test_pristine_controller_remove_rows_reports_deleted_definitions(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    emptied = pristine_sync_definition(service, document, host, job_ids_by_label={"row_1": "1"})
    kept = pristine_sync_definition(
        service,
        document,
        host,
        rows=("row_1", "row_2"),
        job_ids_by_label={"row_1": "1", "row_2": "2"},
    )
    controller = PristineRelaxationController(
        make_context(document=document),
        stub_relaxation_deps(),
        FakeRelaxationView(),
    )
    document.ui_state[controller.active_key] = str(emptied.id)

    assert controller.remove_rows(["row_1"]) == (emptied.id,)

    assert emptied.id not in document.calculations
    assert controller.active_key not in document.ui_state
    assert [row["label"] for row in kept.parameters["configuration"]["rows"]] == ["row_2"]
    assert kept.parameters["job_ids_by_label"] == {"row_2": "2"}


def _renaming_page(tmp_path: Path):
    """Two definitions bind ``row_1``: one a job run unconstrained, one a job run with a fixed cell."""

    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    jobs = {}
    for fixed in (False, True):
        job = _pristine_job(service, document, f"pristine_relax_row_1_{fixed}")
        set_job_state(job, "failed")
        jobs[fixed] = job
        service.register_pristine_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_pristine_relaxation_config(
                PristineRelaxationConfig(
                    rows=(
                        PristineRelaxationRow(label="row_1", fix_all_cell=fixed),
                        PristineRelaxationRow(label="row_2"),
                    )
                )
            ),
            output_directory=document.project_root / "files" / "pristine_relaxation",
            job_ids_by_label={"row_1": str(job.id)},
        )
    view = FakeRelaxationView()
    controller = PristineRelaxationController(
        make_context(document=document, project_service=service), stub_relaxation_deps(), view
    )
    rows = {fixed: PristineRelaxationRow(label="row_1", fix_all_cell=fixed) for fixed in jobs}
    return controller, document, jobs, rows, view


def _bound(document: ProjectDocument) -> list[tuple[dict, list[str]]]:
    """Each definition's job mapping and row labels."""

    return [
        (
            dict(definition.parameters["job_ids_by_label"]),
            [row["label"] for row in definition.parameters["configuration"]["rows"]],
        )
        for definition in document.calculations.values()
    ]


def test_renaming_a_row_moves_its_jobs_in_every_definition(tmp_path: Path) -> None:
    controller, document, jobs, rows, view = _renaming_page(tmp_path)
    assert controller.row_takes_jobs("row_1", rows[False])

    controller.rename_row("row_1", "renamed", rows[False])

    assert _bound(document) == [
        ({"renamed": str(jobs[False].id)}, ["renamed", "row_2"]),
        ({"renamed": str(jobs[True].id)}, ["renamed", "row_2"]),
    ]
    assert not controller.binds_job("row_1")
    # The page was refreshed with the moved jobs.
    assert view.runtime_states


def test_renaming_a_row_to_a_label_a_job_holds_or_a_blank_moves_nothing(tmp_path: Path) -> None:
    controller, document, _jobs, rows, view = _renaming_page(tmp_path)
    before = _bound(document)

    controller.rename_row("row_1", "", rows[False])
    controller.rename_row("row_2", "row_1", rows[False])
    controller.rename_row("row_2", "row 1", rows[False])

    assert _bound(document) == before
    assert view.runtime_states == []

    # Renaming a row to a punctuation variant of its own bound label moves its jobs.
    controller.rename_row("row_1", "row 1", rows[False])
    assert _bound(document) == [
        ({"row 1": str(_jobs[False].id)}, ["row 1", "row_2"]),
        ({"row 1": str(_jobs[True].id)}, ["row 1", "row_2"]),
    ]


def test_renaming_to_own_seed_variant_refuses_when_another_definition_keeps_the_old_key(
    tmp_path: Path,
) -> None:
    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    job_a = _pristine_job(service, document, "pristine_relax_row_1_a")
    job_b = _pristine_job(service, document, "pristine_relax_row_1_b")
    set_job_state(job_a, "failed")
    set_job_state(job_b, "failed")
    row_free = PristineRelaxationRow(label="row_1", fix_all_cell=False)
    row_fixed = PristineRelaxationRow(label="row_1", fix_all_cell=True)
    # Definition A binds row_1 (matching row_free); Definition B lists row_1
    # twice with fix_all_cell=True so renaming row_free does NOT move Definition B.
    service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(PristineRelaxationConfig(rows=(row_free,))),
        output_directory=document.project_root / "files" / "pristine_relaxation",
        job_ids_by_label={"row_1": str(job_a.id)},
    )
    service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(rows=(row_fixed, row_fixed))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
        job_ids_by_label={"row_1": str(job_b.id)},
    )
    view = FakeRelaxationView()
    controller = PristineRelaxationController(
        make_context(document=document, project_service=service),
        stub_relaxation_deps(),
        view,
    )
    before = _bound(document)

    assert controller.colliding_bound_label("row 1", moving_from=("row_1", row_free, ())) == "row_1"
    controller.rename_row("row_1", "row 1", row_free)
    assert _bound(document) == before
    assert view.runtime_states == []


def test_renaming_one_row_of_a_saved_repeat_moves_only_the_jobs_it_ran(tmp_path: Path) -> None:
    # The saved form repeats row_1: one row unconstrained, one with a fixed cell.
    controller, document, jobs, rows, _view = _renaming_page(tmp_path)
    assert controller.row_takes_jobs("row_1", rows[True], [rows[False]])
    assert not controller.row_takes_jobs("row_1", rows[True], [rows[True]])

    controller.rename_row("row_1", "renamed", rows[True], [rows[False]])

    # Each job stays with the row that has its settings.
    assert _bound(document) == [
        ({"row_1": str(jobs[False].id)}, ["row_1", "row_2"]),
        ({"renamed": str(jobs[True].id)}, ["renamed", "row_2"]),
    ]


def test_a_definition_that_lists_a_label_twice_relabels_only_the_renamed_rows_settings(
    tmp_path: Path,
) -> None:
    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    job = _pristine_job(service, document, "pristine_relax_row_1")
    set_job_state(job, "failed")
    rows = {
        fixed: PristineRelaxationRow(label="row_1", fix_all_cell=fixed) for fixed in (False, True)
    }
    definition = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(rows=(rows[False], rows[True]))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
        job_ids_by_label={"row_1": str(job.id)},
    )
    controller = PristineRelaxationController(
        make_context(document=document, project_service=service),
        stub_relaxation_deps(),
        FakeRelaxationView(),
    )
    unlisted = PristineRelaxationRow(
        label="row_1", supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1))
    )
    assert not controller.row_takes_jobs("row_1", unlisted)

    controller.rename_row("row_1", "renamed", rows[True])

    assert [
        (row["label"], row["fix_all_cell"])
        for row in definition.parameters["configuration"]["rows"]
    ] == [("row_1", False), ("renamed", True)]
    assert definition.parameters["job_ids_by_label"] == {"renamed": str(job.id)}


def test_remove_rows_without_a_document_removes_nothing() -> None:
    controller = PristineRelaxationController(
        make_context(), stub_relaxation_deps(), FakeRelaxationView()
    )

    assert controller.remove_rows(["row_1"]) == ()


def test_pristine_controller_form_config_prefers_the_page_over_the_saved_form(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    document.ui_state["pristine_relaxation_form"] = {"rows": [{"label": "saved"}]}
    view = FakeRelaxationView({"rows": [{"label": "on_page"}]})
    controller = PristineRelaxationController(
        make_context(document=document), stub_relaxation_deps(), view
    )

    assert [row.label for row in controller.form_config().rows] == ["on_page"]

    view.form_state = {"rows": []}
    assert [row.label for row in controller.form_config().rows] == ["saved"]

    document.ui_state["pristine_relaxation_form"] = {"rows": []}
    assert controller.form_config() is None


def test_pristine_controller_form_config_without_a_project_is_none() -> None:
    controller = PristineRelaxationController(
        make_context(document=None),
        stub_relaxation_deps(),
        FakeRelaxationView({"rows": [{"label": "on_page"}]}),
    )

    assert controller.form_config() is None


def test_pristine_controller_completed_jobs_lists_rows_with_a_relaxed_structure(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    job = _pristine_job(service, document, "pristine_relax_row_1")
    job.status = JobStatus.COMPLETED
    definition = pristine_sync_definition(
        service, document, host, job_ids_by_label={"row_1": str(job.id)}
    )
    relaxed = Structure(
        label="Relaxed",
        lattice_vectors=host.lattice_vectors,
        species=host.species,
        fractional_positions=host.fractional_positions,
    )
    service.add_structure(document, relaxed)
    result = Result(derived_structure_ids=[relaxed.id])
    document.results[result.id] = result
    run = CalculationRun(job_id=job.id, run_index=1, result_id=result.id)
    context = make_context(
        document=document, project_service=service, run_for_job={job.id: run}.get
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    completed = controller.completed_jobs()

    assert [(item.job_id, item.structure_id) for item in completed] == [(job.id, relaxed.id)]

    definition.parameters["configuration"] = "unreadable"
    assert controller.completed_jobs() == []


def test_pristine_controller_completed_jobs_without_a_definition_is_empty(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    controller = PristineRelaxationController(
        make_context(document=document), stub_relaxation_deps(), FakeRelaxationView()
    )

    assert controller.completed_jobs() == []


def test_pristine_controller_materialize_with_a_missing_host_creates_no_job(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = document.project_root / "files" / "pristine_relaxation"
    pristine_sync_definition(service, document, host)
    del document.structures[host.id]
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _defn: output_root,
    )
    controller = PristineRelaxationController(context, stub_relaxation_deps(), FakeRelaxationView())

    assert controller.materialize(["row_1"]) == []
    assert document.jobs == {}


# --------------------------------------------------------------------------- #
# Row removal (the base's remove_keys with LabelledRowController's hooks)
# --------------------------------------------------------------------------- #


def _removal_page(tmp_path: Path, *, file_answer: str | None = "delete", save: bool = False):
    """Rows ``row_1`` (bound to a job in each of two definitions) and ``row_2``, each with files."""

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    root = document.project_root / "files" / "pristine_relaxation"
    jobs = {
        name: _pristine_job(service, document, f"pristine_{name}")
        for name in ("row_1_old", "row_1", "row_2")
    }
    pristine_sync_definition(
        service,
        document,
        host,
        rows=("row_1",),
        job_ids_by_label={"row_1": str(jobs["row_1_old"].id)},
    )
    pristine_sync_definition(
        service,
        document,
        host,
        rows=("row_1", "row_2"),
        job_ids_by_label={"row_1": str(jobs["row_1"].id), "row_2": str(jobs["row_2"].id)},
    )
    for job in jobs.values():
        (root / job.label).mkdir(parents=True)
        (root / job.label / f"{job.label}.cell").write_text("cell")
    form = {"rows": [{"label": "row_1"}, {"label": "row_2"}]}
    document.ui_state["pristine_relaxation_form"] = copy.deepcopy(form)
    if save:
        service.save_project(document)
    window = RecordingSweepWindow(file_answer=file_answer)
    persisted: list[str] = []
    context = make_context(
        document=document,
        project_service=service,
        window=window,
        persisted=persisted,
        job_output_directory=lambda job: root / job.label,
        definition_output_directory=lambda _definition: root,
    )
    view = FakeRelaxationView(form)
    controller = PristineRelaxationController(context, stub_relaxation_deps(), view)
    return controller, view, window, document, root, jobs, persisted


def test_a_removed_row_asks_about_each_of_its_jobs_folders_and_takes_them(
    tmp_path: Path,
) -> None:
    controller, view, window, document, root, jobs, _persisted = _removal_page(tmp_path)

    controller.remove_keys(["row_1"])

    # Newest definition first.
    assert [question["text"] for question in window.file_questions] == [
        "Relaxation row_1 has associated files in pristine_row_1.",
        "Relaxation row_1 has associated files in pristine_row_1_old.",
    ]
    # Two folders, so 'Delete all' and 'Move all'; one row, so Cancel keeps that row.
    assert all(question["include_apply_all"] for question in window.file_questions)
    assert all(
        question["keep_text"] == "or 'Cancel' to keep the relaxation entry."
        for question in window.file_questions
    )
    assert window.file_questions[0]["title"] == "Remove relaxation with files"
    assert jobs["row_1_old"].id not in document.jobs and jobs["row_1"].id not in document.jobs
    assert not (root / "pristine_row_1_old").exists() and not (root / "pristine_row_1").exists()
    assert view.dropped == [["row_1"]]
    assert [row["label"] for row in document.ui_state["pristine_relaxation_form"]["rows"]] == [
        "row_2"
    ]
    assert window.cleanup_reports == ["Removed 1 relaxation"]
    assert window.window_refreshes == ["jobs_table"]


def test_a_row_whose_folder_cannot_be_updated_stays_and_the_other_row_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, window, document, root, jobs, _persisted = _removal_page(tmp_path)
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_row_1(path: Path) -> None:
        if path.name == "pristine_row_1":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_row_1)

    controller.remove_keys(["row_1", "row_2"])

    assert [title for title, _text in window.warnings] == ["File cleanup failed"]
    assert window.warnings[0][1].startswith("Could not update files for relaxation row_1:")
    # Row 1 keeps the job whose folder could not be deleted; its other job went.
    assert jobs["row_1"].id in document.jobs and (root / "pristine_row_1").is_dir()
    assert jobs["row_1_old"].id not in document.jobs
    assert jobs["row_2"].id not in document.jobs
    assert view.dropped == [["row_2"]]
    assert window.cleanup_reports == ["Removed 1 relaxation"]


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="folder modes do not stop deletion here"
)
def test_every_folder_of_a_row_with_a_running_job_is_checked_before_anything_changes(
    tmp_path: Path,
) -> None:
    # The row's ended job's folder cannot go: its running job is not cancelled, and
    # nothing of the row changes.
    controller, view, window, document, root, jobs, _persisted = _removal_page(tmp_path)
    set_job_state(jobs["row_1"], "running")
    (root / "pristine_row_1_old").chmod(0o555)
    try:
        controller.remove_keys(["row_1"])
    finally:
        (root / "pristine_row_1_old").chmod(0o755)

    assert window.cancelled == []
    assert [title for title, _text in window.warnings] == ["File cleanup failed"]
    assert jobs["row_1"].id in document.jobs and jobs["row_1_old"].id in document.jobs
    assert (root / "pristine_row_1").is_dir() and (root / "pristine_row_1_old").is_dir()
    assert view.dropped == []


def test_a_row_that_lost_only_some_of_its_jobs_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, window, document, _root, jobs, _persisted = _removal_page(tmp_path)
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_row_1(path: Path) -> None:
        if path.name == "pristine_row_1":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_row_1)

    controller.remove_keys(["row_1"])

    assert jobs["row_1_old"].id not in document.jobs and jobs["row_1"].id in document.jobs
    assert view.dropped == []
    assert window.cleanup_reports == ["Removed no relaxations"]
    assert window.window_refreshes == ["jobs_table"]


def test_a_row_that_lost_some_of_its_jobs_saves_the_project_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _view, _window, document, _root, jobs, persisted = _removal_page(
        tmp_path, save=True
    )
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_row_1(path: Path) -> None:
        if path.name == "pristine_row_1":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_row_1)

    controller.remove_keys(["row_1"])

    # The old job's folder is gone: reopening must not bring its record back.
    assert jobs["row_1_old"].id not in document.jobs
    assert persisted == ["Pristine relaxation rows were removed, but autosave failed."]


def _failing_row_1_folder(controller, monkeypatch: pytest.MonkeyPatch) -> None:
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_row_1(path: Path) -> None:
        if path.name == "pristine_row_1":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_row_1)


def _saves_answering(controller, *results: bool | None) -> None:
    """Make the controller's saves return ``results`` in turn (``False``: the save failed)."""

    answers = iter(results)
    controller._context = dataclasses.replace(
        controller._context, persist_ui_state=lambda *, failure_message: next(answers)
    )


@pytest.mark.parametrize(
    ("results", "status"),
    [
        ((False, None), "Removed 1 relaxation"),
        ((None, False), "Removed 1 relaxation; autosave failed"),
    ],
    ids=["first-save-fails", "last-save-fails"],
)
def test_a_removal_says_autosave_failed_when_its_last_save_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    results: tuple[bool | None, ...],
    status: str,
) -> None:
    # Row 1 stays having lost a job (one save), row 2 goes (a second save).
    controller, view, window, _document, _root, _jobs, _persisted = _removal_page(
        tmp_path, save=True
    )
    _failing_row_1_folder(controller, monkeypatch)
    _saves_answering(controller, *results)

    controller.remove_keys(["row_1", "row_2"])

    assert view.dropped == [["row_2"]]
    assert window.cleanup_reports == [status]


def test_a_removal_where_no_row_went_and_the_save_failed_says_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, window, _document, _root, _jobs, _persisted = _removal_page(
        tmp_path, save=True
    )
    _failing_row_1_folder(controller, monkeypatch)
    _saves_answering(controller, False)

    controller.remove_keys(["row_1"])

    assert view.dropped == []
    assert window.cleanup_reports == ["Removed no relaxations; autosave failed"]


def test_a_removal_where_every_row_stays_still_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, view, window, _document, _root, jobs, _persisted = _removal_page(tmp_path)
    set_job_state(jobs["row_2"], "running")
    cleanup = controller._context.job_file_cleanup

    def fail(_path: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(cleanup, "delete_path", fail)

    controller.remove_keys(["row_2"])

    # The job was cancelled before its folder failed: the page shows that.
    assert window.cancelled == [[jobs["row_2"].id]]
    assert view.dropped == []
    assert window.window_refreshes == ["jobs_table"]
    assert len(view.runtime_states) == 1
    assert window.cleanup_reports == []


def test_a_running_row_is_cancelled_and_an_ended_one_is_not(tmp_path: Path) -> None:
    controller, _view, window, _document, _root, jobs, _persisted = _removal_page(tmp_path)
    set_job_state(jobs["row_1"], "running")
    set_job_state(jobs["row_2"], "failed")

    controller.remove_keys(["row_1", "row_2"])

    assert window.cancelled == [[jobs["row_1"].id]]


def test_cancel_at_a_file_question_leaves_everything(tmp_path: Path) -> None:
    controller, view, window, document, root, jobs, persisted = _removal_page(
        tmp_path, file_answer=None, save=True
    )
    set_job_state(jobs["row_1"], "running")

    controller.remove_keys(["row_1", "row_2"])

    assert len(window.file_questions) == 1
    assert window.cancelled == []
    assert all(job.id in document.jobs for job in jobs.values())
    assert all((root / job.label).is_dir() for job in jobs.values())
    assert view.dropped == []
    assert len(document.ui_state["pristine_relaxation_form"]["rows"]) == 2
    assert (window.cleanup_reports, window.window_refreshes, persisted) == ([], [], [])


@pytest.mark.parametrize("save", [True, False], ids=["saved", "never-saved"])
def test_a_removal_with_files_saves_the_project(tmp_path: Path, save: bool) -> None:
    controller, _view, _window, _document, _root, _jobs, persisted = _removal_page(
        tmp_path, save=save
    )

    controller.remove_keys(["row_2"])

    assert persisted == ["Pristine relaxation rows were removed, but autosave failed."]


def test_a_removal_of_a_row_the_saved_project_never_held_does_not_save(tmp_path: Path) -> None:
    controller, view, _window, document, _root, _jobs, persisted = _removal_page(tmp_path)
    document.ui_state["pristine_relaxation_form"]["rows"].append({"label": "row_3"})

    controller.remove_keys(["row_3"])

    assert persisted == []
    assert view.dropped == [["row_3"]]
    assert [row["label"] for row in document.ui_state["pristine_relaxation_form"]["rows"]] == [
        "row_1",
        "row_2",
    ]


def test_without_a_project_the_rows_just_leave_the_page() -> None:
    view = FakeRelaxationView({"rows": [{"label": "row_1"}]})
    controller = PristineRelaxationController(
        make_context(document=None), stub_relaxation_deps(), view
    )

    controller.remove_keys(["row_1"])

    assert view.dropped == [["row_1"]]


def test_pristine_controller_source_structure_returns_active_host(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "source.mufinder", "Source")
    no_doc_controller = PristineRelaxationController(
        make_context(document=None), stub_relaxation_deps(), FakeRelaxationView()
    )
    assert no_doc_controller.source_structure() is None

    controller = PristineRelaxationController(
        make_context(document=document, project_service=service),
        stub_relaxation_deps(),
        FakeRelaxationView(),
    )
    assert controller.source_structure() is None

    host = host_structure()
    service.add_structure(document, host)
    document.project.host_structure_id = host.id

    assert controller.source_structure() is host


def test_pristine_controller_anchors_promoted_relaxed_host_to_parent_and_isolates_imported_hosts(
    tmp_path: Path,
) -> None:
    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow

    service = ProjectService()
    document = service.create_project(tmp_path / "hosts.mufinder", "Hosts")
    cof2 = host_structure(label="CoF2")
    mnsi = host_structure(label="MnSi")
    service.add_structure(document, cof2)
    service.add_structure(document, mnsi)
    document.project.host_structure_id = cof2.id

    row = PristineRelaxationRow(label="relax_1", parameter_values={})
    def_cof2 = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=cof2.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )
    job_cof2 = _pristine_job(service, document, "pristine_relax_relax_1")
    set_job_state(job_cof2, "completed")
    def_cof2.parameters["job_ids_by_label"] = {"relax_1": str(job_cof2.id)}

    relaxed = Structure(
        label="pristine_relax_relax_1 relaxed",
        origin="pristine_relaxation",
        parent_structure_id=cof2.id,
        lattice_vectors=[[4.9, 0.0, 0.0], [0.0, 4.9, 0.0], [0.0, 0.0, 4.9]],
        species=list(cof2.species),
        fractional_positions=[list(pos) for pos in cof2.fractional_positions],
    )
    service.add_structure(document, relaxed)

    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [{"label": "relax_1", "fix_all_cell": False, "params": {}}],
        }
    )
    controller = PristineRelaxationController(
        make_context(document=document, project_service=service),
        stub_relaxation_deps(),
        view,
    )

    # Promoting the relaxed structure keeps Pristine Relaxation anchored to CoF2.
    document.project.host_structure_id = relaxed.id
    assert controller.source_structure() is cof2
    assert controller.active_definition() is def_cof2
    assert controller.build_states()["relax_1"].status == "completed"

    # Switching to a different imported host (MnSi) isolates active_definition per host.
    document.project.host_structure_id = mnsi.id
    assert controller.source_structure() is mnsi
    assert controller.active_definition() is None
    assert controller.build_states()["relax_1"].status == "ready"

    # Registering on MnSi does not overwrite CoF2's active definition when switching back.
    controller.configure(PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,)))
    def_mnsi = controller.active_definition()
    assert def_mnsi is not None
    assert def_mnsi.input_structure_ids == [mnsi.id]

    document.project.host_structure_id = relaxed.id
    assert controller.source_structure() is cof2
    assert controller.active_definition() is def_cof2
    assert controller.build_states()["relax_1"].status == "completed"

    # A legacy project that already registered a pristine definition directly on the promoted
    # relaxed structure keeps that definition accessible.
    legacy_row = PristineRelaxationRow(label="relax_legacy", parameter_values={})
    def_legacy = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=relaxed.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(legacy_row,))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )
    assert controller.source_structure() is relaxed
    assert controller.active_definition() is def_legacy


def test_pristine_removal_refreshes_downstream_before_autosave_only_when_jobs_went(
    tmp_path: Path,
) -> None:
    from mufinder.app.relaxation_types import PristineRelaxationConfig, PristineRelaxationRow
    from mufinder.services.job_file_cleanup import JobCleanupItem

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    job = _pristine_job(service, document, "pristine_relax_relax_1")
    set_job_state(job, "completed")
    row = PristineRelaxationRow(label="relax_1", parameter_values={})
    service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
        job_ids_by_label={"relax_1": str(job.id)},
    )
    service.save_project(document)

    events: list[str] = []
    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [{"label": "relax_1", "fix_all_cell": False, "params": {}}],
        }
    )
    controller = PristineRelaxationController(
        make_context(
            document=document,
            project_service=service,
            persisted=events,
        ),
        stub_relaxation_deps(refresh_after_removal=lambda: events.append("refresh")),
        view,
    )

    # Removing an unrun row (no jobs) does not trigger refresh_after_removal.
    controller.drop_removed_rows([JobCleanupItem(label="relax_unrun", key="relax_unrun", jobs=())])
    assert "refresh" not in events

    # Partial cleanup with a job calls refresh_after_removal before autosave.
    events.clear()
    controller.rows_kept_partly([JobCleanupItem(label="relax_1", key="relax_1", jobs=(job,))])
    assert events == ["refresh", PristineRelaxationController.removal_autosave_failure]

    # Full removal with a job calls refresh_after_removal before autosave.
    events.clear()
    controller.drop_removed_rows([JobCleanupItem(label="relax_1", key="relax_1", jobs=(job,))])
    assert events == ["refresh", PristineRelaxationController.removal_autosave_failure]
