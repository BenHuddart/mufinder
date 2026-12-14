"""Tests for :mod:`mufinder.services.muon_hessians`: where a site's muon Hessian stands."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

from mufinder.services.hessian_wording import SymmetryCredit
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE, muon_charge_state_prefix
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun
from mufinder.domain.workflows import (
    QUANTUM_SINGLEPOINT_CALC_TYPE,
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
)
from mufinder.services.job_monitoring import OwnerDisposition
from mufinder.services.muon_hessians import (
    NO_GEOMETRY_REASON,
    RECLASSIFIED_AS_STOPPING_SITE_REASON,
    RECLASSIFIED_AS_TRANSITION_STATE_REASON,
    muon_hessian_line,
    recorded_relaxation_muon_force,
)
from mufinder.services.project_service import ProjectService
from mufinder.services.quantum_results import (
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    HessianVerdictKind,
)
from mufinder.services.source_candidates import (
    PhononZpeSource,
    muon_relaxation_rows_by_job,
    phonon_source_candidate_by_key,
)
from mufinder.services.stopping_sites import create_transition_state_site
from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

from tests.support.energy_barriers import (
    bind_muon_hessian,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
)
from tests.support.muon_sites import add_second_charge_state_relaxation


def _endpoint(tmp_path: Path):
    service = ProjectService()
    document, _definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    return service, document, source["reactant_site_id"], UUID(source["reactant_run_id"])


def _dated(definition: CalculationDefinition, year: int) -> CalculationDefinition:
    definition.created_at = datetime(year, 1, 1, tzinfo=UTC)
    return definition


def test_an_endpoint_without_a_hessian_is_missing_until_quantum_corrections_lists_it(
    tmp_path: Path,
) -> None:
    _service, document, key, _run = _endpoint(tmp_path)

    missing = muon_hessian_line(document, key, role="endpoint")
    assert missing.disposition is OwnerDisposition.MISSING
    assert missing.job_id is None and not missing.has_result

    listed = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={"configuration": {"selected_sources": [key]}},
    )
    document.calculations[listed.id] = listed
    staged = muon_hessian_line(document, key, role="endpoint")
    assert staged.disposition is OwnerDisposition.STAGED


@pytest.mark.parametrize(
    ("status", "disposition", "word"),
    [
        (JobStatus.DEFINED, OwnerDisposition.STAGED, "defined"),
        (JobStatus.ACTIVE, OwnerDisposition.ACTIVE, "active"),
        (JobStatus.ENDED, OwnerDisposition.ENDED, "failed"),
    ],
)
def test_an_unfinished_hessian_job_reads_as_its_status(
    tmp_path: Path, status: JobStatus, disposition: OwnerDisposition, word: str
) -> None:
    service, document, key, _run = _endpoint(tmp_path)
    job, _result, _definition = bind_muon_hessian(service, document, key, status=status)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is disposition
    assert line.job_id == job.id
    assert line.job_state is status
    assert line.status == word
    assert not line.has_result and line.zpe_eV is None


def test_a_cancelled_hessian_reads_as_ended_and_cancelled(tmp_path: Path) -> None:
    service, document, key, _run = _endpoint(tmp_path)
    job, _result, _definition = bind_muon_hessian(service, document, key, status=JobStatus.ENDED)
    from mufinder.domain.enums import EndReason

    job.end_reason = EndReason.CANCELLED

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.ENDED
    assert line.status == "cancelled"


def test_a_current_muon_only_endpoint_hessian_is_usable_with_its_scope_and_zpe(
    tmp_path: Path,
) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    job, result, _definition = bind_muon_hessian(
        service, document, key, zpe_eV=0.6, source_run_id=run_id
    )

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.USABLE
    assert line.job_id == job.id and result is not None and line.result_id == result.id
    assert line.scope == PHONON_SCOPE_MUON_ONLY
    assert line.zpe_eV == pytest.approx(0.6)
    assert line.source_state is PhononZpeSource.CURRENT
    assert line.verdict is not None and line.verdict.kind is HessianVerdictKind.LOCAL_MINIMUM


def test_a_hessian_of_an_earlier_relaxation_is_stale(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    earlier = CalculationRun(job_id=document.runs[run_id].job_id, status=JobStatus.COMPLETED)
    document.runs[earlier.id] = earlier
    bind_muon_hessian(service, document, key, source_run_id=earlier.id)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.STALE
    assert line.source_state is not PhononZpeSource.CURRENT
    # The result is still the owner's, with its ZPE: the card says which geometry it is of.
    assert line.has_result and line.zpe_eV == pytest.approx(0.5)


def test_a_hessian_that_names_no_relaxation_is_stale_as_unconfirmed(tmp_path: Path) -> None:
    service, document, key, _run = _endpoint(tmp_path)
    bind_muon_hessian(service, document, key, source_run_id=None)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.STALE


def test_a_full_cell_saddle_hessian_is_a_different_scope_when_muon_only_is_asked(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = seed_relaxed_transition_state(
        service, document, phonon_zpe_eV=0.4, phonon_scope=PHONON_SCOPE_FULL_CELL
    )

    asked = muon_hessian_line(
        document, record.source_key, role="saddle", requested_scope=PHONON_SCOPE_MUON_ONLY
    )
    any_scope = muon_hessian_line(document, record.source_key, role="saddle")

    assert asked.disposition is OwnerDisposition.DIFFERENT_SCOPE
    assert asked.scope == PHONON_SCOPE_FULL_CELL
    # A full-cell result still supplies its ZPE.
    assert asked.zpe_eV == pytest.approx(0.4)
    assert any_scope.disposition is OwnerDisposition.USABLE


def test_mixed_scopes_on_one_site_follow_the_owner_binding(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    _old_job, _old, old_definition = bind_muon_hessian(
        service, document, key, scope=PHONON_SCOPE_FULL_CELL, source_run_id=run_id
    )
    _dated(old_definition, 2020)
    new_job, _new, new_definition = bind_muon_hessian(
        service, document, key, scope=PHONON_SCOPE_MUON_ONLY, source_run_id=run_id
    )
    _dated(new_definition, 2024)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.job_id == new_job.id
    assert line.scope == PHONON_SCOPE_MUON_ONLY


def test_a_failed_rerun_shadows_an_earlier_completed_hessian(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    _done, _result, older = bind_muon_hessian(service, document, key, source_run_id=run_id)
    _dated(older, 2020)
    failed, _none, newer = bind_muon_hessian(service, document, key, status=JobStatus.ENDED)
    _dated(newer, 2024)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.ENDED
    assert line.job_id == failed.id
    assert not line.has_result


def test_a_hessian_bound_under_the_older_alias_is_found(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    job, _result, _definition = bind_muon_hessian(
        service, document, key, source_run_id=run_id, mapping="job_ids_by_label"
    )

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.USABLE
    assert line.job_id == job.id


def test_a_running_legacy_singlepoint_is_the_rows_active_job(tmp_path: Path) -> None:
    service, document, key, _run = _endpoint(tmp_path)
    legacy = service.add_job(
        document,
        label="legacy-sp",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
    )
    legacy.status = JobStatus.ACTIVE
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={QUANTUM_SINGLEPOINT_JOB_MAPPING: {key: str(legacy.id)}},
    )
    document.calculations[definition.id] = definition

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.ACTIVE
    assert line.job_id == legacy.id


def test_two_charge_states_of_one_site_have_their_own_hessians(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    site = document.sites[UUID(key)]
    _muonium_job, muonium_key = add_second_charge_state_relaxation(
        document, site, charge_state="muonium", species=("Si", "Si", "H:mu")
    )
    positive, _result, _definition = bind_muon_hessian(service, document, key, source_run_id=run_id)

    assert muon_hessian_line(document, key, role="endpoint").job_id == positive.id
    muonium = muon_hessian_line(document, muonium_key, role="endpoint")
    assert muonium.disposition is OwnerDisposition.MISSING
    assert muonium.job_id is None


def test_an_endpoint_reclassified_as_a_transition_state_is_ineligible(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, _job, _structure, _phonon = seed_relaxed_transition_state(service, document)

    as_endpoint = muon_hessian_line(document, record.source_key, role="endpoint")

    assert as_endpoint.disposition is OwnerDisposition.INELIGIBLE
    assert as_endpoint.reason == RECLASSIFIED_AS_TRANSITION_STATE_REASON


def test_a_saddle_reclassified_as_a_stopping_site_is_ineligible(tmp_path: Path) -> None:
    _service, document, key, _run = _endpoint(tmp_path)

    as_saddle = muon_hessian_line(document, key, role="saddle")

    assert as_saddle.disposition is OwnerDisposition.INELIGIBLE
    assert as_saddle.reason == RECLASSIFIED_AS_STOPPING_SITE_REASON


def test_an_unrelaxed_transition_state_is_a_saddle_whose_hessian_can_run(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Draft TS")

    line = muon_hessian_line(document, record.source_key, role="saddle")

    assert line.disposition is OwnerDisposition.MISSING


def test_a_site_without_geometry_is_ineligible_unless_its_job_is_still_bound(
    tmp_path: Path,
) -> None:
    service, document, _key, _run = _endpoint(tmp_path)

    assert muon_hessian_line(document, "", role="endpoint").reason == NO_GEOMETRY_REASON
    gone = muon_hessian_line(document, "no-such-site", role="endpoint")
    assert gone.disposition is OwnerDisposition.INELIGIBLE
    assert gone.reason == NO_GEOMETRY_REASON

    # A job the owner still binds keeps its line, but cannot confirm a geometry.
    job, _result, _definition = bind_muon_hessian(service, document, "no-such-site")
    bound = muon_hessian_line(document, "no-such-site", role="endpoint")
    assert bound.job_id == job.id
    assert bound.disposition is OwnerDisposition.STALE
    assert bound.source_state is PhononZpeSource.UNCONFIRMED


def test_a_completed_job_without_a_result_reads_as_ended(tmp_path: Path) -> None:
    service, document, key, _run = _endpoint(tmp_path)
    job, result, _definition = bind_muon_hessian(service, document, key)
    assert result is not None
    del document.results[result.id]
    for run in document.runs.values():
        if run.job_id == job.id:
            run.result_id = None

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.ENDED
    assert line.job_id == job.id


def test_the_query_only_reads(tmp_path: Path) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    bind_muon_hessian(service, document, key, source_run_id=run_id)
    before = deepcopy((document.jobs, document.results, document.calculations, document.runs))

    muon_hessian_line(document, key, role="endpoint")

    assert (document.jobs, document.results, document.calculations, document.runs) == before


def test_a_running_legacy_singlepoint_outranks_an_earlier_definitions_result(
    tmp_path: Path,
) -> None:
    service, document, key, run_id = _endpoint(tmp_path)
    _done, _result, older = bind_muon_hessian(service, document, key, source_run_id=run_id)
    _dated(older, 2020)
    legacy = service.add_job(
        document,
        label="legacy-sp",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
    )
    legacy.status = JobStatus.ACTIVE
    active = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={QUANTUM_SINGLEPOINT_JOB_MAPPING: {key: str(legacy.id)}},
    )
    document.calculations[active.id] = _dated(active, 2024)

    line = muon_hessian_line(document, key, role="endpoint")

    assert line.disposition is OwnerDisposition.ACTIVE
    assert line.job_id == legacy.id


def _symmetry_held_saddle(tmp_path: Path, *, constraint: str | None = "symmetry"):
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, job, _structure, phonon = seed_relaxed_transition_state(
        service, document, phonon_zpe_eV=0.4, muon_constraint=constraint
    )
    assert phonon is not None
    phonon.data["muon_zpe_modes"] = [{"frequency_cm": f} for f in (-350.0, 1100.0, 1300.0)]
    run = next(run for run in document.runs.values() if run.job_id == job.id)
    return document, record, run


def test_a_converged_symmetry_constrained_relaxation_holds_the_muon_by_symmetry(
    tmp_path: Path,
) -> None:
    document, record, _run = _symmetry_held_saddle(tmp_path)

    line = muon_hessian_line(document, record.source_key, role="saddle")

    assert line.disposition is OwnerDisposition.USABLE
    assert line.verdict is not None
    assert line.verdict.unconstrained_muon_force_eV_per_A is None
    assert line.symmetry_credit is SymmetryCredit.HELD


def _bind_relaxation_row(document, run, constraint: str) -> None:
    """Bind ``run``'s job to a muon-relaxation row asking for ``constraint``."""

    job = document.jobs[run.job_id]
    host_id = document.project.host_structure_id
    assert host_id is not None and document.project_root is not None
    ProjectService().register_muon_relaxation_definition(
        document,
        input_structure_id=host_id,
        parameters={
            "rows": [
                {
                    "label": job.label,
                    "initial_fractional_position": [0.25, 0.25, 0.25],
                    "muon_constraint": constraint,
                }
            ]
        },
        output_directory=document.project_root / "files" / "muon_relaxation",
        job_ids_by_label={
            f"{muon_charge_state_prefix(POSITIVE_MUON_CHARGE_STATE)}:{job.label}": str(job.id)
        },
    )
    assert muon_relaxation_rows_by_job(document)[job.id]["muon_constraint"] == constraint


@pytest.mark.parametrize(
    ("change", "credit"),
    [
        ("fixed", SymmetryCredit.NONE),
        ("unrecorded", SymmetryCredit.NONE),
        ("not_owned", SymmetryCredit.UNRECORDED),
        ("not_converged", SymmetryCredit.NOT_CONVERGED),
        ("row_says_symmetry", SymmetryCredit.UNRECORDED),
    ],
)
def test_only_the_runs_own_recorded_symmetry_constraint_holds_the_muon(
    tmp_path: Path, change: str, credit: SymmetryCredit
) -> None:
    document, record, run = _symmetry_held_saddle(
        tmp_path, constraint="fixed" if change == "fixed" else "symmetry"
    )
    data = document.results[run.result_id].data
    if change in ("unrecorded", "row_says_symmetry"):
        data.pop("muon_constraint")
        data.pop("workflow_owns_ionic_constraints")
    if change == "not_owned":
        data.pop("workflow_owns_ionic_constraints")
    if change == "not_converged":
        run.convergence_achieved = None
    if change == "row_says_symmetry":
        # The row's settings now (or the hop's symmetry now) do not upgrade the run.
        _bind_relaxation_row(document, run, "symmetry")

    line = muon_hessian_line(document, record.source_key, role="saddle")

    assert line.symmetry_credit is credit


@pytest.mark.parametrize(
    ("run_records", "row_says", "expected"),
    [
        ("symmetry", "fixed", "symmetry"),
        ("fixed", "symmetry", "fixed"),
        (None, "symmetry", "symmetry"),
        (None, "fixed", "fixed"),
    ],
)
def test_a_relaxations_constraint_is_the_runs_own_before_its_rows(
    tmp_path: Path, run_records: str | None, row_says: str, expected: str
) -> None:
    document, record, run = _symmetry_held_saddle(tmp_path, constraint=run_records)
    _bind_relaxation_row(document, run, row_says)
    candidate = phonon_source_candidate_by_key(document, record.source_key)

    _force, _tol, constraint = recorded_relaxation_muon_force(
        document, candidate, muon_relaxation_rows_by_job(document)
    )

    assert constraint == expected


def test_a_stale_hessian_is_never_held_by_the_current_relaxations_symmetry(
    tmp_path: Path,
) -> None:
    document, record, _run = _symmetry_held_saddle(tmp_path)
    phonon = next(
        result
        for result in document.results.values()
        if result.data.get("muon_zpe_total_eV") == 0.4
    )
    phonon.data["source_relaxation_run_id"] = "00000000-0000-0000-0000-000000000001"

    line = muon_hessian_line(document, record.source_key, role="saddle")

    assert line.disposition is OwnerDisposition.STALE
    assert line.symmetry_credit is SymmetryCredit.NONE
