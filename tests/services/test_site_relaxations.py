"""Recording a completed muon relaxation on its source site, per charge state."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import uuid

import pytest

from mufinder.domain.charge_states import (
    charge_qualified_row_key,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_relaxation_calc_type,
)
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, MuonSite
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.services.job_monitoring import OwnerDisposition
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.castep_io.types import ValueWithUnit
from mufinder.services.site_relaxations import (
    MUON_RELAXATION_FORM_STATE_KEY,
    NO_SITE_RECORD_REASON,
    OwnerRelaxationRow,
    RelaxationSettingDifference,
    record_site_relaxation,
    relaxation_row_differences,
    site_relaxation_line,
    supercell_matrix_label,
)
from mufinder.services.source_candidates import phonon_source_candidate_by_key
from mufinder.services.stopping_sites import create_transition_state_site

from tests.support.energy_barriers import (
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
)


def _relaxation(doc: ProjectDocument, charge_state: str) -> tuple[CalculationRun, Job]:
    job = Job(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(charge_state),
        status=JobStatus.COMPLETED,
    )
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    doc.jobs[job.id] = job
    doc.runs[run.id] = run
    return run, job


def test_the_site_link_keeps_the_first_charge_state_and_follows_its_reruns(tmp_path: Path) -> None:
    doc = ProjectService().create_project(tmp_path / "p.mufinder", "P")
    site = MuonSite(label="O1", status="staged")
    doc.sites[site.id] = site

    positive_run, positive_job = _relaxation(doc, POSITIVE_MUON_CHARGE_STATE)
    assert record_site_relaxation(
        doc,
        site,
        positive_run,
        positive_job,
        total_energy_eV=-10.0,
        fractional_position=(0.1, 0.2, 0.3),
    )
    assert (site.status, site.relaxation_run_id, site.total_energy_eV) == (
        "relaxed",
        positive_run.id,
        -10.0,
    )

    # A muonium relaxation of the same start finishing later leaves the link alone.
    muonium_run, muonium_job = _relaxation(doc, MUONIUM_CHARGE_STATE)
    assert not record_site_relaxation(
        doc,
        site,
        muonium_run,
        muonium_job,
        total_energy_eV=-12.0,
        fractional_position=(0.4, 0.5, 0.6),
    )
    assert (site.relaxation_run_id, site.total_energy_eV) == (positive_run.id, -10.0)
    assert site.relaxed_fractional_position == [0.1, 0.2, 0.3]

    # A continued positive-muon relaxation advances it.
    rerun = CalculationRun(job_id=positive_job.id, run_index=2, status=JobStatus.COMPLETED)
    doc.runs[rerun.id] = rerun
    assert record_site_relaxation(
        doc, site, rerun, positive_job, total_energy_eV=-10.5, fractional_position=None
    )
    assert (site.relaxation_run_id, site.total_energy_eV) == (rerun.id, -10.5)


def test_the_site_link_moves_once_the_linked_relaxation_is_gone(tmp_path: Path) -> None:
    doc = ProjectService().create_project(tmp_path / "p.mufinder", "P")
    positive_run, positive_job = _relaxation(doc, POSITIVE_MUON_CHARGE_STATE)
    site = MuonSite(label="O1", status="relaxed", relaxation_run_id=positive_run.id)
    doc.sites[site.id] = site
    del doc.runs[positive_run.id]

    muonium_run, muonium_job = _relaxation(doc, MUONIUM_CHARGE_STATE)
    assert record_site_relaxation(
        doc, site, muonium_run, muonium_job, total_energy_eV=-12.0, fractional_position=None
    )
    assert site.relaxation_run_id == muonium_run.id


def test_a_reset_relaxation_keeps_its_charge_state_as_the_site_key_owner(tmp_path: Path) -> None:
    from mufinder.services.source_candidates import (
        SITE_KEY_CHARGE_STATE_PROPERTY,
        quantum_source_key,
    )

    doc = ProjectService().create_project(tmp_path / "p.mufinder", "P")
    site = MuonSite(label="O1", status="staged")
    doc.sites[site.id] = site
    positive_run, positive_job = _relaxation(doc, POSITIVE_MUON_CHARGE_STATE)
    record_site_relaxation(
        doc, site, positive_run, positive_job, total_energy_eV=-10.0, fractional_position=None
    )
    assert site.properties[SITE_KEY_CHARGE_STATE_PROPERTY] == POSITIVE_MUON_CHARGE_STATE

    # The positive-muon relaxation is reset; the muonium one then finishes.
    site.clear_relaxation()
    muonium_run, muonium_job = _relaxation(doc, MUONIUM_CHARGE_STATE)
    assert not record_site_relaxation(
        doc, site, muonium_run, muonium_job, total_energy_eV=-12.0, fractional_position=None
    )
    assert site.relaxation_run_id is None
    # The bare site-id key still names the positive muon, so nothing stored under
    # either key changes charge state.
    assert quantum_source_key(doc, site, muonium_job) == f"{site.id}:muonium"
    assert quantum_source_key(doc, site, positive_job) == str(site.id)

    rerun = CalculationRun(job_id=positive_job.id, run_index=2, status=JobStatus.COMPLETED)
    doc.runs[rerun.id] = rerun
    assert record_site_relaxation(
        doc, site, rerun, positive_job, total_energy_eV=-10.2, fractional_position=None
    )
    assert site.relaxation_run_id == rerun.id


# --- where Muon Sites > Relaxations stands on relaxing a site ------------------------------


def _ts_document(tmp_path: Path):

    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record = create_transition_state_site(document, (0.5, 0.25, 0.25), name="Draft TS")
    return service, document, record.representative_site_id


def _relaxation_definition(
    document: ProjectDocument, rows: list[dict], *, year: int, jobs: dict[str, Job] | None = None
):

    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        parameters={
            "job_ids_by_label": {key: str(job.id) for key, job in (jobs or {}).items()},
            "configuration": {"rows": rows},
        },
    )
    definition.created_at = datetime(year, 1, 1, tzinfo=UTC)
    document.calculations[definition.id] = definition
    return definition


def _row(site_id, label: str, charge_state: str = POSITIVE_MUON_CHARGE_STATE, **extra) -> dict:
    return {"label": label, "site_id": str(site_id), "charge_state": charge_state, **extra}


def test_a_site_without_a_row_is_missing_and_a_form_row_is_staged(tmp_path: Path) -> None:

    _service, document, site_id = _ts_document(tmp_path)

    missing = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)
    assert missing.disposition is OwnerDisposition.MISSING
    assert missing.row_key == "" and missing.rows == () and missing.staged_row is None

    document.ui_state[MUON_RELAXATION_FORM_STATE_KEY] = {
        "rows": [
            _row(
                site_id,
                "draft_ts",
                supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                parameter_values={"cut_off_energy": "500 eV"},
            )
        ]
    }
    staged = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)
    assert staged.disposition is OwnerDisposition.STAGED
    assert staged.row_key == charge_qualified_row_key(POSITIVE_MUON_CHARGE_STATE, "draft_ts")
    row = staged.staged_row
    assert row is not None and row.definition_id is None and row.job_id is None
    # The settings the row was staged with, as the owner keeps them.
    assert row.supercell_matrix == ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    assert row.parameter_values == {"cut_off_energy": "500 eV"}


def test_a_staged_row_in_a_later_listed_definition_is_found(tmp_path: Path) -> None:

    _service, document, site_id = _ts_document(tmp_path)
    other_site = MuonSite(label="Other", status="staged")
    document.sites[other_site.id] = other_site
    _relaxation_definition(document, [_row(other_site.id, "other")], year=2024)
    older = _relaxation_definition(document, [_row(site_id, "draft_ts")], year=2020)

    line = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)

    assert line.disposition is OwnerDisposition.STAGED
    assert [row.definition_id for row in line.rows] == [older.id]


@pytest.mark.parametrize(
    ("status", "disposition"),
    [
        (JobStatus.DEFINED, "staged"),
        (JobStatus.ACTIVE, "active"),
        (JobStatus.ENDED, "ended"),
    ],
)
def test_a_row_job_reads_as_its_status(tmp_path: Path, status: JobStatus, disposition: str) -> None:

    service, document, site_id = _ts_document(tmp_path)
    job = service.add_job(
        document,
        label="draft_ts",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
    )
    job.status = status
    key = charge_qualified_row_key(POSITIVE_MUON_CHARGE_STATE, "draft_ts")
    _relaxation_definition(document, [_row(site_id, "draft_ts")], year=2024, jobs={key: job})

    line = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)

    assert str(line.disposition) == disposition
    assert line.job_id == job.id
    assert line.row_key == key
    assert line.status == {"staged": "defined", "active": "active", "ended": "failed"}[disposition]


def test_a_running_rerun_outranks_an_earlier_staged_row_in_another_definition(
    tmp_path: Path,
) -> None:

    service, document, site_id = _ts_document(tmp_path)
    _relaxation_definition(document, [_row(site_id, "draft_ts")], year=2024)
    running = service.add_job(
        document,
        label="draft_ts_2",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
    )
    running.status = JobStatus.ACTIVE
    key = charge_qualified_row_key(POSITIVE_MUON_CHARGE_STATE, "draft_ts_2")
    _relaxation_definition(document, [_row(site_id, "draft_ts_2")], year=2020, jobs={key: running})

    line = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)

    assert line.disposition is OwnerDisposition.ACTIVE
    assert line.job_id == running.id
    assert len(line.rows) == 2


def test_two_charge_states_of_one_site_have_their_own_rows(tmp_path: Path) -> None:

    _service, document, site_id = _ts_document(tmp_path)
    _relaxation_definition(document, [_row(site_id, "draft_ts", MUONIUM_CHARGE_STATE)], year=2024)

    assert (
        site_relaxation_line(document, site_id, MUONIUM_CHARGE_STATE, relaxed=None).disposition
        is OwnerDisposition.STAGED
    )
    assert (
        site_relaxation_line(
            document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None
        ).disposition
        is OwnerDisposition.MISSING
    )


def test_a_relaxed_site_is_usable_in_the_cell_it_relaxed_in(tmp_path: Path) -> None:

    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    record, job, structure, _phonon = seed_relaxed_transition_state(service, document)
    candidate = phonon_source_candidate_by_key(
        document, record.source_key, include_unrelaxed_transition_states=True
    )

    line = site_relaxation_line(
        document, record.representative_site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=candidate
    )

    assert line.disposition is OwnerDisposition.USABLE
    assert line.job_id == job.id
    assert line.supercell_label == "unit cell"

    structure.lattice_vectors = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    supercell = site_relaxation_line(
        document, record.representative_site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=candidate
    )
    assert supercell.supercell_label == "2×2×2"


def test_a_site_record_that_is_gone_is_ineligible(tmp_path: Path) -> None:

    _service, document, _site_id = _ts_document(tmp_path)

    for missing in (None, uuid.uuid4()):
        line = site_relaxation_line(document, missing, POSITIVE_MUON_CHARGE_STATE, relaxed=None)
        assert line.disposition is OwnerDisposition.INELIGIBLE
        assert line.reason == NO_SITE_RECORD_REASON


def test_the_staged_row_is_the_one_whose_job_decides(tmp_path: Path) -> None:
    service, document, site_id = _ts_document(tmp_path)
    key = charge_qualified_row_key(POSITIVE_MUON_CHARGE_STATE, "draft_ts")
    document.ui_state[MUON_RELAXATION_FORM_STATE_KEY] = {
        "rows": [_row(site_id, "draft_ts", supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])]
    }
    running = service.add_job(
        document,
        label="draft_ts",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
    )
    running.status = JobStatus.ACTIVE
    stored = _relaxation_definition(
        document,
        [_row(site_id, "draft_ts", supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])],
        year=2024,
        jobs={key: running},
    )

    line = site_relaxation_line(document, site_id, POSITIVE_MUON_CHARGE_STATE, relaxed=None)

    assert line.disposition is OwnerDisposition.ACTIVE
    row = line.staged_row
    assert row is not None
    assert row.definition_id == stored.id and row.job_id == running.id
    assert row.supercell_matrix == ((2, 0, 0), (0, 2, 0), (0, 0, 2))


_CUBE = ((2, 0, 0), (0, 2, 0), (0, 0, 2))


def _owner_row(supercell=None, **values) -> OwnerRelaxationRow:
    return OwnerRelaxationRow("positivemuon:ts", None, None, supercell, values)


def test_a_row_with_the_references_settings_differs_in_nothing() -> None:
    row = _owner_row(cut_off_energy=400.0, kpoint_mp_grid=(2, 2, 2))

    assert (
        relaxation_row_differences(
            row,
            reference_supercell=None,
            reference_parameters={
                "cut_off_energy": ValueWithUnit(400.0, "eV"),
                "kpoint_mp_grid": [2, 2, 2],
                "xc_functional": "PBE",
            },
        )
        == ()
    )


def test_a_row_differs_in_its_cell_and_each_setting_both_name() -> None:
    row = _owner_row(_CUBE, cut_off_energy="500 eV", kpoint_mp_grid="1 1 1", basis_precision="fine")

    differences = relaxation_row_differences(
        row,
        reference_supercell=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        reference_parameters={
            "cut_off_energy": ValueWithUnit(400.0, "eV"),
            "kpoint_mp_grid": (2, 2, 2),
        },
    )

    assert differences == (
        RelaxationSettingDifference("supercell", _CUBE, ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        RelaxationSettingDifference("cut_off_energy", "500 eV", ValueWithUnit(400.0, "eV")),
        RelaxationSettingDifference("kpoint_mp_grid", "1 1 1", (2, 2, 2)),
    )


def test_a_setting_the_row_inherits_is_not_compared() -> None:
    # The row stores only what it overrides; what it inherits is not known here.
    assert (
        relaxation_row_differences(
            _owner_row(),
            reference_supercell=None,
            reference_parameters={"cut_off_energy": 400.0, "kpoint_mp_grid": (4, 4, 4)},
        )
        == ()
    )


def test_an_energy_in_another_unit_is_compared_as_written() -> None:
    differences = relaxation_row_differences(
        _owner_row(cut_off_energy={"value": 30, "unit": "Ha"}),
        reference_supercell=None,
        reference_parameters={"cut_off_energy": 400.0},
    )

    assert [difference.setting for difference in differences] == ["cut_off_energy"]


@pytest.mark.parametrize(
    ("matrix", "label"),
    [(None, "unit cell"), (((1, 0, 0), (0, 1, 0), (0, 0, 1)), "unit cell"), (_CUBE, "2×2×2")],
)
def test_a_supercell_matrix_is_named(matrix, label: str) -> None:
    assert supercell_matrix_label(matrix) == label
