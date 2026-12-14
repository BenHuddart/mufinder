"""Tests for :mod:`mufinder.app.workflow_controllers.energy_barrier_card`: the step card's words.

The card is built from the hop's projection only, so these tests build
projections from seeded documents, or owner lines directly, and read the lines.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.services.hessian_wording import SymmetryCredit
from mufinder.app.workflow_controllers.energy_barrier_card import (
    catalogue_site_note,
    EARLIER_BAND_TEXT,
    EARLIER_CONFIGURATION_TEXT,
    ENDPOINT_HESSIAN_CAPTION,
    ENDPOINT_UNCONFIRMED_TEXT,
    FULL_CELL_FIRST_ORDER_TEXT,
    FULL_CELL_MINIMUM_TEXT,
    MUON_ONLY_FIRST_ORDER_TEXT,
    MUON_ONLY_MINIMUM_TEXT,
    NOT_RUN_TEXT,
    NOT_STAGED_TEXT,
    NO_MODE_FILE_TOOLTIP,
    PREVIOUS_RELAXATION_TEXT,
    STAGED_ON_DEFAULTS_TEXT,
    STAGED_TEXT,
    HESSIAN_ROW_ACTIONS,
    StagedDefaults,
    hessian_batch_status,
    hessian_card_line,
    hessian_role_word,
    hop_card_model,
    missing_hessian_lines,
    relaxation_card_actions,
    relaxation_differences_text,
    relaxation_status_text,
    staged_defaults_text,
)
from mufinder.domain.charge_states import charge_qualified_row_key
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
from mufinder.domain.models import CalculationDefinition, CalculationRun
from mufinder.services.energy_barrier_hops import energy_barrier_hop_projection
from mufinder.services.job_monitoring import OwnerDisposition
from mufinder.services.muon_hessians import MuonHessianLine
from mufinder.services.project_document import definitions_for_stage
from mufinder.services.project_service import ProjectService
from mufinder.services.quantum_results import (
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    evaluate_hessian_saddle_verdict,
)
from mufinder.services.site_relaxations import (
    RelaxationSettingDifference,
    SiteRelaxationLine,
)
from mufinder.services.source_candidates import (
    PhononZpeSource,
    TransitionStateHessianAssessment,
)
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
)

from tests.support.energy_barriers import (
    add_band,
    attach_comparable_relaxation_rows,
    attach_endpoint_energies_and_zpe,
    bind_muon_hessian,
    neb_job,
    seed_energy_barriers_document,
    seed_relaxed_transition_state,
)


def _relaxation(disposition: OwnerDisposition, **extra) -> SiteRelaxationLine:
    return SiteRelaxationLine(uuid4(), "positive_muon", disposition, **extra)


@pytest.mark.parametrize(
    ("line", "text"),
    [
        (None, NOT_STAGED_TEXT),
        (_relaxation(OwnerDisposition.MISSING), "not staged"),
        (_relaxation(OwnerDisposition.STAGED), "staged, not submitted"),
        (_relaxation(OwnerDisposition.ACTIVE, status="running"), "running"),
        (_relaxation(OwnerDisposition.ENDED, status="failed"), "failed"),
        (_relaxation(OwnerDisposition.ENDED, status="cancelled"), "cancelled"),
        (_relaxation(OwnerDisposition.USABLE, supercell_label="2×2×2"), "relaxed (2×2×2)"),
        (_relaxation(OwnerDisposition.STALE), "earlier geometry"),
        (_relaxation(OwnerDisposition.INELIGIBLE, reason="No site record."), "No site record."),
    ],
)
def test_the_relaxation_line_words_each_disposition(line, text: str) -> None:
    assert relaxation_status_text(line) == text


def _hessian(
    disposition: OwnerDisposition,
    *,
    frequencies: tuple[float, ...] = (1200.0, 1400.0, 1600.0),
    scope: str = PHONON_SCOPE_MUON_ONLY,
    source_state: PhononZpeSource = PhononZpeSource.CURRENT,
    zpe_eV: float | None = 0.25,
    force: float | None = 0.01,
    unrelaxed: bool = False,
    all_frequencies: tuple[float, ...] | None = None,
    held: bool = False,
    symmetry: SymmetryCredit | None = None,
    **extra,
) -> MuonHessianLine:
    """A Hessian line; by default a relaxed geometry whose force check passed."""

    data: dict[str, object] = {
        "phonon_scope": scope,
        "muon_zpe_modes": [{"frequency_cm": freq} for freq in frequencies],
    }
    if all_frequencies is not None:
        data["phonon_mode_eigenvalues_cm"] = list(all_frequencies)
    verdict = evaluate_hessian_saddle_verdict(
        data,
        is_unrelaxed=unrelaxed,
        unconstrained_muon_force_eV_per_A=force,
    )
    return MuonHessianLine(
        "key",
        disposition,
        job_id=uuid4(),
        result_id=uuid4(),
        scope=scope,  # type: ignore[arg-type]
        assessment=TransitionStateHessianAssessment(source_state, verdict),
        zpe_eV=zpe_eV,
        symmetry_credit=symmetry or (SymmetryCredit.HELD if held else SymmetryCredit.NONE),
        **extra,
    )


@pytest.mark.parametrize(
    ("line", "status", "tone"),
    [
        (None, NOT_RUN_TEXT, "muted"),
        (MuonHessianLine("k", OwnerDisposition.MISSING), "not run", "muted"),
        (MuonHessianLine("k", OwnerDisposition.STAGED), STAGED_TEXT, "muted"),
        (MuonHessianLine("k", OwnerDisposition.ACTIVE, status="queued"), "queued", "job:queued"),
        (MuonHessianLine("k", OwnerDisposition.ENDED, status="failed"), "failed", "job:failed"),
        (
            MuonHessianLine("k", OwnerDisposition.INELIGIBLE, reason="Reclassified."),
            "Reclassified.",
            "warning",
        ),
    ],
)
def test_a_hessian_line_without_a_result_words_its_job(line, status: str, tone: str) -> None:
    card_line = hessian_card_line(line, role="endpoint")

    assert card_line.status == status
    assert card_line.tone == tone


def test_an_endpoint_hessian_reads_as_a_minimum_only_in_its_scope() -> None:
    usable = _hessian(OwnerDisposition.USABLE)
    muon_only = hessian_card_line(usable, role="endpoint")
    assert usable.assessment is not None
    full_cell_verdict = replace(usable.assessment.verdict, phonon_scope=PHONON_SCOPE_FULL_CELL)
    full_cell = hessian_card_line(
        replace(
            usable,
            scope=PHONON_SCOPE_FULL_CELL,
            assessment=replace(usable.assessment, verdict=full_cell_verdict),
        ),
        role="endpoint",
    )

    # One row: the short verdict and the ZPE; the scope it is a minimum in is in the tooltip.
    assert muon_only.status == "Minimum · ZPE 250 meV"
    assert muon_only.details == ()
    assert muon_only.tooltip.splitlines()[0] == MUON_ONLY_MINIMUM_TEXT
    assert MUON_ONLY_MINIMUM_TEXT == "Minimum with the host fixed"
    # A minimum is what an endpoint should be: no transition-state warning.
    assert muon_only.tone == ""
    assert full_cell.status == "Minimum · ZPE 250 meV"
    assert full_cell.tooltip.splitlines()[0] == FULL_CELL_MINIMUM_TEXT
    assert FULL_CELL_MINIMUM_TEXT == "Minimum in the full cell"


def test_an_endpoint_with_an_unstable_mode_warns() -> None:
    line = hessian_card_line(
        _hessian(OwnerDisposition.USABLE, frequencies=(-350.0, 1100.0, 1300.0)), role="endpoint"
    )

    assert line.status == "Unstable · ZPE 250 meV"
    assert line.tone == "warning"


def test_an_endpoint_with_an_unstable_mode_is_worded_for_an_endpoint() -> None:
    line = hessian_card_line(
        _hessian(OwnerDisposition.USABLE, frequencies=(-350.0, -300.0, 1300.0)), role="endpoint"
    )

    assert line.tooltip.splitlines()[:2] == [
        "2 unstable modes with the host fixed",
        "The site is not a minimum.",
    ]
    assert "saddle" not in line.tooltip


def test_a_full_cell_endpoint_without_its_host_spectrum_is_unconfirmed_as_a_minimum() -> None:
    line = hessian_card_line(
        _hessian(OwnerDisposition.USABLE, scope=PHONON_SCOPE_FULL_CELL), role="endpoint"
    )

    assert line.status == f"{ENDPOINT_UNCONFIRMED_TEXT} · ZPE 250 meV"
    assert line.tone == "warning"
    assert "saddle" not in line.tooltip
    assert "not confirmed" not in line.tooltip.splitlines()[0]
    assert "missing or unreadable" in line.tooltip
    assert "a minimum in the full cell" in line.tooltip


def test_a_saddle_hessian_reads_as_one_unstable_mode_in_its_scope() -> None:
    muon_only = hessian_card_line(
        _hessian(OwnerDisposition.USABLE, frequencies=(-350.0, 1100.0, 1300.0)), role="saddle"
    )

    assert muon_only.status == MUON_ONLY_FIRST_ORDER_TEXT == "One unstable mode with the host fixed"
    assert FULL_CELL_FIRST_ORDER_TEXT == "One unstable mode in the full cell"


def test_a_different_scope_hessian_names_its_scope_and_keeps_its_zpe() -> None:
    line = hessian_card_line(
        _hessian(OwnerDisposition.DIFFERENT_SCOPE, scope=PHONON_SCOPE_FULL_CELL), role="saddle"
    )

    assert any("full cell, not a muon-only Hessian" in text for text in line.details)
    assert "ZPE 250 meV" in line.details
    assert MUON_ONLY_FIRST_ORDER_TEXT not in line.status


@pytest.mark.parametrize(
    ("source_state", "mark"),
    [(PhononZpeSource.EARLIER, "earlier"), (PhononZpeSource.UNCONFIRMED, "unconfirmed")],
)
def test_a_stale_hessian_says_which_geometry_it_is_of(
    source_state: PhononZpeSource, mark: str
) -> None:
    saddle = hessian_card_line(
        _hessian(OwnerDisposition.STALE, source_state=source_state), role="saddle"
    )
    endpoint = hessian_card_line(
        _hessian(OwnerDisposition.STALE, source_state=source_state), role="endpoint"
    )

    assert saddle.status.endswith(f"({mark} geometry)")
    assert f"ZPE 250 meV ({mark} geometry)" in saddle.details
    assert saddle.tone == "warning"
    assert endpoint.status == f"Minimum ({mark}) · ZPE 250 meV"
    assert f"ZPE 250 meV ({mark} geometry)" in endpoint.tooltip
    assert endpoint.tone == "warning"


def test_a_stale_full_cell_saddle_hessian_names_its_scope_and_its_geometry() -> None:
    line = hessian_card_line(
        _hessian(
            OwnerDisposition.STALE,
            scope=PHONON_SCOPE_FULL_CELL,
            source_state=PhononZpeSource.EARLIER,
        ),
        role="saddle",
    )

    assert line.status.endswith("(earlier geometry)")
    assert any("full cell, not a muon-only Hessian" in text for text in line.details)


def test_a_completed_hessian_without_a_readable_result_says_so() -> None:
    line = hessian_card_line(
        MuonHessianLine(
            "k", OwnerDisposition.ENDED, job_state=JobStatus.COMPLETED, status="completed"
        ),
        role="endpoint",
    )

    assert line.status == "completed, no readable result"
    assert line.tone == "warning"


# --- the card built from a projection --------------------------------------------------------


def _card(document, key: str = "source-key", row_status: str = "ready"):
    definitions = definitions_for_stage(
        document, WorkflowStage.ENERGY_BARRIERS, calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE
    )
    projection = energy_barrier_hop_projection(
        document,
        key,
        definition=definitions[0] if definitions else None,
        definitions=definitions,
        path_definitions=definitions,
        band_images=lambda _result: None,
    )
    assert projection is not None
    return projection, hop_card_model(projection, row_status=row_status)


def _linked_hop(tmp_path: Path, *, endpoint_zpe: bool):
    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    attach_endpoint_energies_and_zpe(
        service,
        document,
        source,
        reactant_energy_eV=-100.0,
        product_energy_eV=-100.01,
        reactant_zpe_eV=0.6 if endpoint_zpe else None,
        product_zpe_eV=None,
        muon_force_eV_per_A=0.01,
    )
    record, job, _structure, _phonon = seed_relaxed_transition_state(
        service, document, total_energy_eV=-99.95, phonon_zpe_eV=0.5
    )
    attach_comparable_relaxation_rows(
        document,
        [
            document.jobs[UUID(source["reactant_job_id"])],
            document.jobs[UUID(source["product_job_id"])],
            job,
        ],
    )
    definition.parameters["configuration"].setdefault("row_settings", {})["source-key"] = {
        "saddle_site_id": str(record.id)
    }
    return service, document, definition, source


def test_a_linked_hop_shows_the_saddle_and_both_endpoint_hessians(tmp_path: Path) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)

    _projection, card = _card(document)

    assert card.lines["relaxation"].status == "relaxed (unit cell)"
    assert "hessian" in card.lines
    assert card.lines["initial_hessian"].caption == ""
    assert card.lines["initial_hessian"].status == "Minimum · ZPE 600 meV"
    assert card.lines["final_hessian"].status == NOT_RUN_TEXT
    assert card.actions["open_initial_modes"].visible is True
    assert card.actions["open_initial_modes"].accessible_name == "Open initial Hessian modes"
    assert card.actions["open_final_modes"].visible is False


def test_the_result_line_says_which_hessians_the_zpe_correction_lacks(tmp_path: Path) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)

    projection, card = _card(document)

    assert projection.direct is not None and projection.direct.forward_eV is not None
    details = card.lines["result"].details
    # The initial endpoint and the saddle have ZPEs; only the final one is missing.
    assert "ΔZPE needs a usable final Hessian." in details


def test_the_result_line_names_every_missing_hessian(tmp_path: Path) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=False)

    _projection, card = _card(document)

    assert "ΔZPE needs usable initial and final Hessians." in card.lines["result"].details


def test_the_result_line_needs_nothing_once_every_hessian_is_usable(tmp_path: Path) -> None:
    service, document, _definition, source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    assert projection.final_hessian is not None
    bind_muon_hessian(
        service,
        document,
        projection.final_hessian.source_key,
        zpe_eV=0.58,
        source_run_id=UUID(source["product_run_id"]),
    )

    _projection, card = _card(document)

    assert not any(text.startswith("ΔZPE needs") for text in card.lines["result"].details)
    assert card.actions["open_final_modes"].visible is True


def test_the_result_line_leaves_an_excluded_hessian_to_the_evaluators_reason(
    tmp_path: Path,
) -> None:
    service, document, _definition, source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _before = _card(document)
    assert projection.final_hessian is not None
    bind_muon_hessian(
        service,
        document,
        projection.final_hessian.source_key,
        zpe_eV=0.58,
        source_run_id=UUID(source["product_run_id"]),
        frequencies_cm=(-350.0, 1100.0, 1300.0),
    )

    _projection, card = _card(document)

    details = card.lines["result"].details
    assert any(text.startswith("Final-site ZPE was excluded") for text in details)
    assert not any(text.startswith("ΔZPE needs") for text in details)


def test_open_modes_needs_the_results_mode_file(tmp_path: Path) -> None:
    service, document, _definition, source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _before = _card(document)
    assert projection.final_hessian is not None
    bind_muon_hessian(
        service,
        document,
        projection.final_hessian.source_key,
        zpe_eV=0.58,
        source_run_id=UUID(source["product_run_id"]),
        phonon_file="final.phonon",
    )

    _projection, card = _card(document)

    final = card.actions["open_final_modes"]
    assert (final.visible, final.enabled) == (True, True)
    # The saddle's and the initial site's results name no mode file: shown, but unavailable.
    for action_id in ("open_modes", "open_initial_modes"):
        action = card.actions[action_id]
        assert (action.visible, action.enabled) == (True, False)
        assert action.tooltip == NO_MODE_FILE_TOOLTIP


def test_a_hop_between_images_of_one_site_shows_one_endpoint_line(tmp_path: Path) -> None:
    _service, document, definition, source = _linked_hop(tmp_path, endpoint_zpe=True)
    same = {
        **source,
        **{
            key.replace("reactant_", "product_"): value
            for key, value in source.items()
            if key.startswith("reactant_")
        },
    }
    document.ui_state["energy_barriers_form"]["generated_sources"] = [same]
    definition.parameters["configuration"]["sources"] = [same]

    _projection, card = _card(document)

    assert card.lines["initial_hessian"].caption == ENDPOINT_HESSIAN_CAPTION == "Endpoint Hessian"
    # The one endpoint line keeps the full wording behind its short status.
    assert card.lines["initial_hessian"].tooltip.splitlines()[0] == MUON_ONLY_MINIMUM_TEXT
    assert "final_hessian" not in card.lines
    assert card.actions["open_initial_modes"].accessible_name == "Open endpoint Hessian modes"


def test_an_unlinked_hop_shows_no_hessian_lines(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, _root = seed_energy_barriers_document(service, tmp_path)

    _projection, card = _card(document)

    assert not {"relaxation", "hessian", "initial_hessian", "final_hessian"} & set(card.lines)


def test_a_band_from_an_earlier_configuration_says_so(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    definition.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    job, _result = add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={
            "job_ids_by_label": {},
            "configuration": dict(definition.parameters["configuration"]),
        },
    )
    newer.created_at = datetime(2024, 1, 1, tzinfo=UTC)
    document.calculations[newer.id] = newer

    _projection, card = _card(document, row_status="completed")

    assert card.lines["band"].status == "completed"
    assert EARLIER_CONFIGURATION_TEXT in card.lines["band"].details


def test_a_running_band_holds_its_saddle_link(tmp_path: Path) -> None:
    _service, document, definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)

    job = neb_job(ProjectService(), document, "neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.ACTIVE
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

    _projection, card = _card(document, row_status="active")

    assert card.actions["unlink"].enabled is False
    assert card.actions["choose_seed"].enabled is False
    assert card.lines["band"].status == "active"


def test_a_stale_endpoint_result_can_still_be_opened(tmp_path: Path) -> None:
    service, document, _definition, source = _linked_hop(tmp_path, endpoint_zpe=False)
    projection, _before = _card(document)
    assert projection.initial_hessian is not None
    earlier = CalculationRun(job_id=UUID(source["reactant_job_id"]), status=JobStatus.COMPLETED)
    document.runs[earlier.id] = earlier
    bind_muon_hessian(
        service,
        document,
        projection.initial_hessian.source_key,
        source_run_id=earlier.id,
        muon_force_eV_per_A=0.01,
    )

    _projection, card = _card(document)

    assert card.lines["initial_hessian"].status == "Minimum (earlier) · ZPE 500 meV"
    assert card.actions["open_initial_modes"].visible is True


def test_a_stale_result_that_records_no_force_is_a_pre_screen_of_the_earlier_geometry(
    tmp_path: Path,
) -> None:
    # The relaxation's force is of the current geometry, not the one the Hessian read.
    service, document, _definition, source = _linked_hop(tmp_path, endpoint_zpe=False)
    projection, _before = _card(document)
    assert projection.initial_hessian is not None
    earlier = CalculationRun(job_id=UUID(source["reactant_job_id"]), status=JobStatus.COMPLETED)
    document.runs[earlier.id] = earlier
    bind_muon_hessian(
        service, document, projection.initial_hessian.source_key, source_run_id=earlier.id
    )

    _projection, card = _card(document)

    line = card.lines["initial_hessian"]
    assert line.status == "Pre-screen (earlier) · ZPE 500 meV"
    assert line.tooltip.splitlines()[0] == (
        "Pre-screen: 0 unstable modes with the host fixed ⚠ (earlier geometry)"
    )
    assert line.tone == "warning"


@pytest.mark.parametrize(
    ("source_state", "detail"),
    [
        (PhononZpeSource.EARLIER, "The Hessian run on the earlier geometry recorded no"),
        (PhononZpeSource.UNCONFIRMED, "No unconstrained muon force is recorded for this geometry"),
    ],
)
def test_only_a_known_earlier_geometry_is_named_in_a_stale_pre_screens_detail(
    source_state: PhononZpeSource, detail: str
) -> None:
    line = hessian_card_line(
        _hessian(
            OwnerDisposition.STALE,
            frequencies=(-350.0, 1100.0, 1300.0),
            force=None,
            source_state=source_state,
        ),
        role="saddle",
    )

    assert line.details[0].startswith(detail)


def test_a_job_an_earlier_configuration_holds_is_named_beside_the_rows_status(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    definition.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    running = neb_job(service, document, "neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    running.status = JobStatus.ACTIVE
    definition.parameters["job_ids_by_label"]["source-key"] = str(running.id)
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={
            "job_ids_by_label": {},
            "configuration": dict(definition.parameters["configuration"]),
        },
    )
    newer.created_at = datetime(2024, 1, 1, tzinfo=UTC)
    document.calculations[newer.id] = newer

    projection, card = _card(document)

    # The row, its menu and the card follow the active configuration's (absent) job.
    assert projection.neb_job_id is None
    assert card.lines["band"].status == "ready"
    assert card.actions["run_local"].visible is True
    assert "An earlier configuration of the hop has a NEB job: active." in (
        card.lines["band"].details
    )


def test_a_band_from_an_earlier_job_says_so_beside_the_current_jobs_status(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    definition.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    old_job, _result = add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(old_job.id)
    failed = neb_job(service, document, "neb-again", NUDGED_ELASTIC_BAND_CALC_TYPE)
    failed.status = JobStatus.ENDED
    newer = CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        parameters={
            "job_ids_by_label": {"source-key": str(failed.id)},
            "configuration": dict(definition.parameters["configuration"]),
        },
    )
    newer.created_at = datetime(2024, 1, 1, tzinfo=UTC)
    document.calculations[newer.id] = newer

    projection, card = _card(document, row_status="failed")

    assert projection.neb_job_id == failed.id and projection.band_job_id == old_job.id
    assert card.lines["band"].status == "failed"
    assert EARLIER_BAND_TEXT in card.lines["band"].details


def test_configure_follows_the_hops_row_not_the_band_shown(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, _root = seed_energy_barriers_document(service, tmp_path)
    job, _result = add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

    _projection, editable = _card(document, row_status="ready")
    _projection, locked = _card(document, row_status="completed")

    assert editable.actions["configure"].text == "Configure…"
    assert locked.actions["configure"].text == "Configured…"


def test_a_running_relaxation_labels_the_previous_relaxations_force(tmp_path: Path) -> None:
    service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _before = _card(document)
    assert projection.saddle is not None
    run = next(
        run for run in document.runs.values() if run.job_id == projection.saddle.relaxation_job_id
    )
    document.results[run.result_id].data["unconstrained_muon_force_eV_per_A"] = 0.012
    # A second relaxation of the same transition state is running.
    record = document.stopping_sites[projection.saddle.site_id]
    rerun = service.add_job(
        document,
        label="ts_again",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    rerun.status = JobStatus.ACTIVE
    rows = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        parameters={
            "job_ids_by_label": {
                charge_qualified_row_key("positive_muon", "ts_again"): str(rerun.id)
            },
            "configuration": {
                "rows": [
                    {
                        "label": "ts_again",
                        "site_id": str(record.representative_site_id),
                        "charge_state": "positive_muon",
                    }
                ]
            },
        },
    )
    document.calculations[rows.id] = rows

    _projection, card = _card(document)

    line = card.lines["relaxation"]
    assert line.status == "active"
    assert line.details == (
        f"{PREVIOUS_RELAXATION_TEXT}: pre-constraint muon force 0.012 eV/Å (tolerance 0.050 eV/Å)",
    )


@pytest.mark.parametrize(
    "relaxation",
    [
        pytest.param(None, id="not staged"),
        pytest.param(_relaxation(OwnerDisposition.STAGED), id="staged, never run"),
    ],
)
def test_the_relaxation_line_shows_no_force_a_pre_screen_hessian_measured(
    tmp_path: Path, relaxation: SiteRelaxationLine | None
) -> None:
    # A muon Hessian run at the unrelaxed geometry records a force of its own: that
    # force belongs to the Hessian's output, not to a relaxation that never ran.
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    saddle = projection.saddle
    assert saddle is not None and saddle.hessian is not None
    pre_screen = replace(
        saddle,
        is_relaxed=False,
        relaxation=relaxation,
        recorded_muon_force_eV_per_A=None,
        hessian=replace(saddle.hessian, effective_force_eV_per_A=0.734),
    )

    card = hop_card_model(replace(projection, saddle=pre_screen), row_status="ready")

    assert not any("0.734" in detail for detail in card.lines["relaxation"].details)
    assert card.lines["relaxation"].details == ()


def _with_relaxation(projection, line: SiteRelaxationLine | None):
    assert projection.saddle is not None
    return replace(projection, saddle=replace(projection.saddle, relaxation=line))


def _shown(actions) -> list[str]:
    return [action for action, shown in actions.items() if shown.visible]


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        pytest.param(None, ["stage_relaxation"], id="missing"),
        pytest.param(
            _relaxation(OwnerDisposition.STAGED, row_key="positivemuon:ts"),
            [
                "configure_relaxation",
                "run_relaxation_local",
                "run_relaxation_cluster",
                "remove_relaxation",
                "show_relaxation",
            ],
            id="staged",
        ),
        pytest.param(
            # A row whose job is written but not submitted runs, and leaves through its job.
            _relaxation(OwnerDisposition.STAGED, row_key="positivemuon:ts", job_id=uuid4()),
            [
                "configure_relaxation",
                "run_relaxation_local",
                "run_relaxation_cluster",
                "show_relaxation",
            ],
            id="written",
        ),
        pytest.param(
            _relaxation(
                OwnerDisposition.ACTIVE, row_key="positivemuon:ts", job_id=uuid4(), status="running"
            ),
            ["cancel_relaxation", "show_relaxation"],
            id="active",
        ),
        pytest.param(
            _relaxation(
                OwnerDisposition.USABLE,
                row_key="positivemuon:ts",
                job_id=uuid4(),
                status="completed",
            ),
            ["show_relaxation"],
            id="usable",
        ),
        pytest.param(
            _relaxation(
                OwnerDisposition.ENDED, row_key="positivemuon:ts", job_id=uuid4(), status="failed"
            ),
            [
                "configure_relaxation",
                "run_relaxation_local",
                "run_relaxation_cluster",
                "inspect_relaxation",
                "show_relaxation",
            ],
            id="failed",
        ),
        pytest.param(
            _relaxation(
                OwnerDisposition.ENDED,
                row_key="positivemuon:ts",
                job_id=uuid4(),
                status="cancelled",
            ),
            [
                "configure_relaxation",
                "run_relaxation_local",
                "run_relaxation_cluster",
                "show_relaxation",
            ],
            id="cancelled",
        ),
        pytest.param(
            _relaxation(OwnerDisposition.INELIGIBLE, reason="No site record."),
            [],
            id="ineligible",
        ),
    ],
)
def test_the_relaxation_line_offers_what_muon_sites_offers_for_its_row(
    tmp_path: Path, line, shown: list[str]
) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    projection = _with_relaxation(projection, line)
    if line is None:
        assert projection.saddle_actions is not None
        projection = replace(
            projection, saddle_actions=replace(projection.saddle_actions, can_stage=True)
        )

    assert _shown(relaxation_card_actions(projection)) == shown
    card = hop_card_model(projection, row_status="ready")
    assert _shown({k: v for k, v in card.actions.items() if k in shown or "relax" in k}) == shown
    # Only a staged row keeps its link under the status, out of the slot that
    # ``Stage relaxation`` has just left.
    staged = line is not None and line.disposition is OwnerDisposition.STAGED
    assert card.lines["relaxation"].link_under_status is staged


def test_a_stale_hop_offers_no_relaxation_actions(tmp_path: Path) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    staged = _with_relaxation(
        projection, _relaxation(OwnerDisposition.STAGED, row_key="positivemuon:ts")
    )

    assert _shown(relaxation_card_actions(replace(staged, stale_reason="Endpoint moved."))) == []


def test_the_relaxation_line_names_the_settings_the_hop_does_not_share(tmp_path: Path) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    staged = _with_relaxation(
        projection, _relaxation(OwnerDisposition.STAGED, row_key="positivemuon:ts")
    )
    differences = (
        RelaxationSettingDifference(
            "supercell", ((2, 0, 0), (0, 2, 0), (0, 0, 2)), ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ),
    )

    card = hop_card_model(staged, row_status="ready", relaxation_differences=differences)

    # A warning, in the warning tone, not one of the muted details.
    assert card.lines["relaxation"].warnings == (
        "Staged with a 2×2×2 supercell; this hop's endpoints use the unit cell: "
        "energies will not be comparable.",
    )
    assert not any("comparable" in text for text in card.lines["relaxation"].details)


@pytest.mark.parametrize(
    ("disposition", "lead"),
    [
        (OwnerDisposition.STAGED, "Staged with"),
        (OwnerDisposition.ACTIVE, "Running with"),
        (OwnerDisposition.USABLE, "Ran with"),
        (OwnerDisposition.ENDED, "Ran with"),
    ],
)
def test_the_comparison_says_where_the_row_stands(disposition, lead: str) -> None:
    difference = RelaxationSettingDifference("cut_off_energy", (500.0, "ev"), (400.0, "ev"))

    assert relaxation_differences_text((difference,), disposition=disposition) == (
        f"{lead} a cut-off of 500 eV; this hop's endpoints use a cut-off of 400 eV: "
        "energies will not be comparable."
    )


@pytest.mark.parametrize(
    ("disposition", "said"),
    [(OwnerDisposition.STAGED, True), (OwnerDisposition.ACTIVE, False)],
    ids=["staged", "running"],
)
def test_a_row_staged_on_the_project_defaults_says_so(
    tmp_path: Path, disposition, said: bool
) -> None:
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    projection, _card_before = _card(document)
    staged = _with_relaxation(
        projection,
        _relaxation(disposition, row_key="positivemuon:ts", job_id=None, status="running"),
    )

    card = hop_card_model(
        staged,
        row_status="ready",
        relaxation_defaults=StagedDefaults(
            ("cut_off_energy", "basis_precision", "kpoints"), ("param", "cell")
        ),
    )

    assert (STAGED_ON_DEFAULTS_TEXT in card.lines["relaxation"].warnings) is said


@pytest.mark.parametrize(
    ("defaults", "text"),
    [
        pytest.param(StagedDefaults(), "", id="none"),
        pytest.param(
            StagedDefaults(("cut_off_energy", "basis_precision"), ("param",)),
            "Staged with the project's default cut-off and basis precision: "
            "the initial site's parameter file was not found.",
            id="param-missing",
        ),
        pytest.param(
            StagedDefaults(("kpoints",), ("cell",)),
            "Staged with the project's default k-points: "
            "the initial site's cell file was not found.",
            id="cell-missing",
        ),
        pytest.param(
            StagedDefaults(("cut_off_energy", "basis_precision", "kpoints"), ("param", "cell")),
            STAGED_ON_DEFAULTS_TEXT,
            id="all-missing",
        ),
    ],
)
def test_the_defaults_line_names_each_setting_left_to_the_defaults(defaults, text: str) -> None:
    assert staged_defaults_text(defaults) == text


def test_the_comparison_lists_several_settings_and_writes_grids_in_whole_numbers() -> None:
    differences = (
        RelaxationSettingDifference(
            "supercell", ((2, 0, 0), (0, 2, 0), (0, 0, 2)), ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ),
        RelaxationSettingDifference("cut_off_energy", (1000.0, "ev"), (400.0, "ev")),
        RelaxationSettingDifference("kpoint_mp_grid", (5.0, 5.0, 3.0), (2.0, 2.0, 2.0)),
    )

    assert relaxation_differences_text(differences, disposition=OwnerDisposition.STAGED) == (
        "Staged with a 2×2×2 supercell, a cut-off of 1000 eV and a 5×5×3 k-point grid; "
        "this hop's endpoints use the unit cell, a cut-off of 400 eV and a 2×2×2 k-point "
        "grid: energies will not be comparable."
    )


@pytest.mark.parametrize(
    ("difference", "disposition", "text"),
    [
        (
            RelaxationSettingDifference(
                "supercell", ((1, 1, 0), (0, 1, 0), (0, 0, 2)), ((2, 0, 0), (0, 1, 0), (0, 0, 1))
            ),
            OwnerDisposition.STAGED,
            "Staged with the [1 1 0; 0 1 0; 0 0 2] supercell; this hop's endpoints use a "
            "2×1×1 supercell: energies will not be comparable.",
        ),
        (
            RelaxationSettingDifference(
                "cut_off_energy", (30.0, "ha"), {"value": 800, "unit": "eV"}
            ),
            OwnerDisposition.STAGED,
            "Staged with a cut-off of 30 Ha; this hop's endpoints use a cut-off of 800 eV: "
            "energies will not be comparable.",
        ),
        (
            RelaxationSettingDifference("cut_off_energy", "500 eV", 400.0),
            OwnerDisposition.USABLE,
            "Ran with a cut-off of 500 eV; this hop's endpoints use a cut-off of 400 eV: "
            "energies will not be comparable.",
        ),
        (
            RelaxationSettingDifference("basis_precision", "fine", "medium"),
            OwnerDisposition.STAGED,
            "Staged with FINE basis precision; this hop's endpoints use MEDIUM basis precision: "
            "energies will not be comparable.",
        ),
        (
            RelaxationSettingDifference("kpoint_mp_spacing", 0.05, 0.03),
            OwnerDisposition.STAGED,
            "Staged with a k-point spacing of 0.05 Å⁻¹; this hop's endpoints use a k-point "
            "spacing of 0.03 Å⁻¹: energies will not be comparable.",
        ),
    ],
)
def test_each_compared_setting_is_worded(difference, disposition, text: str) -> None:
    assert relaxation_differences_text((difference,), disposition=disposition) == text
    assert relaxation_differences_text((), disposition=disposition) == ""


# --- the Hessian lines' buttons, by where Quantum Corrections stands on each ---


def _bare_linked_hop(tmp_path: Path):
    """A hop linked to a relaxed saddle, with no muon Hessian anywhere."""

    service = ProjectService()
    document, definition, source, _root = seed_energy_barriers_document(service, tmp_path)
    attach_endpoint_energies_and_zpe(service, document, source)
    record, job, _structure, _phonon = seed_relaxed_transition_state(service, document)
    definition.parameters["configuration"].setdefault("row_settings", {})["source-key"] = {
        "saddle_site_id": str(record.id)
    }
    return service, document, definition, source


def _bind(service, document, line_id: str, **kwargs):
    """Bind a muon Hessian on the geometry hop ``source-key``'s ``line_id`` shows."""

    projection, _card_model = _card(document)
    line = {
        "hessian": projection.saddle_hessian,
        "initial_hessian": projection.initial_hessian,
        "final_hessian": projection.final_hessian,
    }[line_id]
    run_id = _relaxation_run_for(document, line.source_key)
    return bind_muon_hessian(service, document, line.source_key, source_run_id=run_id, **kwargs)


def _relaxation_run_for(document, source_key: str):
    from mufinder.services.source_candidates import phonon_source_candidate_by_key

    candidate = phonon_source_candidate_by_key(document, source_key)
    run = getattr(candidate, "run", None)
    return getattr(run, "id", None)


def _list_in_quantum_corrections(document, *keys: str) -> None:
    from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

    listed = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        parameters={"configuration": {"selected_sources": list(keys)}},
    )
    document.calculations[listed.id] = listed


def _shown_actions(card) -> set[str]:
    return {action for action, state in card.actions.items() if state.visible}


def test_run_missing_hessians_counts_every_hessian_quantum_corrections_lacks(
    tmp_path: Path,
) -> None:
    _service, document, _definition, _source = _bare_linked_hop(tmp_path)

    projection, card = _card(document)

    run = card.actions["run_missing_hessians"]
    assert (run.visible, run.enabled, run.text) == (True, True, "Run 3 missing Hessians…")
    assert "saddle, initial site and final site" in run.tooltip
    assert [line_id for line_id, _line in missing_hessian_lines(projection)] == [
        "hessian",
        "initial_hessian",
        "final_hessian",
    ]
    # A missing Hessian has nothing of its own to act on; the old single-site run is gone.
    assert not _shown_actions(card) & set(HESSIAN_ROW_ACTIONS)
    assert "run_hessian" not in _shown_actions(card)


def test_run_missing_hessians_counts_one_and_is_hidden_at_none(tmp_path: Path) -> None:
    service, document, _definition, source = _bare_linked_hop(tmp_path)
    projection, _card_before = _card(document)
    _bind(service, document, "hessian")
    _bind(service, document, "initial_hessian", scope="full_cell")

    _projection, card = _card(document)
    assert card.actions["run_missing_hessians"].text == "Run 1 missing Hessian…"
    assert "final site, which has none yet" in card.actions["run_missing_hessians"].tooltip
    assert card.lines["hessian_batch"].visible

    _bind(service, document, "final_hessian")
    _projection, card = _card(document)
    # Nothing missing: the button and its row go, rather than stay greyed out.
    assert not card.actions["run_missing_hessians"].visible
    assert not card.lines["hessian_batch"].visible


@pytest.mark.parametrize(
    ("status", "shown"),
    [
        # A running job is in the Job Dashboard: no link while it runs.
        (JobStatus.ACTIVE, {"cancel_initial_hessian"}),
        (JobStatus.ENDED, {"inspect_initial_hessian", "show_initial_hessian"}),
        (JobStatus.COMPLETED, {"open_initial_modes"}),
    ],
)
def test_each_endpoint_line_offers_what_its_job_allows(
    tmp_path: Path, status: JobStatus, shown: set[str]
) -> None:
    service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    _bind(service, document, "initial_hessian", status=status)

    _projection, card = _card(document)

    initial = {action for action in _shown_actions(card) if "initial" in action}
    assert initial == shown


def test_a_staged_hessian_offers_its_rows_configure_and_run_buttons(tmp_path: Path) -> None:
    _service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    _list_in_quantum_corrections(document, projection.final_hessian.source_key)

    _projection, card = _card(document)

    assert {action for action in _shown_actions(card) if "final" in action} == {
        "configure_final_hessian",
        "run_final_hessian_local",
        "run_final_hessian_cluster",
        "show_final_hessian",
    }
    assert card.lines["final_hessian"].status == STAGED_TEXT
    assert card.actions["run_missing_hessians"].text == "Run 2 missing Hessians…"


def test_a_staged_or_running_hessian_names_the_mode_it_runs_with(tmp_path: Path) -> None:
    service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    _bind(service, document, "initial_hessian", status=JobStatus.ACTIVE)
    _list_in_quantum_corrections(document, projection.final_hessian.source_key)
    projection, _card_model = _card(document)
    running = projection.initial_hessian.status

    card = hop_card_model(
        projection,
        row_status="ready",
        hessian_scopes={"final_hessian": "Full cell", "initial_hessian": "Muon only"},
    )

    # As Quantum Corrections' Mode column words it, so a staged full-cell row reads apart.
    assert card.lines["final_hessian"].status == "staged · full cell"
    assert card.lines["initial_hessian"].status == f"{running} · muon only"
    # Without a Mode, the line says what it said.
    assert hop_card_model(projection, row_status="ready").lines["final_hessian"].status == (
        STAGED_TEXT
    )


@pytest.mark.parametrize(
    ("status", "scope", "rerun"),
    [
        (JobStatus.ACTIVE, PHONON_SCOPE_MUON_ONLY, False),
        (JobStatus.ENDED, PHONON_SCOPE_MUON_ONLY, True),
        (JobStatus.COMPLETED, PHONON_SCOPE_MUON_ONLY, False),
        (JobStatus.COMPLETED, PHONON_SCOPE_FULL_CELL, True),
    ],
)
def test_the_saddle_is_run_again_only_through_its_own_button(
    tmp_path: Path, status: JobStatus, scope: str, rerun: bool
) -> None:
    service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    _bind(service, document, "hessian", status=status, scope=scope)

    projection, card = _card(document)

    assert ("run_hessian" in _shown_actions(card)) is rerun
    # Never counted as missing: a result, a job or a different scope is never replaced.
    assert "hessian" not in dict(missing_hessian_lines(projection))


def test_a_full_cell_endpoint_result_is_usable_and_never_counted_missing(tmp_path: Path) -> None:
    service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    _bind(service, document, "initial_hessian", scope="full_cell")

    projection, card = _card(document)

    assert projection.initial_hessian.disposition is OwnerDisposition.USABLE
    assert "initial_hessian" not in dict(missing_hessian_lines(projection))
    assert {action for action in _shown_actions(card) if "initial" in action} == {
        "open_initial_modes"
    }


def test_a_hop_between_images_of_one_site_counts_its_endpoint_once(tmp_path: Path) -> None:
    _service, document, definition, source = _bare_linked_hop(tmp_path)
    same = {
        **source,
        **{
            key.replace("reactant_", "product_"): value
            for key, value in source.items()
            if key.startswith("reactant_")
        },
    }
    document.ui_state["energy_barriers_form"]["generated_sources"] = [same]
    definition.parameters["configuration"]["sources"] = [same]

    projection, card = _card(document)

    assert card.actions["run_missing_hessians"].text == "Run 2 missing Hessians…"
    assert [
        hessian_role_word(projection, line_id) for line_id, _l in missing_hessian_lines(projection)
    ] == [
        "saddle",
        "endpoint",
    ]
    _list_in_quantum_corrections(document, projection.initial_hessian.source_key)
    _projection, card = _card(document)
    assert card.actions["configure_initial_hessian"].accessible_name == "Configure endpoint Hessian"
    assert card.actions["show_initial_hessian"].accessible_name == (
        "Show endpoint Hessian in Quantum Corrections"
    )


def test_a_stale_hop_runs_nothing(tmp_path: Path) -> None:
    _service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    stale = replace(projection, stale_reason="The hop changed.")

    card = hop_card_model(stale, row_status="ready")

    assert not card.actions["run_missing_hessians"].visible
    assert missing_hessian_lines(stale) == ()


_INVALID = (
    "This hop is not valid under spin-preserving symmetry. Its final position is not a "
    "symmetry image of the relaxed final site."
)


@pytest.mark.parametrize("has_job", [False, True])
def test_a_hop_add_hops_found_invalid_says_so_once_as_a_warning(
    tmp_path: Path, has_job: bool
) -> None:
    _service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)
    flagged = replace(
        projection,
        stale_reason="" if has_job else f"Not listed by Add hops: {_INVALID}",
        invalid_reason=_INVALID,
    )

    card = hop_card_model(flagged, row_status="completed" if has_job else "not valid")

    # Once, in the warning colour, whether the hop has a job or not; never in the subheading.
    assert card.warning == _INVALID
    assert "Stale" not in card.subheading
    assert _INVALID not in card.subheading


def test_another_stale_hop_keeps_its_reason_in_the_subheading(tmp_path: Path) -> None:
    _service, document, _definition, _source = _bare_linked_hop(tmp_path)
    projection, _before = _card(document)

    card = hop_card_model(
        replace(projection, stale_reason="Endpoint relaxed again."), row_status="stale endpoint"
    )

    assert card.subheading.endswith("\nStale: Endpoint relaxed again.")
    assert card.warning == ""


def test_a_catalogued_site_note_words_its_records() -> None:
    from mufinder.services.energy_barrier_hops import CatalogueSiteReadout

    readout = CatalogueSiteReadout(
        key="ts",
        name="TS 1",
        charge_state="positive_muon",
        is_transition_state=True,
        endpoint="",
        run_label="mu-ts_1",
        muon_constraint="fixed",
        hessian=MuonHessianLine("ts", OwnerDisposition.MISSING),
        relative_energy_eV=0.050,
    )

    note = catalogue_site_note(readout)

    assert note.name == "TS 1"
    assert note.is_transition_state
    assert not note.hessian_tested
    assert note.detail == (
        "catalogued transition state, positive muon; relaxation 'mu-ts_1', muon fixed; "
        "muon Hessian: not run; ΔE +50 meV from the initial site."
    )
    # A Hessian under way is not asked for again; one staged but not run still is.
    running = MuonHessianLine("ts", OwnerDisposition.ACTIVE, status="running")
    assert catalogue_site_note(replace(readout, hessian=running)).hessian_tested
    staged = MuonHessianLine("ts", OwnerDisposition.STAGED)
    assert not catalogue_site_note(replace(readout, hessian=staged)).hessian_tested
    # No energy is given when the relaxations are not comparable.
    assert "ΔE" not in catalogue_site_note(replace(readout, relative_energy_eV=None)).detail


def test_the_batch_status_names_each_left_out_hessian_by_role() -> None:
    from mufinder.services.muon_hessians import MuonHessianSubmission

    roles = {"ts": "saddle", "a": "initial site", "b": "final site"}
    assert (
        hessian_batch_status(
            (
                MuonHessianSubmission("ts", "skipped", "not relaxed"),
                MuonHessianSubmission("a", "submitted"),
                MuonHessianSubmission("b", "submitted"),
            ),
            roles,
        )
        == "Submitted 2 muon Hessians; skipped the saddle: not relaxed"
    )
    assert (
        hessian_batch_status((MuonHessianSubmission("a", "submitted"),), roles)
        == "Submitted 1 muon Hessian"
    )
    assert (
        hessian_batch_status(
            (
                MuonHessianSubmission("a", "refused", "not submitted"),
                MuonHessianSubmission("b", "refused", "not submitted"),
            ),
            roles,
        )
        == "No muon Hessians submitted"
    )


#: A full-cell spectrum: three acoustic modes, the muon's three and two real host modes.
def _full_spectrum(muon: tuple[float, ...], host: tuple[float, ...] = (200.0, 300.0)):
    return (0.0, 0.1, -0.2, *muon, *host)


_ONE_MODE = (-350.0, 1100.0, 1300.0)
_NO_MODE = (900.0, 1100.0, 1300.0)
_TWO_MODES = (-350.0, -300.0, 1300.0)

#: Each condition a Hessian line words: (id, factory arguments, saddle status, detail
#: fragment, whether the line warns, endpoint short verdict).
_WORDING_CASES = [
    (
        "relaxed-muon-only-one",
        {"frequencies": _ONE_MODE},
        "One unstable mode with the host fixed",
        "does not show which sites this geometry joins",
        False,
        "Unstable",
    ),
    (
        "relaxed-full-cell-one",
        {
            "frequencies": _ONE_MODE,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_ONE_MODE),
        },
        "One unstable mode in the full cell",
        "Every host mode beyond the three acoustic modes is real in this cell",
        False,
        "Unstable",
    ),
    (
        "relaxed-muon-only-none",
        {"frequencies": _NO_MODE},
        "No unstable mode with the host fixed ⚠",
        "not a saddle in the muon's three coordinates",
        True,
        "Minimum",
    ),
    (
        "relaxed-full-cell-none",
        {
            "frequencies": _NO_MODE,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_NO_MODE),
        },
        "No unstable mode in the full cell ⚠",
        "not a saddle in this cell",
        True,
        "Minimum",
    ),
    (
        "relaxed-muon-only-two",
        {"frequencies": _TWO_MODES},
        "2 unstable modes with the host fixed ⚠",
        "Nudge off the ridge along a transverse imaginary mode and relax again.",
        True,
        "Unstable",
    ),
    (
        "relaxed-full-cell-two",
        {
            "frequencies": _TWO_MODES,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_TWO_MODES),
        },
        "2 unstable modes in the full cell ⚠",
        "Nudge off the ridge",
        True,
        "Unstable",
    ),
    (
        "unrelaxed-muon-only-one",
        {"frequencies": _ONE_MODE, "unrelaxed": True},
        "Pre-screen: 1 unstable mode with the host fixed",
        "not a relaxation result",
        True,
        "Pre-screen",
    ),
    (
        "unrelaxed-full-cell-two",
        {"frequencies": _TWO_MODES, "unrelaxed": True, "scope": PHONON_SCOPE_FULL_CELL},
        "Pre-screen: 2 unstable muon modes ⚠",
        "so only the muon modes are counted",
        True,
        "Pre-screen",
    ),
    (
        "unrelaxed-full-cell-one",
        {
            "frequencies": _ONE_MODE,
            "unrelaxed": True,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_ONE_MODE),
        },
        "Pre-screen: 1 unstable mode in the full cell",
        "not a relaxation result",
        True,
        "Pre-screen",
    ),
    (
        "unrelaxed-full-cell-host-mode",
        {
            "frequencies": _NO_MODE,
            "unrelaxed": True,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_NO_MODE, host=(-80.0, 200.0)),
        },
        "Pre-screen: 1 unstable mode in the full cell, 1 of the host ⚠",
        "not a relaxation result",
        True,
        "Pre-screen",
    ),
    (
        "force-unknown-near-zero",
        {"frequencies": (-350.0, 3.0, 1300.0), "force": None},
        "Pre-screen: near-zero mode ⚠",
        "No unconstrained muon force is recorded",
        True,
        "Pre-screen",
    ),
    (
        "force-fails-near-zero",
        {"frequencies": (2.0, 1100.0, 1300.0), "force": 0.5},
        "Pre-screen: near-zero mode ⚠",
        "its curvature sign is uncertain",
        True,
        "Pre-screen",
    ),
    (
        "unrelaxed-near-zero",
        {"frequencies": (-350.0, 2.0, 1300.0), "unrelaxed": True},
        "Pre-screen: near-zero mode ⚠",
        "not a relaxation result",
        True,
        "Pre-screen",
    ),
    (
        "force-fails",
        {"frequencies": _ONE_MODE, "force": 0.5},
        "Pre-screen: 1 unstable mode with the host fixed ⚠",
        "|F_μ| = 0.5000 eV/Å exceeds the force tolerance 0.05 eV/Å",
        True,
        "Pre-screen",
    ),
    (
        "force-unknown-one",
        {"frequencies": _ONE_MODE, "force": None},
        "Pre-screen: 1 unstable mode with the host fixed",
        "No unconstrained muon force is recorded",
        True,
        "Pre-screen",
    ),
    (
        "force-unknown-none",
        {"frequencies": _NO_MODE, "force": None},
        "Pre-screen: 0 unstable modes with the host fixed ⚠",
        "No unconstrained muon force is recorded",
        True,
        "Pre-screen",
    ),
    (
        "held-muon-only-one",
        {
            "frequencies": _ONE_MODE,
            "force": None,
            "held": True,
        },
        "One unstable mode with the host fixed",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        False,
        "Unstable",
    ),
    (
        "held-muon-only-none",
        {
            "frequencies": _NO_MODE,
            "force": None,
            "held": True,
        },
        "No unstable mode with the host fixed ⚠",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        True,
        "Minimum",
    ),
    (
        "held-muon-only-two",
        {
            "frequencies": _TWO_MODES,
            "force": None,
            "held": True,
        },
        "2 unstable modes with the host fixed ⚠",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        True,
        "Unstable",
    ),
    (
        "held-full-cell-one",
        {
            "frequencies": _ONE_MODE,
            "force": None,
            "held": True,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_ONE_MODE),
        },
        "One unstable mode in the full cell",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        False,
        "Unstable",
    ),
    (
        "held-full-cell-none",
        {
            "frequencies": _NO_MODE,
            "force": None,
            "held": True,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_NO_MODE),
        },
        "No unstable mode in the full cell ⚠",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        True,
        "Minimum",
    ),
    (
        "held-full-cell-two",
        {
            "frequencies": _TWO_MODES,
            "force": None,
            "held": True,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_TWO_MODES),
        },
        "2 unstable modes in the full cell ⚠",
        "on a symmetry element: the force across it is zero by symmetry if the host kept that symmetry, which is not checked",
        True,
        "Unstable",
    ),
    (
        "symmetry-not-converged",
        {"frequencies": _ONE_MODE, "force": None, "symmetry": SymmetryCredit.NOT_CONVERGED},
        "Pre-screen: 1 unstable mode with the host fixed",
        "held the muon on a symmetry element but did not converge",
        True,
        "Pre-screen",
    ),
    (
        "symmetry-unrecorded",
        {"frequencies": _ONE_MODE, "force": None, "symmetry": SymmetryCredit.UNRECORDED},
        "Pre-screen: 1 unstable mode with the host fixed",
        "does not record that the workflow applied a symmetry constraint",
        True,
        "Pre-screen",
    ),
    (
        "held-force-fails",
        {"frequencies": _ONE_MODE, "force": 0.5, "held": True},
        "Pre-screen: 1 unstable mode with the host fixed ⚠",
        "exceeds the force tolerance",
        True,
        "Pre-screen",
    ),
    (
        "near-zero",
        {"frequencies": (-350.0, 3.0, 1300.0)},
        "Near-zero mode ⚠",
        "numerically ambiguous",
        True,
        "Near-zero mode ⚠",
    ),
    (
        "incomplete-muon-modes",
        {"frequencies": (-350.0, 1100.0)},
        "Incomplete muon modes (2/3) ⚠",
        "all 3 muon modes are required",
        True,
        "Incomplete muon modes (2/3) ⚠",
    ),
    (
        "incomplete-full-spectrum",
        {"frequencies": _ONE_MODE, "scope": PHONON_SCOPE_FULL_CELL},
        "Incomplete full-cell spectrum ⚠",
        "the host's own modes cannot be checked",
        True,
        ENDPOINT_UNCONFIRMED_TEXT,
    ),
    (
        "acoustic-unverified",
        {
            "frequencies": _ONE_MODE,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": (0.0, 0.1, 40.0, *_ONE_MODE, 200.0),
        },
        "Unverified acoustic modes ⚠",
        "lacks three near-zero acoustic modes",
        True,
        ENDPOINT_UNCONFIRMED_TEXT,
    ),
    (
        "host-instability",
        {
            "frequencies": _ONE_MODE,
            "scope": PHONON_SCOPE_FULL_CELL,
            "all_frequencies": _full_spectrum(_ONE_MODE, host=(-80.0, 200.0)),
        },
        "2 unstable modes in the full cell, 1 of the host ⚠",
        "The host has 1 imaginary mode (-80.0 cm⁻¹)",
        True,
        "Host unstable ⚠",
    ),
]


@pytest.mark.parametrize(
    ("kwargs", "status", "detail", "warns"),
    [case[1:5] for case in _WORDING_CASES],
    ids=[case[0] for case in _WORDING_CASES],
)
def test_a_saddle_hessian_claims_no_more_than_its_checks_show(
    kwargs: dict, status: str, detail: str, warns: bool
) -> None:
    scope = kwargs.get("scope", PHONON_SCOPE_MUON_ONLY)
    line = hessian_card_line(_hessian(OwnerDisposition.USABLE, **kwargs), role="saddle")

    assert line.status == status
    assert any(detail in text for text in line.details), line.details
    assert (line.tone == "warning") is warns
    if scope == PHONON_SCOPE_FULL_CELL:
        assert "Computed for the full cell, not a muon-only Hessian." in line.details


@pytest.mark.parametrize(
    ("kwargs", "short"),
    [(case[1], case[5]) for case in _WORDING_CASES],
    ids=[case[0] for case in _WORDING_CASES],
)
def test_an_endpoint_hessian_speaks_of_the_sites_local_stability_only(
    kwargs: dict, short: str
) -> None:
    line = hessian_card_line(_hessian(OwnerDisposition.USABLE, **kwargs), role="endpoint")

    assert line.status == f"{short} · ZPE 250 meV"
    for word in ("saddle", "joins", "transition state", "first-order", "connect"):
        assert word not in line.tooltip.lower()


def test_a_pre_screen_endpoint_gives_its_count_in_the_tooltip_and_warns() -> None:
    line = hessian_card_line(
        _hessian(OwnerDisposition.USABLE, frequencies=_NO_MODE, unrelaxed=True), role="endpoint"
    )

    assert line.status == "Pre-screen · ZPE 250 meV"
    assert line.tooltip.splitlines()[:2] == [
        "Pre-screen: 0 unstable modes with the host fixed ⚠",
        "The Hessian was computed on a geometry that is not a relaxation result, so its modes "
        "are a pre-screen.",
    ]
    assert line.tone == "warning"


#: Phrases the page keeps for one kind of evidence: a Hessian result whose force check
#: passed for one unstable mode, and a converged path for a connection.
_RESERVED_HESSIAN_PHRASE = "one unstable mode"
_RESERVED_PATH_PHRASE = "connects these sites"
#: Words that would claim more than a curvature count shows ("not confirmed" and
#: "unconfirmed" say less, so they may stand).
_OVERCLAIMS = re.compile(
    r"first[- ]order|higher-order|true saddle|stationary|(?<!un)(?<!not )confirmed"
)


def _card_texts(card) -> list[tuple[str, str]]:
    texts: list[tuple[str, str]] = []
    for line_id, line in card.lines.items():
        texts.extend((line_id, text) for text in (line.status, line.tooltip, *line.details))
        texts.extend((line_id, text) for text in line.warnings)
    for action_id, action in card.actions.items():
        texts.extend((action_id, text) for text in (action.text, action.tooltip))
    return [(owner, text) for owner, text in texts if text]


def test_the_reserved_phrases_appear_only_for_the_evidence_they_name(tmp_path: Path) -> None:
    rendered: list[tuple[str, str, str]] = []
    for case_id, kwargs, *_rest in _WORDING_CASES:
        for role in ("saddle", "endpoint"):
            line = hessian_card_line(_hessian(OwnerDisposition.USABLE, **kwargs), role=role)
            for text in (line.status, line.tooltip, *line.details):
                rendered.append((case_id, role, text))
            hessian = _hessian(OwnerDisposition.USABLE, **kwargs)
            from mufinder.services.energy_barrier_hops import CatalogueSiteReadout

            note = catalogue_site_note(
                CatalogueSiteReadout(
                    key="k",
                    name="Site",
                    charge_state="positive_muon",
                    is_transition_state=role == "saddle",
                    endpoint="",
                    run_label="mu-site",
                    muon_constraint="",
                    hessian=hessian,
                    relative_energy_eV=None,
                )
            )
            rendered.append((case_id, f"catalogue-{role}", note.detail))
    _service, document, _definition, _source = _linked_hop(tmp_path, endpoint_zpe=True)
    _projection, card = _card(document)
    rendered.extend(("linked-hop", owner, text) for owner, text in _card_texts(card))

    one_mode_cases = {
        "relaxed-muon-only-one",
        "relaxed-full-cell-one",
        "held-muon-only-one",
        "held-full-cell-one",
    }
    for case_id, owner, text in rendered:
        lowered = text.lower()
        assert _RESERVED_PATH_PHRASE not in lowered, (case_id, owner, text)
        if _RESERVED_HESSIAN_PHRASE in lowered:
            assert case_id in one_mode_cases, (case_id, owner, text)
        assert not _OVERCLAIMS.search(lowered), (case_id, owner, text)
