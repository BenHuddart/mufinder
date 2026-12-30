"""Quantum-corrections workflow controller.

Owns the quantum-corrections workflow: each relaxed muon source runs as one
CASTEP ``TASK : PHONON`` job, which converges the ground state and computes the
Gamma-point phonons in the same run.

- **Sources and rows.** Rows are the eligible relaxed muon sites from
  :mod:`mufinder.services.source_candidates`. A row is bound to its phonon job
  through the definition's ``phonon_job_ids_by_label`` (aliased as
  ``job_ids_by_label``), and its state is that job's projected status, or
  ``ready`` without one. Listing, storing, naming and renaming the sources is
  the shared work of
  :class:`~mufinder.app.workflow_controllers.relaxed_site_sources.RelaxedSiteSourceController`.
- **Materialize.** :meth:`QuantumCorrectionsController.materialize` builds a
  config per ready row, expands them through ``expand_quantum_phonon_jobs``
  and writes each job into the row's seed directory. A new job whose seed
  directory already exists gets a fresh seed, so it never starts from another
  run's checkpoint.
- **Submission guards.** :meth:`QuantumCorrectionsController.pre_submit_check`
  checks the active definition against the active host, refuses rows whose
  legacy singlepoint is still active, and tells the user when a row an older
  version configured for DFPT or linear response will run as finite
  displacement, the only phonon method the workflow writes.
- **Result.** :meth:`QuantumCorrectionsController.validate_artifacts` fails a
  phonon job whose ``.phonon`` is missing or unparseable;
  :meth:`QuantumCorrectionsController.build_result` contributes the muon ZPE,
  phonon eigenvalues, mode participations and the ``w1`` entanglement witness.
  :meth:`QuantumCorrectionsController.open_analysis` opens the analysis window.
- **Configure.** :meth:`QuantumCorrectionsController.configure_sources` runs the
  Configure dialog from :meth:`QuantumCorrectionsController.configure_request`
  and stores it through :meth:`QuantumCorrectionsController.apply_configuration`;
  it is editable unless a selected row's job is active, and then opens read-only
  with the reason.
- **Changing a completed row.** A completed row stays configurable and runs
  again with other parameters through the shared route of
  :class:`~mufinder.app.workflow_controllers.completed_row_edits.CompletedRowEditsController`:
  changing it asks first, the row reads ``edited`` and keeps its phonon result
  until it runs again, and the result goes once that submission is accepted.
- **Recovery.** A failed, stopped or cancelled phonon job runs again from its
  row or the dashboard's ``Resubmit…``.
  :meth:`QuantumCorrectionsController.directory_companions` lets starting it
  again clean a directory the job shares with a legacy singlepoint.

Older projects ran a singlepoint job before the phonon job. Those
``castep_quantum_singlepoint`` jobs, bound through
``singlepoint_job_ids_by_label``, are still recognised: they collect cleanly,
keep their own directory, and a row whose singlepoint is still active is
refused submission until it finishes or is cancelled.

Task farming is applied by the shared submit backend, which reads each row's
farm count from its configuration extras.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
import math
import os
from pathlib import Path
from typing import Literal
from uuid import UUID

from mufinder.castep_io.cell_parser import CellParseError, parse_cell_text
from mufinder.castep_io.input_diff import JobInputTexts, read_job_inputs
from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_io.schema import KeywordSpec, canonical_keyword_name
from mufinder.castep_io.types import ValueWithUnit
from mufinder.castep_io.validators import normalize_position_species
from mufinder.domain.charge_states import is_muonium
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.magnetic_properties import (
    atomic_spins_from_structure,
    collinear_spins_from_structure,
    has_nonzero_spins,
)
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    Result,
    StoppingSite,
    Structure,
)
from mufinder.domain.text import natural_sort_key, plural
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.job_monitoring import job_status_word
from mufinder.services.muon_hessians import MuonHessianSubmission
from mufinder.services.job_results import parse_numeric
from mufinder.services.result_files import (
    PHONON_FILE_KEY,
    ResultFileNotFoundError,
    phonon_matches_result,
    record_located_phonon_file,
    resolve_result_file,
    stored_result_file,
)
from mufinder.services.project_service import ProjectDocument
from mufinder.services.quantum_results import (
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    SOURCE_CONVERGED_NEB_PEAK_KEY,
    W1_DEFINITION,
    WARNING_MARK,
    HessianSaddleVerdict,
    HessianVerdictKind,
    evaluate_hessian_saddle_verdict,
    format_phonon_residual_force_failure,
    mode_widths_from_result_data,
    phonon_scope_from_result_data,
    phonon_warnings_from_result_data,
    w1_from_result_data,
)
from mufinder.services.job_paths import (
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
    QUANTUM_SINGLEPOINT_SEED_MAPPING,
)
from mufinder.services.source_candidates import (
    PHONON_SOURCE_FINGERPRINT_MAPPING,
    PhononSourceCandidate,
    PhononZpeSource,
    UnrelaxedTransitionStateSource,
    charge_state_for_job,
    find_phonon_job_for_source_key,
    is_converged_neb_peak,
    neb_peak_force_tolerance,
    job_row_key,
    newest_results_for_calc_type,
    orphan_result_charge_label,
    orphan_result_site_label,
    phonon_result_source_state,
    phonon_source_charge_state,
    phonon_source_geometry_fingerprint,
    phonon_source_is_transition_state,
    phonon_zpe_source_state,
    quantum_seed_name_for_key,
    quantum_source_label,
    quantum_source_relative_energies,
    relaxed_site_job_keys,
    result_row_key,
    run_for_result,
    source_relaxation_parameter_values,
    structure_geometry_fingerprint,
)
from mufinder.services.stopping_sites import (
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    keys_leaving_catalogue,
    site_record_names,
    stopping_sites_by_key,
)
from mufinder.services.zpe_ranking import (
    PHONON_JOB_MAPPING,
    PHONON_SOURCE_RUN_MAPPING,
    phonon_job_for_row,
    zpe_ranking,
)
from mufinder.castep_io.param_parser import ParamParseError, parse_param_assignments
from mufinder.science.quantum_phonons import (
    NON_POSITIVE_MUON_MODES_WARNING,
    PhononParseError,
    muon_mass_warning,
    muon_zpe,
    parse_phonon_path,
    w1_entanglement_witness,
)
from mufinder.workflow import StructureBridgeError, structure_to_spec
from mufinder.workflow.quantum import (
    QUANTUM_PHONON_CALC_TYPE,
    QUANTUM_PHONON_METHOD,
    QUANTUM_PHONON_SET_CALC_TYPE,
    QUANTUM_SINGLEPOINT_CALC_TYPE,
    PhononScope,
    QuantumPhononJobConfig,
    QuantumPhononSource,
    expand_quantum_phonon_jobs,
    muon_only_override_errors,
)
from mufinder.workflow.naming import (
    MAX_JOB_NAME_LENGTH,
    JobNameTooLongError,
    compact_suffixed_job_name,
    validate_job_folder_name,
)
from mufinder.workflow.types import JobSpec

from mufinder.app import workflow_table_utils
from mufinder.app.adapter_common import (
    build_workflow_settings_template,
    project_convergence_parameter_values,
)
from mufinder.app.quantum_analysis_dialog import QuantumPhononAnalysisDialog
from mufinder.app.quantum_corrections_widget import (
    NO_VALUE_TEXT,
    ORPHAN_ROW_NOTE,
    QuantumCorrectionsWidget,
    QuantumSourceRow,
)
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.workflow_config_codecs import (
    num_farms_from_extras,
    row_settings_payload,
    source_row_parameter_values,
    store_workflow_row_configuration,
    workflow_row_configuration,
    workflow_row_configuration_exists,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    PlannedJob,
    WorkflowControllerContext,
    close_tracked_dialogs,
    dedupe_jobs,
    locked_configuration_reason,
)
from mufinder.app.workflow_controllers.completed_row_edits import definition_with_row_payload
from mufinder.app.workflow_controllers.relaxed_site_sources import (
    STALE_ROW_STATUS,
    RelaxedSiteSourceController,
)
from mufinder.app.workflow_dialogs import (
    PHONON_SCOPE_FULL_CELL_LABEL,
    PHONON_SCOPE_MUON_ONLY_LABEL,
    UNRELAXED_FULL_CELL_TOOLTIP,
    QuantumCorrectionsConfigDialog,
    SourceConfigureRequest,
    SourceConfigureResult,
    included_rows_text,
    run_source_configure_dialog,
)
from mufinder.app.workflow_parameters import (
    build_workflow_parameter_surface,
    merge_batch_values,
    merge_species_options,
    shared_parameter_values,
    with_parameter_defaults,
    without_unset_optional_bools,
    workflow_basic_parameter_names,
)
from mufinder.app.workflow_submission import (
    CONFIGURABLE_WORKFLOW_ROW_STATUSES,
    EDITED_ROW_STATUS,
    AcceptedJobs,
    ClearOutputs,
    RunAgainPlan,
    effective_row_status,
    workflow_row_state_is_ready,
)

_CONFIG_KEYWORD_NAMES = workflow_basic_parameter_names()
#: ``PHONON_METHOD`` is fixed at finite displacement and ``NUM_FARMS`` comes
#: from the row's extras (the Configure dialog's Farms control), so the dialog
#: neither shows them nor offers them under ``Add Parameter``, and rendering
#: drops any stray saved keyword copy.
_EXCLUDED_KEYWORD_NAMES = ("task", "phonon_method", "num_farms")
#: Stored phonon-method spellings an older configuration wrote, mapped to the
#: CASTEP value: the dialog's ``phonon_method`` row stored the CASTEP value and
#: older row extras and definitions stored the lower-case internal name.
_LEGACY_METHOD_TO_CASTEP = {
    "finite_displacement": "FINITEDISPLACEMENT",
    "dfpt": "DFPT",
    "linear_response": "LINEARRESPONSE",
}
_DEFAULT_ELEC_ENERGY_TOL = ValueWithUnit(1e-9, "eV")
_SEED_MAPPING = "job_seed_names_by_label"
_PHONON_SCOPE_MAPPING = "phonon_scopes_by_label"
_PHONON_UNRELAXED_MAPPING = "phonon_source_unrelaxed_by_label"
_UNSET_CANDIDATE = object()
#: What an edited row's tooltip adds below its result.
EDITED_ROW_NOTE = "Parameters changed since this result; running the row again replaces it."
#: What a row whose source geometry moved on adds below its result.
GEOMETRY_CHANGED_ROW_NOTE = (
    "Source geometry changed since this result; running the row again replaces it."
)


def _normalize_phonon_scope(value: object) -> PhononScope | None:
    """Return canonical phonon scope (``full_cell`` or ``muon_only``), or ``None``."""

    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized == PHONON_SCOPE_MUON_ONLY:
        return PHONON_SCOPE_MUON_ONLY
    if normalized == PHONON_SCOPE_FULL_CELL:
        return PHONON_SCOPE_FULL_CELL
    return None


def _phonon_scope_display_label(scope: str) -> str:
    """Return the user-facing sentence-case Mode label for ``scope``."""

    return (
        PHONON_SCOPE_MUON_ONLY_LABEL
        if scope == PHONON_SCOPE_MUON_ONLY
        else PHONON_SCOPE_FULL_CELL_LABEL
    )


def _phonon_scope_from_input_texts(inputs: JobInputTexts) -> PhononScope:
    """Infer whether a legacy ``.cell``/``.param`` pair was generated for ``muon_only``.

    Used only when neither ``phonon_scopes_by_label`` nor the phonon result
    recorded a scope. Requires the full ``muon_only`` signature
    (``PHONON_SUM_RULE_METHOD : NONE``, ``FIX_COM : FALSE``, and an
    ``IONIC_CONSTRAINTS`` block freezing every non-muon atom in x/y/z while
    leaving the muon unconstrained) so a ``full_cell`` run with partial
    user-supplied constraints is never misclassified.
    """

    try:
        assignments = parse_param_assignments(inputs.param, strict=False)
    except (ParamParseError, ValueError):
        return PHONON_SCOPE_FULL_CELL
    sum_rule = str(assignments.get("phonon_sum_rule_method", "")).strip().upper()
    if sum_rule != "NONE":
        return PHONON_SCOPE_FULL_CELL
    try:
        parsed_cell = parse_cell_text(inputs.cell)
    except (CellParseError, ValueError):
        return PHONON_SCOPE_FULL_CELL

    fix_com_false = False
    for scalar in parsed_cell.cell_file.scalars:
        if canonical_keyword_name("cell", scalar.name) == "fix_com":
            fix_com_false = scalar.value is False or (
                isinstance(scalar.value, str)
                and scalar.value.strip().lower() in {"false", "f", "0"}
            )
    if not fix_com_false:
        return PHONON_SCOPE_FULL_CELL

    constraints_block = next(
        (
            block
            for block in parsed_cell.cell_file.blocks
            if canonical_keyword_name("cell", block.name) == "ionic_constraints"
        ),
        None,
    )
    if constraints_block is None:
        return PHONON_SCOPE_FULL_CELL

    muon_norm = normalize_position_species("H:mu")
    species_counts: dict[str, int] = {}
    expected_frozen_host: set[tuple[str, int]] = set()
    muon_count = 0
    for raw_species in parsed_cell.species:
        norm = normalize_position_species(raw_species)
        species_counts[norm] = species_counts.get(norm, 0) + 1
        if norm == muon_norm:
            muon_count += 1
        else:
            expected_frozen_host.add((norm, species_counts[norm]))
    if muon_count == 0 or not expected_frozen_host:
        return PHONON_SCOPE_FULL_CELL
    if len(constraints_block.rows) != len(expected_frozen_host):
        return PHONON_SCOPE_FULL_CELL

    actual_frozen: set[tuple[str, int]] = set()
    for row in constraints_block.rows:
        if len(row) != 6:
            return PHONON_SCOPE_FULL_CELL
        _cid, species_tok, index_tok, vx, vy, vz = row
        try:
            atom_index = int(index_tok)
            vec = (float(vx), float(vy), float(vz))
        except (TypeError, ValueError):
            return PHONON_SCOPE_FULL_CELL
        if any(abs(comp - 1.0) > 1e-6 for comp in vec):
            return PHONON_SCOPE_FULL_CELL
        actual_frozen.add((normalize_position_species(str(species_tok)), atom_index))

    if actual_frozen == expected_frozen_host:
        return PHONON_SCOPE_MUON_ONLY
    return PHONON_SCOPE_FULL_CELL


def _format_hessian_verdict(
    verdict: HessianSaddleVerdict, *, zpe_mark: str = ""
) -> tuple[str, bool]:
    """Return ``(cell_text, is_warning)`` for a transition-state row's Hessian column."""

    if verdict.kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
        if verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0:
            text = f"near-zero mode (unrelaxed) {WARNING_MARK}"
        elif verdict.muon_morse_index == 1 and verdict.host_imaginary_count == 0:
            text = "1 imag (unrelaxed estimate)"
        else:
            text = f"{verdict.muon_morse_index} imag (unrelaxed) {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.FIRST_ORDER_SADDLE:
        text = (
            "1 imag (muon)" if verdict.phonon_scope == PHONON_SCOPE_MUON_ONLY else "1 imag (full)"
        )
    elif verdict.kind is HessianVerdictKind.NON_STATIONARY_FORCE:
        text = f"non-stationary {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.NEAR_ZERO_MODE:
        text = f"near-zero mode {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.HOST_INSTABILITY:
        text = f"host instability {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.LOCAL_MINIMUM:
        text = f"0 imag {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.HIGHER_ORDER_SADDLE:
        text = f"{verdict.muon_morse_index} imag {WARNING_MARK}"
    else:
        text = verdict.label
    if zpe_mark:
        text = f"{text} ({zpe_mark})"
    return text, bool(verdict.is_warning or zpe_mark)


def _transition_state_warnings(
    warnings: Sequence[str], verdict: HessianSaddleVerdict
) -> tuple[str, ...]:
    """Keep real phonon warnings on transition states while dropping false equilibrium saddle notes."""

    expected_one_imag = verdict.kind is HessianVerdictKind.FIRST_ORDER_SADDLE or (
        verdict.kind
        in (HessianVerdictKind.UNRELAXED_ESTIMATE, HessianVerdictKind.CONVERGED_NEB_PEAK)
        and verdict.muon_morse_index == 1
        and verdict.host_imaginary_count == 0
        and verdict.muon_near_zero_count == 0
    )
    if not expected_one_imag:
        return tuple(warnings)
    return tuple(warning for warning in warnings if warning != NON_POSITIVE_MUON_MODES_WARNING)


def _result_was_unrelaxed(
    result_data: Mapping[str, object],
    *,
    live_is_unrelaxed: bool,
    zpe_mark: str,
) -> bool:
    """Return whether a stored phonon result came from an unrelaxed transition state.

    Historical (``earlier`` / ``unconfirmed``) results are classified strictly
    from their own recorded provenance so resetting a relaxation never turns a
    completed relaxed Hessian into an unrelaxed estimate.
    """

    if "source_unrelaxed_transition_state" in result_data:
        return bool(result_data.get("source_unrelaxed_transition_state"))
    if "unrelaxed_estimate" in result_data:
        return bool(result_data.get("unrelaxed_estimate"))
    raw_run_id = result_data.get("source_relaxation_run_id")
    if isinstance(raw_run_id, str) and raw_run_id.strip():
        return False
    return bool(live_is_unrelaxed and zpe_mark == "")


def _legacy_method_value(value: object) -> str:
    """Return the CASTEP spelling of a phonon method an older configuration stored."""

    text = str(value).strip()
    return _LEGACY_METHOD_TO_CASTEP.get(text.lower(), text.upper())


def _fresh_seed_name(seed_name: str, *, output_root: Path, taken: set[str]) -> str:
    """Return a bounded seed derived from ``seed_name`` that no directory or other row uses."""

    candidate = compact_suffixed_job_name(seed_name, "phonon")
    index = 2
    while candidate in taken or os.path.lexists(output_root / candidate):
        candidate = compact_suffixed_job_name(seed_name, f"phonon_{index}")
        index += 1
    return candidate


def _format_three_decimals(value: float | None, *, signed: bool = False) -> str:
    """Format a number to three decimals: ``–`` without one, and an unsigned ``0.000`` at zero."""

    if value is None:
        return NO_VALUE_TEXT
    if round(value, 3) == 0:
        return "0.000"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _muon_mode_texts(data: Mapping[str, object]) -> tuple[str, str]:
    """Return the muon-mode frequencies and ``Widths (Å)`` texts of a phonon payload.

    The selected ``muon_zpe_modes`` frequencies (one decimal, comma-separated) and
    their zero-point widths (two decimals, space-separated, from
    :func:`~mufinder.services.quantum_results.mode_widths_from_result_data`), both
    in ascending frequency order.
    """

    modes = data.get("muon_zpe_modes")
    if not isinstance(modes, list):
        return "", ""
    frequencies = [
        parse_numeric(mode.get("frequency_cm")) for mode in modes if isinstance(mode, Mapping)
    ]
    widths = mode_widths_from_result_data(data)
    pairs = sorted(
        (frequency, width)
        for frequency, width in zip(frequencies, widths, strict=True)
        if frequency is not None
    )
    return (
        ", ".join(f"{frequency:.1f}" for frequency, _width in pairs),
        " ".join(f"{width:.2f}" for _frequency, width in pairs),
    )


def _result_cells(result: Result) -> dict[str, object]:
    """Return a row's fields read from its stored phonon result, ``Δ(E + ZPE)`` aside."""

    data = result.data if isinstance(result.data, dict) else {}
    muon_modes, widths = _muon_mode_texts(data)
    return {
        "zpe": _format_three_decimals(parse_numeric(data.get("muon_zpe_total_eV"))),
        "widths": widths or NO_VALUE_TEXT,
        # A payload stored before ``w1_definition`` holds the witness in an earlier
        # form; ``w1_from_result_data`` recomputes it as ``P - 3``.
        "witness": _format_three_decimals(w1_from_result_data(data)),
        "muon_modes": muon_modes,
        "result_id": str(result.id),
        "warnings": phonon_warnings_from_result_data(data),
    }


def _legacy_method_notice(rows: list[tuple[str, str]]) -> tuple[str, str]:
    """Return the one-line notice for rows an older version configured for another method."""

    listing = ", ".join(f"{label} ({method})" for label, method in rows)
    return (
        "Phonon method changed",
        "Running as finite displacement (FINITEDISPLACEMENT), the only method "
        f"Quantum Corrections uses: {listing}.",
    )


def _locked_reason(jobs: Sequence[Job | None], statuses: Sequence[str]) -> str:
    """Return why the Configure dialog opens read-only for rows in ``statuses``.

    A row whose only job is a legacy singlepoint names that job; every other
    row gets the shared reason for its phonon job (see
    :func:`~mufinder.app.workflow_controllers.base.locked_configuration_reason`).
    """

    for job, status in zip(jobs, statuses, strict=True):
        if job is None or status in CONFIGURABLE_WORKFLOW_ROW_STATUSES:
            continue
        if job.calc_type == QUANTUM_SINGLEPOINT_CALC_TYPE:
            return (
                f"A selected row's singlepoint from an older MuFinder version is {status}; "
                "wait for it to finish or cancel it to edit the parameters."
            )
        return locked_configuration_reason([job], [status], job_noun="phonon job")
    return ""


@dataclass(frozen=True)
class QuantumCorrectionsDeps:
    """The window-side handles the quantum-corrections controller needs.

    The host-mismatch handlers ask whether to switch the active host (shared
    with every host-guarded workflow), ``show_page`` opens a navigator route,
    and ``get_open_file_name`` is the window's
    :meth:`~mufinder.app.file_dialogs.RememberedFileDialogs.get_open_file_name`.
    Everything else the controller reads from the shared
    :class:`~mufinder.app.workflow_controllers.base.WorkflowControllerContext`
    or the service layer.
    """

    handle_structure_host_mismatch: Callable[[object], bool]
    handle_site_host_mismatch: Callable[[object], bool]
    show_page: Callable[[str], object]
    get_open_file_name: Callable[[str, str, str], tuple[str, str]]
    dialog_parent: Callable[[], object] | None = None


@dataclass(frozen=True)
class QuantumConfigureRequest(SourceConfigureRequest):
    """The quantum Configure dialog's seed: the shared request plus its own values.

    The dialog is editable unless a selected row's job is active, or is a
    completed job whose inputs cannot be read; ``locked_reason`` says why it
    opened read-only and is empty when it is editable.
    """

    locked_reason: str
    phonon_scope: str = PHONON_SCOPE_FULL_CELL
    phonon_scope_mixed: bool = False
    phonon_scope_locked: bool = False
    phonon_scope_lock_reason: str = ""


class QuantumCorrectionsController(RelaxedSiteSourceController):
    """Controller for the quantum-corrections workflow: one phonon job per row."""

    calc_types = frozenset({QUANTUM_SINGLEPOINT_CALC_TYPE, QUANTUM_PHONON_CALC_TYPE})
    output_folder = "quantum_corrections"
    stage = WorkflowStage.QUANTUM_CORRECTIONS
    definition_calc_type = QUANTUM_PHONON_SET_CALC_TYPE
    no_ready_message = (
        "Only eligible muon sites that are ready, failed, stopped or cancelled can be submitted."
    )
    fixed_keyword_names = _EXCLUDED_KEYWORD_NAMES
    include_unrelaxed_transition_states = True
    site_selection_accepted_kinds = "all"
    site_selection_allow_unrelaxed = True
    page_title = "Quantum Corrections"
    site_selection_prompt = "Select sites for quantum corrections"
    row_noun = "site"
    removed_entry_noun = ("site", "sites")
    supports_orphan_result_rows = True
    orphan_labels_from_definition = True
    orphan_result_fallback_label = "Quantum phonon"
    removal_autosave_failure = "Quantum Corrections sites were removed, but autosave failed."
    job_mapping_names = (QUANTUM_SINGLEPOINT_JOB_MAPPING, PHONON_JOB_MAPPING, "job_ids_by_label")
    result_noun = "phonon result"
    result_noun_plural = "phonon results"
    replaced_result_detail = (
        "Running again deletes the phonon result, its ZPE and what the page derives "
        "from it (Δ(E + ZPE) and the ranking), and clears the job's folder. Until that "
        "run's submission is accepted, the row keeps its current result, and setting "
        "the parameters back keeps it for good."
    )

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: QuantumCorrectionsDeps,
        view: QuantumCorrectionsWidget,
    ) -> None:
        super().__init__(context, deps, view)
        self._analysis_dialogs: dict[UUID, QuantumPhononAnalysisDialog] = {}
        #: Previous on-disk input paths preserved across a planned seed-folder move
        #: so ``completed_jobs_to_run_again`` compares against the job's real inputs
        #: even while ``job_output_directory`` points at the empty new folder.
        self._pre_move_input_paths: dict[UUID, tuple[Path, Path] | None] = {}
        #: Per-refresh cache of newest phonon results keyed by job id.
        self._scoped_newest_by_job: Mapping[UUID, Result] | None = None
        #: The sources a batch of missing Hessians in progress runs muon only, the
        #: unrelaxed ones among them whose pre-screen it already confirmed, why it
        #: leaves a source out at acceptance (its recheck) and what it left out.
        self._batch_muon_only: frozenset[str] = frozenset()
        self._batch_prescreened: frozenset[str] = frozenset()
        self._batch_recheck: Callable[[str], str] | None = None
        self._batch_left_out: dict[str, str] = {}

    @contextmanager
    def _using_newest_results(self, newest_by_job: Mapping[UUID, Result]) -> Iterator[None]:
        previous = self._scoped_newest_by_job
        self._scoped_newest_by_job = newest_by_job
        try:
            yield
        finally:
            self._scoped_newest_by_job = previous

    def clear_planned(self) -> None:
        self._pre_move_input_paths.clear()
        super().clear_planned()

    def _job_input_paths(self, job: Job) -> tuple[Path, Path] | None:
        if job.id in self._pre_move_input_paths:
            return self._pre_move_input_paths[job.id]
        return super()._job_input_paths(job)

    _deps: QuantumCorrectionsDeps
    _view: QuantumCorrectionsWidget

    # --- sources and jobs ---

    def source_label(self, candidate: PhononSourceCandidate) -> str:
        return quantum_source_label(self._context.document(), candidate)

    def seed_name_for_key(self, definition: CalculationDefinition | None, key: str) -> str:
        return quantum_seed_name_for_key(self._context.document(), definition, key)

    def phonon_job_for_key(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's phonon job, falling back to the ``job_ids_by_label`` alias."""

        document = self._context.document()
        return None if document is None else phonon_job_for_row(document, definition, key)

    def result_job_for_key(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's phonon job: running the row again replaces its result."""

        return self.phonon_job_for_key(definition, key)

    def legacy_singlepoint_job_for_key(
        self, definition: CalculationDefinition | None, key: str
    ) -> Job | None:
        """Return the singlepoint an older MuFinder version ran for the row, if any."""

        return self.job_for_key(
            definition,
            key,
            mapping_name=QUANTUM_SINGLEPOINT_JOB_MAPPING,
            calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
        )

    def row_job(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the job a row's state, Cancel and Inspect act on.

        That is the row's phonon job. A row without one whose legacy
        singlepoint is still active shows that singlepoint instead, so it is
        not ready and can be cancelled from the table.
        """

        phonon_job = self.phonon_job_for_key(definition, key)
        if phonon_job is not None:
            return phonon_job
        singlepoint = self.legacy_singlepoint_job_for_key(definition, key)
        if singlepoint is not None and singlepoint.status == JobStatus.ACTIVE:
            return singlepoint
        return None

    mapping_name = PHONON_JOB_MAPPING

    def result_for_id(self, result_id: str) -> Result | None:
        """Return the completed phonon result ``result_id`` names, if any."""

        return self.phonon_result(result_id)

    def newest_results(self, document: ProjectDocument) -> tuple[dict[UUID, Result], list[Result]]:
        """Return ``(newest phonon result per job_id, standalone results)``."""

        return newest_results_for_calc_type(
            document, QUANTUM_PHONON_CALC_TYPE, require_mapping_data=True
        )

    def removal_jobs_for_key(self, definition: CalculationDefinition | None, key: str) -> list[Job]:
        """Return both the row's phonon job and any legacy singlepoint job for row removal."""

        if definition is None:
            return []
        jobs = [
            job
            for job in (
                self.phonon_job_for_key(definition, key),
                self.legacy_singlepoint_job_for_key(definition, key),
            )
            if job is not None
        ]
        return dedupe_jobs(jobs)

    def orphan_companion_jobs_for_key(
        self, definition: CalculationDefinition, key: str, orphan_job: Job
    ) -> Sequence[Job]:
        """Return the legacy singlepoint only when ``orphan_job`` is the row's canonical phonon job."""

        if self.phonon_job_for_key(definition, key) is not orphan_job:
            return ()
        singlepoint = self.legacy_singlepoint_job_for_key(definition, key)
        return (singlepoint,) if singlepoint is not None else ()

    def orphan_job_row_key(self, job: Job) -> str | None:
        """Return ``job:<id>`` for an unlisted bound job on an ineligible site."""

        bound_def, bound_key = self.definition_and_key_for_job(job)
        if bound_def is None or bound_key is None:
            return None
        if self.candidate_by_key(bound_key) is not None:
            return None
        phonon = self.phonon_job_for_key(bound_def, bound_key)
        if phonon is job:
            return job_row_key(job.id)
        if phonon is None and self.legacy_singlepoint_job_for_key(bound_def, bound_key) is job:
            return job_row_key(job.id)
        return None

    def drop_job_mappings_for_keys(
        self, definition: CalculationDefinition, keys: Collection[str]
    ) -> None:
        """Drop ``keys`` from every phonon, seed, source-run, scope and legacy singlepoint mapping."""

        for mapping_name in (
            PHONON_JOB_MAPPING,
            "job_ids_by_label",
            _SEED_MAPPING,
            PHONON_SOURCE_RUN_MAPPING,
            PHONON_SOURCE_FINGERPRINT_MAPPING,
            _PHONON_SCOPE_MAPPING,
            _PHONON_UNRELAXED_MAPPING,
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        ):
            mapping = definition.parameters.get(mapping_name)
            if isinstance(mapping, dict):
                for key in keys:
                    mapping.pop(key, None)

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        super().rows_kept_partly(cleaned)
        self._close_analysis_of_removed_results()

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        super().drop_removed_rows(removed)
        self._close_analysis_of_removed_results()

    def task_farming_for_job(self, job: Job) -> tuple[bool, int | None] | None:
        """Return ``(farming_enabled, num_farms)`` for a quantum phonon job."""

        if job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return None
        return self.row_task_farming(job, self.definition_and_key_for_job)

    def directory_companions(self, job: Job) -> list[Job]:
        """Return the legacy singlepoint that shares a phonon job's directory.

        An older project ran each row's singlepoint and phonon job in one seed
        directory. Starting the phonon job again empties that directory,
        singlepoint files included, so the row reruns as a fresh job; the singlepoint stays in the Job Dashboard as a record. An active
        singlepoint is never a companion.
        """

        if job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return []
        definition, key = self.definition_and_key_for_job(job)
        if definition is None or key is None:
            return []
        singlepoint = self.legacy_singlepoint_job_for_key(definition, key)
        if singlepoint is None or singlepoint.status == JobStatus.ACTIVE:
            return []
        directory = self._context.job_output_directory(job)
        if directory is None or self._context.job_output_directory(singlepoint) != directory:
            return []
        return [singlepoint]

    # --- configuration ---

    @staticmethod
    def parameter_specs() -> list[KeywordSpec]:
        """Return the Configure dialog's parameter surface (tight default ``elec_energy_tol``)."""

        specs = build_workflow_parameter_surface(
            workflow_stage="quantum_corrections",
            basic_names=_CONFIG_KEYWORD_NAMES,
            excluded_names=_EXCLUDED_KEYWORD_NAMES,
        )
        return [
            replace(spec, default_value=_DEFAULT_ELEC_ENERGY_TOL)
            if spec.name == "elec_energy_tol"
            else spec
            for spec in specs
        ]

    def default_phonon_scope(self, candidate: PhononSourceCandidate | None) -> PhononScope:
        """Return the default phonon scope for ``candidate`` (Muon only for transition states)."""

        if candidate is None:
            return PHONON_SCOPE_FULL_CELL
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            return PHONON_SCOPE_MUON_ONLY
        if phonon_source_is_transition_state(candidate):
            return PHONON_SCOPE_MUON_ONLY
        return PHONON_SCOPE_FULL_CELL

    def _recorded_run_scope(
        self,
        definition: CalculationDefinition | None,
        key: str | None,
        job: Job | None,
        *,
        newest_by_job: Mapping[UUID, Result] | None = None,
    ) -> PhononScope | None:
        """Return the scope explicitly recorded for ``job`` at write or result time, if any."""

        if definition is not None and key:
            scopes = definition.parameters.get(_PHONON_SCOPE_MAPPING)
            if isinstance(scopes, Mapping):
                recorded = _normalize_phonon_scope(scopes.get(key))
                if recorded is not None:
                    return recorded
        if job is not None:
            result: Result | None = None
            if newest_by_job is not None:
                result = newest_by_job.get(job.id)
            elif self._scoped_newest_by_job is not None:
                result = self._scoped_newest_by_job.get(job.id)
            else:
                document = self._context.document()
                if document is not None:
                    result = self.newest_results(document)[0].get(job.id)
            if result is not None and isinstance(result.data, Mapping):
                from_result = _normalize_phonon_scope(result.data.get("phonon_scope"))
                if from_result is not None:
                    return from_result
        return None

    def _job_phonon_scope(
        self, definition: CalculationDefinition | None, key: str | None, job: Job | None
    ) -> PhononScope:
        """Return the phonon scope recorded or written for ``job`` (defaulting legacy runs to full_cell)."""

        recorded = self._recorded_run_scope(definition, key, job)
        if recorded is not None:
            return recorded
        if job is not None:
            files = self._job_input_paths(job)
            if files is not None:
                inputs = read_job_inputs(files[0].parent, files[0].stem)
                if inputs is not None:
                    return _phonon_scope_from_input_texts(inputs)
        return PHONON_SCOPE_FULL_CELL

    def row_source_stamp(self, key: str) -> object:
        """Return the source and recorded-scope stamp of row ``key`` for edit-cache invalidation."""

        base = super().row_source_stamp(key)
        definition = self.active_definition()
        job = self.phonon_job_for_key(definition, key) if definition is not None else None
        recorded_scope = self._recorded_run_scope(definition, key, job)
        return (base, recorded_scope)

    def effective_phonon_scope(
        self,
        definition: CalculationDefinition | None,
        key: str,
        *,
        candidate: PhononSourceCandidate | None | object = _UNSET_CANDIDATE,
    ) -> PhononScope:
        """Return row ``key``'s active phonon scope (clamping unrelaxed transition states to muon_only)."""

        if candidate is _UNSET_CANDIDATE:
            resolved_candidate = self._resolve_candidate(key)
        else:
            resolved_candidate = candidate
        if isinstance(resolved_candidate, UnrelaxedTransitionStateSource):
            return PHONON_SCOPE_MUON_ONLY
        if key in self._batch_muon_only:
            # A missing Hessian submitted from another page is a muon-only one.
            return PHONON_SCOPE_MUON_ONLY
        _params, _advanced, extras = workflow_row_configuration(definition, key)
        stored = _normalize_phonon_scope(extras.get("phonon_scope"))
        if stored is not None:
            return stored
        existing_job = self.phonon_job_for_key(definition, key)
        if existing_job is not None:
            return self._job_phonon_scope(definition, key, existing_job)
        return self.default_phonon_scope(resolved_candidate)

    def _row_spin_default(self, candidate: PhononSourceCandidate | None) -> bool | None:
        if candidate is None:
            return None
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            if is_muonium(candidate.charge_state):
                return True
            structure = candidate.structure
            collinear = collinear_spins_from_structure(structure)
            if collinear is not None:
                return True if has_nonzero_spins(collinear) else None
            if not isinstance(structure.properties.get("supercell_asset"), dict):
                fallback = atomic_spins_from_structure(structure)
                if (
                    fallback is not None
                    and len(fallback) == len(structure.species)
                    and has_nonzero_spins(fallback)
                ):
                    return True
            return None
        inherited = source_relaxation_parameter_values(
            candidate.job, self._context.job_output_directory
        )
        if "spin_polarized" in inherited:
            return bool(inherited["spin_polarized"])
        if is_muonium(charge_state_for_job(candidate.job)):
            return True
        return None

    def row_default_overrides(self, key: str) -> dict[str, object]:
        spin_default = self._row_spin_default(self._resolve_candidate(key))
        return {"spin_polarized": spin_default} if spin_default is not None else {}

    def runtime_configuration(
        self, definition: CalculationDefinition | None, key: str
    ) -> dict[str, object]:
        """Return a row's effective parameter values.

        The row's stored values sit over its source relaxation's settings (or the
        project's convergence defaults for an unrelaxed transition state), with
        the workflow's tight ``elec_energy_tol`` default. The keywords the
        workflow writes itself are left out, including a ``phonon_method`` an
        older configuration stored: every row runs finite displacement (see
        :meth:`legacy_phonon_method`).
        """

        candidate = self._resolve_candidate(key)
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            document = self._context.document()
            inherited = (
                project_convergence_parameter_values(
                    document.project,
                    target_lattice=candidate.structure.lattice_vectors,
                )
                if document is not None
                else {}
            )
            spin_default = self._row_spin_default(candidate)
            if "spin_polarized" not in inherited and spin_default is not None:
                inherited = {**inherited, "spin_polarized": spin_default}
        else:
            inherited = (
                source_relaxation_parameter_values(
                    candidate.job, self._context.job_output_directory
                )
                if candidate is not None
                else {}
            )
            if (
                candidate is not None
                and "spin_polarized" not in inherited
                and is_muonium(charge_state_for_job(candidate.job))
            ):
                inherited = {**inherited, "spin_polarized": True}
        return source_row_parameter_values(
            definition,
            key,
            inherited,
            dropped=_EXCLUDED_KEYWORD_NAMES,
            defaults={"elec_energy_tol": _DEFAULT_ELEC_ENERGY_TOL},
        )

    @staticmethod
    def legacy_phonon_method(definition: CalculationDefinition | None, key: str) -> str | None:
        """Return the phonon method an older configuration chose for a row, unless it is ours.

        Older versions offered DFPT and linear response. The row's stored
        ``phonon_method`` parameter wins, then a ``phonon_method`` in its
        extras, then the definition's ``configuration["method"]``. Returns the
        CASTEP spelling, or ``None`` when nothing is stored or the stored
        method is finite displacement.
        """

        params, _advanced, extras = workflow_row_configuration(definition, key)
        config = definition.parameters.get("configuration", {}) if definition is not None else {}
        for stored in (
            params.get("phonon_method"),
            extras.get("phonon_method"),
            config.get("method") if isinstance(config, dict) else None,
        ):
            if stored is None or not str(stored).strip():
                continue
            method = _legacy_method_value(stored)
            return None if method == QUANTUM_PHONON_METHOD else method
        return None

    def register_definition(self, document, **kwargs: object) -> CalculationDefinition:
        """Register the first quantum-phonon definition, with its job mappings."""

        definition = self._context.project_service.register_quantum_phonon_definition(
            document, **kwargs
        )
        self.ensure_job_mappings(definition)
        return definition

    def new_definition_parameters(self) -> dict[str, object]:
        return {"phonon_job_ids_by_label": {}, "job_seed_names_by_label": {}}

    def ensure_job_mappings(self, definition: CalculationDefinition) -> None:
        definition.parameters.setdefault("phonon_job_ids_by_label", {})
        definition.parameters.setdefault("job_seed_names_by_label", {})

    def stored_source_keys(
        self, config: Mapping[str, object], definition: CalculationDefinition
    ) -> list[str]:
        """Return the source keys a definition's stored ``sources`` already select.

        An entry names its ``key``; an entry saved before entries carried one is
        keyed by its ``site_id``. A definition with no stored ``sources`` list falls
        back to its input site ids.
        """

        stored = config.get("sources")
        if not isinstance(stored, list):
            return [str(site_id) for site_id in definition.input_site_ids]
        return [
            str(entry.get("key") or entry.get("site_id") or "")
            for entry in stored
            if isinstance(entry, dict) and (entry.get("key") or entry.get("site_id"))
        ]

    def configure_request(self, keys: Sequence[str]) -> QuantumConfigureRequest | None:
        """Return what the Configure dialog opens with for the rows ``keys`` name.

        ``None`` when there is no document or no eligible row among ``keys``.
        """

        document = self._context.document()
        if document is None:
            return None
        all_candidates = self.candidates()
        by_key = {candidate.key: candidate for candidate in all_candidates}
        candidates = [by_key[key] for key in keys if key in by_key]
        if not candidates:
            return None
        definition = self.active_definition()
        newest_by_job = self.newest_results(document)[0]
        with self._using_candidates(all_candidates), self._using_newest_results(newest_by_job):
            states = self._build_states_for(all_candidates, definition, newest_by_job)
            values_by_key: list[dict[str, object]] = []
            defaults_by_key: list[dict[str, object]] = []
            row_default_overrides: list[dict[str, object]] = []
            advanced_names: set[str] = set()
            num_farms_values: list[int] = []
            phonon_scopes: list[PhononScope] = []
            for candidate in candidates:
                _params, row_advanced_names, extras = workflow_row_configuration(
                    definition, candidate.key
                )
                values_by_key.append(
                    without_unset_optional_bools(
                        self.runtime_configuration(definition, candidate.key)
                    )
                )
                # The row with no settings of its own, which Reset goes back to.
                defaults_by_key.append(
                    without_unset_optional_bools(self.runtime_configuration(None, candidate.key))
                )
                spin_default = self._row_spin_default(candidate)
                row_default_overrides.append(
                    {"spin_polarized": spin_default} if spin_default is not None else {}
                )
                advanced_names.update(
                    name
                    for name in row_advanced_names
                    if name.strip().lower() not in _EXCLUDED_KEYWORD_NAMES
                )
                num_farms_values.append(num_farms_from_extras(extras))
                phonon_scopes.append(
                    self.effective_phonon_scope(definition, candidate.key, candidate=candidate)
                )
            configurable = {
                candidate.key: self.row_is_configurable(states, definition, candidate.key)
                for candidate in candidates
            }
        read_only = not all(configurable.values())
        locked_reason = (
            _locked_reason(
                [
                    None if configurable[candidate.key] else self.row_job(definition, candidate.key)
                    for candidate in candidates
                ],
                [
                    str(getattr(states.get(candidate.key), "status", "ready"))
                    for candidate in candidates
                ],
            )
            if read_only
            else ""
        )
        unrelaxed_candidates = [
            candidate
            for candidate in candidates
            if isinstance(candidate, UnrelaxedTransitionStateSource)
        ]
        phonon_scope_locked = bool(unrelaxed_candidates)
        phonon_scope_mixed = len(set(phonon_scopes)) > 1
        if phonon_scope_locked and phonon_scope_mixed:
            unrelaxed_names = ", ".join(self.site_names(unrelaxed_candidates))
            verb = (
                "is unrelaxed and requires"
                if len(unrelaxed_candidates) == 1
                else "are unrelaxed and require"
            )
            phonon_scope_lock_reason = (
                f"{UNRELAXED_FULL_CELL_TOOLTIP} {unrelaxed_names} {verb} Muon only. "
                "Configure relaxed and unrelaxed sites separately to change Mode."
            )
        elif phonon_scope_locked:
            phonon_scope_lock_reason = UNRELAXED_FULL_CELL_TOOLTIP
        else:
            phonon_scope_lock_reason = ""
        resolved_scope = (
            PHONON_SCOPE_FULL_CELL
            if phonon_scope_mixed
            else (PHONON_SCOPE_MUON_ONLY if phonon_scope_locked else phonon_scopes[0])
        )
        names = self.site_names(candidates)
        if phonon_scope_mixed:
            displacements_line = (
                "\nDisplacements depend on each site's mode (3 for Muon only, "
                "3 × atoms for Full cell)."
            )
        elif resolved_scope == PHONON_SCOPE_MUON_ONLY:
            displacements_line = "\nDisplacements required for the phonon run: 3 (muon only)"
        else:
            displacements_line = (
                f"\nDisplacements required for the phonon run: "
                f"{3 * len(candidates[0].structure.species)}"
            )
        details = displacements_line + (f"\n\n{locked_reason}" if locked_reason else "")
        default_overrides = shared_parameter_values(row_default_overrides)
        return QuantumConfigureRequest(
            keys=tuple(candidate.key for candidate in candidates),
            row_values=tuple(values_by_key),
            advanced_names=frozenset(advanced_names),
            title=(
                "Inspect quantum corrections parameters"
                if read_only
                else "Configure quantum corrections parameters"
            ),
            intro_text=included_rows_text("sources", names) + details,
            intro_full_text=included_rows_text("sources", names, every=True) + details,
            read_only=read_only,
            num_farms=_agreed(num_farms_values, default=1),
            species_options=merge_species_options(candidate.structure for candidate in candidates),
            default_overrides=default_overrides,
            row_defaults=tuple(defaults_by_key),
            locked_reason=locked_reason,
            phonon_scope=resolved_scope,
            phonon_scope_mixed=phonon_scope_mixed,
            phonon_scope_locked=phonon_scope_locked,
            phonon_scope_lock_reason=phonon_scope_lock_reason,
        )

    def run_configure_dialog(self, request: SourceConfigureRequest) -> SourceConfigureResult | None:
        """Run the Quantum Corrections Configure dialog, with its Mode and farm count."""

        dialog_kwargs: dict[str, object] = {
            "specs": with_parameter_defaults(self.parameter_specs(), request.default_overrides),
            "num_farms": request.num_farms,
            "intro_text": request.intro_text,
            "read_only": request.read_only,
            "species_options": request.species_options,
            "parent": self.dialog_parent(),
        }
        if isinstance(request, QuantumConfigureRequest):
            dialog_kwargs["phonon_scope"] = request.phonon_scope
            dialog_kwargs["phonon_scope_mixed"] = request.phonon_scope_mixed
            dialog_kwargs["phonon_scope_locked"] = request.phonon_scope_locked
            dialog_kwargs["phonon_scope_lock_reason"] = request.phonon_scope_lock_reason

        def _collect_extras(dialog: QuantumCorrectionsConfigDialog) -> dict[str, object]:
            collected: dict[str, object] = {}
            if dialog.num_farms_edited():
                collected["num_farms"] = dialog.num_farms()
            scope_edited = getattr(dialog, "phonon_scope_edited", None)
            scope_getter = getattr(dialog, "phonon_scope", None)
            if callable(scope_edited) and callable(scope_getter) and scope_edited():
                chosen = _normalize_phonon_scope(scope_getter())
                if chosen is not None:
                    collected["phonon_scope"] = chosen
            return collected

        def _validate_rows(dialog: QuantumCorrectionsConfigDialog) -> list[str]:
            if request.read_only:
                return []
            definition = self.active_definition()
            all_candidates = self.candidates()
            by_key = {candidate.key: candidate for candidate in all_candidates}
            values = dict(dialog.collect_values())
            advanced_names = frozenset(dialog.advanced_names())
            untouched_mixed = frozenset(dialog.untouched_mixed_names())
            reset_getter = getattr(dialog, "reset_names", None)
            reset_names = frozenset(reset_getter()) if callable(reset_getter) else frozenset()
            extras = _collect_extras(dialog)
            preview_result = SourceConfigureResult(
                values=values,
                advanced_names=advanced_names,
                untouched_mixed=untouched_mixed,
                extras=extras,
                opening_values={},
                reset_names=reset_names,
            )
            multi = len(request.keys) > 1
            errors: list[str] = []
            seen: set[str] = set()
            with self._using_candidates(all_candidates):
                for index, key in enumerate(request.keys):
                    candidate = by_key.get(key)
                    if isinstance(candidate, UnrelaxedTransitionStateSource):
                        row_scope: PhononScope = PHONON_SCOPE_MUON_ONLY
                    elif "phonon_scope" in extras:
                        chosen_scope = _normalize_phonon_scope(extras.get("phonon_scope"))
                        row_scope = chosen_scope or self.effective_phonon_scope(
                            definition, key, candidate=candidate
                        )
                    else:
                        row_scope = self.effective_phonon_scope(
                            definition, key, candidate=candidate
                        )
                    if row_scope != PHONON_SCOPE_MUON_ONLY:
                        continue
                    if definition is not None:
                        payload = self._row_payload(definition, key, preview_result, extras)
                        preview = definition_with_row_payload(definition, key, payload)
                        merged_values = self.runtime_configuration(preview, key)
                    else:
                        row_opening = (
                            request.row_values[index] if index < len(request.row_values) else {}
                        )
                        merged_values = merge_batch_values(values, row_opening, untouched_mixed)
                    try:
                        overrides = build_workflow_settings_template(merged_values)
                    except ValueError as exc:
                        row_errors = [str(exc)]
                    else:
                        row_errors = muon_only_override_errors(
                            overrides.cell,
                            overrides.param,
                            owner="Muon only mode",
                        )
                    if not row_errors:
                        continue
                    label = self.site_names([candidate])[0] if candidate is not None else str(key)
                    for err in row_errors:
                        msg = f"{label}: {err}" if multi else err
                        if msg not in seen:
                            seen.add(msg)
                            errors.append(msg)
            return errors

        dialog_kwargs["row_validator"] = _validate_rows

        return run_source_configure_dialog(
            partial(QuantumCorrectionsConfigDialog, **dialog_kwargs),
            request,
            extras=_collect_extras,
        )

    def row_payload_extras(
        self, definition: CalculationDefinition, key: str, extras: Mapping[str, object]
    ) -> dict[str, object]:
        """Return the dialog's extras over row ``key``'s own farm count and phonon mode."""

        existing_extras = workflow_row_configuration(definition, key)[2]
        merged: dict[str, object] = {"num_farms": num_farms_from_extras(existing_extras)}
        existing_scope = _normalize_phonon_scope(existing_extras.get("phonon_scope"))
        if existing_scope is not None:
            merged["phonon_scope"] = existing_scope
        merged.update(extras)
        candidate = self._resolve_candidate(key)
        if isinstance(candidate, UnrelaxedTransitionStateSource) and "phonon_scope" in merged:
            merged["phonon_scope"] = PHONON_SCOPE_MUON_ONLY
        return merged

    def _configuration_changes_row(
        self, key: str, result: SourceConfigureResult, extras: Mapping[str, object]
    ) -> bool:
        if super()._configuration_changes_row(key, result, extras):
            return True
        definition = self.active_definition()
        if definition is None:
            return True
        preview = definition_with_row_payload(
            definition, key, self._row_payload(definition, key, result, extras)
        )
        return self.effective_phonon_scope(definition, key) != self.effective_phonon_scope(
            preview, key
        )

    def _compare_with_run(
        self,
        definition: CalculationDefinition | None,
        key: str,
        files: tuple[Path, Path],
        params: Mapping[str, object],
        advanced: Sequence[str],
    ) -> bool | None:
        old = read_job_inputs(files[0].parent, files[0].stem)
        if old is None:
            return None
        current_scope = self.effective_phonon_scope(definition, key)
        job = self.phonon_job_for_key(definition, key)
        run_scope = self._recorded_run_scope(definition, key, job)
        if run_scope is None:
            run_scope = _phonon_scope_from_input_texts(old)
        if current_scope != run_scope:
            return True
        return super()._compare_with_run(definition, key, files, params, advanced)

    def expand_row_jobs(self, configs: list[object]) -> list[JobSpec]:
        return expand_quantum_phonon_jobs(jobs=configs, name_prefix="quantum_phonon")

    def phonon_result(self, result_id: str) -> Result | None:
        """Return the completed quantum-phonon result ``result_id`` names, if any."""

        document = self._context.document()
        if document is None:
            return None
        try:
            parsed_result_id = UUID(str(result_id))
        except ValueError:
            return None
        result = document.results.get(parsed_result_id)
        if result is None or result.result_type != QUANTUM_PHONON_CALC_TYPE:
            return None
        return result

    def phonon_analysis_input(self, result: Result) -> tuple[Path, str]:
        """Return the ``.phonon`` file and the name the analysis window opens on.

        The name is the site's and charge state's (see :meth:`site_title`), or the
        job's label for a result whose site is gone. Raises ``ValueError`` with a
        user-facing reason when the result names no phonon file, or
        :class:`~mufinder.services.result_files.ResultFileNotFoundError` when
        :func:`~mufinder.services.result_files.resolve_result_file` cannot tell
        which file it is.
        """

        document = self._context.document()
        phonon_path = (
            resolve_result_file(result, PHONON_FILE_KEY, document.project_root)
            if document is not None
            else None
        )
        if document is None or phonon_path is None:
            raise ValueError("The completed result does not reference a phonon file.")
        title = "Quantum phonon"
        run = run_for_result(document, result)
        job = document.jobs.get(run.job_id) if run is not None and run.job_id is not None else None
        if job is not None:
            _definition, key = self.definition_and_key_for_job(job)
            title = (
                (self.site_title(key) if key is not None else "")
                or job.label.strip()
                or "Quantum phonon"
            )
        return phonon_path, title

    def _locate_phonon_file(self, result: Result, reason: str) -> bool:
        """Ask for the phonon file ``result`` lost and record it; return whether it was.

        A file whose Gamma frequencies are not the result's belongs to another run
        and is refused.
        """

        answer = workflow_table_utils.confirm_choice(
            self.dialog_parent(),
            "Phonon file not found",
            reason,
            [("locate", "Locate file…"), ("cancel", "Cancel")],
            default="locate",
            escape="cancel",
        )
        if answer != "locate":
            return False
        chosen, _selected_filter = self._deps.get_open_file_name(
            "Locate phonon file",
            "CASTEP phonon files (*.phonon);;All files (*)",
            "locate_phonon_file",
        )
        document = self._context.document()
        if not chosen or document is None or document.results.get(result.id) is not result:
            return False
        try:
            matches = phonon_matches_result(parse_phonon_path(chosen), result)
        except (OSError, ValueError) as exc:
            self._context.show_warning("Phonon analysis unavailable", str(exc))
            return False
        if not matches:
            self._context.show_warning(
                "Phonon analysis unavailable",
                f"This file is from another run; its frequencies differ from the result's:\n{chosen}",
            )
            return False
        record_located_phonon_file(result, Path(chosen), document.project_root)
        self._context.persist_ui_state(
            failure_message="Phonon file was located, but autosave failed."
        )
        return True

    def _analysis_site_context(
        self, result: Result
    ) -> tuple[Structure | None, Structure | None, str | None, str, str]:
        """Return the host, the site's relaxed cell and charge state, and the table's ZPE
        mark and note.

        The analysis window names the principal axes on the relaxed cell's image of the
        site, and marks its numbers as the table marks the row's ``ZPE``. A result with
        no listed site gives no relaxed cell, charge state or mark.
        """

        document = self._context.document()
        if document is None:
            return None, None, None, "", ""
        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        run = run_for_result(document, result)
        job = document.jobs.get(run.job_id) if run is not None and run.job_id else None
        key = self.definition_and_key_for_job(job)[1] if job is not None else None
        candidate = self.candidate_by_key(key) if key else None
        if candidate is None:
            return host, None, None, "", ""
        charge_state = phonon_source_charge_state(candidate)
        ranking = zpe_ranking(document, self.candidates())
        if ranking.results.get(candidate.key) is not result:
            return host, candidate.structure, charge_state, "", ""
        mark = ranking.mark(candidate.key)
        note = ranking.notes(candidate.key)[0] if mark and ranking.notes(candidate.key) else ""
        return host, candidate.structure, charge_state, mark, note

    def analysis_dialog(self, result_id: UUID) -> QuantumPhononAnalysisDialog | None:
        """Return the analysis window open on the result ``result_id``, if any."""

        return self._analysis_dialogs.get(result_id)

    def open_analysis(self, result_id: str) -> None:
        """Open the analysis window of a completed result, or raise the one already open."""

        result = self.phonon_result(result_id)
        if result is None:
            return
        existing = self._analysis_dialogs.get(result.id)
        if existing is not None:
            if existing.isVisible():
                existing.raise_()
                existing.activateWindow()
                return
            self._analysis_dialogs.pop(result.id, None)
            existing.deleteLater()

        try:
            try:
                phonon_path, title = self.phonon_analysis_input(result)
            except ResultFileNotFoundError as exc:
                if not self._locate_phonon_file(result, str(exc)):
                    return
                phonon_path, title = self.phonon_analysis_input(result)
            host, relaxed_site, charge_state, mark, note = self._analysis_site_context(result)
            dialog = QuantumPhononAnalysisDialog(
                phonon_path=str(phonon_path),
                site_label=title,
                result_data=result.data if isinstance(result.data, dict) else {},
                host=host,
                relaxed_site=relaxed_site,
                charge_state=charge_state,
                zpe_mark=mark,
                zpe_note=note,
                parent=self.dialog_parent(),
            )
        except (ValueError, PhononParseError) as exc:
            self._context.show_warning("Phonon analysis unavailable", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self._context.show_warning(
                "Phonon analysis unavailable", f"Could not open the analysis window: {exc}"
            )
            return

        # A closed window is deleted later, by when the result may have a new one.
        dialog.destroyed.connect(
            lambda *_args, opened=result.id, window=dialog: (
                self._analysis_dialogs.pop(opened, None)
                if self._analysis_dialogs.get(opened) is window
                else None
            )
        )
        self._analysis_dialogs[result.id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def close_dialogs(self) -> None:
        """Close every open phonon analysis window."""

        self.close_analysis_dialogs()

    def close_analysis_dialogs(self) -> None:
        """Close every phonon analysis window, those tracked and those parented to the window."""

        try:
            view = self._current_view()
            if view is not None:
                parent = view.window()
            else:
                provider = getattr(self._deps, "dialog_parent", None)
                parent = provider() if callable(provider) else None
        except RuntimeError:
            parent = None
        close_tracked_dialogs(
            self._analysis_dialogs,
            parent,
            QuantumPhononAnalysisDialog,
            delete_later=True,
        )

    # --- submission contract ---
    #
    # normalize=str and the base-default ``is_ready`` (workflow_row_state_is_ready)
    # apply. There is no submission_groups override: the rows submit as one
    # group, and task farming is applied by the shared submit backend.

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Validate the selection before anything is materialized.

        In order:

        - a selection of only ``completed`` rows (their parameters unchanged
          since their run) has nothing to run: one notice says so and how to run
          such a row again (:meth:`nothing_to_run`), instead of the
          backends' generic "No eligible jobs";
        - the active definition's structures and sites must belong to the
          active host (:func:`~mufinder.app.workflow_controllers.base.confirm_active_host`);
          a mismatch the user does not resolve refuses silently;
        - a row whose legacy singlepoint is still active is refused, with an
          explanation naming it, until that job finishes or is cancelled;
        - a ready row an older version configured for DFPT or linear
          response (see :meth:`legacy_phonon_method`) is not refused: a
          one-line notice names it and says it runs as finite displacement,
          and the submission goes ahead. The notice is left out only when the
          row's phonon job already has finite displacement in its written
          ``.param`` (see :meth:`_job_runs_finite_displacement`), so a job an
          older version wrote with another method is always announced.
        """

        if not super().pre_submit_check(keys):
            return False

        active_legacy = self._rows_with_active_legacy_singlepoint(keys)
        if active_legacy:
            listing = "\n".join(f"  - {label} ({status})" for label, status in active_legacy)
            self._context.show_info(
                "Singlepoint still in progress",
                "These rows still have a singlepoint job from an older MuFinder version in progress:\n\n"
                f"{listing}\n\n"
                "Wait for it to finish, or cancel it, before submitting the row. The row then "
                "runs as a single phonon job in a fresh directory.",
            )
            return False

        legacy_methods = self._rows_with_legacy_phonon_method(keys)
        if legacy_methods:
            self._context.show_info(*_legacy_method_notice(legacy_methods))

        for sources, confirm in self._unrelaxed_source_questions(
            self._ready_unrelaxed_transition_states(keys)
        ):
            if not confirm(sources):
                return False

        replacing_geometry_rows = self._rows_replacing_earlier_geometry_results(keys)
        if replacing_geometry_rows and not self._confirm_earlier_geometry_replacement(
            replacing_geometry_rows
        ):
            return False
        return True

    def _rows_replacing_earlier_geometry_results(
        self, keys: list[object]
    ) -> list[PhononSourceCandidate]:
        """Return ready completed rows whose source geometry changed since their completed run."""

        definition = self.active_definition()
        document = self._context.document()
        if definition is None or document is None:
            return []
        candidates = self.candidates()
        by_key = {candidate.key: candidate for candidate in candidates}
        newest_by_job, _standalone = self.newest_results(document)
        states = self._build_states_for(candidates, definition, newest_by_job)
        replacing: list[PhononSourceCandidate] = []
        for key in dict.fromkeys(str(value) for value in keys):
            if not workflow_row_state_is_ready(states, key):
                continue
            job = self.phonon_job_for_key(definition, key)
            if job is None or job.status != JobStatus.COMPLETED:
                continue
            candidate = by_key.get(key)
            if candidate is None:
                continue
            if not self._source_geometry_changed_since_run(
                definition, key, job, candidate=candidate, newest_by_job=newest_by_job
            ):
                continue
            replacing.append(candidate)
        return replacing

    def _confirm_earlier_geometry_replacement(
        self, candidates: Sequence[PhononSourceCandidate]
    ) -> bool:
        """Ask the user before replacing completed phonon results invalidated by a geometry change."""

        names = self.site_names(candidates)
        if len(names) == 1:
            subject = f"{names[0]} has a completed phonon result from an earlier geometry."
            title = "Replace earlier phonon result?"
        else:
            subject = (
                f"{plural(len(names), 'selected site')} have completed phonon results from "
                f"earlier geometries: {', '.join(names)}."
            )
            title = "Replace earlier phonon results?"
        choice = workflow_table_utils.confirm_choice(
            self.dialog_parent(),
            title,
            (
                f"{subject}\n\n"
                "Running again replaces the earlier phonon result and writes the new job into "
                "a fresh folder."
            ),
            choices=(("replace", "Replace and run"), ("cancel", "Cancel")),
            default="cancel",
            escape="cancel",
            destructive=("replace",),
        )
        return choice == "replace"

    def _ready_unrelaxed_transition_states(
        self, keys: list[object]
    ) -> list[UnrelaxedTransitionStateSource]:
        """Return ready unrelaxed transition-state candidates among ``keys``."""

        document = self._context.document()
        definition = self.active_definition()
        candidates = self.candidates()
        by_key = {candidate.key: candidate for candidate in candidates}
        newest_by_job = self.newest_results(document)[0] if document is not None else {}
        states = self._build_states_for(candidates, definition, newest_by_job)
        ready: list[UnrelaxedTransitionStateSource] = []
        for key in dict.fromkeys(str(value) for value in keys):
            if key in states and not workflow_row_state_is_ready(states, key):
                continue
            if key in self._batch_prescreened:
                # A batch of missing Hessians has asked already.
                continue
            candidate = by_key.get(key)
            if isinstance(candidate, UnrelaxedTransitionStateSource):
                ready.append(candidate)
        return ready

    def _unrelaxed_source_questions(
        self, candidates: Sequence[UnrelaxedTransitionStateSource]
    ) -> list[tuple[list[UnrelaxedTransitionStateSource], Callable[..., bool]]]:
        """Pair the unrelaxed candidates and the converged NEB peaks with the question each needs."""

        peaks = [candidate for candidate in candidates if candidate.is_converged_neb_peak]
        others = [candidate for candidate in candidates if not candidate.is_converged_neb_peak]
        questions = (
            (others, self._confirm_unrelaxed_prescreen),
            (peaks, self._confirm_neb_peak_hessian),
        )
        return [(sources, confirm) for sources, confirm in questions if sources]

    def _confirm_neb_peak_hessian(
        self,
        candidates: Sequence[UnrelaxedTransitionStateSource],
        *,
        safe_label: str = "Cancel",
    ) -> bool:
        """Ask before a muon-only Hessian at converged NEB peaks, saying what to check in it.

        Each peak is given with the force tolerance its band converged to, when known.
        ``safe_label`` is :meth:`_confirm_unrelaxed_prescreen`'s.
        """

        names = self.site_names(candidates)
        if len(names) == 1:
            title = "Run muon-only Hessian at NEB peak?"
            tolerance = candidates[0].neb_force_tolerance_eV_per_A
            band = (
                "a converged NEB calculation"
                if tolerance is None
                else f"an NEB calculation converged to a force tolerance of {tolerance:.3g} eV/Å"
            )
            subject = f"{names[0]} is the climbing image of {band}."
            peak, check = "the NEB peak", "Check that the result contains"
        else:
            title = "Run muon-only Hessians at NEB peaks?"
            tolerances = [candidate.neb_force_tolerance_eV_per_A for candidate in candidates]
            listed = ", ".join(
                name if tolerance is None else f"{name} to {tolerance:.3g} eV/Å"
                for name, tolerance in zip(names, tolerances, strict=True)
            )
            given = "" if not any(tolerances) else ", with the force tolerance each band reached"
            subject = (
                f"{plural(len(names), 'selected site')} are climbing images of converged NEB "
                f"calculations{given}: {listed}."
            )
            peak, check = "each NEB peak", "Check that each result contains"
        choice = workflow_table_utils.confirm_choice(
            self.dialog_parent(),
            title,
            (
                f"{subject}\n\n"
                "The muon-only Hessian evaluates the curvature of the potential energy surface "
                f"at {peak} with the host atoms held fixed.\n\n"
                f"{check} one unstable mode corresponding to the reaction coordinate."
            ),
            choices=(("run", "Run Hessian"), ("cancel", safe_label)),
            default="cancel",
            escape="cancel",
        )
        return choice == "run"

    def _confirm_unrelaxed_prescreen(
        self,
        candidates: Sequence[UnrelaxedTransitionStateSource],
        *,
        safe_label: str = "Cancel",
    ) -> bool:
        """Ask the user to confirm running a muon-only pre-screen on an unrelaxed transition state.

        ``safe_label`` names the safe answer, which is the default and Escape:
        ``Cancel`` here, or what leaving the pre-screen out does in a batch
        that goes on without it.
        """

        names = self.site_names(candidates)
        if len(names) == 1:
            subject = f"{names[0]} is an unrelaxed transition state."
        else:
            subject = f"{plural(len(names), 'selected site')} are unrelaxed transition states: {', '.join(names)}."
        choice = workflow_table_utils.confirm_choice(
            self.dialog_parent(),
            "Run unrelaxed transition-state pre-screen?",
            (
                f"{subject}\n\n"
                "Forces on an unrelaxed host structure are non-zero, so a Muon only phonon run "
                "gives an approximate rigid-host curvature estimate rather than a confirmed "
                "stationary saddle point. CASTEP may also refuse the phonon run if residual forces "
                "are too large."
            ),
            choices=(("run", "Run pre-screen"), ("cancel", safe_label)),
            default="cancel",
            escape="cancel",
        )
        return choice == "run"

    def ensure_and_run_muon_hessian(
        self,
        site_key: str,
        *,
        target: Literal["local", "cluster"] = "local",
        default_cluster_name: str | None = None,
    ) -> bool:
        """Add ``site_key`` to Quantum Corrections (if absent), default to Muon only, and submit.

        Intended for 1-click transition-state Hessian launch from Energy Barriers.
        Respects the unrelaxed pre-screen and earlier-geometry replacement
        confirmations and returns ``True`` only when a job is actually dispatched.
        """

        document = self._context.document()
        candidate = self.candidate_by_key(site_key)
        if document is None or candidate is None:
            return False
        listed_keys = {row.key for row in self.listed_rows()}
        added = site_key not in listed_keys
        if added:
            definition = self.ensure_definition([site_key], hold_record=True)
            if definition is None:
                return False
            self.refresh_view()
        else:
            definition = self.active_definition()

        if (
            definition is not None
            and not isinstance(candidate, UnrelaxedTransitionStateSource)
            and self.effective_phonon_scope(definition, site_key, candidate=candidate)
            != PHONON_SCOPE_MUON_ONLY
        ):
            existing_job = self.phonon_job_for_key(definition, site_key)
            if existing_job is not None and existing_job.status == JobStatus.ACTIVE:
                return False
            if (
                existing_job is not None
                and existing_job.status == JobStatus.COMPLETED
                and not self._source_geometry_changed_since_run(
                    definition, site_key, existing_job, candidate=candidate
                )
            ):
                site_name = self.site_names([candidate])[0]
                choice = workflow_table_utils.confirm_choice(
                    self.dialog_parent(),
                    "Replace full-cell phonon result?",
                    (
                        f"{site_name} already has a completed full-cell phonon result.\n\n"
                        "Switching to Muon only and running again replaces the full-cell result "
                        "and writes the new job into a fresh folder."
                    ),
                    choices=(("switch", "Switch and run"), ("cancel", "Cancel")),
                    default="cancel",
                    escape="cancel",
                    destructive=("switch",),
                )
                if choice != "switch":
                    return False
            params, advanced, extras = workflow_row_configuration(definition, site_key)
            store_workflow_row_configuration(
                definition,
                site_key,
                row_settings_payload(
                    params,
                    advanced,
                    {**dict(extras), "phonon_scope": PHONON_SCOPE_MUON_ONLY},
                ),
            )
            self.refresh_view()
            if not added:
                self._context.persist_ui_state(
                    failure_message=f"{self.page_title} configuration was updated, but autosave failed."
                )

        if added:
            self._context.persist_ui_state(
                failure_message=f"Site was added to {self.page_title}, but autosave failed."
            )

        if (
            definition is None
            or self.effective_phonon_scope(definition, site_key, candidate=candidate)
            != PHONON_SCOPE_MUON_ONLY
        ):
            return False

        self.submit([site_key], target=target, default_cluster_name=default_cluster_name)
        return self._last_submit_dispatched

    # --- one source by its key, for a page that drives it from elsewhere ---
    #
    # The Energy Barriers step card submits a hop's missing muon Hessians, and
    # configures, runs, cancels and inspects one Hessian, through these. Each
    # acts as this page's own controls do, through its dialogs, checks and
    # questions, and leaves the row as the page would.

    def missing_hessian_reason(self, key: str) -> str:
        """Why source ``key`` is not a muon Hessian this page is missing, ``""`` when it is.

        Missing means a site the page can run that it neither lists nor binds a
        job for, in any definition (a legacy singlepoint included).
        """

        document = self._context.document()
        if document is None:
            return "no project is open"
        if self.candidate_by_key(key) is None:
            return "no longer a site Quantum Corrections can run"
        if key in {row.key for row in self.listed_rows()}:
            return "already in Quantum Corrections"
        _definition, job, _result = find_phonon_job_for_source_key(document, key)
        if job is not None or any(
            (legacy := self.legacy_singlepoint_job_for_key(definition, key)) is not None
            and legacy.status == JobStatus.ACTIVE
            for definition in self.definitions()
        ):
            # A finished legacy singlepoint is no Hessian: a phonon job may follow it.
            return "already has a Hessian job"
        return ""

    def run_missing_muon_hessians(
        self,
        source_keys: Sequence[str],
        *,
        target: Literal["local", "cluster"],
        recheck: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
    ) -> tuple[MuonHessianSubmission, ...]:
        """Submit a muon-only Hessian for each of ``source_keys`` this page is missing, as one Run.

        One submission to ``target`` through this page's own :meth:`submit`
        (its checks, its submission dialog, ``plan_jobs`` and ``on_accepted``),
        so jobs and folders are made only once it is accepted. A source that is
        not missing (:meth:`missing_hessian_reason`) or that ``recheck`` (the
        caller's own check of a list of sources, returning why each it refuses
        no longer applies) refuses is left out; nothing is ever replaced. An
        unrelaxed transition state is asked about once, with this page's own
        pre-screen or NEB peak question; when other sources go on without it, its
        safe answer leaves it out. Both checks run again at acceptance, with the
        geometry each was planned on, so a source reclassified, given a job or
        relaxed again while the dialogs were open is left out then. Returns
        each source's outcome, in the order given: ``submitted`` once the
        runner took its job (the job is active).
        """

        keys = list(dict.fromkeys(str(key).strip() for key in source_keys if str(key).strip()))
        left_out: dict[str, MuonHessianSubmission] = {}

        def _why_not(batch: Sequence[str]) -> dict[str, str]:
            reasons = {key: reason for key in batch if (reason := self.missing_hessian_reason(key))}
            rest = [key for key in batch if key not in reasons]
            if recheck is not None and rest:
                reasons.update(
                    {key: reason for key, reason in recheck(rest).items() if key in rest and reason}
                )
            return reasons

        refused = _why_not(keys)
        going = [key for key in keys if key not in refused]
        left_out.update(
            {key: MuonHessianSubmission(key, "skipped", reason) for key, reason in refused.items()}
        )
        unrelaxed = [
            candidate
            for key in going
            if isinstance(candidate := self.candidate_by_key(key), UnrelaxedTransitionStateSource)
        ]
        for sources, confirm in self._unrelaxed_source_questions(unrelaxed):
            neb_peak = sources[0].is_converged_neb_peak
            skip = "Skip Hessian" if neb_peak else "Skip pre-screen"
            if not confirm(sources, safe_label=skip if len(going) > len(sources) else "Cancel"):
                reason = "not confirmed" if neb_peak else "not relaxed"
                for candidate in sources:
                    left_out[candidate.key] = MuonHessianSubmission(
                        candidate.key, "skipped", reason
                    )
                going = [key for key in going if key not in left_out]
        dispatched: dict[str, MuonHessianSubmission] = {}
        if going:
            document = self._context.document()
            jobs_before = set(document.jobs) if document is not None else set()
            self._batch_muon_only = frozenset(going)
            self._batch_prescreened = frozenset(candidate.key for candidate in unrelaxed)
            self._batch_recheck = _why_not
            self._batch_left_out = {}
            try:
                self.submit(going, target=target)
            finally:
                at_acceptance = self._batch_left_out
                self._batch_muon_only = frozenset()
                self._batch_prescreened = frozenset()
                self._batch_recheck = None
                self._batch_left_out = {}
            for key in going:
                job = (
                    find_phonon_job_for_source_key(document, key)[1]
                    if document is not None
                    else None
                )
                if key in at_acceptance:
                    dispatched[key] = MuonHessianSubmission(key, "skipped", at_acceptance[key])
                elif job is None or job.id in jobs_before:
                    dispatched[key] = MuonHessianSubmission(key, "refused", "not submitted")
                elif job.status != JobStatus.ACTIVE:
                    # Created on acceptance, but the runner did not take it: a job it
                    # takes is active (submitting) before the submission returns.
                    dispatched[key] = MuonHessianSubmission(key, "refused", "did not start")
                else:
                    dispatched[key] = MuonHessianSubmission(key, "submitted")
        return tuple(left_out.get(key) or dispatched[key] for key in keys)

    def accept_submission(
        self,
        keys: Sequence[object],
        run_again: RunAgainPlan | None,
        jobs: Sequence[Job],
        start_again_ids: Collection[UUID],
        clear_outputs: ClearOutputs,
    ) -> AcceptedJobs | None:
        """Accept as the shared step does; a batch of missing Hessians first checks each again.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.accept_submission`.
        In a batch (:meth:`run_missing_muon_hessians`), a source that is no
        longer missing, that the caller's recheck now refuses, or whose
        geometry changed since its job was planned, does not go ahead and
        nothing is written for it.
        """

        recheck = self._batch_recheck
        if recheck is not None:
            planned_by_job = {job.id: self.planned_job(job.id) for job in jobs}
            job_keys = {
                job.id: planned.key
                if (planned := planned_by_job[job.id]) is not None
                else str(self.key_for_job(job.id) or "")
                for job in jobs
            }
            reasons = recheck([key for key in job_keys.values() if key])
            kept: list[Job] = []
            for job in jobs:
                key = job_keys[job.id]
                planned = planned_by_job[job.id]
                reason = reasons.get(key, "") if key else "no longer missing"
                if not reason and planned is not None and self._planned_geometry_moved(planned):
                    reason = "its geometry changed"
                if reason:
                    self._batch_left_out[key] = reason
                else:
                    kept.append(job)
            if not kept:
                return AcceptedJobs(jobs=[])
            jobs = kept
        return super().accept_submission(keys, run_again, jobs, start_again_ids, clear_outputs)

    def _planned_geometry_moved(self, planned: PlannedJob) -> bool:
        """Whether row ``planned.key`` now describes another source run or geometry than its plan."""

        described = self.describe_rows([planned.key])
        if described is None:
            return True
        spec = next((spec for key, spec, _job in described[2] if key == planned.key), None)
        if spec is None:
            return True
        stamps = ("source_relaxation_run_id", "source_geometry_fingerprint")
        return any(
            spec.provenance.get(name) != planned.spec.provenance.get(name) for name in stamps
        )

    def site_name(self, key: str) -> str:
        """How this page names the site of source ``key`` in its questions, quotes included.

        ``'8g · site 1' (positive muon)``, as :meth:`site_names` gives it; ``'key'``
        for a source the page has no site for.
        """

        candidate = self.candidate_by_key(key)
        return self.site_names([candidate])[0] if candidate is not None else f"'{key}'"

    def hessian_scope(self, key: str, job_id: UUID | None = None) -> str:
        """The Mode this page gives source ``key``'s Hessian: ``Muon only`` or ``Full cell``.

        With ``job_id``, the scope that job runs with, while it is the job the
        page binds for the source; without, the scope the page's listed row
        would run with. ``""`` for neither.
        """

        document = self._context.document()
        if document is None:
            return ""
        if job_id is not None:
            definition, job, _result = find_phonon_job_for_source_key(document, key)
            if job is None or job.id != job_id:
                return ""
            return _phonon_scope_display_label(self._job_phonon_scope(definition, key, job))
        if key not in {row.key for row in self.listed_rows()}:
            return ""
        return _phonon_scope_display_label(
            self.effective_phonon_scope(self.active_definition(), key)
        )

    def shows_row(self, key: str, job_id: UUID | None) -> bool:
        """Whether the page lists row ``key`` holding job ``job_id`` (``None``: holding none)."""

        if key not in {row.key for row in self.listed_rows()}:
            return False
        return [job.id for job in self.jobs_for_keys([key])] == ([job_id] if job_id else [])

    def configure_row(self, key: str, job_id: UUID | None = None) -> bool:
        """Open row ``key``'s ``Configure…`` dialog over the window, as the row's own button does.

        Accepting stores the row's parameters and saves; dismissing changes
        nothing. Returns whether it was accepted; ``False`` for a source the
        page does not list, or whose row holds another job than ``job_id``.
        """

        if not self.shows_row(key, job_id):
            return False
        return self.configure_sources([key])

    def run_row(
        self, key: str, *, target: Literal["local", "cluster"], job_id: UUID | None = None
    ) -> bool:
        """Run row ``key`` on ``target`` as the page's ``Run local`` / ``Run on cluster`` does.

        :meth:`submit` for that row alone, with its checks and questions and
        the submission dialog the target shows. Returns whether anything was
        submitted; ``False`` for a source the page does not list, or whose
        row holds another job than ``job_id``.
        """

        if not self.shows_row(key, job_id):
            return False
        self.submit([key], target=target)
        return self._last_submit_dispatched

    def _row_job_now(self, key: str, job_id: UUID) -> Job | None:
        """Job ``job_id`` while it is still the job the page's row ``key`` shows, else ``None``."""

        document = self._context.document()
        job = document.jobs.get(job_id) if document is not None else None
        if job is None or [item.id for item in self.jobs_for_keys([key])] != [job.id]:
            return None
        return job

    def cancel_row_job(self, key: str, job_id: UUID) -> bool:
        """Cancel job ``job_id`` while row ``key`` shows it and it is queued or running.

        Through the window's cancellation, as the row menu's ``Cancel`` once
        confirmed; the caller confirms. Returns whether cancellation was asked
        for; ``False`` for a job that ended or a row showing another job.
        """

        job = self._row_job_now(key, job_id)
        if job is None or job.status != JobStatus.ACTIVE:
            return False
        self._context.cancel_jobs([job])
        return True

    def inspect_row_failure(self, key: str, job_id: UUID) -> bool:
        """Show why job ``job_id`` of row ``key`` failed, through the row menu's ``Inspect failure``.

        Returns ``False`` without showing anything for a job that has not
        ended, or that the page's row ``key`` does not show.
        """

        job = self._row_job_now(key, job_id)
        if job is None or job.status != JobStatus.ENDED:
            return False
        self._view.inspect_failed_requested.emit([key])
        return True

    def show_row(self, key: str, job_id: UUID | None = None) -> bool:
        """Show this page with the row of job ``job_id`` selected, else row ``key``.

        A job an earlier definition binds shows under its own row (a
        completed result's ``result:<id>``), so it is found by the job. Returns
        whether the page lists the row.
        """

        if job_id is not None:
            row_key = self.key_for_job(job_id)
            if row_key is None:
                # The job has no row on this page: show no other row in its place.
                return False
            key = str(row_key)
        route = self.route
        if route is not None:
            self._deps.show_page(route)
        return self._view.select_rows_for_keys([key])

    def _rows_with_active_legacy_singlepoint(self, keys: list[object]) -> list[tuple[str, str]]:
        """Return ``(label, status)`` for selected rows whose legacy singlepoint is active."""

        definition = self.active_definition()
        if definition is None:
            return []
        rows: list[tuple[str, str]] = []
        for key in [str(value) for value in keys]:
            candidate = self.candidate_by_key(key)
            if candidate is None:
                continue
            job = self.row_job(definition, key)
            if job is not None and job.calc_type == QUANTUM_SINGLEPOINT_CALC_TYPE:
                rows.append((self.source_label(candidate), job_status_word(job)))
        return rows

    def _rows_with_legacy_phonon_method(self, keys: list[object]) -> list[tuple[str, str]]:
        """Return ``(label, CASTEP method)`` for ready rows stored with another phonon
        method whose job is not already written as finite displacement."""

        definition = self.active_definition()
        if definition is None:
            return []
        states = self.build_states()
        rows: list[tuple[str, str]] = []
        for key in [str(value) for value in keys]:
            candidate = self.candidate_by_key(key)
            if (
                candidate is None
                or not workflow_row_state_is_ready(states, key)
                or self._job_runs_finite_displacement(self.phonon_job_for_key(definition, key))
            ):
                continue
            method = self.legacy_phonon_method(definition, key)
            if method is not None:
                rows.append((self.source_label(candidate), method))
        return rows

    def _job_runs_finite_displacement(self, job: Job | None) -> bool:
        """Return whether ``job``'s written ``.param`` already asks for finite displacement.

        ``False`` without a job, without a readable ``.param``, or when it
        names another method (a job an older version wrote).
        """

        if job is None:
            return False
        directory = self._context.job_output_directory(job)
        if directory is None:
            return False
        param_path = directory / f"{self._context.job_seed_name(job)}.param"
        try:
            assignments = parse_param_assignments(
                param_path.read_text(encoding="utf-8"), strict=False
            )
        except (OSError, UnicodeDecodeError, ParamParseError, ValueError):
            return False
        method = assignments.get("phonon_method")
        return method is not None and _legacy_method_value(method) == QUANTUM_PHONON_METHOD

    def _source_geometry_changed_since_run(
        self,
        definition: CalculationDefinition | None,
        key: str,
        job: Job,
        *,
        candidate: PhononSourceCandidate | None | object = _UNSET_CANDIDATE,
        newest_by_job: Mapping[UUID, Result] | None = None,
    ) -> bool:
        """Return whether completed ``job``'s source geometry has moved on since it ran."""

        if job.status != JobStatus.COMPLETED or job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return False
        document = self._context.document()
        resolved_candidate = (
            self._resolve_candidate(key) if candidate is _UNSET_CANDIDATE else candidate
        )
        if document is None or resolved_candidate is None:
            return False
        if newest_by_job is None:
            if self._scoped_newest_by_job is not None:
                newest_by_job = self._scoped_newest_by_job
            else:
                newest_by_job, _standalone = self.newest_results(document)
        result = newest_by_job.get(job.id)
        return (
            phonon_result_source_state(resolved_candidate, definition, job, result)
            is PhononZpeSource.EARLIER
        )

    def _build_states_for(
        self,
        candidates: Sequence[PhononSourceCandidate],
        definition: CalculationDefinition | None,
        newest_by_job: Mapping[UUID, Result] | None,
    ) -> dict[str, RelaxationRunState]:
        """Build row states reusing a pre-resolved candidate list and newest-result index."""

        states: dict[str, RelaxationRunState] = {}
        stale = {
            row.key: row.stale_reason
            for row in self.listed_rows(candidates, definition)
            if row.stale_reason
        }
        document = self._context.document()
        resolved_newest = (
            newest_by_job
            if newest_by_job is not None
            else (self.newest_results(document)[0] if document is not None else {})
        )
        with self._using_candidates(candidates), self._using_newest_results(resolved_newest):
            for candidate in candidates:
                job = self.row_job(definition, candidate.key)
                if job is None:
                    states[candidate.key] = (
                        RelaxationRunState(
                            status=STALE_ROW_STATUS, error_message=stale[candidate.key]
                        )
                        if candidate.key in stale
                        else RelaxationRunState(status="ready")
                    )
                    continue
                edited = self.completed_row_is_edited(definition, candidate.key, job)
                states[candidate.key] = RelaxationRunState(
                    status=EDITED_ROW_STATUS if edited else effective_row_status(job),
                    job_id=job.id,
                    job_label=job.label,
                    error_message=job.error_message,
                )
        return states

    def build_states(self) -> dict[str, RelaxationRunState]:
        """Return each eligible row's state, resolving candidates and results once."""

        return self._build_states_for(self.candidates(), self.active_definition(), None)

    def completed_row_is_edited(
        self, definition: CalculationDefinition | None, key: str, job: Job
    ) -> bool:
        """Return whether completed ``job``'s row ``key`` reads ``edited``; never a singlepoint's."""

        if job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return False
        if super().completed_row_is_edited(definition, key, job):
            return True
        return self._source_geometry_changed_since_run(definition, key, job)

    def _allocate_fresh_seed(
        self,
        definition: CalculationDefinition | None,
        key: str,
        output_root: Path,
        *,
        exclude_current: bool = False,
    ) -> str:
        """Allocate a fresh seed name under ``output_root`` that collides with no existing folder."""

        stored = definition.parameters.get(_SEED_MAPPING, {}) if definition is not None else {}
        seed_name = self.seed_name_for_key(definition, key)
        reserved = self.reserved_names(output_root)
        taken = {
            str(value)
            for other, value in (stored if isinstance(stored, dict) else {}).items()
            if other != key
        }
        if exclude_current:
            taken.add(seed_name)
        return _fresh_seed_name(seed_name, output_root=output_root, taken=taken | reserved)

    def _needs_fresh_seed_directory(
        self,
        definition: CalculationDefinition | None,
        key: str,
        existing: Job,
        spec: JobSpec,
    ) -> bool:
        """Return whether rewriting ``existing`` needs a fresh seed folder to avoid stale ``.check``."""

        if definition is None:
            return False
        recorded_fps = definition.parameters.get(PHONON_SOURCE_FINGERPRINT_MAPPING)
        raw_recorded_fp = recorded_fps.get(key) if isinstance(recorded_fps, Mapping) else None
        recorded_fp = raw_recorded_fp.strip() if isinstance(raw_recorded_fp, str) else ""
        raw_new_fp = spec.provenance.get("source_geometry_fingerprint")
        new_fp = raw_new_fp.strip() if isinstance(raw_new_fp, str) else ""
        if recorded_fp and new_fp and recorded_fp != new_fp:
            return True

        recorded_runs = definition.parameters.get(PHONON_SOURCE_RUN_MAPPING)
        has_recorded_run_entry = isinstance(recorded_runs, Mapping) and key in recorded_runs
        raw_recorded_run = recorded_runs.get(key) if has_recorded_run_entry else None
        recorded_run = raw_recorded_run.strip() if isinstance(raw_recorded_run, str) else None
        raw_new_run = spec.provenance.get("source_relaxation_run_id")
        new_run = raw_new_run.strip() if isinstance(raw_new_run, str) else None
        if recorded_run is not None and recorded_run != new_run:
            return True

        recorded_unrelaxed_map = definition.parameters.get(_PHONON_UNRELAXED_MAPPING)
        has_unrelaxed_entry = (
            isinstance(recorded_unrelaxed_map, Mapping) and key in recorded_unrelaxed_map
        )
        new_unrelaxed = bool(spec.provenance.get("source_unrelaxed_transition_state"))
        if has_unrelaxed_entry and bool(recorded_unrelaxed_map.get(key)) != new_unrelaxed:
            return True
        if has_recorded_run_entry and recorded_run is None and new_run is not None:
            return True

        recorded_scope = self._job_phonon_scope(definition, key, existing)
        new_scope = _normalize_phonon_scope(spec.provenance.get("phonon_scope"))
        if new_scope is not None and recorded_scope != new_scope:
            return True

        return self._source_geometry_changed_since_run(definition, key, existing)

    def _planned_seed(
        self, definition: CalculationDefinition | None, key: str, output_root: Path
    ) -> str:
        """Return the seed a row's new phonon job is planned under, changing nothing.

        The row's seed, unless its directory already exists or another planned
        job took it: then a fresh seed that no directory, other row or planned
        job uses.
        """

        stored = definition.parameters.get(_SEED_MAPPING, {}) if definition is not None else {}
        stored_seed = stored.get(key) if isinstance(stored, dict) else None
        has_saved_seed = isinstance(stored_seed, str) and bool(stored_seed.strip())
        seed_name = self.seed_name_for_key(definition, key)
        reserved = self.reserved_names(output_root)
        taken = {
            str(value)
            for other, value in (stored if isinstance(stored, dict) else {}).items()
            if other != key
        }
        if has_saved_seed:
            validate_job_folder_name(seed_name, allow_suffix_headroom=True)
        elif max(len(seed_name), len(seed_name.encode("utf-8"))) > MAX_JOB_NAME_LENGTH:
            # An unrecorded overlong seed belongs to an existing legacy job (such as a
            # legacy singlepoint); keep its inferred folder untouched and allocate a fresh
            # bounded phonon seed for the new job.
            return _fresh_seed_name(seed_name, output_root=output_root, taken=taken | reserved)
        else:
            validate_job_folder_name(seed_name, allow_suffix_headroom=False)
        if not os.path.lexists(output_root / seed_name) and seed_name not in reserved:
            return seed_name
        return _fresh_seed_name(seed_name, output_root=output_root, taken=taken | reserved)

    def plan_jobs(self, keys: list[object]) -> list[Job]:
        """Return each ready row's phonon job, planning one for a row that has none.

        Nothing changes: a new job is planned under its row's seed, or a fresh
        one when that folder exists, and is labelled with its spec's name. An
        existing job whose source geometry or phonon mode changed moves to a
        fresh seed directory so CASTEP never resumes an incompatible ``.check``.
        """

        try:
            described = self.describe_rows(keys)
        except JobNameTooLongError:
            raise
        except (ValueError, StructureBridgeError):
            return []
        if described is None:
            return []
        definition, output_root, rows = described
        jobs: list[Job] = []
        for key, spec, existing in rows:
            if existing is not None:
                if self._needs_fresh_seed_directory(definition, key, existing, spec):
                    fresh_seed = self._allocate_fresh_seed(
                        definition, key, output_root, exclude_current=True
                    )
                    if existing.id not in self._pre_move_input_paths:
                        self._pre_move_input_paths[existing.id] = super()._job_input_paths(existing)
                    self.plan_move(existing, output_root / fresh_seed)
                self.plan_rewrite(existing, spec)
                jobs.append(existing)
                continue
            jobs.append(
                self.plan_new_job(
                    spec,
                    output_root,
                    key,
                    calc_type=QUANTUM_PHONON_CALC_TYPE,
                    definition=definition,
                    label=spec.name,
                    seed=self._planned_seed(definition, key, output_root),
                )
            )
        return dedupe_jobs(jobs)

    def write_jobs(
        self,
        keys: list[object],
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
    ) -> list[Job]:
        """Create the planned phonon jobs and rewrite the defined ones, of the rows ``going`` names.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.write_jobs`.
        Once every input is written the definition gains the sources of the
        rows going ahead (:meth:`ensure_definition`, which registers one when
        there is none, its "Configured …" record held until the submission is
        accepted), a rewritten job takes its spec's name, seed (when moved),
        source run, geometry fingerprint and mode once it goes ahead
        (:meth:`when_going`), and the seed, provenance and legacy singlepoint
        maps follow for a new job, whose seed is its planned folder's name.
        """

        document = self._context.document()
        str_keys = [str(key) for key in keys]
        described = self.describe_rows(str_keys, also=run_again_ids)
        if document is None or described is None:
            if any(job_id in going for job_id in self._planned):
                raise ValueError("the rows' sources can no longer be read")
            return []
        active, output_root, rows = described
        writes: list[tuple[JobSpec, Path]] = []
        rewritten: list[tuple[str, JobSpec, Job, str, bool]] = []
        adopted: list[tuple[PlannedJob, JobSpec]] = []
        jobs: list[Job] = []
        going_keys: list[str] = []
        for key, spec, existing in rows:
            if existing is not None:
                if existing.id not in going:
                    continue
                jobs.append(existing)
                going_keys.append(key)
                current_seed = self.seed_name_for_key(active, key)
                planned_move = self.planned_folder(existing.id)
                if planned_move is not None:
                    seed_name = planned_move.name
                    target_folder = planned_move
                    moving = True
                elif self._needs_fresh_seed_directory(active, key, existing, spec):
                    seed_name = self._allocate_fresh_seed(
                        active, key, output_root, exclude_current=True
                    )
                    target_folder = output_root / seed_name
                    moving = True
                else:
                    seed_name = current_seed
                    target_folder = output_root / seed_name
                    moving = False
                rewrite = (
                    existing.status == JobStatus.DEFINED or existing.id in run_again_ids or moving
                )
                if rewrite and self.job_may_write_folder(existing, target_folder):
                    writes.append((replace(spec, name=seed_name), output_root))
                    rewritten.append((key, spec, existing, seed_name, moving))
                continue
            planned = self.planned_for_key(key)
            if planned is None or planned.job.id not in going:
                continue
            writes.append((planned.spec, output_root))
            adopted.append((planned, spec))
            jobs.append(planned.job)
            going_keys.append(key)
        if not jobs:
            return []
        self.write_inputs(writes)
        definition = self.ensure_definition(going_keys, hold_record=True)
        if definition is None:
            raise ValueError("the rows' sources are no longer eligible")
        phonon_mapping = _definition_mapping(definition, PHONON_JOB_MAPPING)
        seed_mapping = _definition_mapping(definition, _SEED_MAPPING)
        source_runs = _definition_mapping(definition, PHONON_SOURCE_RUN_MAPPING)
        source_fingerprints = _definition_mapping(definition, PHONON_SOURCE_FINGERPRINT_MAPPING)
        phonon_scopes = _definition_mapping(definition, _PHONON_SCOPE_MAPPING)
        source_unrelaxed = _definition_mapping(definition, _PHONON_UNRELAXED_MAPPING)
        # Load-bearing: ``phonon_job_for_key`` falls back to reading
        # ``job_ids_by_label``, so keep the phonon mapping aliased there.
        definition.parameters["job_ids_by_label"] = phonon_mapping
        for key, spec, existing, seed_name, moving in rewritten:
            self.when_going(existing, partial(setattr, existing, "label", spec.name))
            self.when_going(
                existing,
                partial(source_runs.__setitem__, key, spec.provenance["source_relaxation_run_id"]),
            )
            self.when_going(
                existing,
                partial(
                    source_fingerprints.__setitem__,
                    key,
                    spec.provenance["source_geometry_fingerprint"],
                ),
            )
            self.when_going(
                existing,
                partial(phonon_scopes.__setitem__, key, spec.provenance["phonon_scope"]),
            )
            self.when_going(
                existing,
                partial(
                    source_unrelaxed.__setitem__,
                    key,
                    bool(spec.provenance.get("source_unrelaxed_transition_state")),
                ),
            )
            if moving:
                original_seed = self.seed_name_for_key(definition, key)
                if (
                    seed_name != original_seed
                    and self.legacy_singlepoint_job_for_key(definition, key) is not None
                ):
                    legacy_seeds = _definition_mapping(definition, QUANTUM_SINGLEPOINT_SEED_MAPPING)
                    self.when_going(existing, partial(legacy_seeds.setdefault, key, original_seed))
                self.when_going(existing, partial(seed_mapping.__setitem__, key, seed_name))
                self.when_going(existing, partial(setattr, existing, "remote_directory", None))
        for planned, spec in adopted:
            row_seed = self.seed_name_for_key(definition, planned.key)
            if (
                planned.folder.name != row_seed
                and self.legacy_singlepoint_job_for_key(definition, planned.key) is not None
            ):
                # The legacy singlepoint keeps the folder the row's seed named.
                legacy_seeds = _definition_mapping(definition, QUANTUM_SINGLEPOINT_SEED_MAPPING)
                legacy_seeds.setdefault(planned.key, row_seed)
            seed_mapping[planned.key] = planned.folder.name
            source_runs[planned.key] = spec.provenance["source_relaxation_run_id"]
            source_fingerprints[planned.key] = spec.provenance["source_geometry_fingerprint"]
            phonon_scopes[planned.key] = spec.provenance["phonon_scope"]
            source_unrelaxed[planned.key] = bool(
                spec.provenance.get("source_unrelaxed_transition_state")
            )
            phonon_mapping[planned.key] = str(self.adopt_planned(planned).id)
        jobs = dedupe_jobs(jobs)
        if jobs:
            self.refresh_view()
        return jobs

    def materialize(self, keys: list[object], *, save: bool = True) -> list[Job]:
        """Create the rows' phonon jobs now and save when ``save`` is true.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.materialize`.
        """

        jobs = super().materialize(keys, save=save)
        if save:
            self.save_materialized(
                jobs,
                failure_message="Quantum Corrections jobs were generated, but autosave failed.",
            )
        return jobs

    def row_job_config(
        self, definition: CalculationDefinition | None, key: str
    ) -> QuantumPhononJobConfig | None:
        """Return the phonon job config row ``key`` builds from its settings, if it builds."""

        candidate = self._resolve_candidate(key)
        if candidate is None:
            return None
        try:
            structure = structure_to_spec(candidate.structure)
        except StructureBridgeError:
            return None
        _params, _advanced, extras = workflow_row_configuration(definition, key)
        values = self.runtime_configuration(definition, key)
        try:
            overrides = build_workflow_settings_template(values)
        except ValueError:
            return None
        scope = self.effective_phonon_scope(definition, key, candidate=candidate)
        is_unrelaxed = isinstance(candidate, UnrelaxedTransitionStateSource)
        fingerprint = phonon_source_geometry_fingerprint(candidate)
        return QuantumPhononJobConfig(
            source=QuantumPhononSource(
                label=self.source_label(candidate),
                structure=structure,
                source_site_id=candidate.site.id,
                source_relaxation_run_id=None if is_unrelaxed else candidate.run.id,
                source_relaxation_job_id=None if is_unrelaxed else candidate.job.id,
                charge_state=phonon_source_charge_state(candidate),
                total_energy_eV=candidate.total_energy_eV,
                provenance={
                    "source_geometry_fingerprint": fingerprint,
                    "source_unrelaxed_transition_state": is_unrelaxed,
                },
            ),
            num_farms=num_farms_from_extras(extras),
            scope=scope,
            cell_overrides=overrides.cell,
            param_overrides=overrides.param,
        )

    # --- result contract ---

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Fail a quantum-phonon job whose ``.phonon`` is missing or unusable.

        Reads the carrier: ``phonon_missing`` for an absent file, and
        ``phonon_error`` for a file that does not parse or fails the ZPE / Gamma /
        witness computation during collection. Surfaces CASTEP residual-force
        refusals clearly when CASTEP aborts before writing ``.phonon``. A legacy
        singlepoint job is accepted.
        """

        if job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return None
        if artifacts.phonon_missing:
            seed_name = self._context.job_seed_name(job)
            error_text = (parsed.error_message or "").strip()
            residual_diagnosis = format_phonon_residual_force_failure(
                error_text, seed_name=seed_name
            )
            if residual_diagnosis is not None:
                return residual_diagnosis
            if error_text:
                return (
                    f"Expected CASTEP phonon output was not found: {seed_name}.phonon "
                    f"(CASTEP reported: {error_text})"
                )
            return f"Expected CASTEP phonon output was not found: {seed_name}.phonon"
        if artifacts.phonon_error is not None:
            return f"Failed to parse CASTEP phonon output: {artifacts.phonon_error}"
        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute the phonon/ZPE payload for a completed quantum-phonon job.

        A legacy quantum-*singlepoint* job, which an older project may still be
        running, contributes nothing (an empty
        :class:`~mufinder.app.workflow_controllers.base.ControllerResult`, a strict
        no-op): its result is the base payload only.

        For a quantum-*phonon* job, :meth:`validate_artifacts` has already
        verified the ``.phonon`` file exists and that the full ZPE / Gamma /
        witness computation succeeds (failing the job on any
        :class:`~mufinder.science.quantum_phonons.PhononParseError`). The file is
        parsed **once** on the runner worker thread and carried on
        ``artifacts.phonon``; this controller derives the ZPE / eigenvalue /
        witness payload from the carried calculation with no second disk read. The
        ``.phonon`` file itself is **not** contributed to ``output_files``: the
        call site already passes ``_output_files_for_job(job)``.
        """

        if job.calc_type != QUANTUM_PHONON_CALC_TYPE:
            return ControllerResult()

        phonon = artifacts.phonon
        if phonon is None:
            return ControllerResult()
        phonon_path = artifacts.phonon_path
        if phonon_path is None:
            output_dir = self._context.job_output_directory(job)
            seed_name = self._context.job_seed_name(job)
            phonon_path = None if output_dir is None else output_dir / f"{seed_name}.phonon"

        definition, key = self.definition_and_key_for_job(job)
        phonon_scope = self._job_phonon_scope(definition, key, job)
        zpe = muon_zpe(phonon)
        source_provenance = self._input_source_provenance(job)
        payload: dict[str, object] = {
            **source_provenance,
            "phonon_scope": phonon_scope,
            PHONON_FILE_KEY: (
                stored_result_file(phonon_path, self._context.document().project_root)
                if phonon_path is not None
                else ""
            ),
            "gamma_only": len(phonon.qpoints) == 1 and phonon.qpoints[0].is_gamma,
            "phonon_mode_eigenvalues_cm": [
                float(value) for value in phonon.gamma_point().frequencies_cm
            ],
            "muon_zpe_total_eV": zpe.total_eV,
            "muon_zpe_modes": [
                {
                    "mode_index": mode.mode_index,
                    "frequency_cm": mode.frequency_cm,
                    "participation": mode.participation,
                    "zpe_eV": mode.zpe_eV,
                    "width_A": mode.width_A,
                }
                for mode in zpe.modes
            ],
            "w1_entanglement_witness": (
                None if phonon_scope == PHONON_SCOPE_MUON_ONLY else w1_entanglement_witness(phonon)
            ),
            "w1_definition": W1_DEFINITION,
        }
        if parsed.unconstrained_muon_force_eV_per_A is not None and math.isfinite(
            parsed.unconstrained_muon_force_eV_per_A
        ):
            payload["unconstrained_muon_force_eV_per_A"] = float(
                parsed.unconstrained_muon_force_eV_per_A
            )
        if zpe.warnings:
            payload["phonon_warnings"] = list(zpe.warnings)
        # The muon-mass check is also raised to the run's warnings so it reaches the
        # jobs dashboard, not only the durable payload: a run CASTEP performed with
        # the default hydrogen mass produces plausible-looking numbers that are
        # roughly a factor of three off, and nothing downstream can repair them.
        mass_warning = muon_mass_warning(phonon)
        warnings = [] if mass_warning is None else [mass_warning]
        return ControllerResult(payload=payload, warnings=warnings)

    def _input_source_provenance(self, job: Job) -> dict[str, object]:
        """Resolve input-time source provenance, geometry fingerprint and force metadata for ``job``.

        When ``phonon_source_run_ids_by_label`` records the exact relaxation run
        that seeded ``job``'s inputs, reads provenance strictly from that
        recorded run (omitting everything if that run is gone rather than
        attributing the result to a replacement relaxation). When
        ``phonon_source_unrelaxed_by_label`` marks an unrelaxed transition-state
        pre-screen, records ``source_relaxation_run_id: None``,
        ``source_unrelaxed_transition_state: True``, and the recorded geometry
        fingerprint, and marks one that is the site's converged NEB peak
        (:data:`SOURCE_CONVERGED_NEB_PEAK_KEY`). Without a recorded run, records
        provenance from the live candidate only when timestamps prove it seeded
        ``job`` (:data:`PhononZpeSource.CURRENT`).
        """

        document = self._context.document()
        definition, key = self.definition_and_key_for_job(job)
        if document is None or definition is None or key is None:
            return {}

        source_fps = definition.parameters.get(PHONON_SOURCE_FINGERPRINT_MAPPING)
        raw_fp = source_fps.get(key) if isinstance(source_fps, Mapping) else None
        recorded_fp = raw_fp.strip() if isinstance(raw_fp, str) and raw_fp.strip() else None

        source_unrelaxed = definition.parameters.get(_PHONON_UNRELAXED_MAPPING)
        if isinstance(source_unrelaxed, Mapping) and bool(source_unrelaxed.get(key)):
            provenance: dict[str, object] = {
                "source_relaxation_run_id": None,
                "source_unrelaxed_transition_state": True,
            }
            if recorded_fp is not None:
                provenance["source_geometry_fingerprint"] = recorded_fp
            site_id, charge_state = _stored_or_live_unrelaxed_identity(
                document, definition, key, self.candidate_by_key(key)
            )
            if site_id is not None:
                provenance["source_site_id"] = site_id
            if charge_state is not None:
                provenance["charge_state"] = charge_state
            site = document.sites.get(UUID(site_id)) if site_id is not None else None
            if (
                site is not None
                and recorded_fp is not None
                and is_converged_neb_peak(site, charge_state, recorded_fp)
            ):
                provenance[SOURCE_CONVERGED_NEB_PEAK_KEY] = True
                tolerance = neb_peak_force_tolerance(site, charge_state, recorded_fp)
                if tolerance is not None:
                    # The muon force is judged against what the band converged to.
                    provenance["geom_force_tol_eV_per_A"] = tolerance
            return provenance

        source_runs = definition.parameters.get(PHONON_SOURCE_RUN_MAPPING)
        raw_run_id = source_runs.get(key) if isinstance(source_runs, Mapping) else None
        if isinstance(raw_run_id, str) and raw_run_id.strip():
            run_id_text = raw_run_id.strip()
            try:
                source_run = document.runs.get(UUID(run_id_text))
            except ValueError:
                return {}
            if source_run is None:
                # Recorded source run was deleted: never attribute to a replacement relaxation.
                return {}
            provenance = {
                "source_relaxation_run_id": run_id_text,
                "source_unrelaxed_transition_state": False,
            }
            source_job = (
                document.jobs.get(source_run.job_id) if source_run.job_id is not None else None
            )
            if source_run.job_id is not None:
                provenance["source_relaxation_job_id"] = str(source_run.job_id)
            charge_state = charge_state_for_job(source_job)
            if charge_state is not None:
                provenance["charge_state"] = charge_state
            source_site_id = _proven_site_id_for_run(document, definition, key, source_run)
            if source_site_id is not None:
                provenance["source_site_id"] = source_site_id
            if recorded_fp is not None:
                provenance["source_geometry_fingerprint"] = recorded_fp
            elif (fp := _fingerprint_for_run(document, source_run)) is not None:
                provenance["source_geometry_fingerprint"] = fp
            provenance.update(_relaxation_force_provenance(document, source_run))
            return provenance

        candidate = self.candidate_by_key(key)
        if (
            candidate is not None
            and not isinstance(candidate, UnrelaxedTransitionStateSource)
            and phonon_zpe_source_state(candidate, job, None) is PhononZpeSource.CURRENT
        ):
            provenance = {
                "source_site_id": str(candidate.site.id),
                "source_relaxation_run_id": str(candidate.run.id),
                "source_relaxation_job_id": str(candidate.job.id),
                "source_unrelaxed_transition_state": False,
                "source_geometry_fingerprint": phonon_source_geometry_fingerprint(candidate),
            }
            charge_state = charge_state_for_job(candidate.job)
            if charge_state is not None:
                provenance["charge_state"] = charge_state
            provenance.update(_relaxation_force_provenance(document, candidate.run))
            return provenance
        return {}

    # --- view contract ---

    def refresh_view(self) -> None:
        """Rebuild the table: one row per listed site, with its result's columns.

        Unlike the row-table widgets, which build rows from
        ``set_runtime_states``, the quantum widget takes pre-built
        :class:`~mufinder.app.quantum_corrections_widget.QuantumSourceRow` lists, so
        the row building lives here.
        """

        document = self._context.document()
        self._close_analysis_of_removed_results()
        view = self._current_view()
        if view is None:
            return
        if document is None:
            view.set_sources([])
            return

        source_rows: list[QuantumSourceRow] = []
        listed_job_ids: set[UUID] = set()
        listed_result_ids: set[UUID] = set()
        candidates = self.candidates()
        definition = self.active_definition()
        newest_by_job, standalone_results = self.newest_results(document)
        with self._using_candidates(candidates), self._using_newest_results(newest_by_job):
            quantum_states = self._build_states_for(candidates, definition, newest_by_job)
            ranking = zpe_ranking(document, candidates)
            relative_energies = quantum_source_relative_energies(candidates)
            for listed in self.listed_rows(candidates, definition):
                candidate = listed.candidate
                _params, _advanced, extras = workflow_row_configuration(definition, listed.key)
                configured = workflow_row_configuration_exists(definition, listed.key)
                if candidate is None:
                    # A chosen site that is no longer an eligible relaxed site, before it ran.
                    stored_scope = _normalize_phonon_scope(extras.get("phonon_scope"))
                    source_rows.append(
                        QuantumSourceRow(
                            key=listed.key,
                            label=listed.name,
                            charge_state=listed.charge_label,
                            relative_energy=NO_VALUE_TEXT,
                            displacements="",
                            source_job="",
                            num_farms_display=str(num_farms_from_extras(extras)),
                            status=listed.stale_reason,
                            configured=configured,
                            stale=True,
                            removable=True,
                            leaves_catalogue=listed.leaves_catalogue,
                            has_job=False,
                            mode=_phonon_scope_display_label(
                                stored_scope or PHONON_SCOPE_FULL_CELL
                            ),
                        )
                    )
                    continue
                state = quantum_states.get(candidate.key)
                phonon_job = self.phonon_job_for_key(definition, candidate.key)
                row_job = phonon_job or self.legacy_singlepoint_job_for_key(
                    definition, candidate.key
                )
                is_unrelaxed = isinstance(candidate, UnrelaxedTransitionStateSource)
                is_ts = is_unrelaxed or phonon_source_is_transition_state(candidate)
                scope = self.effective_phonon_scope(definition, candidate.key, candidate=candidate)
                displacements = (
                    "3 (muon only)"
                    if scope == PHONON_SCOPE_MUON_ONLY
                    else str(3 * len(candidate.structure.species))
                )
                row = QuantumSourceRow(
                    key=candidate.key,
                    label=listed.name,
                    charge_state=listed.charge_label,
                    relative_energy=_format_three_decimals(
                        relative_energies.get(candidate.key), signed=True
                    ),
                    displacements=displacements,
                    source_job="" if is_unrelaxed else candidate.job.label,
                    num_farms_display=str(num_farms_from_extras(extras)),
                    # A chosen site that went stale shows why as its status.
                    status=listed.stale_reason or getattr(state, "status", "ready") or "ready",
                    configured=configured,
                    stale=bool(listed.stale_reason),
                    removable=True,
                    leaves_catalogue=listed.leaves_catalogue,
                    has_job=row_job is not None,
                    mode=_phonon_scope_display_label(scope),
                    is_transition_state=is_ts,
                )
                result = ranking.results.get(candidate.key)
                if result is not None:
                    listed_result_ids.add(result.id)
                    result_cells = _result_cells(result)
                    result_data = result.data if isinstance(result.data, Mapping) else {}
                    zpe_mark = ranking.mark(candidate.key)
                    row_notes: list[str] = list(ranking.notes(candidate.key))
                    hessian_text = ""
                    hessian_warning = False
                    if is_ts:
                        result_is_unrelaxed = _result_was_unrelaxed(
                            result_data,
                            live_is_unrelaxed=is_unrelaxed,
                            zpe_mark=zpe_mark,
                        )
                        force_override, tol_override = (
                            _live_candidate_force_fallback(document, candidate, result_data)
                            if not result_is_unrelaxed and zpe_mark == ""
                            else (None, None)
                        )
                        verdict = evaluate_hessian_saddle_verdict(
                            result_data,
                            is_unrelaxed=result_is_unrelaxed,
                            unconstrained_muon_force_eV_per_A=force_override,
                            force_tolerance_eV_per_A=tol_override,
                        )
                        hessian_text, hessian_warning = _format_hessian_verdict(
                            verdict, zpe_mark=zpe_mark
                        )
                        result_cells["warnings"] = _transition_state_warnings(
                            result_cells["warnings"], verdict
                        )
                        if verdict.detail and verdict.detail not in row_notes:
                            row_notes.append(verdict.detail)
                    if row.status == EDITED_ROW_STATUS:
                        params_edited = phonon_job is not None and super().completed_row_is_edited(
                            definition, candidate.key, phonon_job
                        )
                        if params_edited:
                            row_notes.append(EDITED_ROW_NOTE)
                        else:
                            row_notes.append(GEOMETRY_CHANGED_ROW_NOTE)
                    row = replace(
                        row,
                        corrected_energy=_format_three_decimals(
                            ranking.corrected_eV(candidate.key), signed=True
                        ),
                        zpe_mark=zpe_mark,
                        notes=tuple(row_notes),
                        hessian=hessian_text,
                        hessian_warning=hessian_warning,
                        **result_cells,
                    )
                source_rows.append(row)
                if phonon_job is not None:
                    listed_job_ids.add(phonon_job.id)
        names = site_record_names(document, candidates)
        records = stopping_sites_by_key(document)
        orphan_rows = self._rows_without_a_site(
            document,
            newest_by_job,
            standalone_results,
            listed_job_ids,
            listed_result_ids,
            {candidate.key for candidate in candidates},
            names,
            records,
        )
        view.set_sources(source_rows + orphan_rows)

    def _close_analysis_of_removed_results(self) -> None:
        """Close each open analysis window whose result is no longer in the project.

        Running an edited row again, or removing a row with its job and result,
        removes its result; its window would otherwise go on showing it as current.
        """

        document = self._context.document()
        for result_id, dialog in list(self._analysis_dialogs.items()):
            if document is not None and result_id in document.results:
                continue
            self._analysis_dialogs.pop(result_id, None)
            dialog.close()
            dialog.deleteLater()

    def _rows_without_a_site(
        self,
        document: ProjectDocument,
        newest_by_job: Mapping[UUID, Result],
        standalone_results: Sequence[Result],
        listed_job_ids: set[UUID],
        listed_result_ids: set[UUID],
        eligible_keys: set[str],
        names: Mapping[str, str],
        records: Mapping[str, StoppingSite],
    ) -> list[QuantumSourceRow]:
        """Return read-only rows for completed phonon results and surviving orphan jobs.

        Each keeps its numbers, its analysis window and full removal under
        ``result:<id>`` (or ``job:<id>`` for a surviving legacy singlepoint
        whose phonon sibling was removed); it has no energy to rank, so it takes
        no part in ``Δ(E + ZPE)``. A phonon job that is running again or was
        reset no longer stands behind its result, and the Job Dashboard shows
        it, so it gets no row.
        """

        rows: list[tuple[tuple[object, ...], QuantumSourceRow]] = []
        covered_def_keys: set[tuple[UUID, str]] = set()
        for job_id, result in newest_by_job.items():
            if job_id in listed_job_ids or result.id in listed_result_ids:
                continue
            job = document.jobs.get(job_id)
            if job is not None and job.status != JobStatus.COMPLETED:
                continue
            bound_def, bound_key = (
                self.definition_and_key_for_job(job) if job is not None else (None, None)
            )
            clears_binding = False
            if bound_def is not None and bound_key and job is not None:
                if self.phonon_job_for_key(bound_def, bound_key) is job:
                    covered_def_keys.add((bound_def.id, bound_key))
                removed_ids = {
                    job.id,
                    *(c.id for c in self.orphan_companion_jobs_for_key(bound_def, bound_key, job)),
                }
                clears_binding = not any(
                    bound_job.id not in removed_ids
                    for bound_job in self.removal_jobs_for_key(bound_def, bound_key)
                )
            label = orphan_result_site_label(
                document,
                result,
                job,
                names,
                records=records,
                bound_def=bound_def,
                bound_key=bound_key,
                fallback=self.orphan_result_fallback_label,
            )
            charge_label = orphan_result_charge_label(
                document,
                result,
                records=records,
                bound_def=bound_def,
                bound_key=bound_key,
                fallback=NO_VALUE_TEXT,
            )
            leaves_catalogue = bool(
                clears_binding
                and bound_def is not None
                and bound_key
                and bound_key in keys_leaving_catalogue(document, bound_def, [bound_key])
            )
            orphan_data = result.data if isinstance(result.data, Mapping) else {}
            orphan_scope = phonon_scope_from_result_data(orphan_data)
            orphan_is_ts = bool(
                orphan_data.get("source_unrelaxed_transition_state")
                or orphan_data.get("unrelaxed_estimate")
                or (
                    bound_key
                    and bound_key in records
                    and records[bound_key].origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
                )
            )
            orphan_cells = _result_cells(result)
            orphan_notes = [ORPHAN_ROW_NOTE]
            orphan_hessian = ""
            orphan_hessian_warning = False
            if orphan_is_ts:
                verdict = evaluate_hessian_saddle_verdict(orphan_data)
                orphan_hessian, orphan_hessian_warning = _format_hessian_verdict(verdict)
                orphan_cells["warnings"] = _transition_state_warnings(
                    orphan_cells["warnings"], verdict
                )
                if verdict.detail:
                    orphan_notes.insert(0, verdict.detail)
            row = QuantumSourceRow(
                key=result_row_key(result.id),
                label=label,
                charge_state=charge_label,
                relative_energy=NO_VALUE_TEXT,
                displacements="",
                source_job="",
                num_farms_display=NO_VALUE_TEXT,
                status="completed",
                notes=tuple(orphan_notes),
                read_only=True,
                removable=True,
                leaves_catalogue=leaves_catalogue,
                has_job=job is not None,
                mode=_phonon_scope_display_label(orphan_scope),
                hessian=orphan_hessian,
                hessian_warning=orphan_hessian_warning,
                is_transition_state=orphan_is_ts,
                **orphan_cells,
            )
            rows.append(((job is None, natural_sort_key(label), str(result.id)), row))
        for result in standalone_results:
            if result.id in listed_result_ids:
                continue
            label = orphan_result_site_label(
                document,
                result,
                None,
                names,
                records=records,
                fallback=self.orphan_result_fallback_label,
            )
            charge_label = orphan_result_charge_label(
                document,
                result,
                records=records,
                fallback=NO_VALUE_TEXT,
            )
            orphan_data = result.data if isinstance(result.data, Mapping) else {}
            orphan_scope = phonon_scope_from_result_data(orphan_data)
            orphan_is_ts = bool(
                orphan_data.get("source_unrelaxed_transition_state")
                or orphan_data.get("unrelaxed_estimate")
            )
            orphan_cells = _result_cells(result)
            orphan_notes = [ORPHAN_ROW_NOTE]
            orphan_hessian = ""
            orphan_hessian_warning = False
            if orphan_is_ts:
                verdict = evaluate_hessian_saddle_verdict(orphan_data)
                orphan_hessian, orphan_hessian_warning = _format_hessian_verdict(verdict)
                orphan_cells["warnings"] = _transition_state_warnings(
                    orphan_cells["warnings"], verdict
                )
                if verdict.detail:
                    orphan_notes.insert(0, verdict.detail)
            row = QuantumSourceRow(
                key=result_row_key(result.id),
                label=label,
                charge_state=charge_label,
                relative_energy=NO_VALUE_TEXT,
                displacements="",
                source_job="",
                num_farms_display=NO_VALUE_TEXT,
                status="completed",
                notes=tuple(orphan_notes),
                read_only=True,
                removable=True,
                leaves_catalogue=False,
                has_job=False,
                mode=_phonon_scope_display_label(orphan_scope),
                hessian=orphan_hessian,
                hessian_warning=orphan_hessian_warning,
                is_transition_state=orphan_is_ts,
                **orphan_cells,
            )
            rows.append(((True, natural_sort_key(label), str(result.id)), row))
        seen_orphan_jobs: set[UUID] = set()
        for definition in self.definitions():
            for bound_key in relaxed_site_job_keys(document, definition):
                if bound_key in eligible_keys or (definition.id, bound_key) in covered_def_keys:
                    continue
                orphan_job = self.phonon_job_for_key(
                    definition, bound_key
                ) or self.legacy_singlepoint_job_for_key(definition, bound_key)
                if (
                    orphan_job is None
                    or orphan_job.id in listed_job_ids
                    or orphan_job.id in seen_orphan_jobs
                ):
                    continue
                seen_orphan_jobs.add(orphan_job.id)
                label = orphan_result_site_label(
                    document,
                    None,
                    orphan_job,
                    names,
                    records=records,
                    bound_def=definition,
                    bound_key=bound_key,
                    fallback=self.orphan_result_fallback_label,
                )
                charge_label = orphan_result_charge_label(
                    document,
                    None,
                    records=records,
                    bound_def=definition,
                    bound_key=bound_key,
                    fallback=NO_VALUE_TEXT,
                )
                leaves_catalogue = bound_key in keys_leaving_catalogue(
                    document, definition, [bound_key]
                )
                row = QuantumSourceRow(
                    key=job_row_key(orphan_job.id),
                    label=label,
                    charge_state=charge_label,
                    relative_energy=NO_VALUE_TEXT,
                    displacements="",
                    source_job="",
                    num_farms_display=NO_VALUE_TEXT,
                    status=job_status_word(orphan_job),
                    notes=(ORPHAN_ROW_NOTE,),
                    read_only=True,
                    removable=True,
                    leaves_catalogue=leaves_catalogue,
                    has_job=True,
                    mode=_phonon_scope_display_label(
                        self._job_phonon_scope(definition, bound_key, orphan_job)
                    ),
                )
                rows.append(((False, natural_sort_key(label), str(orphan_job.id)), row))
        return [row for _order, row in sorted(rows, key=lambda pair: pair[0])]


def _stored_or_live_unrelaxed_identity(
    document: ProjectDocument,
    definition: CalculationDefinition,
    key: str,
    candidate: PhononSourceCandidate | None,
) -> tuple[str | None, str | None]:
    """Return ``(site_id, charge_state)`` for an unrelaxed transition-state pre-screen row."""

    site_id: str | None = None
    charge_state: str | None = None
    config = definition.parameters.get("configuration")
    sources = config.get("sources") if isinstance(config, Mapping) else None
    if isinstance(sources, list):
        for entry in sources:
            if not isinstance(entry, Mapping):
                continue
            entry_key = str(entry.get("key") or entry.get("site_id") or "").strip()
            if entry_key != key:
                continue
            raw_site = entry.get("site_id")
            if isinstance(raw_site, str) and raw_site.strip():
                site_id = raw_site.strip()
            raw_charge = entry.get("charge_state")
            if isinstance(raw_charge, str) and raw_charge.strip():
                charge_state = raw_charge.strip()
            break
    if candidate is not None:
        if site_id is None:
            site_id = str(candidate.site.id)
        if charge_state is None:
            charge_state = phonon_source_charge_state(candidate)
    if site_id is None:
        raw_prefix = key.partition(":")[0]
        try:
            parsed_site_id = UUID(raw_prefix)
        except ValueError:
            parsed_site_id = None
        if parsed_site_id is not None and parsed_site_id in document.sites:
            site_id = str(parsed_site_id)
    return site_id, charge_state


def _fingerprint_for_run(document: ProjectDocument, source_run: CalculationRun) -> str | None:
    """Return the geometry fingerprint of ``source_run``'s first derived structure, if present."""

    if source_run.result_id is None:
        return None
    result = document.results.get(source_run.result_id)
    if result is None:
        return None
    for struct_id in result.derived_structure_ids:
        structure = document.structures.get(struct_id)
        if structure is not None:
            return structure_geometry_fingerprint(structure)
    return None


def _relaxation_force_provenance(
    document: ProjectDocument, source_run: CalculationRun
) -> dict[str, object]:
    """Copy ``unconstrained_muon_force_eV_per_A`` and ``geom_force_tol_eV_per_A`` from ``source_run``."""

    if source_run.result_id is None:
        return {}
    relax_result = document.results.get(source_run.result_id)
    if relax_result is None or not isinstance(relax_result.data, Mapping):
        return {}
    provenance: dict[str, object] = {}
    force = parse_numeric(relax_result.data.get("unconstrained_muon_force_eV_per_A"))
    if force is not None and math.isfinite(force):
        provenance["unconstrained_muon_force_eV_per_A"] = float(force)
    tol = parse_numeric(relax_result.data.get("geom_force_tol_eV_per_A"))
    if tol is not None and math.isfinite(tol) and tol > 0.0:
        provenance["geom_force_tol_eV_per_A"] = float(tol)
    return provenance


def _live_candidate_force_fallback(
    document: ProjectDocument,
    candidate: PhononSourceCandidate,
    phonon_data: Mapping[str, object],
) -> tuple[float | None, float | None]:
    """Return relaxation ``(force, tol)`` fallbacks when absent on a current phonon payload."""

    if isinstance(candidate, UnrelaxedTransitionStateSource):
        return None, None
    relax_prov = _relaxation_force_provenance(document, candidate.run)
    phonon_force = parse_numeric(phonon_data.get("unconstrained_muon_force_eV_per_A"))
    force_override = (
        float(relax_prov["unconstrained_muon_force_eV_per_A"])
        if (phonon_force is None or not math.isfinite(phonon_force))
        and "unconstrained_muon_force_eV_per_A" in relax_prov
        else None
    )
    phonon_tol = parse_numeric(phonon_data.get("geom_force_tol_eV_per_A"))
    tol_override = (
        float(relax_prov["geom_force_tol_eV_per_A"])
        if (phonon_tol is None or not math.isfinite(phonon_tol) or phonon_tol <= 0.0)
        and "geom_force_tol_eV_per_A" in relax_prov
        else None
    )
    return force_override, tol_override


def _proven_site_id_for_run(
    document: ProjectDocument,
    definition: CalculationDefinition,
    key: str,
    source_run: CalculationRun,
) -> str | None:
    """Return the site id proven to belong to ``source_run`` for row ``key``, else ``None``."""

    run_id_text = str(source_run.id)
    config = definition.parameters.get("configuration")
    sources = config.get("sources") if isinstance(config, Mapping) else None
    if isinstance(sources, list):
        for entry in sources:
            if not isinstance(entry, Mapping):
                continue
            entry_key = str(entry.get("key") or entry.get("site_id") or "").strip()
            entry_run = str(entry.get("source_relaxation_run_id") or "").strip()
            if entry_key == key and entry_run == run_id_text:
                raw_site = entry.get("site_id")
                if isinstance(raw_site, str) and raw_site.strip():
                    return raw_site.strip()
    for site in document.sites.values():
        if site.relaxation_run_id == source_run.id:
            return str(site.id)
    raw_prefix = key.partition(":")[0]
    try:
        parsed_site_id = UUID(raw_prefix)
    except ValueError:
        return None
    if parsed_site_id in document.sites:
        return str(parsed_site_id)
    return None


def _definition_mapping(definition: CalculationDefinition, name: str) -> dict[str, object]:
    """Return ``definition``'s ``name`` mapping, replacing a missing or malformed one."""

    mapping = definition.parameters.setdefault(name, {})
    if not isinstance(mapping, dict):
        mapping = {}
        definition.parameters[name] = mapping
    return mapping


def _agreed(values: Sequence[object], *, default: object) -> object:
    """Return the value every entry of ``values`` shares, else ``default``."""

    if values and all(value == values[0] for value in values):
        return values[0]
    return default


__all__ = [
    "QuantumConfigureRequest",
    "QuantumCorrectionsController",
    "QuantumCorrectionsDeps",
]
