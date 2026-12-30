"""Energy-barriers (NEB & transition-state) workflow controller.

Owns the Energy Barriers page, which is built around the hop:

- **Hops.** Generates symmetry-distinct hops between two equilibrium stopping
  sites chosen via the ``Site catalogue`` (``accepted_kinds="stopping_sites"``)
  from the ``Add hops`` dialog, links optional transition-state saddles per hop
  in definition ``row_settings`` extras (preserved when the physical hop is
  generated again), evaluates comparable classical and Ito *et al.*
  (*Phys. Rev. B* **108**, 224301 (2023)) ZPE-corrected barriers via
  :func:`evaluate_path_barriers`, materialises TS-seeded or ``Auto (IDPP)``
  ``POSITIONS_FRAC_INTERMEDIATE`` via :func:`seeded_intermediate_structure`,
  snapshots seed provenance onto NEB jobs and results on submission so later
  live edits never relabel completed bands, and promotes strict interior NEB
  peaks via :func:`promote_neb_peak_to_transition_state`.
- **Step card.** Builds the current hop's card from its projection
  (:func:`~mufinder.app.workflow_controllers.energy_barrier_card.hop_card_model`)
  and carries out its actions (:meth:`EnergyBarriersController.run_card_action`).
- **Choose transition state.** While that dialog is open, populates
  :class:`TransitionStateExplorerWidget` with symmetry-distinct candidate
  transition-state loci (and optional UEP field) for the hop it shows, and
  lists saved transition-state :class:`~mufinder.domain.models.StoppingSite`
  records with their constrained relaxation status, comparable ``ΔE``,
  pre-constraint ``|F_μ|``, Gamma-point Hessian saddle verdict, and muon ZPE.
  Wires explorer actions to :func:`create_transition_state_site`,
  :func:`nudge_transition_state_off_ridge`, :func:`set_stopping_site_kind`,
  :meth:`MuonRelaxationController.stage_transition_state`,
  :meth:`QuantumCorrectionsController.ensure_and_run_muon_hessian`,
  :class:`QuantumPhononAnalysisDialog`, and the ``Site catalogue``.
- **Lazily created view.** The energy-barriers view is created only when its
  route is first opened, while the controller is registered at startup so
  completed NEB jobs dispatch through it regardless.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
from pathlib import Path
import threading
import time
from typing import Any, Literal, Protocol
from uuid import UUID

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_io.schema import KeywordSpec
from mufinder.castep_io.ts_parser import (
    TransitionStateImage,
    TransitionStateParseError,
    parse_transition_state_file,
)
from mufinder.castep_io.cell_parser import parse_cell_file
from mufinder.castep_io.types import AtomicPosition, PositionBlock, ValueWithUnit
from mufinder.domain.charge_states import (
    POSITIVE_MUON_CHARGE_STATE,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.magnetic_properties import has_nonzero_spins
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    SITE_KIND_TRANSITION_STATE,
    SITE_KINDS_BY_CHARGE_PROPERTY,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    Result,
    StoppingSite,
    Structure,
    site_transition_state_charges,
)
from mufinder.domain.text import listed, natural_sort_key, plural
from mufinder.domain.workflows import (
    UEP_SOURCE_CALC_TYPE,
)
from mufinder.persistence.codec import uuid_or_none
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.energy_barriers import (
    EnergyBarrierError,
    MagneticCounterpart,
    TransitionStateCandidate,
    TransitionStateDiscovery,
    band_distances_ang,
    cell_host_drift,
    discover_transition_state_candidates,
    drift_free_muon_host_fractional,
    hop_cartesian_vector,
    imaginary_mode_tangent_angle_deg,
    nearest_symmetry_image,
    prepare_transition_state_structures,
    seeded_intermediate_structure,
    unwrapped_hop_endpoints,
    uep_registered,
)
from mufinder.science.lattice import lattice_matrix, nearest_image_delta, wrap_fractional
from mufinder.science.spin_symmetry import (
    SpinSymmetry,
    SpinSymmetryPolicy,
    spin_policy_for_charge_state,
)
from mufinder.science.muon_distortion import MuonDistortionError
from mufinder.science.quantum_phonons import (
    PhononCalculation,
    PhononParseError,
    parse_phonon_path,
    select_muon_modes,
    structure_from_phonon_calculation,
)
from mufinder.science.site_generation import lattice_cart_to_frac, lattice_frac_to_cart
from mufinder.science.uep import UepError, UepField, load_uep_source
from mufinder.services.definition_mappings import (
    ensure_job_mapping,
    remove_generated_sources,
    remove_source_keys_from_definition,
)
from mufinder.services.perf_trace import PerfTrace
from mufinder.services.energy_barrier_hops import (
    HopSaddles,
    NEB_SEED_PROVENANCE_MAPPING,
    transition_state_catalogue_matches,
    transition_states_held_by_active_nebs,
    SADDLE_LINK_FIELDS,
    EnergyBarrierHopProjection,
    SavedTransitionStateReadout,
    completed_energy_barrier_bands_by_key,
    energy_barrier_band_hop_name,
    energy_barrier_band_saddle,
    energy_barrier_band_seed_provenance,
    energy_barrier_hop_projection,
    energy_barrier_job_seed_provenance,
    energy_barrier_path_charge_state,
    energy_barrier_saddle_link_fields,
    endpoint_rerun_reasons,
    hops_linking_transition_state,
    hops_through_site,
    resolve_energy_barrier_saddle_link,
    saved_transition_state_actions,
    saved_transition_state_readout,
    band_has_strict_interior_peak,
    energy_barrier_hop_row_state,
    energy_barrier_row_farms,
)
from mufinder.services.energy_barrier_names import (
    charged_label,
    energy_barrier_hop_names,
    energy_barrier_pair_names,
    more_than_one_charge_state,
)
from mufinder.services.generation_runs import staged_charge_states_by_site
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.job_monitoring import OwnerDisposition, job_status_word
from mufinder.services.job_paths import JobInputOwners
from mufinder.services.hessian_wording import pre_screen_warns
from mufinder.services.muon_hessians import (
    MuonHessianLine,
    MuonHessianSubmission,
)
from mufinder.services.project_service import ProjectDocument
from mufinder.services.result_files import (
    BAND_FILE_KEY,
    PHONON_FILE_KEY,
    ResultFileNotFoundError,
    resolve_result_file,
    stored_result_file,
)
from mufinder.services.site_relaxations import (
    integer_supercell_matrix,
    relaxation_row_differences,
)
from mufinder.services.quantum_results import (
    NEAR_ZERO_FREQUENCY_CM,
    PHONON_SCOPE_MUON_ONLY,
    WARNING_MARK,
    HessianSaddleVerdict,
    HessianVerdictKind,
)
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    BarrierEvaluation,
    relaxation_held_muon_by_symmetry,
    EnergyBarrierCompletedNebCandidate,
    EnergyBarrierNebCandidate,
    EnergyBarrierSourceCandidate,
    PathBarrierSummary,
    PhononSourceCandidate,
    PhononZpeSource,
    QuantumSourceCandidate,
    UnrelaxedTransitionStateSource,
    charge_state_for_job,
    charge_state_label_for_job,
    compare_relaxation_comparability,
    eligible_energy_barrier_endpoint_candidates,
    eligible_energy_barrier_source_candidates,
    energy_barrier_form_state,
    energy_barrier_generated_sources,
    energy_barrier_max_path_length_text,
    energy_barrier_neb_source_candidates,
    energy_barrier_neb_sources_by_job_id,
    energy_barrier_path_preview_structure,
    energy_barrier_hop_copies,
    energy_barrier_hop_symmetry,
    energy_barrier_magnetic_counterparts,
    energy_barrier_source_site_labels,
    energy_barrier_source_stale_reason,
    eligible_phonon_source_candidates,
    enumerate_energy_barrier_source_candidates,
    evaluate_path_barriers,
    evaluate_transition_state_hessian,
    find_phonon_job_for_source_key,
    float_from_source,
    fractional_triplet_from_source,
    hop_charge_state_problem,
    keep_stored_path_keys,
    invalid_hop_explanation,
    energy_barrier_neb_path_source_for_result,
    is_add_hops_reason,
    energy_barrier_stored_hops,
    judge_stored_hops,
    mark_invalid_hops,
    remove_stored_hops,
    stored_hop_charge_state,
    muon_relaxation_rows_by_job,
    neb_barrier_energies,
    newest_phonon_results,
    phonon_source_candidate_by_key,
    phonon_source_geometry_fingerprint,
    phonon_source_is_transition_state,
    quantum_source_candidate_by_key,
    quantum_source_relative_energies,
    selected_energy_barrier_endpoint_keys,
    serialize_energy_barrier_neb_sources,
    serialize_energy_barrier_source_candidates,
    source_relaxation_parameter_values,
    strict_interior_neb_peak,
    uuid_from_source,
)
from mufinder.services.stopping_sites import (
    STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON,
    SiteSelectionRequest,
    observed_relaxation_settings,
    relaxation_input_files_found,
    create_transition_state_site,
    nudge_transition_state_off_ridge,
    preview_stopping_site_kind_change,
    promote_neb_peak_to_transition_state,
    reconcile_stopping_sites,
    relaxed_site_selection_reason,
    set_stopping_site_kind,
    site_record_names,
    site_relaxed_with_text,
    site_usage,
    stopping_site_by_key,
    stopping_sites,
    transition_state_metadata_for_charge,
)
from mufinder.services.site_reclassification import (
    site_reclassification_impact,
    site_reclassification_offer,
)
from mufinder.services.tabular_export import export_provenance
from mufinder.services.uep_grouping import uep_source_structure_id
from mufinder.workflow import StructureBridgeError, structure_to_spec
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    TRANSITION_STATE_SEARCH_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    NudgedElasticBandJobConfig,
    NudgedElasticBandSource,
    expand_nudged_elastic_band_jobs,
    merge_serialized_sources,
    replace_serialized_sources_for_pair,
    strip_legacy_energy_barrier_params,
)
from mufinder.workflow.types import JobSpec

from mufinder.app import muon_sites_dialog, workflow_table_utils
from mufinder.app.adapter_common import (
    build_workflow_settings_template,
    coerce_supercell_matrix,
    project_convergence_parameter_values,
)
from mufinder.app.energy_barriers_dialogs import (
    COUNTERPART_FINAL,
    COUNTERPART_INITIAL,
    CounterpartNote,
)
from mufinder.app.energy_barriers_hop_card import HopCardModel
from mufinder.app.energy_barriers_widget import (
    METHOD_DIRECT,
    METHOD_NEB,
    EnergyBarrierEndpointRow,
    EnergyBarrierPreviewImageRow,
    EnergyBarriersWidget,
    EnergyBarrierSourceRow,
    HopCopies,
)
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.transition_state_explorer_widget import (
    CatalogueSiteNote,
    ExplorerHopOption,
    SavedTransitionStateRow,
    TransitionStateSavePayload,
)
from mufinder.app.workflow_config_codecs import (
    batch_row_payload,
    num_farms_from_extras,
    row_settings_payload,
    store_workflow_row_configuration,
    workflow_row_configuration,
    workflow_row_configuration_exists,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    WorkflowControllerContext,
    confirm_active_host,
    dedupe_jobs,
)
from mufinder.app.workflow_controllers.completed_row_edits import CompletedRowEditsController
from mufinder.app.workflow_controllers.energy_barrier_card import (
    HELD_BY_RUNNING_NEB_TOOLTIP,
    catalogue_site_note,
    HESSIAN_LINE_ROLES,
    HESSIAN_ROW_ACTIONS,
    hessian_action_id,
    farm_count_label,
    RELAXATION_ROW_ACTIONS,
    StagedDefaults,
    hessian_batch_status,
    hessian_card_actions,
    hessian_card_lines,
    hessian_is_pre_screen,
    hessian_role_word,
    hessian_verdict_wording,
    hop_card_model,
    missing_hessian_lines,
    relaxation_card_actions,
    relaxation_status_text,
)
from mufinder.app.workflow_controllers.labelled_rows import removed_row_keys
from mufinder.app.workflow_dialogs import (
    NudgedElasticBandConfigDialog,
    SourceConfigureRequest,
    SourceConfigureResult,
    included_rows_text,
    run_source_configure_dialog,
)
from mufinder.app.workflow_parameters import (
    build_workflow_parameter_surface,
    drop_explicit_conflicts,
    merge_species_options,
    shared_parameter_values,
    with_parameter_defaults,
    without_unset_optional_bools,
    workflow_basic_parameter_names,
)
from mufinder.app.workflow_submission import (
    ACTIVE_WORKFLOW_ROW_STATUSES,
    WorkflowSubmissionPlan,
    effective_row_status,
    workflow_row_state_is_configurable,
)
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT, format_energy_mev

# The NEB dialog's default rows after the shared ones: the two NEB settings that
# are routinely changed. The dialog adds the task-farm row below them. The other
# NEB keywords stay behind Add Parameter, and climbing image is locked on (see the
# dialog's locked_values): a barrier calculation needs the top image driven onto
# the saddle, so it is not user-editable here.
_KEYWORD_NAMES = workflow_basic_parameter_names(
    "tssearch_max_path_points",
    "tssearch_force_tol",
)
# A value stored for one of these stays in the dialog as an added row, including
# one the dialog would not keep by itself (Normed off) or that differs between
# the selected paths.
_ADD_PARAMETER_NEB_KEYWORDS = (
    "tssearch_neb_spring_constant",
    "tssearch_neb_tangent_mode",
    "tssearch_neb_method",
    "tssearch_neb_max_iter",
    "tssearch_neb_normed",
)
# Default NEB image count (TSSEARCH_MAX_PATH_POINTS, intermediate images only).
# Odd, as climbing-image NEB requires. 11 gives a finer band than the CASTEP minimum: a smoother barrier
# path and a lower residual force at the climbing image (7 images left a
# ~0.08 eV/Ang plateau just above the force tol).
_DEFAULT_IMAGES = 11
# Editable NEB force-convergence tolerance (TSSEARCH_FORCE_TOL). The default
# mirrors CASTEP's own (0.05 eV/Ang via GEOM_FORCE_TOL); it is exposed so a
# stubborn band whose barrier has converged but whose max force component
# plateaus above 0.05 can be loosened. The keyword's canonical unit is H/BOHR;
# it is surfaced in eV/Ang, the unit the .castep output reports.
_FORCE_TOL_UNIT = "eV/ang"
_DEFAULT_FORCE_TOL = ValueWithUnit(0.05, _FORCE_TOL_UNIT)
_PATH_SYMMETRY_NOTE_CACHE_SIZE = 64
_CACHE_MAX_SIZE = 64
_DEFAULT_RIDGE_NUDGE_STEP_ANG = 0.10
#: What Add hops says when the two sites have no symmetry-distinct hop to add.
NO_HOPS_FOUND_TITLE = "No hops found"
NO_HOPS_FOUND_TEXT = (
    "No symmetry-distinct hop between these sites could be generated. If Max length is "
    "set, raise it or leave it blank for Auto."
)
#: What ``Choose transition state`` says of a hop whose endpoint was reclassified.
STALE_HOP_CHOOSER_TEXT = (
    "This hop is stale: one of its sites was reclassified as a transition state. A hop needs "
    "a stopping site at each end, so no transition state is offered for it."
)
#: The confirmation of ``Reclassify site as transition state…``: its title and accept button.
RECLASSIFY_SITE_TITLE = "Reclassify site as transition state"
RECLASSIFY_SITE_ACCEPT_TEXT = "Reclassify as transition state"
#: Card notes just worked out by show_path, for the Hessian the hop has now.
_NOTES_FRESH = object()
_SADDLE_EXTRA_KEYS = SADDLE_LINK_FIELDS
_AUTO_IDPP_LABEL = "Auto (IDPP)"


def path_symmetry_note_text(symmetry: SpinSymmetry) -> str:
    """Say which operations hops use, for the Add hops dialog."""

    if symmetry.lowers_crystal_symmetry:
        relation = ", lower than the crystal symmetry"
    elif symmetry.policy is not SpinSymmetryPolicy.CRYSTAL:
        relation = ", the same as the crystal symmetry"
    else:
        relation = ""
    return f"Hops use {symmetry.label}{relation}."


#: What a magnetic counterpart is, under every counterpart note's positions.
MAGNETIC_COUNTERPART_TOOLTIP = (
    "A magnetic counterpart is crystallographically the same site, but the host's "
    "spins around it differ, so it is not a copy of the relaxed site."
)


#: The host properties that decide which operations relate muon positions.
_HOST_SYMMETRY_PROPERTIES = (
    "atomic_spins",
    "initial_magnetic_moments",
    "magnetic_structure",
    "propagation_vector",
)


def _host_symmetry_signature(host: Structure | None) -> str:
    """What a result computed from ``host``'s symmetry depends on, edited in place or not."""

    if host is None:
        return ""
    return repr(
        (
            host.id,
            host.lattice_vectors,
            host.species,
            host.fractional_positions,
            *(host.properties.get(name) for name in _HOST_SYMMETRY_PROPERTIES),
        )
    )


#: How many counterpart positions a counterpart line names before "and N more".
COUNTERPART_POSITIONS_SHOWN = 3


def _short_fractional(values: Sequence[float]) -> str:
    """``(0, 0.5, 0.25)``: up to three decimals, trailing zeros dropped, 1 as 0."""

    parts = []
    for value in values:
        rounded = round(float(value), 3)
        text = "0" if rounded in (0.0, 1.0) else f"{rounded:.3f}".rstrip("0").rstrip(".")
        parts.append(text)
    return f"({', '.join(parts)})"


def magnetic_counterpart_note(
    site_name: str, counterparts: Sequence[MagneticCounterpart], endpoint: str = COUNTERPART_INITIAL
) -> CounterpartNote | None:
    """Say that ``site_name``, the ``endpoint`` site, has magnetic counterparts not in the
    catalogue, or ``None``.

    The line names each counterpart's host-cell fractional position, up to
    :data:`COUNTERPART_POSITIONS_SHOWN` and then how many more; the tooltip gives
    every one with its supercell position and distance, and the accessible
    description the whole note.
    """

    missing = [counterpart for counterpart in counterparts if not counterpart.in_catalogue]
    if not missing:
        return None
    positions = [_short_fractional(counterpart.host_position) for counterpart in missing]
    # A position never breaks across lines in the wrapped note.
    unbroken = [position.replace(" ", "\N{NO-BREAK SPACE}") for position in positions]
    if len(missing) == 1:
        text = (
            f"{site_name} has 1 magnetic counterpart at {unbroken[0]} that is not in the "
            "site catalogue. Relax a muon there to list hops between them."
        )
    else:
        shown = unbroken[:COUNTERPART_POSITIONS_SHOWN]
        more = len(unbroken) - len(shown)
        listed = (
            f"{', '.join(shown)} and {more} more"
            if more
            else f"{', '.join(shown[:-1])} and {shown[-1]}"
        )
        text = (
            f"{site_name} has {len(missing)} magnetic counterparts, at {listed}, that are "
            "not in the site catalogue. Relax a muon at each to list hops to them."
        )
    lines = [MAGNETIC_COUNTERPART_TOOLTIP]
    for counterpart, position in zip(missing, positions, strict=True):
        image = ", ".join(f"{value:.3f}" for value in counterpart.position)
        lines.append(
            f"Host-cell fractional position {position}; in the site's supercell "
            f"({image}), {counterpart.distance_ang:.2f} Å from the site."
        )
    description = " ".join([text, *lines])
    return CounterpartNote(
        text=text, tooltip="\n".join(lines), endpoint=endpoint, description=description
    )


def _staged_defaults(
    own: Mapping[str, object],
    endpoint: Mapping[str, object] | None,
    files_found: tuple[bool, bool],
) -> StagedDefaults:
    """The settings a staged row takes from the project's defaults because the initial
    endpoint's file that gives them was not found: from what the row holds (``own``),
    what the endpoint's inputs give and which of its ``.param`` and ``.cell`` were found.

    A file that was found but leaves a setting out (no basis precision, say) is
    not reported: CASTEP's own default is then what the endpoint ran with too.
    """

    given = {**(endpoint or {}), **own}
    groups = {
        "cut_off_energy": (("cut_off_energy",), "param"),
        "basis_precision": (("basis_precision",), "param"),
        "kpoints": (("kpoint_mp_grid", "kpoint_mp_spacing"), "cell"),
    }
    missing = tuple(
        kind for kind, found in zip(("param", "cell"), files_found, strict=True) if not found
    )
    return StagedDefaults(
        settings=tuple(
            setting
            for setting, (names, kind) in groups.items()
            if kind in missing and not any(name in given for name in names)
        ),
        missing_files=missing,
    )


class SaddleRelaxationOwner(Protocol):
    """What Energy Barriers asks of ``Muon Sites > Relaxations`` for a transition state's relaxation.

    :class:`~mufinder.app.workflow_controllers.muon_relaxation.MuonRelaxationController`
    provides it. Each method acts on one row, by its key, through the page's own
    dialogs, checks and confirmations.
    """

    def stage_transition_state_row(
        self,
        site: object,
        *,
        charge_state: str,
        supercell_matrix: object = None,
        parameter_values: Mapping[str, object] | None = None,
    ) -> str | None: ...

    def configure_row(self, key: str) -> bool: ...

    def run_row(self, key: str, *, target: Literal["local", "cluster"]) -> bool: ...

    def remove_row(self, key: str, *, note: str = "") -> bool: ...

    def cancel_row_job(self, key: str, job_id: UUID) -> bool: ...

    def inspect_row_failure(self, key: str, job_id: UUID) -> bool: ...

    def show_row(self, key: str) -> bool: ...

    def row_site(self, key: str) -> UUID | None: ...

    def row_run_settings(self, key: str) -> dict[str, object] | None: ...


class MuonHessianOwner(Protocol):
    """What Energy Barriers asks of ``Quantum Corrections`` for a hop's muon Hessians.

    :class:`~mufinder.app.workflow_controllers.quantum_corrections.QuantumCorrectionsController`
    provides it. Each method acts on its sources by key, through the page's own
    submission, dialogs, checks and confirmations.
    """

    def run_missing_muon_hessians(
        self,
        source_keys: Sequence[str],
        *,
        target: Literal["local", "cluster"],
        recheck: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
    ) -> tuple[MuonHessianSubmission, ...]: ...

    def shows_row(self, key: str, job_id: UUID | None) -> bool: ...

    def hessian_scope(self, key: str, job_id: UUID | None = None) -> str: ...

    def configure_row(self, key: str, job_id: UUID | None = None) -> bool: ...

    def run_row(
        self, key: str, *, target: Literal["local", "cluster"], job_id: UUID | None = None
    ) -> bool: ...

    def cancel_row_job(self, key: str, job_id: UUID) -> bool: ...

    def inspect_row_failure(self, key: str, job_id: UUID) -> bool: ...

    def show_row(self, key: str, job_id: UUID | None = None) -> bool: ...

    def site_name(self, key: str) -> str: ...

    def ensure_and_run_muon_hessian(
        self, site_key: str, *, target: Literal["local", "cluster"]
    ) -> bool: ...


#: Where the keyboard focus goes on a Hessian line after each of its actions, by verb.
#: How many other hops a Hessian's cancel question names before it counts the rest.
_HOPS_NAMED = 3

_HESSIAN_NEXT_FOCUS: dict[str, tuple[str, ...]] = {
    "configure": ("run_local", "configure"),
    "run_local": ("cancel", "run_local"),
    "run_cluster": ("cancel", "run_cluster"),
    "cancel": ("inspect", "cancel"),
    "inspect": ("inspect",),
}

#: The step card's Relaxation-line actions, carried out through Muon Sites.
_RELAXATION_CARD_ACTIONS = frozenset(
    {"stage_relaxation", "show_relaxation", *RELAXATION_ROW_ACTIONS}
)
#: The Relaxation-line actions on the row the Muon Sites page lists under its key.
_RELAXATION_PAGE_ROW_ACTIONS = frozenset(
    {
        "configure_relaxation",
        "run_relaxation_local",
        "run_relaxation_cluster",
        "remove_relaxation",
        "show_relaxation",
    }
)
#: Where the keyboard focus goes on the Relaxation line after each of its actions.
_RELAXATION_NEXT_FOCUS: dict[str, tuple[str, ...]] = {
    "stage_relaxation": ("configure_relaxation", "run_relaxation_local"),
    "configure_relaxation": ("run_relaxation_local", "configure_relaxation"),
    "run_relaxation_local": ("cancel_relaxation", "run_relaxation_local"),
    "run_relaxation_cluster": ("cancel_relaxation", "run_relaxation_cluster"),
    "remove_relaxation": ("stage_relaxation",),
    "cancel_relaxation": ("inspect_relaxation", "run_relaxation_local", "cancel_relaxation"),
    "inspect_relaxation": ("inspect_relaxation", "configure_relaxation"),
}


@dataclass(frozen=True)
class EnergyBarriersDeps:
    """The window-side and cross-controller handles Energy Barriers needs.

    The host-mismatch handlers ask whether to switch the active host (shared with
    every host-guarded workflow), ``show_warning`` reports a rejected input and
    ``dialog_parent`` parents dialogs. Cross-workflow hand-offs wire directly to
    :class:`MuonRelaxationController`, :class:`QuantumCorrectionsController`, and
    :class:`SiteCatalogueController` without adding handlers to ``MainWindow``;
    ``saddle_relaxations`` is the Muon Sites relaxation page that owns a
    transition state's relaxation (:class:`SaddleRelaxationOwner`), and
    ``muon_hessians`` the Quantum Corrections page that owns every site's muon
    Hessian (:class:`MuonHessianOwner`).
    """

    handle_structure_host_mismatch: Callable[[object], bool]
    handle_site_host_mismatch: Callable[[object], bool]
    show_warning: Callable[[str, str], None]
    dialog_parent: Callable[[], QWidget | None]
    show_page: Callable[[str], bool] = lambda _route: False
    saddle_relaxations: SaddleRelaxationOwner | None = None
    muon_hessians: MuonHessianOwner | None = None
    open_phonon_analysis: Callable[[str], None] | None = None
    open_site_catalogue: Callable[[object], None] | None = None
    refresh_site_consumers: Callable[[bool], None] = lambda _reclassified: None
    has_cluster_profiles: Callable[[], bool] = lambda: False


_TS_DISCOVERY_POLL_INTERVAL_MS = 25


@dataclass(frozen=True, slots=True)
class _UepSourceSpec:
    """Cheap filesystem metadata locating the active host's UEP source without parsing it."""

    sig: tuple[object, ...]
    den_path: Path
    castep_path: Path
    cell_path: Path | None
    #: The cell of the structure the UEP source job ran on.
    source_lattice: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class _ExplorerHopDiscoverySpec:
    """Inputs needed to discover transition-state candidate loci for one hop on demand."""

    hop_key: str
    cache_key: tuple[object, ...]
    host: Structure
    reactant: Structure
    product: Structure
    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    charge_state: str | None
    uep_spec: _UepSourceSpec | None = None
    uep_field: UepField | None = None
    needs_uep_load: bool = False

    @property
    def uep_sig(self) -> object:
        return self.uep_spec.sig if self.uep_spec is not None else None


@dataclass(frozen=True, slots=True)
class _TsDiscoveryRequest:
    generation: int
    spec: _ExplorerHopDiscoverySpec


@dataclass(frozen=True, slots=True)
class _TsDiscoveryResult:
    generation: int
    hop_key: str
    cache_key: tuple[object, ...]
    #: The hop's candidates and symmetry; ``None`` when discovery failed.
    discovery: TransitionStateDiscovery | None = None
    uep_sig: object = None
    uep_field: UepField | None = None
    uep_loaded: bool = False
    #: Why discovery failed; ``""`` when ``discovery`` is its answer.
    failure: str = ""


class _TsDiscoveryMailbox:
    """Thread-safe queue handing off-thread TS discovery results back to the GUI thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: deque[_TsDiscoveryResult] = deque()

    def put(self, result: _TsDiscoveryResult) -> None:
        with self._lock:
            self._items.append(result)

    def drain(self) -> list[_TsDiscoveryResult]:
        with self._lock:
            items = list(self._items)
            self._items.clear()
            return items


#: Why the UEP is not offered for a hop, as the explorer's tooltips say it.
UEP_MUONIUM_REASON = "UEP applies to a positive muon only."
UEP_UNREGISTERED_REASON = "The UEP source does not match this supercell."


def uep_closed_reason(
    spec: _UepSourceSpec | None,
    charge_state: str | None,
    hop_lattice: Sequence[Sequence[float]] | None,
) -> str:
    """Why the UEP is not offered for a hop; ``""`` when it is, or when there is none.

    The UEP is the potential a bare positive muon sees in the frozen host, read in the
    hop's cell only when that cell is a supercell of the source's cell. The one gate
    for every use of it in the explorer: card readout, snap, profile and discovery.
    """

    if spec is None:
        return ""
    if canonical_charge_state(charge_state) != POSITIVE_MUON_CHARGE_STATE:
        return UEP_MUONIUM_REASON
    if not spec.source_lattice or hop_lattice is None:
        return UEP_UNREGISTERED_REASON
    if not uep_registered(spec.source_lattice, hop_lattice):
        return UEP_UNREGISTERED_REASON
    return ""


def _uep_source_lattice(cell_path: Path | None, source: Structure) -> tuple[tuple[float, ...], ...]:
    """The cell the UEP source job ran on: its own ``.cell``, which holds any supercell
    the row asked for, else the structure it was configured on."""

    lattice: Sequence[Sequence[float]] = source.lattice_vectors
    if cell_path is not None:
        try:
            lattice = parse_cell_file(cell_path, geometry_only=True).lattice_vectors
        except (OSError, ValueError):
            pass
    return tuple(tuple(float(v) for v in row) for row in lattice)


def _uep_cell_mtime(cell_path: Path | None) -> int | None:
    """When the UEP source's ``.cell`` last changed, so a new one is read again."""

    try:
        return cell_path.stat().st_mtime_ns if cell_path is not None else None
    except OSError:
        return None


def _load_uep_field_from_spec(spec: _UepSourceSpec) -> UepField | None:
    """Parse the active host's UEP density file and build a :class:`UepField`."""

    try:
        source = load_uep_source(
            den_fmt_path=spec.den_path,
            castep_path=spec.castep_path,
            cell_path=spec.cell_path,
        )
        return UepField(source)
    except (OSError, UepError, ValueError):
        return None


def _ts_discovery_worker_entry(
    request: _TsDiscoveryRequest,
    mailbox: _TsDiscoveryMailbox,
) -> None:
    spec = request.spec
    uep_field = spec.uep_field
    uep_loaded = False
    discovery: TransitionStateDiscovery | None = None
    failure = ""
    try:
        if spec.needs_uep_load and spec.uep_spec is not None:
            uep_field = _load_uep_field_from_spec(spec.uep_spec)
            uep_loaded = True
        discovery = _enumerate_hop_candidates(spec, uep_field)
    except Exception as exc:  # noqa: BLE001 - guarantee mailbox delivery clears in-flight state
        discovery = None
        failure = _discovery_failure_text(exc)
    finally:
        mailbox.put(
            _TsDiscoveryResult(
                generation=request.generation,
                hop_key=spec.hop_key,
                cache_key=spec.cache_key,
                discovery=discovery,
                uep_sig=spec.uep_sig,
                uep_field=uep_field,
                uep_loaded=uep_loaded,
                failure=failure,
            )
        )


def _enumerate_hop_candidates(
    spec: _ExplorerHopDiscoverySpec, uep_field: UepField | None
) -> TransitionStateDiscovery:
    if uep_field is not None and not uep_registered(
        uep_field.lattice_vectors, spec.reactant.lattice_vectors
    ):
        # The field as loaded is in another cell than its job's records said: no UEP.
        uep_field = None
    return discover_transition_state_candidates(
        pristine_structure=spec.host,
        reactant_structure=spec.reactant,
        product_structure=spec.product,
        start_fractional=spec.start_fractional,
        end_fractional=spec.end_fractional,
        charge_state=spec.charge_state,
        uep_field=uep_field,
    )


def _notes_signature(sites: Mapping[str, CatalogueSiteNote]) -> tuple[object, ...]:
    """What the explorer shows of the matched sites, to tell when it changes."""

    return tuple(sorted((key, note) for key, note in sites.items()))


def _discovery_failure_text(exc: BaseException) -> str:
    """Say why discovering a hop's loci failed, in a sentence for the explorer."""

    reason = str(exc).strip()
    return reason or type(exc).__name__


@dataclass(frozen=True)
class PathPreview:
    """What the viewer and step card show for one generated hop without a band."""

    structure: Structure
    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    title: str
    summary: str
    saddle_cartesian: tuple[float, float, float] | None = None
    notes: str = ""
    #: The angle between the linked saddle's imaginary mode and the hop, in degrees.
    mode_angle_deg: float | None = None
    #: Finds the hop's symmetry copies.
    copies: HopCopies | None = None


def _no_hop_copies(_start: object, _end: object) -> tuple[()]:
    return ()


def _hop_host_structure_id(document: ProjectDocument, source: Mapping[str, object]) -> UUID | None:
    """The host structure a hop's initial endpoint was relaxed from, when it is known."""

    reactant_id = uuid_or_none(source.get("reactant_structure_id"))
    reactant = document.structures.get(reactant_id) if reactant_id is not None else None
    return reactant.parent_structure_id if reactant is not None else None


class EnergyBarriersController(CompletedRowEditsController):
    """Controller for the two-tab Energy Barriers workspace."""

    calc_types = frozenset({NUDGED_ELASTIC_BAND_CALC_TYPE, TRANSITION_STATE_SEARCH_CALC_TYPE})
    planned_calc_type = NUDGED_ELASTIC_BAND_CALC_TYPE
    output_folder = "energy_barriers_neb"
    stage = WorkflowStage.ENERGY_BARRIERS
    definition_calc_type = NUDGED_ELASTIC_BAND_SET_CALC_TYPE
    no_ready_message = (
        "Only NEB paths that are ready, failed, stopped or cancelled can be submitted."
    )
    row_noun = "path"
    completed_row_noun = "path"
    removed_entry_noun = ("energy-barrier path", "energy-barrier paths")
    removal_autosave_failure = "Energy Barriers paths were removed, but autosave failed."

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: EnergyBarriersDeps,
        view_getter: Callable[[], EnergyBarriersWidget | None],
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view_getter = view_getter
        self._path_symmetry_notes: dict[str, str] = {}
        self._counterparts: dict[str, tuple[MagneticCounterpart, ...]] = {}
        self._ts_file_cache: dict[tuple[str, int, int], list[TransitionStateImage]] = {}
        self._phonon_cache: dict[tuple[str, int, int], PhononCalculation] = {}
        self._ts_candidates_cache: dict[tuple[object, ...], TransitionStateDiscovery] = {}
        self._uep_cache_lock = threading.Lock()
        self._uep_field_cache: tuple[object, UepField | None] | None = None
        self._explorer_hops_signature: object = None
        self._explorer_hop_specs: dict[str, _ExplorerHopDiscoverySpec] = {}
        #: The hop each explorer spec is for, to match its candidates with the catalogue.
        self._explorer_hop_sources: dict[str, EnergyBarrierSourceCandidate] = {}
        #: Each discovery's candidates with their catalogue matches, and what the
        #: catalogue changed (added candidates, methods and matches), so the explorer is
        #: given the same candidates while those stay the same.
        self._annotated_ts_candidates: dict[
            tuple[object, ...], tuple[tuple[object, ...], tuple[TransitionStateCandidate, ...]]
        ] = {}
        #: Each discovery's candidates with the catalogue's sites added and matched, by
        #: discovery and sites.
        self._catalogue_geometry_cache: dict[
            object, tuple[object, tuple[TransitionStateCandidate, ...]]
        ] = {}
        self._applied_explorer_hop_state: tuple[str, tuple[object, ...], object] | None = None
        # The (hop, inputs) whose discovery last failed: a refresh does not try it again,
        # only Retry, reopening the dialog, choosing the hop again or changed inputs.
        self._failed_discovery: tuple[str, object] | None = None
        self._ts_discovery_generation = 0
        self._ts_discovery_in_flight = False
        self._ts_discovery_active_key: tuple[str, tuple[object, ...]] | None = None
        self._ts_discovery_thread: threading.Thread | None = None
        self._ts_discovery_pending: _TsDiscoveryRequest | None = None
        self._ts_discovery_mailbox = _TsDiscoveryMailbox()
        self._ts_discovery_timer: QTimer | None = None
        self._endpoint_document: ProjectDocument | None = None
        #: The step card's extra lines for the hop shown: (key, Hessian lines, band lines).
        # The current hop's Saddle Hessian and Band notes: (key, the linked saddle's
        # Hessian result they were worked out for, notes, notes). ``_NOTES_FRESH`` marks
        # notes show_path has just worked out, for whatever Hessian the hop has now.
        self._card_notes: tuple[str, object, tuple[str, ...], tuple[str, ...]] = (
            "",
            _NOTES_FRESH,
            (),
            (),
        )
        #: Whether showing a hop filled the step card during the current refresh.
        self._card_shown = False
        #: The relaxation row and job the card last showed, by hop: what its buttons act on.
        self._card_relaxation_binding: dict[str, tuple[str, UUID | None]] = {}
        #: The source and job each Hessian line last showed, by hop and line: what they act on.
        self._card_hessian_binding: dict[str, dict[str, tuple[str, UUID | None]]] = {}
        #: Whether an action on another page's row is under way (a second click waits it out).
        self._owner_action_busy = False

    def bind_view(self, view: EnergyBarriersWidget) -> None:
        """Connect all Energy Barriers and Transition State Explorer view signals."""

        view.change_reactant_requested.connect(lambda: self.choose_endpoint("reactant"))
        view.change_product_requested.connect(lambda: self.choose_endpoint("product"))
        view.set_add_hops_handler(self.generate_paths)
        view.set_row_remover(self)
        view.configure_result_requested.connect(self.configure_paths)
        view.submit_neb_local_requested.connect(lambda values: self.submit(values, target="local"))
        view.submit_neb_cluster_requested.connect(
            lambda values: self.submit(values, target="cluster")
        )
        view.choose_saddle_requested.connect(self.choose_saddle_for_paths)
        view.save_peak_requested.connect(self.promote_neb_peak)
        view.path_selected.connect(self.show_path)
        view.choose_dialog_opened.connect(self._on_choose_dialog_opened)
        view.choose_dialog_closed.connect(self._on_choose_dialog_closed)
        view.link_transition_state_requested.connect(self.link_transition_state)
        view.card_action_requested.connect(self.run_card_action)
        view.disposing.connect(self.cancel_ts_discovery)

        if isinstance(view, QWidget):
            timer = QTimer(view)
            timer.setInterval(_TS_DISCOVERY_POLL_INTERVAL_MS)
            timer.timeout.connect(self._poll_ts_discovery_mailbox)
            self._ts_discovery_timer = timer

        explorer = view.transition_state_explorer
        explorer.hop_changed.connect(self._on_explorer_hop_changed)
        explorer.save_transition_state_requested.connect(self.save_transition_state)
        explorer.stage_relaxation_requested.connect(self.stage_transition_state_relaxation)
        explorer.run_muon_hessian_requested.connect(self.run_transition_state_hessian)
        explorer.open_modes_requested.connect(self.open_transition_state_modes)
        explorer.mark_as_stopping_site_requested.connect(
            self.mark_transition_state_as_stopping_site
        )
        explorer.nudge_off_ridge_requested.connect(self.nudge_transition_state_off_ridge_action)
        explorer.open_site_catalogue_requested.connect(self.open_site_catalogue)
        explorer.remove_transition_state_requested.connect(self.remove_transition_state)
        explorer.reclassify_site_requested.connect(self.reclassify_site_as_transition_state)
        explorer.retry_discovery_requested.connect(self._retry_hop_candidates)

    # --- endpoints and paths ---

    def candidates(self) -> list[EnergyBarrierSourceCandidate]:
        """Return the generated paths whose endpoint records still exist."""

        return eligible_energy_barrier_source_candidates(self._context.document())

    def neb_candidates(self) -> list[EnergyBarrierNebCandidate]:
        """Return every generated path as an NEB source, sorted by key."""

        return energy_barrier_neb_source_candidates(self._context.document())

    def path_definitions(self) -> list[CalculationDefinition]:
        """Return every definition that can hold generated paths.

        The transition-state-search sets an older configuration stored paths
        in, in project order, then this workflow's NEB definitions.
        """

        document = self._context.document()
        if document is None:
            return []
        legacy = [
            definition
            for definition in document.calculations.values()
            if definition.workflow_stage == WorkflowStage.ENERGY_BARRIERS
            and definition.calc_type == TRANSITION_STATE_SEARCH_SET_CALC_TYPE
        ]
        return legacy + self.definitions()

    def _picker_endpoint_candidates(
        self, document: ProjectDocument | None
    ) -> list[QuantumSourceCandidate]:
        """Return equilibrium endpoint candidates matching the active-host Site catalogue picker.

        When the document carries reconciled :class:`~mufinder.domain.models.StoppingSite`
        records, restricts endpoints to the live, non-stale equilibrium stopping-site
        records offered on the active host in Site catalogue order (so switching hosts or
        grouped workspaces never surfaces or persists an unselectable endpoint). Before
        reconciliation (e.g. synthetic fixtures), filters eligible equilibrium candidates
        to the active host.
        """

        if document is None:
            return []
        candidates = eligible_energy_barrier_endpoint_candidates(document)
        if not candidates:
            return []
        by_key = {candidate.key: candidate for candidate in candidates}
        if document.stopping_sites:
            ordered: list[QuantumSourceCandidate] = []
            seen: set[str] = set()
            for record in stopping_sites(document):
                if (
                    not record.source_key
                    or record.source_key in seen
                    or record.stale_reason
                    or record.origin_kind
                    in (STOPPING_SITE_TRANSITION_STATE_ORIGIN, STOPPING_SITE_UEP_ORIGIN)
                ):
                    continue
                candidate = by_key.get(record.source_key)
                if candidate is None:
                    continue
                seen.add(record.source_key)
                ordered.append(candidate)
            return ordered
        host_id = document.project.host_structure_id
        if host_id is None:
            return candidates
        return [
            candidate
            for candidate in candidates
            if candidate.site.source_structure_id in (None, host_id)
            or _structure_belongs_to_host(document, candidate.structure.id, host_id)
        ]

    def endpoint_rows(self) -> list[EnergyBarrierEndpointRow]:
        """Return every eligible relaxed equilibrium stopping site offered as an endpoint.

        Named directly from each site's :class:`~mufinder.domain.models.StoppingSite`
        record, with relative energy above the lowest comparable site in meV and
        charge state only when more than one charge state is present.
        """

        document = self._context.document()
        candidates = self._picker_endpoint_candidates(document)
        if not candidates:
            return []
        relative = quantum_source_relative_energies(candidates)
        names = self._endpoint_names(document, candidates)
        name_counts = Counter(names.values())
        rows: list[EnergyBarrierEndpointRow] = []
        for candidate in candidates:
            name = names[candidate.key]
            if name_counts[name] > 1:
                name = f"{name} · {candidate.job.label}"
            rows.append(
                EnergyBarrierEndpointRow(
                    key=candidate.key,
                    label=name + _endpoint_energy_suffix(relative.get(candidate.key)),
                )
            )
        return rows

    @staticmethod
    def _endpoint_names(
        document: ProjectDocument | None, candidates: Sequence[QuantumSourceCandidate]
    ) -> dict[str, str]:
        """Name each endpoint candidate as the Site catalogue does, with its charge when mixed."""

        if document is None or not candidates:
            return {}
        record_names = site_record_names(document, candidates)
        show_charge = more_than_one_charge_state(candidates)
        return {
            candidate.key: charged_label(record_names[candidate.key], candidate.job, show_charge)
            for candidate in candidates
        }

    def choose_endpoint(self, side: Literal["reactant", "product"]) -> None:
        """Open the Site catalogue in single-select equilibrium mode to pick an endpoint."""

        document = self._context.document()
        if document is None:
            return
        request = SiteSelectionRequest(
            prompt=(
                "Select initial stopping site for Energy Barriers"
                if side == "reactant"
                else "Select final stopping site for Energy Barriers"
            ),
            reason=relaxed_site_selection_reason(document),
            many=False,
            verb="Select",
            noun=("site", "sites"),
            allow_unrelaxed=False,
            allow_already_selected=True,
            accepted_kinds="stopping_sites",
        )
        choice = muon_sites_dialog.choose_sites(
            document,
            request,
            relaxed_with=lambda row: site_relaxed_with_text(
                document, row, self._context.job_output_directory
            ),
            parent=self.dialog_parent(),
        )
        if choice.requested_route:
            # The user is going elsewhere: the Add hops dialog would stay over the page.
            view = self._view_getter()
            if view is not None:
                view.close_add_hops_dialog()
            self._deps.show_page(choice.requested_route)
            return
        if not choice.keys:
            return
        chosen_key = choice.keys[0]
        endpoint_keys = [row.key for row in self.endpoint_rows()]
        reactant_key, product_key = selected_energy_barrier_endpoint_keys(document, endpoint_keys)
        if side == "reactant":
            reactant_key = chosen_key
            if not product_key:
                product_key = chosen_key
        else:
            product_key = chosen_key
            if not reactant_key:
                reactant_key = chosen_key
        self.select_endpoints(reactant_key, product_key)
        self._context.persist_ui_state(
            failure_message="Endpoint selection was updated, but autosave failed."
        )

    def select_endpoints(self, reactant_key: str, product_key: str) -> None:
        """Remember the endpoint pair the form selects."""

        document = self._context.document()
        if document is None:
            return
        state = energy_barrier_form_state(document)
        state["selected_reactant_key"] = reactant_key
        state["selected_product_key"] = product_key
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = state
        self.refresh_view()

    def generate_paths(
        self, reactant_key: str, product_key: str, max_path_length_text: str = ""
    ) -> bool:
        """Generate the distinct hops between two relaxed equilibrium sites into the form state.

        The endpoints must both be chosen equilibrium stopping sites sharing a
        charge state, and a maximum path length, when given, must be positive.
        Matching physical hops keep their key and per-path ``row_settings``
        (including ``saddle_site_id``) across regeneration. Returns whether the
        hops were generated; a refused request, or one that finds no hop, says
        why, changes nothing and returns ``False``.
        """

        document = self._context.document()
        if document is None:
            return False
        if not reactant_key or not product_key:
            self._context.show_info(
                "Select endpoints",
                "Choose initial and final relaxed structures before adding hops.",
            )
            return False
        reactant = quantum_source_candidate_by_key(document, reactant_key)
        product = quantum_source_candidate_by_key(document, product_key)
        if reactant is None or product is None:
            return False
        if phonon_source_is_transition_state(reactant) or phonon_source_is_transition_state(
            product
        ):
            self._deps.show_warning(
                "Invalid endpoint",
                "Transition states cannot be used as path endpoints. Choose relaxed stopping sites.",
            )
            return False
        if charge_state_for_job(reactant.job) != charge_state_for_job(product.job):
            self._context.show_info(
                "Charge-state mismatch",
                "Initial and final structures must use the same muon charge state.",
            )
            return False
        try:
            max_distance_ang = _parse_max_path_length(max_path_length_text)
        except ValueError as exc:
            self._deps.show_warning("Invalid path length", str(exc))
            return False
        candidates = enumerate_energy_barrier_source_candidates(
            document,
            reactant_key,
            product_key,
            max_distance_ang=max_distance_ang,
        )
        # Every stored hop of the pair, in the form and in path definitions, is judged
        # by itself, whether or not any hop is listed this time.
        all_stored = energy_barrier_stored_hops(document)
        durable_keys = self._durable_hop_keys(document, all_stored)
        charge_state = charge_state_for_job(reactant.job)
        judged = judge_stored_hops(
            document,
            all_stored,
            reactant_site_id=str(reactant.site.id),
            product_site_id=str(product.site.id),
            charge_state=charge_state,
            durable_keys=durable_keys,
        )
        if not candidates:
            changed = mark_invalid_hops(document, judged.invalid_reasons, judged.valid_keys)
            if remove_stored_hops(document, judged.removable_keys) or changed:
                self.refresh_view()
                self._context.persist_ui_state(
                    failure_message="Energy Barriers hops were checked, but autosave failed."
                )
            # No row is added, and the Add hops dialog stays open for another try.
            self._context.show_info(
                NO_HOPS_FOUND_TITLE,
                NO_HOPS_FOUND_TEXT,
            )
            return False
        state = energy_barrier_form_state(document)
        state["selected_reactant_key"] = reactant_key
        state["selected_product_key"] = product_key
        if max_distance_ang is None:
            state.pop("max_path_length_ang", None)
        else:
            state["max_path_length_ang"] = max_distance_ang
        stored = state.get("generated_sources", [])
        stored_by_key = {
            str(source.get("key", "")).strip(): source
            for source in all_stored
            if isinstance(source, dict) and str(source.get("key", "")).strip()
        }
        # A row saved without a charge state that belongs to the pair's other charge
        # state is not this regeneration's to replace.
        other_charge_keys = {
            str(source.get("key", "")).strip()
            for source in (stored if isinstance(stored, list) else ())
            if isinstance(source, dict)
            and not source.get("charge_state")
            and stored_hop_charge_state(document, source) not in (None, charge_state)
        }
        # A hop kept only in a path definition is matched and keeps its key when it has
        # a job, settings or a saddle; other copies there are leftovers of form rows.
        form_keys = {
            str(source.get("key", "")).strip()
            for source in (stored if isinstance(stored, list) else ())
            if isinstance(source, dict)
        }
        matchable = [
            source
            for source in all_stored
            if str(source.get("key", "")).strip() in form_keys | durable_keys
        ]
        regenerated = keep_stored_path_keys(
            document, candidates, matchable, durable_keys=durable_keys, judgement=judged
        )
        new_sources = serialize_energy_barrier_source_candidates(regenerated.candidates)
        for entry in new_sources:
            key = str(entry.get("key", "")).strip()
            prior = stored_by_key.get(key)
            if prior is None:
                continue
            for extra_key in _SADDLE_EXTRA_KEYS:
                if extra_key in prior and extra_key not in entry:
                    entry[extra_key] = prior[extra_key]
        state["generated_sources"] = replace_serialized_sources_for_pair(
            stored,
            reactant_site_id=str(reactant.site.id),
            product_site_id=str(product.site.id),
            new_sources=new_sources,
            charge_state=charge_state,
            keep_keys=durable_keys | other_charge_keys,
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = state
        listed_keys = {candidate.key for candidate in regenerated.candidates}
        remove_stored_hops(document, regenerated.removable_keys)
        mark_invalid_hops(
            document,
            regenerated.invalid_reasons,
            listed_keys | regenerated.valid_keys,
        )
        self.refresh_view()
        self._context.persist_ui_state(
            failure_message="Energy Barriers paths were generated, but autosave failed."
        )
        return True

    def _durable_hop_keys(
        self, document: ProjectDocument, sources: Sequence[Mapping[str, object]]
    ) -> set[str]:
        """The keys of ``sources`` with a job, saved settings or a linked saddle."""

        definitions = self.path_definitions()
        keys = {str(source.get("key", "")).strip() for source in sources}
        return {
            key
            for key in keys
            if key
            and (
                any(
                    self.job_for_key(definition, key) is not None
                    or workflow_row_configuration_exists(definition, key)
                    for definition in definitions
                )
                or any(self._persisted_saddle_fields(document, None, key))
            )
        }

    def path_symmetry_note(self, reactant_key: str) -> str:
        """Return which symmetry groups the paths from ``reactant_key``, for the page."""

        document = self._context.document()
        host_id = document.project.host_structure_id if document is not None else None
        host = document.structures.get(host_id) if document is not None and host_id else None
        reactant = quantum_source_candidate_by_key(document, reactant_key) if reactant_key else None
        if host is None or reactant is None:
            return ""
        cache_key = repr(
            (
                id(document),
                reactant.structure.id,
                charge_state_for_job(reactant.job),
                _host_symmetry_signature(host),
            )
        )
        note = self._path_symmetry_notes.get(cache_key)
        if note is None:
            symmetry = energy_barrier_hop_symmetry(document, reactant_key)
            note = "" if symmetry is None else path_symmetry_note_text(symmetry)
            if len(self._path_symmetry_notes) >= _PATH_SYMMETRY_NOTE_CACHE_SIZE:
                self._path_symmetry_notes.clear()
            self._path_symmetry_notes[cache_key] = note
        return note

    def magnetic_counterpart_notes(
        self, reactant_key: str, product_key: str
    ) -> tuple[CounterpartNote, ...]:
        """Return a note for each endpoint site with a magnetic counterpart not in the catalogue.

        The counterparts are cached; the notes name the sites as the catalogue names
        them now.
        """

        document = self._context.document()
        host_id = document.project.host_structure_id if document is not None else None
        host = document.structures.get(host_id) if document is not None and host_id else None
        if host is None:
            return ()
        endpoints = [(COUNTERPART_INITIAL, reactant_key)]
        if product_key != reactant_key:
            endpoints.append((COUNTERPART_FINAL, product_key))
        endpoints = [(endpoint, key) for endpoint, key in endpoints if key]
        if not endpoints:
            return ()
        catalogue = self._picker_endpoint_candidates(document)
        signature = (
            id(document),
            # A continued relaxation moves its muon under the same structure id.
            tuple(
                (
                    candidate.key,
                    candidate.structure.id,
                    repr(candidate.structure.lattice_vectors),
                    repr(candidate.structure.fractional_positions),
                )
                for candidate in catalogue
            ),
            _host_symmetry_signature(host),
        )
        names = self._endpoint_names(document, catalogue)
        notes = []
        for endpoint, key in endpoints:
            cache_key = repr((key, *signature))
            counterparts = self._counterparts.get(cache_key)
            if counterparts is None:
                counterparts = energy_barrier_magnetic_counterparts(document, key, catalogue)
                if len(self._counterparts) >= _PATH_SYMMETRY_NOTE_CACHE_SIZE:
                    self._counterparts.clear()
                self._counterparts[cache_key] = counterparts
            note = magnetic_counterpart_note(names.get(key, "The site"), counterparts, endpoint)
            if note is not None:
                notes.append(note)
        return tuple(notes)

    # --- Choose transition state actions ---

    def save_transition_state(self, payload: object) -> StoppingSite | None:
        """Create and persist a transition-state record from the explorer payload."""

        document = self._context.document()
        if document is None or not isinstance(payload, TransitionStateSavePayload):
            return None
        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if host is None:
            self._deps.show_warning(
                "No host structure",
                "Load a host crystal structure before saving a transition state.",
            )
            return None

        hop_candidate = next(
            (item for item in self.candidates() if item.key == payload.hop_key), None
        )
        charge_state = (
            charge_state_for_job(hop_candidate.reactant.job) if hop_candidate is not None else None
        ) or POSITIVE_MUON_CHARGE_STATE

        supercell_matrix: list[list[int]] | None = None
        if hop_candidate is not None:
            supercell_matrix = integer_supercell_matrix(
                host.lattice_vectors, hop_candidate.reactant.structure.lattice_vectors
            )

        # The explorer's position is in the hop's frame, the pristine host moved by the
        # initial endpoint cell's rigid host drift; the saddle relaxes in a pristine
        # supercell, so the drift is taken out.
        position_ang = np.asarray(payload.cartesian_position_ang, dtype=float)
        if hop_candidate is not None:
            position_ang = position_ang - cell_host_drift(
                host, hop_candidate.reactant.structure
            ) @ np.asarray(hop_candidate.reactant.structure.lattice_vectors, dtype=float)
        # Convert it to host-cell fractional coordinates, and also keep the exact
        # supercell fractional coordinate so AFM supercells with k != 0 never fold
        # across magnetic sublattices.
        host_frac = wrap_fractional(lattice_cart_to_frac(position_ang, host.lattice_vectors))
        origin = "symmetry_locus" if payload.locus_dimension < 3 else "manual"
        metadata: dict[str, Any] = {
            "locus_dimension": int(payload.locus_dimension),
            "symmetry_constraint_count": int(payload.symmetry_constraint_count),
            "constraint_normals_cartesian": [
                [float(v) for v in vec] for vec in payload.constraint_normals_cartesian
            ],
            "wyckoff_label": payload.wyckoff_label,
            "site_symmetry_symbol": payload.site_symmetry_symbol,
            "candidate_source": payload.source,
            "hop_key": payload.hop_key,
            "hop_start_fractional": [float(v) for v in payload.start_fractional],
            "hop_end_fractional": [float(v) for v in payload.end_fractional],
            # ``None`` (null) when the symmetry at a moved position was not established.
            "exchanges_endpoints": (
                None if payload.exchanges_endpoints is None else bool(payload.exchanges_endpoints)
            ),
            "stabilizer_order": (
                None if payload.stabilizer_order is None else int(payload.stabilizer_order)
            ),
        }
        if hop_candidate is not None and supercell_matrix is not None:
            super_frac = wrap_fractional(
                lattice_cart_to_frac(
                    position_ang,
                    hop_candidate.reactant.structure.lattice_vectors,
                ),
                snap_tolerance=1e-9,
            )
            metadata["supercell_fractional_position"] = [
                float(super_frac[0]),
                float(super_frac[1]),
                float(super_frac[2]),
            ]
        try:
            record = create_transition_state_site(
                document,
                (float(host_frac[0]), float(host_frac[1]), float(host_frac[2])),
                charge_state=charge_state,
                origin=origin,
                host_structure_id=host.id,
                supercell_matrix=supercell_matrix,
                metadata=metadata,
            )
        except (ValueError, RuntimeError) as exc:
            self._deps.show_warning("Could not save transition state", str(exc))
            return None

        self._context.persist_ui_state(
            failure_message="Transition state was saved, but autosave failed."
        )
        self._deps.refresh_site_consumers(False)
        self.refresh_view()
        view = self._view_getter()
        if view is not None:
            view.transition_state_explorer.set_saved_transition_states(
                self._saved_transition_state_rows(document),
                selected_site_id=str(record.id),
            )
        self._context.status_message(f"Saved transition state '{record.name}'")
        return record

    def _relaxation_reference(
        self, document: ProjectDocument, record: StoppingSite, muon_site: MuonSite, hop_key: str
    ) -> tuple[str, object, QuantumSourceCandidate | None, object]:
        """What a transition state's relaxation takes its settings from, for hop ``hop_key``.

        Returns ``(charge_state, supercell_matrix, reference, reference_supercell)``:
        the transition state's charge state; the cell to stage it in (the one
        it was saved in, else its reference's); the reference relaxation; and
        the cell the reference relaxed in (``None`` when not known). The
        reference is ``hop_key``'s initial endpoint when it is in the same
        charge state, else the reference endpoint of that charge state.
        """

        charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
        ts_meta = transition_state_metadata_for_charge(muon_site, charge_state)
        supercell_matrix = coerce_supercell_matrix(ts_meta.get("supercell_matrix"))
        hop = (
            next((item for item in self.candidates() if item.key == hop_key), None)
            if hop_key
            else None
        )
        reference = (
            hop.reactant
            if hop is not None and charge_state_for_job(hop.reactant.job) == charge_state
            else self._reference_endpoint_for_charge(
                document,
                charge_state,
                preferred_supercell_matrix=supercell_matrix,
            )
        )
        reference_supercell = None
        if reference is not None:
            host_id = record.host_structure_id or document.project.host_structure_id
            host = document.structures.get(host_id) if host_id is not None else None
            if host is not None:
                reference_supercell = coerce_supercell_matrix(
                    integer_supercell_matrix(
                        host.lattice_vectors, reference.structure.lattice_vectors
                    )
                )
        if supercell_matrix is None:
            supercell_matrix = reference_supercell
        return charge_state, supercell_matrix, reference, reference_supercell

    def _transition_state_site(
        self, document: ProjectDocument, site_id_str: str
    ) -> tuple[StoppingSite, MuonSite] | None:
        record = self._transition_state_record(document, site_id_str)
        if record is None or record.representative_site_id is None:
            return None
        muon_site = document.sites.get(record.representative_site_id)
        return None if muon_site is None else (record, muon_site)

    def stage_transition_state_relaxation(
        self, site_id_str: str, hop_key: str = "", *, refresh: bool = True
    ) -> str | None:
        """Stage a saved transition state in ``Muon Sites > Relaxations``, staying on this page.

        A row the page already has for the transition state in its charge state
        is used as it is. Otherwise the relaxation takes its settings from
        ``hop_key``'s initial endpoint, so its energy compares with that hop's;
        without a hop, from the reference endpoint of its charge state. Returns
        the row's key. ``refresh`` shows the page afresh afterwards; a caller
        that does so itself passes ``False``.
        """

        document = self._context.document()
        owner = self._deps.saddle_relaxations
        if document is None or owner is None:
            return None
        found = self._transition_state_site(document, site_id_str)
        if found is None:
            self._deps.show_warning(
                "Transition state unavailable",
                "This transition state no longer has a site record to relax.",
            )
            return None
        record, muon_site = found
        charge_state, supercell_matrix, reference, _cell = self._relaxation_reference(
            document, record, muon_site, hop_key
        )
        # The endpoint's settings only while its folder still holds its own inputs: a
        # newer job that wrote the same seed there did not run with this hop's settings.
        parameter_values = (
            source_relaxation_parameter_values(reference.job, self._context.job_output_directory)
            if reference is not None
            and observed_relaxation_settings(
                document, reference.job, self._context.job_output_directory
            )
            is not None
            else None
        )
        try:
            staged_key = owner.stage_transition_state_row(
                muon_site.id,
                charge_state=charge_state,
                supercell_matrix=supercell_matrix,
                parameter_values=parameter_values,
            )
        except ValueError as exc:
            self._deps.show_warning("Could not stage relaxation", str(exc))
            return None
        if staged_key:
            self._context.status_message(
                f"Staged the relaxation of '{record.name}' in Muon Sites > Relaxations"
            )
        if refresh:
            self.refresh_view()
        return staged_key

    def _relaxation_comparison(
        self, key: str, projection: EnergyBarrierHopProjection
    ) -> dict[str, Any]:
        """How the saddle's relaxation row compares with hop ``key``'s endpoints, for the card.

        ``relaxation_differences``: the settings the row has that the hop's
        initial endpoint did not use. The row is the one that decides the
        Relaxation line (its job's, else the staged one): a submitted row by
        what its job's inputs say it ran with, a staged row by what it would
        run with (:meth:`SaddleRelaxationOwner.row_run_settings`), so the
        comparison does not depend on which hop staged it. The endpoint's
        settings are read from its own inputs while no newer job has written
        over them. ``relaxation_defaults``: each of the cut-off, basis precision
        and k-points that the row holds no value of its own for and the
        endpoint's inputs do not give, so it takes the project's default, with
        the endpoint's input files that were not found.
        """

        none: dict[str, Any] = {"relaxation_differences": ()}
        document = self._context.document()
        line = projection.saddle_relaxation
        site_id = projection.link.site_id
        if document is None or line is None or site_id is None:
            return none
        row = line.staged_row
        found = self._transition_state_site(document, str(site_id))
        if row is None or found is None:
            return none
        record, muon_site = found
        _charge, _cell, reference, reference_supercell = self._relaxation_reference(
            document, record, muon_site, key
        )
        own = row.parameter_values
        if reference is None:
            return {**none, "relaxation_defaults": _staged_defaults(own, None, (False, False))}
        saddle_job = document.jobs.get(row.job_id) if row.job_id is not None else None
        if saddle_job is not None and saddle_job.status != JobStatus.DEFINED:
            # A submitted row is compared by what its job ran with, read from its inputs.
            ran_with = observed_relaxation_settings(
                document, saddle_job, self._context.job_output_directory
            )
        else:
            # A staged row by what it would run with: its values over the defaults.
            owner = self._deps.saddle_relaxations
            ran_with = (
                owner.row_run_settings(row.row_key)
                if owner is not None and owner.row_site(row.row_key) == muon_site.id
                else None
            )
        if ran_with:
            row = replace(row, parameter_values={**row.parameter_values, **ran_with})
        settings = observed_relaxation_settings(
            document, reference.job, self._context.job_output_directory
        )
        differences = relaxation_row_differences(
            row,
            # A reference cell that is not known is not compared.
            reference_supercell=(
                reference_supercell if reference_supercell is not None else row.supercell_matrix
            ),
            reference_parameters=settings or {},
        )
        found = relaxation_input_files_found(
            document, reference.job, self._context.job_output_directory
        )
        return {
            "relaxation_differences": differences,
            "relaxation_defaults": _staged_defaults(own, settings, found),
        }

    def run_transition_state_hessian(self, site_id_str: str) -> bool:
        """Add the transition state to Quantum Corrections in Muon-only mode and submit."""

        document = self._context.document()
        owner = self._deps.muon_hessians
        if document is None or owner is None:
            return False
        record = self._transition_state_record(document, site_id_str)
        if record is None or not record.source_key:
            return False

        target: Literal["local", "cluster"] = "local"
        if self._deps.has_cluster_profiles():
            choice = workflow_table_utils.confirm_choice(
                self.dialog_parent(),
                "Run muon Hessian",
                f"Choose where to run the Muon-only Hessian for '{record.name}'.",
                choices=(
                    ("local", "Run locally"),
                    ("cluster", "Run on cluster"),
                    ("cancel", "Cancel"),
                ),
                default="cancel",
                escape="cancel",
            )
            if choice not in ("local", "cluster"):
                return False
            target = choice  # type: ignore[assignment]

        dispatched = bool(owner.ensure_and_run_muon_hessian(record.source_key, target=target))
        self.refresh_view()
        return dispatched

    def open_transition_state_modes(self, site_id_str: str) -> None:
        """Open ``QuantumPhononAnalysisDialog`` for a TS with a completed phonon run."""

        document = self._context.document()
        if document is None or self._deps.open_phonon_analysis is None:
            return
        record = self._transition_state_record(document, site_id_str)
        if record is None:
            return
        result = self._phonon_result_for_source_key(document, record.source_key)
        if result is None:
            self._deps.show_warning(
                "Phonon analysis unavailable",
                f"'{record.name}' has no completed Hessian result to open.",
            )
            return
        self._deps.open_phonon_analysis(str(result.id))

    def mark_transition_state_as_stopping_site(self, site_id_str: str) -> bool:
        """Confirm and reclassify a relaxed transition state as an equilibrium stopping site."""

        document = self._context.document()
        if document is None:
            return False
        record = self._transition_state_record(document, site_id_str)
        if record is None:
            return False
        if self._refuse_if_held_by_running_neb(document, record):
            return False
        preview = preview_stopping_site_kind_change(document, record.id, SITE_KIND_STOPPING_SITE)
        if not preview.can_change:
            if preview.reason:
                self._deps.show_warning("Cannot reclassify transition state", preview.reason)
            return False

        detail_lines = [
            f"'{record.name}' will move from Transition states to Stopping sites, keeping its "
            "name and notes."
        ]
        if preview.affected_unsubmitted_rows:
            count = len(preview.affected_unsubmitted_rows)
            detail_lines.append(
                f"{plural(count, 'unsubmitted Energy Barriers path')} linked to this saddle will "
                "be marked stale until you choose another saddle or reset to Auto (IDPP)."
            )
        if not workflow_table_utils.confirm_destructive(
            self.dialog_parent(),
            "Mark as stopping site",
            f"Mark '{record.name}' as a stopping site?",
            "\n\n".join(detail_lines),
            accept_label="Mark as stopping site",
            reject_label="Cancel",
        ):
            return False

        try:
            outcome = set_stopping_site_kind(document, record.id, SITE_KIND_STOPPING_SITE)
        except ValueError as exc:
            self._deps.show_warning("Cannot reclassify transition state", str(exc))
            return False
        if not outcome.changed:
            return False

        self._context.persist_ui_state(
            failure_message="Transition state was reclassified, but autosave failed."
        )
        self._deps.refresh_site_consumers(True)
        self.refresh_view()
        self._context.status_message(f"Marked '{record.name}' as a stopping site")
        return True

    def reclassify_site_as_transition_state(self, hop_key: str, site_key: str) -> bool:
        """Confirm, then reclassify catalogued stopping site ``site_key`` as a transition state.

        ``Reclassify site as transition state…`` in the ``Choose transition state``
        window asks it for the stopping site at the candidate it shows for hop
        ``hop_key``. The Site catalogue's reclassification is used as it stands: the
        same refusals, the same confirmation (which also says when ``hop_key`` goes
        stale) and :func:`set_stopping_site_kind`. Every page that shows the site
        follows, and the record is selected under ``Saved transition states``, for
        ``Link to this hop``. Nothing is linked.
        """

        document = self._context.document()
        if document is None:
            return False
        record = stopping_site_by_key(document, site_key)
        if record is None:
            return False
        # The hop must still be one to search: a stale or flagged hop offers no candidate.
        if self.hop_projection(hop_key) is None or self._hop_failure_text(hop_key, ""):
            self._deps.show_warning(
                "Cannot reclassify site",
                "This hop is not valid, so it has no candidate to reclassify.",
            )
            return False
        offer = site_reclassification_offer(document, record.id)
        if (
            not offer.enabled
            or offer.preview is None
            or offer.target_kind != SITE_KIND_TRANSITION_STATE
        ):
            self._deps.show_warning(
                "Cannot reclassify site",
                offer.tooltip
                if offer.target_kind is None
                else f"'{record.name}' is already a transition state.",
            )
            return False
        impact = site_reclassification_impact(document, offer.preview, shown_hop_key=hop_key)
        if not workflow_table_utils.confirm_destructive(
            self.dialog_parent(),
            RECLASSIFY_SITE_TITLE,
            f"Reclassify '{record.name}' as a transition state?",
            impact.detail,
            accept_label=RECLASSIFY_SITE_ACCEPT_TEXT,
            reject_label="Cancel",
            detailed_text=impact.names,
        ):
            return False
        try:
            outcome = set_stopping_site_kind(document, record.id, SITE_KIND_TRANSITION_STATE)
        except ValueError as exc:
            self._deps.show_warning("Cannot reclassify site", str(exc))
            return False
        if not outcome.changed:
            return False

        saved = self._context.persist_ui_state(
            failure_message="The site was reclassified, but autosave failed."
        )
        self._deps.refresh_site_consumers(True)
        self.refresh_view()
        view = self._view_getter()
        if view is not None:
            view.transition_state_explorer.set_saved_transition_states(
                self._saved_transition_state_rows(document),
                selected_site_id=str(record.id),
            )
        if saved is not False:
            # A failed autosave keeps its own message in the status bar.
            self._context.status_message(f"Marked '{record.name}' as a transition state")
        return True

    def nudge_transition_state_off_ridge_action(
        self, site_id_str: str, hop_key: str = ""
    ) -> StoppingSite | None:
        """Create a child transition state nudged along a transverse imaginary mode.

        The direction transverse to the reaction path is ``hop_key``'s; without one, the
        hop the explorer shows. From a hop (the step card's ``Nudge off ridge``) it
        needs that hop to link ``site_id_str`` with a link it can change, and the
        current Hessian to find a higher-order saddle; the child is then linked to
        that hop in place of its parent, which keeps its links to other hops. When
        the hop refuses the new link, the child stays saved and the parent stays
        linked, and the status bar says both.
        """

        document = self._context.document()
        if document is None:
            return None
        record = self._transition_state_record(document, site_id_str)
        if record is None:
            return None
        if hop_key:
            refusal = self._card_nudge_refusal(hop_key, record)
            if refusal:
                self._deps.show_warning("Nudge off ridge unavailable", refusal)
                return None
        newest_phonons = newest_phonon_results(document)
        phonon_def, phonon_job, phonon_result = find_phonon_job_for_source_key(
            document, record.source_key, completed_results=newest_phonons
        )
        if phonon_result is None or phonon_job is None:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                f"'{record.name}' needs a completed Hessian before nudging off the ridge.",
            )
            return None
        candidate = phonon_source_candidate_by_key(
            document, record.source_key, include_unrelaxed_transition_states=True
        )
        assessment = evaluate_transition_state_hessian(
            candidate, phonon_def, phonon_job, phonon_result
        )
        if assessment.source_state is not PhononZpeSource.CURRENT:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                f"The completed Hessian for '{record.name}' belongs to an earlier or "
                "unconfirmed geometry. Re-run the muon Hessian for the current geometry "
                "before nudging off the ridge (historical modes remain viewable via Open modes).",
            )
            return None
        phonon = self._parsed_phonon_for_result(document, phonon_result)
        if phonon is None:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                f"Could not read the phonon file for '{record.name}'. "
                "Use Open modes to see why or to locate the file.",
            )
            return None
        imag_vectors, imag_freqs = _imaginary_muon_modes(phonon)
        if not imag_vectors:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                f"No imaginary muon modes were found in the Hessian for '{record.name}'.",
            )
            return None

        # Rotate phonon eigenvectors from the .phonon file's muon image into candidate.structure's
        # symmetry frame when they sit on different symmetry images.
        host_id = record.host_structure_id or document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if host is not None and candidate is not None:
            # The muon in the structure's own frame, the one nearest_symmetry_image compares in.
            target_muon = _structure_muon_own_fractional(candidate.structure)
            if target_muon is not None:
                try:
                    imag_vectors = [
                        self._rotate_mode_to_target(
                            document,
                            candidate.structure,
                            record,
                            candidate,
                            vec,
                            target_muon,
                            charge_state=record.charge_state,
                            phonon=phonon,
                        )
                        for vec in imag_vectors
                    ]
                except EnergyBarrierError:
                    pass

        hop_tangent = self._hop_tangent_in_ts_frame(
            document, record, hop_key=hop_key, strict=bool(hop_key)
        )
        if hop_tangent is None and hop_key:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                "MuFinder could not read this hop's direction, so it cannot tell which "
                "direction is transverse to it.",
            )
            return None
        if hop_tangent is None:
            self._deps.show_warning(
                "Nudge off ridge unavailable",
                "Generate or select a hop first so MuFinder knows which direction is transverse "
                "to the reaction path.",
            )
            return None

        basis = self._nudge_basis(document, record)
        choice = workflow_table_utils.confirm_choice(
            self.dialog_parent(),
            "Nudge off ridge",
            f"Create a new transition state displaced {_DEFAULT_RIDGE_NUDGE_STEP_ANG:.2f} Å off "
            f"'{record.name}' along its transverse imaginary mode?",
            detail=self._nudge_detail(record, hop_key),
            choices=(
                ("plus", f"Nudge +{_DEFAULT_RIDGE_NUDGE_STEP_ANG:.2f} Å"),
                ("minus", f"Nudge −{_DEFAULT_RIDGE_NUDGE_STEP_ANG:.2f} Å"),
                ("cancel", "Cancel"),
            ),
            default="cancel",
            escape="cancel",
        )
        if choice not in ("plus", "minus"):
            return None
        # A job can finish while the question is open: nudge only the geometry and
        # Hessian the modes and direction were read from.
        refusal = self._card_nudge_refusal(hop_key, record) if hop_key else ""
        if not refusal and self._nudge_basis(document, record) != basis:
            refusal = (
                f"'{record.name}' or its Hessian changed while the question was open. "
                "Nothing was created; nudge again to use them as they are now."
            )
        if refusal:
            self._deps.show_warning("Nudge off ridge unavailable", refusal)
            return None
        direction_sign = 1 if choice == "plus" else -1
        try:
            child = nudge_transition_state_off_ridge(
                document,
                record.id,
                mode_vectors_cartesian=imag_vectors,
                hop_tangent_cartesian=hop_tangent,
                step_ang=_DEFAULT_RIDGE_NUDGE_STEP_ANG,
                direction_sign=direction_sign,
                mode_eigenvalues=imag_freqs,
            )
        except (EnergyBarrierError, ValueError) as exc:
            self._deps.show_warning("Nudge off ridge failed", str(exc))
            return None

        self._context.persist_ui_state(
            failure_message="Nudged transition state was created, but autosave failed."
        )
        self._deps.refresh_site_consumers(False)
        relinked = bool(hop_key) and self.set_path_saddle([hop_key], child.id)
        self.refresh_view()
        view = self._view_getter()
        if view is not None:
            view.transition_state_explorer.set_saved_transition_states(
                self._saved_transition_state_rows(document),
                selected_site_id=str(child.id),
            )
        if not hop_key:
            message = f"Created nudged transition state '{child.name}'"
        elif relinked:
            message = f"Created nudged transition state '{child.name}' and linked it to this hop"
        else:
            message = (
                f"Created nudged transition state '{child.name}'; this hop still links "
                f"'{record.name}'"
            )
        # The status bar's last word: linking writes its own sentence.
        self._context.status_message(message)
        return child

    @staticmethod
    def _nudge_basis(
        document: ProjectDocument, record: StoppingSite
    ) -> tuple[UUID | None, str | None]:
        """The Hessian result and source geometry a nudge of ``record`` reads its modes from."""

        _definition, _job, result = find_phonon_job_for_source_key(document, record.source_key)
        candidate = phonon_source_candidate_by_key(
            document, record.source_key, include_unrelaxed_transition_states=True
        )
        fingerprint = (
            phonon_source_geometry_fingerprint(candidate) if candidate is not None else None
        )
        return (result.id if result is not None else None, fingerprint)

    def _nudge_detail(self, record: StoppingSite, hop_key: str) -> str:
        """What a nudge keeps and, from a hop's card, which link it replaces."""

        if not hop_key:
            return "The original ridge transition state is kept for comparison."
        projection = self.hop_projection(hop_key)
        hop = f"the hop '{projection.name}'" if projection is not None else "this hop"
        return (
            f"The new transition state replaces '{record.name}' on {hop}, which changes the "
            f"hop's direct barrier and NEB seed. '{record.name}' is kept, with its links to "
            "other hops."
        )

    def _card_nudge_refusal(self, hop_key: str, record: StoppingSite) -> str:
        """Why hop ``hop_key``'s card cannot nudge ``record`` off the ridge now, ``""`` when it can."""

        projection = self.hop_projection(hop_key)
        if projection is None or projection.link.site_id != record.id:
            return f"This hop no longer links '{record.name}'."
        if projection.link.stale_reason or projection.saddle_actions is None:
            return f"This hop's link to '{record.name}' is out of date."
        if not projection.saddle_actions.can_nudge:
            return (
                f"'{record.name}' needs a current Hessian with its mode file and 2 or more "
                "unstable muon modes."
            )
        if not projection.row_state.can_change_saddle:
            return "Wait for the hop's NEB job to finish before changing its transition state."
        return ""

    def open_site_catalogue(self) -> None:
        """Open the Site catalogue, focusing the selected transition state if any."""

        if self._deps.open_site_catalogue is None:
            return
        view = self._view_getter()
        selected_id = (
            uuid_or_none(view.transition_state_explorer.selected_saved_site_id())
            if view is not None
            else None
        )
        self._deps.open_site_catalogue(selected_id)

    def remove_transition_state(self, site_id_str: str) -> bool:
        """Remove a saved transition state with no active relaxation or phonon jobs."""

        document = self._context.document()
        if document is None:
            return False
        record = self._transition_state_record(document, site_id_str)
        if record is None:
            return False
        if self._refuse_if_held_by_running_neb(document, record):
            return False

        charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
        staged_by_site = staged_charge_states_by_site(document)
        if record.representative_site_id is not None and charge_state in staged_by_site.get(
            record.representative_site_id, ()
        ):
            self._deps.show_warning(
                "Transition state is staged for relaxation",
                f"'{record.name}' is staged in Muon Sites > Relaxations. "
                "Remove that relaxation row first.",
            )
            return False
        if (
            record.representative_job_id is not None
            and record.representative_job_id in document.jobs
        ):
            self._deps.show_warning(
                "Transition state has a relaxation job",
                f"'{record.name}' has a relaxation job in Muon Sites > Relaxations. "
                "Remove that relaxation row first.",
            )
            return False
        if self._phonon_job_for_source_key(document, record.source_key) is not None:
            self._deps.show_warning(
                "Transition state has a phonon job",
                f"'{record.name}' has a Hessian job in Quantum Corrections. "
                "Remove that row from Quantum Corrections first.",
            )
            return False

        # Clear any unsubmitted Energy Barriers saddle links referencing this TS across
        # definitions, form row_settings, and serialized source lists.
        def _matches_record(mapping: Mapping[str, object]) -> bool:
            return uuid_or_none(mapping.get("saddle_site_id")) == record.id or (
                bool(record.source_key)
                and str(mapping.get("saddle_source_key") or "").strip() == record.source_key
            )

        for definition in self.path_definitions():
            config = definition.parameters.get("configuration")
            row_settings = config.get("row_settings") if isinstance(config, dict) else None
            if isinstance(row_settings, dict):
                for path_key in list(row_settings):
                    entry = row_settings.get(path_key)
                    if isinstance(entry, dict) and _matches_record(entry):
                        params, advanced, extras = workflow_row_configuration(definition, path_key)
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            extras.pop(extra_key, None)
                        store_workflow_row_configuration(
                            definition, path_key, row_settings_payload(params, advanced, extras)
                        )
            raw_sources = config.get("sources") if isinstance(config, dict) else None
            if isinstance(raw_sources, list):
                for source in raw_sources:
                    if isinstance(source, dict) and _matches_record(source):
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            source.pop(extra_key, None)

        form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
        if isinstance(form_state, dict):
            form_rows = form_state.get("row_settings")
            if isinstance(form_rows, dict):
                for path_key in list(form_rows):
                    entry = form_rows.get(path_key)
                    if isinstance(entry, dict) and _matches_record(entry):
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            entry.pop(extra_key, None)
                        if not _row_settings_entry_has_content(entry):
                            form_rows.pop(path_key, None)
                if not form_rows:
                    form_state.pop("row_settings", None)
            form_sources = form_state.get("generated_sources")
            if isinstance(form_sources, list):
                for source in form_sources:
                    if isinstance(source, dict) and _matches_record(source):
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            source.pop(extra_key, None)

        muon_site = (
            document.sites.get(record.representative_site_id)
            if record.representative_site_id is not None
            else None
        )
        if muon_site is not None:
            raw_kinds = muon_site.properties.get(SITE_KINDS_BY_CHARGE_PROPERTY)
            if isinstance(raw_kinds, dict):
                raw_kinds.pop(charge_state, None)
                if not raw_kinds:
                    muon_site.properties.pop(SITE_KINDS_BY_CHARGE_PROPERTY, None)
            has_other_usage = bool(
                muon_site.relaxation_run_id is not None
                or site_transition_state_charges(muon_site)
                or staged_by_site.get(muon_site.id)
                or any(use.kind.value != "energy_barriers" for use in site_usage(document, record))
            )
            if not has_other_usage:
                document.sites.pop(muon_site.id, None)
        document.stopping_sites.pop(record.id, None)
        reconcile_stopping_sites(document)

        self._context.persist_ui_state(
            failure_message="Transition state was removed, but autosave failed."
        )
        self._deps.refresh_site_consumers(False)
        self.refresh_view()
        self._context.status_message(f"Removed transition state '{record.name}'")
        return True

    # --- Saddle / seed linking and NEB peak promotion ---

    def choose_saddle_for_paths(self, keys: Sequence[object]) -> None:
        """Link a transition state to ``keys`` via the Site catalogue, or reset to ``Auto (IDPP)``."""

        document = self._context.document()
        if document is None:
            return
        str_keys = [str(key).strip() for key in keys if str(key).strip()]
        if not str_keys:
            return
        definition = self.active_definition()
        has_existing = any(
            any(self._persisted_saddle_fields(document, definition, key)) for key in str_keys
        )
        if has_existing:
            choice = workflow_table_utils.confirm_choice(
                self.dialog_parent(),
                "Choose saddle / seed",
                "Link a transition state from the Site catalogue, or reset the selected "
                f"{plural(len(str_keys), 'hop')} to Auto (IDPP).",
                choices=(
                    ("pick", "Choose transition state…"),
                    ("auto", f"Use {_AUTO_IDPP_LABEL}"),
                    ("cancel", "Cancel"),
                ),
                default="pick",
                escape="cancel",
            )
            if choice == "auto":
                self.set_path_saddle(str_keys, None)
                return
            if choice != "pick":
                return

        request = SiteSelectionRequest(
            prompt="Select transition state for Energy Barriers",
            many=False,
            verb="Select",
            noun=("transition state", "transition states"),
            allow_unrelaxed=True,
            allow_already_selected=True,
            accepted_kinds="transition_states",
        )
        picked = muon_sites_dialog.choose_sites(
            document,
            request,
            relaxed_with=lambda row: site_relaxed_with_text(
                document, row, self._context.job_output_directory
            ),
            parent=self.dialog_parent(),
        )
        if picked.requested_route:
            self._deps.show_page(picked.requested_route)
            return
        if not picked.keys:
            return
        site_record = stopping_site_by_key(document, picked.keys[0])
        if site_record is None:
            return
        self.set_path_saddle(str_keys, site_record.id)

    def set_path_saddle(self, keys: Sequence[object], saddle_site_id: UUID | str | None) -> bool:
        """Persist ``saddle_site_id`` (or clear to ``Auto (IDPP)``) in ``row_settings`` extras."""

        document = self._context.document()
        if document is None:
            return False
        str_keys = [str(key).strip() for key in dict.fromkeys(keys) if str(key).strip()]
        if not str_keys:
            return False

        record: StoppingSite | None = None
        if saddle_site_id is not None:
            parsed_id = uuid_or_none(saddle_site_id)
            record = document.stopping_sites.get(parsed_id) if parsed_id is not None else None
            if record is None or record.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN:
                self._deps.show_warning(
                    "Invalid transition state",
                    "Choose a transition-state record from the Site catalogue.",
                )
                return False

        neb_by_key = {candidate.key: candidate for candidate in self.neb_candidates()}
        valid_keys = [key for key in str_keys if key in neb_by_key]
        if not valid_keys:
            return False
        states = self.build_states()
        active = [
            key
            for key in valid_keys
            if str(getattr(states.get(key), "status", "")).strip().lower()
            in ACTIVE_WORKFLOW_ROW_STATUSES
        ]
        if active:
            # The one check for every way in: the card, the row menu and Link to this hop.
            self._deps.show_warning(
                "NEB job running",
                "Wait for the hop's NEB job to finish before changing its transition state or seed.",
            )
            return False

        if record is not None:
            saddle_charge = canonical_charge_state(record.charge_state) or None
            mismatched = [
                key
                for key in valid_keys
                if (
                    path_charge := energy_barrier_path_charge_state(
                        document, neb_by_key[key].source
                    )
                )
                is not None
                and saddle_charge is not None
                and path_charge != saddle_charge
            ]
            if mismatched:
                self._deps.show_warning(
                    "Charge-state mismatch",
                    f"'{record.name}' uses {muon_charge_state_label(saddle_charge or '')}, which "
                    "does not match the selected path's muon charge state.",
                )
                return False
            other_host = [
                key
                for key in valid_keys
                if record.host_structure_id is not None
                and (hop_host := _hop_host_structure_id(document, neb_by_key[key].source))
                is not None
                and hop_host != record.host_structure_id
            ]
            if other_host:
                self._deps.show_warning(
                    "Host mismatch",
                    f"'{record.name}' was saved on another host structure. Link a "
                    "transition state saved on the hop's own host.",
                )
                return False

        if record is None:
            for existing_def in self.path_definitions():
                for key in valid_keys:
                    params, advanced, extras = workflow_row_configuration(existing_def, key)
                    if any(extra_key in extras for extra_key in _SADDLE_EXTRA_KEYS):
                        updated_extras = dict(extras)
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            updated_extras.pop(extra_key, None)
                        store_workflow_row_configuration(
                            existing_def,
                            key,
                            row_settings_payload(params, advanced, updated_extras),
                        )
            for key in valid_keys:
                self._clear_external_saddle_links(document, key)
        else:
            definition = self.ensure_definition(valid_keys, hold_record=True)
            if definition is None:
                return False
            for key in valid_keys:
                params, advanced, extras = workflow_row_configuration(definition, key)
                updated_extras = dict(extras)
                updated_extras["saddle_site_id"] = str(record.id)
                updated_extras["saddle_source_key"] = record.source_key
                updated_extras.pop("saddle_stale_reason", None)
                store_workflow_row_configuration(
                    definition, key, row_settings_payload(params, advanced, updated_extras)
                )
                self._clear_external_saddle_links(document, key)

        reconcile_stopping_sites(document)
        self.refresh_view()
        self._context.persist_ui_state(
            failure_message="Energy Barriers saddle link was updated, but autosave failed."
        )
        if record is None:
            self._context.status_message(
                f"Reset {plural(len(valid_keys), 'hop')} to {_AUTO_IDPP_LABEL}"
            )
        else:
            self._context.status_message(
                f"Linked '{record.name}' to {plural(len(valid_keys), 'hop')}"
            )
        return True

    def promote_neb_peak(self, key: str) -> StoppingSite | None:
        """Promote a completed NEB band's strict interior peak image to a transition state."""

        document = self._context.document()
        if document is None or not key:
            return None
        band = self._completed_bands().get(key)
        if band is None:
            self._deps.show_warning(
                "No completed NEB band",
                "Select a path with a completed NEB band to save its peak as a transition state.",
            )
            return None
        images = self._band_images(band.result)
        if images is None:
            self._deps.show_warning(
                "NEB band unavailable",
                "The completed NEB `.ts` trajectory file could not be read.",
            )
            return None
        try:
            record = promote_neb_peak_to_transition_state(document, band.result, images=images)
        except ValueError as exc:
            self._deps.show_warning("Cannot save NEB peak", str(exc))
            return None

        self._context.persist_ui_state(
            failure_message="NEB peak was saved as a transition state, but autosave failed."
        )
        self._deps.refresh_site_consumers(False)
        self.refresh_view()
        view = self._view_getter()
        if view is not None:
            view.transition_state_explorer.set_saved_transition_states(
                self._saved_transition_state_rows(document),
                selected_site_id=str(record.id),
            )
        self._context.status_message(f"Saved NEB peak as transition state '{record.name}'")
        return record

    # --- Hop viewer and step card ---

    def hop_projection(self, key: str) -> EnergyBarrierHopProjection | None:
        """Return what the project's records give for hop ``key``, or ``None`` without a row.

        See :func:`~mufinder.services.energy_barrier_hops.energy_barrier_hop_projection`.
        Only reads; the page's tables are unaffected.
        """

        document = self._context.document()
        if document is None:
            return None
        return energy_barrier_hop_projection(
            document,
            key,
            definition=self.active_definition(),
            definitions=self.definitions(),
            path_definitions=self.path_definitions(),
            band_images=self._band_images,
            output_directory=self._context.job_output_directory,
        )

    def path_preview(self, key: str) -> PathPreview | None:
        """Return what the viewer shows for path ``key`` while it has no band."""

        candidate = next(
            (candidate for candidate in self.candidates() if candidate.key == key), None
        )
        if candidate is None:
            return None
        document = self._context.document()
        assert document is not None
        structure = energy_barrier_path_preview_structure(document, candidate)
        definition = self.active_definition()
        saddle_record, saddle_candidate, saddle_stale_reason = self._resolve_live_saddle(
            document, definition, key
        )
        saddle_cart: tuple[float, float, float] | None = None
        charge_state = charge_state_for_job(candidate.reactant.job)
        if saddle_record is not None and not saddle_stale_reason:
            target_super = self._target_saddle_supercell_fractional(
                document,
                structure,
                candidate.path.start_fractional,
                candidate.path.end_fractional,
                saddle_record,
                saddle_candidate,
                charge_state=charge_state,
            )
            if target_super is not None:
                cart = lattice_frac_to_cart(target_super, structure.lattice_vectors)
                saddle_cart = (float(cart[0]), float(cart[1]), float(cart[2]))

        title_parts = [self._hop_names().get(key, key)]
        notes_parts: list[str] = []
        angle_deg: float | None = None
        summary_parts = [
            f"{candidate.path.length_ang:.4g} Å",
            charge_state_label_for_job(candidate.reactant.job),
            "pristine supercell",
        ]
        raw_source = next(
            (
                source
                for source in energy_barrier_generated_sources(document)
                if str(source.get("key", "")).strip() == key
            ),
            {},
        )
        endpoint_stale_reason = (
            ""
            if self.job_for_neb_source_key(definition, key) is not None
            else energy_barrier_source_stale_reason(document, raw_source)
        )
        if endpoint_stale_reason:
            notes_parts.append(f"Stale endpoint: {endpoint_stale_reason}")
        if saddle_record is not None:
            if saddle_stale_reason:
                notes_parts.append(
                    f"Linked saddle '{saddle_record.name}' is stale: {saddle_stale_reason}"
                )
            elif not endpoint_stale_reason:
                barrier_summary = evaluate_path_barriers(
                    document,
                    reactant=candidate.reactant,
                    product=candidate.product,
                    saddle=saddle_candidate,
                    output_directory=self._context.job_output_directory,
                )
                direct = barrier_summary.direct_saddle
                angle_deg = self._imaginary_mode_angle_for_hop(
                    document,
                    structure,
                    candidate.path.start_fractional,
                    candidate.path.end_fractional,
                    saddle_record,
                    saddle_candidate,
                    charge_state=charge_state,
                )
                if (
                    direct is not None
                    and direct.comparable
                    and direct.classical_forward_eV is not None
                ):
                    title_parts.append(f"linked saddle {saddle_record.name}")
                    summary_parts = _barrier_summary_fragments(direct)
                else:
                    title_parts.append(f"seeded from {saddle_record.name}")
                if angle_deg is not None:
                    title_parts[-1] += f" (imag mode {angle_deg:.1f}° from hop)"
                if direct is not None:
                    notes_parts.extend(direct.incomparability_reasons)
                    notes_parts.extend(direct.provenance_notes)

        return PathPreview(
            structure=structure,
            start_fractional=candidate.path.start_fractional,
            end_fractional=candidate.path.end_fractional,
            title="  ·  ".join(title_parts),
            summary="  ·  ".join(summary_parts),
            saddle_cartesian=saddle_cart,
            notes=" ".join(dict.fromkeys(notes_parts)),
            mode_angle_deg=angle_deg,
            copies=self._hop_copies_finder(document, key, candidate),
        )

    def _hop_copies_finder(
        self,
        document: ProjectDocument,
        key: str,
        candidate: EnergyBarrierSourceCandidate | None,
        frame_structure: Structure | None = None,
    ) -> HopCopies | None:
        """What finds hop ``key``'s symmetry copies in ``frame_structure``'s frame.

        The frame is the initial endpoint's relaxed cell unless another is given.
        ``None`` without the hop. A hop Add hops found is not a hop under the
        symmetry has no copies.
        """

        if candidate is None:
            return None
        raw_source = next(
            (
                source
                for source in energy_barrier_generated_sources(document)
                if str(source.get("key", "")).strip() == key
            ),
            {},
        )
        if invalid_hop_explanation(str(raw_source.get("stale_reason") or "")):
            return _no_hop_copies
        return partial(
            energy_barrier_hop_copies,
            document,
            frame_structure if frame_structure is not None else candidate.reactant.structure,
            charge_state=charge_state_for_job(candidate.reactant.job),
        )

    def show_path(self, key: str) -> None:
        """Show hop ``key`` in the viewer and on the step card; an empty ``key`` empties both."""

        view = self._view_getter()
        if view is None:
            return
        self._card_notes = (key, _NOTES_FRESH, (), ())
        if not key:
            view.clear_neb_preview()
            view.set_hop_card(HopCardModel())
            return
        band = self._completed_bands().get(key)
        if band is not None:
            band_notes = self._show_band(view, key, band)
            self._card_notes = (key, _NOTES_FRESH, (), band_notes)
        else:
            try:
                preview = self.path_preview(key)
            except ValueError as exc:
                preview = None
                view.clear_neb_preview(message=f"{self._hop_names().get(key, key)}: {exc}")
            else:
                if preview is None:
                    view.clear_neb_preview(message="")
            if preview is not None:
                hop = hop_cartesian_vector(
                    preview.start_fractional,
                    preview.end_fractional,
                    preview.structure.lattice_vectors,
                )
                start = lattice_frac_to_cart(
                    preview.start_fractional, preview.structure.lattice_vectors
                )
                view.set_path_preview(
                    structure=preview.structure,
                    start_cartesian=start,
                    end_cartesian=[float(value) + float(step) for value, step in zip(start, hop)],
                    saddle_cartesian=preview.saddle_cartesian,
                    copies=preview.copies,
                )
                if preview.mode_angle_deg is not None:
                    self._card_notes = (
                        key,
                        _NOTES_FRESH,
                        (f"Imaginary mode {preview.mode_angle_deg:.1f}° from the hop",),
                        (),
                    )
        self._card_shown = True
        view.set_hop_card(self.hop_card(key))

    def _show_band(
        self, view: EnergyBarriersWidget, key: str, band: EnergyBarrierCompletedNebCandidate
    ) -> tuple[str, ...]:
        """Show a finished band, each image's energy relative to the initial image.

        Returns the lines the step card adds under the band: the angle between
        the linked saddle's imaginary mode and the band, when it is known.
        """

        hop = self._band_name(key, band)
        document = self._context.document()
        if document is None:
            return ()
        try:
            ts_path = resolve_result_file(band.result, BAND_FILE_KEY, document.project_root)
        except ResultFileNotFoundError as exc:
            view.clear_neb_preview(message=f"{hop}: {exc.short}")
            return ()
        if ts_path is None:
            view.clear_neb_preview(message=f"{hop}: the band file was not found")
            return ()
        images = self._band_images(band.result)
        if images is None:
            view.clear_neb_preview(message=f"{hop}: the band file could not be read")
            return ()
        try:
            distances = band_distances_ang(images)
        except EnergyBarrierError as exc:
            view.clear_neb_preview(message=f"{hop}: {exc}")
            return ()

        initial_energy = images[0].energy
        band_notes = self._band_mode_angle_notes(key, band, images)
        structures = [self._image_structure(band.job.label, image) for image in images]
        copies = (
            self._hop_copies_finder(
                document,
                key,
                next((item for item in self.candidates() if item.key == key), None),
                frame_structure=structures[0],
            )
            if structures
            else None
        )
        view.set_neb_preview(
            image_rows=[
                EnergyBarrierPreviewImageRow(
                    label=f"Image {number}",
                    distance=f"{distance:.3f} Å",
                    energy=format_energy_mev(image.energy - initial_energy, signed=True),
                    distance_value=distance,
                    energy_value=image.energy,
                )
                for number, (image, distance) in enumerate(zip(images, distances), start=1)
            ],
            structures=structures,
            path_name=lambda: self._band_name(key, band),
            provenance=lambda job_id=band.job.id: export_provenance(
                self._context.document(), (job_id,)
            ),
            copies=copies,
        )
        return band_notes

    def _band_mode_angle_notes(
        self,
        key: str,
        band: EnergyBarrierCompletedNebCandidate,
        images: Sequence[TransitionStateImage],
    ) -> tuple[str, ...]:
        """The band's step-card lines: its linked saddle's imaginary mode against the band."""

        document = self._context.document()
        band_notes: list[str] = []
        candidate = next((item for item in self.candidates() if item.key == key), None)
        if document is not None and candidate is not None:
            definition = self.active_definition()
            seed_prov = self._band_seed_provenance(document, band)
            saddle_record, saddle_candidate, saddle_stale_reason = self._effective_saddle_for_band(
                document, definition, key, seed_prov
            )
            if saddle_record is not None and not saddle_stale_reason:
                summary = evaluate_path_barriers(
                    document,
                    reactant=candidate.reactant,
                    product=candidate.product,
                    saddle=saddle_candidate,
                    neb_result=band.result,
                    neb_images=images,
                    output_directory=self._context.job_output_directory,
                )
                if not summary.geometries_differ:
                    angle_deg = self._imaginary_mode_angle_for_band(
                        document,
                        images,
                        saddle_record,
                        saddle_candidate,
                        charge_state=charge_state_for_job(candidate.reactant.job),
                    )
                    if angle_deg is not None:
                        band_notes.append(f"Imaginary mode {angle_deg:.1f}° from the band")
        return tuple(band_notes)

    def _card_notes_for(self, key: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Hop ``key``'s Saddle Hessian and Band notes, worked out again from the project."""

        band = self._completed_bands().get(key)
        if band is not None:
            images = self._band_images(band.result)
            return ((), self._band_mode_angle_notes(key, band, images) if images else ())
        try:
            preview = self.path_preview(key)
        except ValueError:
            return ((), ())
        if preview is None or preview.mode_angle_deg is None:
            return ((), ())
        return ((f"Imaginary mode {preview.mode_angle_deg:.1f}° from the hop",), ())

    # --- the step card ---

    def hop_card(self, key: str) -> HopCardModel:
        """Return what the step card shows for hop ``key``; see :func:`hop_card_model`."""

        view = self._view_getter()
        if not key or view is None:
            return HopCardModel()
        projection = self.hop_projection(key)
        if projection is None:
            return HopCardModel()
        hessian_revision = (
            projection.saddle.phonon_result_id if projection.saddle is not None else None
        )
        notes_key, notes_revision, hessian_notes, band_notes = self._card_notes
        if notes_key != key:
            hessian_notes, band_notes = (), ()
        elif notes_revision is not _NOTES_FRESH and notes_revision != hessian_revision:
            # The linked saddle's Hessian finished, changed or went since the notes were
            # worked out: its mode's angle is worked out again, without redrawing the viewer.
            hessian_notes, band_notes = self._card_notes_for(key)
        self._card_notes = (key, hessian_revision, hessian_notes, band_notes)
        relaxation = projection.saddle_relaxation
        if relaxation is not None and relaxation.row_key:
            self._card_relaxation_binding[key] = (relaxation.row_key, relaxation.job_id)
        else:
            self._card_relaxation_binding.pop(key, None)
        self._card_hessian_binding[key] = {
            line_id: (line.source_key, line.job_id)
            for line_id, line in hessian_card_lines(projection)
        }
        return hop_card_model(
            projection,
            row_status=view.row_status_for_key(key),
            hessian_notes=hessian_notes,
            band_notes=band_notes,
            hessian_scopes=self._hessian_scopes(projection),
            **self._relaxation_comparison(key, projection),
        )

    def _hessian_scopes(self, projection: EnergyBarrierHopProjection) -> dict[str, str]:
        """The Mode Quantum Corrections gives each staged or running Hessian line, by line id."""

        owner = self._deps.muon_hessians
        if owner is None:
            return {}
        scopes: dict[str, str] = {}
        for line_id, line in hessian_card_lines(projection):
            if line.disposition is OwnerDisposition.STAGED:
                scopes[line_id] = owner.hessian_scope(line.source_key)
            elif line.disposition is OwnerDisposition.ACTIVE and line.job_id is not None:
                scopes[line_id] = owner.hessian_scope(line.source_key, line.job_id)
        return {line_id: scope for line_id, scope in scopes.items() if scope}

    def link_transition_state(self, hop_key: str, site_id: str) -> bool:
        """Link saved transition state ``site_id`` to hop ``hop_key`` (Link to this hop)."""

        return self.set_path_saddle([hop_key], site_id)

    def unlink_saddle(self, key: str, *, route: Literal["direct", "neb"]) -> bool:
        """Confirm, then remove hop ``key``'s saddle link so it seeds from Auto (IDPP)."""

        projection = self.hop_projection(key)
        if projection is None or projection.link.is_auto:
            return False
        name = projection.link.name or "the linked transition state"
        title, accept = (
            ("Unlink transition state", "Unlink")
            if route == "direct"
            else ("Reset NEB seed", "Reset to 'Auto'")
        )
        if not workflow_table_utils.confirm_destructive(
            self.dialog_parent(),
            title,
            f"Unlink '{name}' from '{projection.name}'?",
            "The hop loses its direct barrier, and its NEB starts from Auto (IDPP). The "
            "transition state stays in the Site catalogue.",
            accept_label=accept,
            reject_label="Cancel",
        ):
            return False
        return self.set_path_saddle([key], None)

    def run_card_action(self, action: str, key: str) -> None:
        """Carry out step-card ``action`` for hop ``key``."""

        view = self._view_getter()
        if view is None or not key:
            return
        projection = self.hop_projection(key)
        site_id = (
            str(projection.link.site_id)
            if projection is not None and projection.link.site_id is not None
            else ""
        )
        if action == "choose_ts":
            view.open_choose_dialog(key)
        elif action == "unlink":
            self.unlink_saddle(key, route="direct")
        elif action == "reset_auto":
            self.unlink_saddle(key, route="neb")
        elif action == "choose_seed":
            self.choose_saddle_for_paths([key])
        elif action in _RELAXATION_CARD_ACTIONS and projection is not None:
            self.run_relaxation_action(action, key)
        elif (
            action == "run_missing_hessians" or action in HESSIAN_ROW_ACTIONS
        ) and projection is not None:
            self.run_hessian_action(action, key)
        elif action == "run_hessian" and site_id:
            self.run_transition_state_hessian(site_id)
        elif action == "open_modes" and site_id:
            self.open_transition_state_modes(site_id)
        elif action in ("open_initial_modes", "open_final_modes") and projection is not None:
            line = (
                projection.initial_hessian
                if action == "open_initial_modes"
                else projection.final_hessian
            )
            if line is not None and line.result_id is not None:
                if self._deps.open_phonon_analysis is not None:
                    self._deps.open_phonon_analysis(str(line.result_id))
        elif action == "nudge" and site_id:
            self.nudge_transition_state_off_ridge_action(site_id, hop_key=key)
        elif action == "mark_stopping" and site_id:
            self.mark_transition_state_as_stopping_site(site_id)
        elif action == "configure":
            self.configure_paths([key])
        elif action == "run_local":
            self.submit([key], target="local")
        elif action == "run_cluster":
            self.submit([key], target="cluster")
        elif action == "cancel":
            if workflow_table_utils.confirm_cancel_calculations(self.dialog_parent(), 1):
                view.cancel_requested.emit([key])
        elif action == "inspect":
            view.inspect_failed_requested.emit([key])
        elif action == "save_peak":
            self.promote_neb_peak(key)

    def run_relaxation_action(self, action: str, key: str) -> bool:
        """Carry out the Relaxation line's ``action`` for hop ``key`` through Muon Sites.

        Checked again first: the action must still show for the relaxation as
        it stands, and a button that acts on a row or a job acts only on the
        row and job the card showed, so a job that finished or a row that
        changed meanwhile is left alone and the card is shown afresh. The card
        stays on the hop, and the keyboard focus goes to the line's next
        button; an action that was dismissed (``Configure…`` closed with
        Escape, say) keeps it on its own button. Returns whether the action was
        carried out.
        """

        if self._owner_action_busy:
            return False
        self._owner_action_busy = True
        try:
            done = self._run_relaxation_action(action, key)
        finally:
            self._owner_action_busy = False
        if action == "show_relaxation" and done:
            return True
        self.refresh_view()
        view = self._view_getter()
        if view is not None and view.current_hop_key() == key:
            card = view.hop_card
            following = _RELAXATION_NEXT_FOCUS.get(action, ())
            if not card.focus_line_action(
                "relaxation", following if done else (action, *following)
            ):
                card.scroll_area().setFocus()
        return done

    def _run_relaxation_action(self, action: str, key: str) -> bool:
        owner = self._deps.saddle_relaxations
        projection = self.hop_projection(key)
        document = self._context.document()
        if owner is None or projection is None or projection.link.site_id is None:
            return False
        offered = relaxation_card_actions(projection).get(action)
        line = projection.saddle_relaxation
        shown_row, shown_job = self._card_relaxation_binding.get(key, ("", None))
        current = (line.row_key, line.job_id) if line is not None and line.row_key else ("", None)
        if (
            offered is None
            or not offered.visible
            or (action in RELAXATION_ROW_ACTIONS and current != (shown_row, shown_job))
        ):
            self._context.status_message(
                "The transition state's relaxation changed; the card shows it as it is now"
            )
            return False
        site_id = str(projection.link.site_id)
        row_key = current[0]
        if action == "stage_relaxation":
            return bool(self.stage_transition_state_relaxation(site_id, hop_key=key, refresh=False))
        if action in _RELAXATION_PAGE_ROW_ACTIONS:
            # The page's row under that key must be this transition state's, not another
            # site's that took its label.
            found = self._transition_state_site(document, site_id) if document else None
            page_site = owner.row_site(row_key)
            if found is None or page_site != found[1].id:
                self._context.status_message(
                    "Muon Sites > Relaxations does not list this relaxation's row"
                    if page_site is None
                    else "Muon Sites > Relaxations lists another site's row under this "
                    "relaxation's name; the card leaves it alone"
                )
                return False
        if action == "show_relaxation":
            return owner.show_row(row_key)
        if action == "configure_relaxation":
            return owner.configure_row(row_key)
        if action in ("run_relaxation_local", "run_relaxation_cluster"):
            target: Literal["local", "cluster"] = (
                "local" if action == "run_relaxation_local" else "cluster"
            )
            return owner.run_row(row_key, target=target)
        if action == "remove_relaxation":
            name = projection.link.name or "this transition state"
            note = (
                f"It is the relaxation of the transition state '{name}', which stays in "
                "the Site catalogue and can be staged again."
            )
            if owner.remove_row(row_key, note=note):
                return True
            self._context.status_message("The relaxation's row was kept")
            return False
        job_id = current[1]
        if job_id is None:
            return False
        if action == "inspect_relaxation":
            if owner.inspect_row_failure(row_key, job_id):
                return True
            self._context.status_message(
                "Muon Sites does not list this relaxation's job; inspect it from the Job Dashboard"
            )
            return False
        # cancel_relaxation
        if not self._confirm_relaxation_cancel(projection):
            return False
        if not owner.cancel_row_job(row_key, job_id):
            self._context.status_message(
                "The transition state's relaxation had already finished; nothing was cancelled"
            )
            return False
        return True

    def _confirm_relaxation_cancel(self, projection: EnergyBarrierHopProjection) -> bool:
        """Ask before cancelling the saddle's relaxation, naming the other hops that link it."""

        name = projection.link.name or "the linked transition state"
        site_id = projection.link.site_id
        others = (
            [
                hop
                for hop in hops_linking_transition_state(
                    self._context.document(),
                    self.active_definition(),
                    self.path_definitions(),
                    site_id,
                )
                if hop != projection.key
            ]
            if site_id is not None
            else []
        )
        hop_names = self._hop_names()
        names = [hop_names.get(hop, hop) for hop in others]
        detail = (
            f"{plural(len(others), 'other hop links', 'other hops link')} this transition state "
            f"and will lose its relaxation too: {', '.join(names)}."
            if others
            else "The transition state stays in the Site catalogue and can be relaxed again."
        )
        return workflow_table_utils.confirm_destructive(
            self.dialog_parent(),
            "Cancel relaxation",
            f"Cancel the relaxation of '{name}'?",
            detail,
            accept_label="Cancel relaxation",
            reject_label=workflow_table_utils.DONT_CANCEL_TEXT,
        )

    def run_hessian_action(self, action: str, key: str) -> bool:
        """Carry out a Hessian line's ``action`` for hop ``key`` through Quantum Corrections.

        ``run_missing_hessians`` submits a muon-only Hessian for each of the
        hop's lines Quantum Corrections has neither a row nor a job for, in one
        submission to one target (:meth:`run_missing_hessians`). The other
        actions act on one line's row, as the Relaxation line's do
        (:meth:`run_relaxation_action`): checked again first, acting only on
        the source and job the card showed, one action at a time, and leaving
        the focus on the line's next button, or on its own button when the
        action was dismissed. Returns whether the action was carried out.
        """

        if self._owner_action_busy:
            return False
        self._owner_action_busy = True
        try:
            if action == "run_missing_hessians":
                done = self.run_missing_hessians(key)
            else:
                done = self._run_hessian_row_action(action, key)
        finally:
            self._owner_action_busy = False
        if action in HESSIAN_ROW_ACTIONS and HESSIAN_ROW_ACTIONS[action][1] == "show" and done:
            return True
        self.refresh_view()
        view = self._view_getter()
        if view is None or view.current_hop_key() != key:
            return done
        card = view.hop_card
        if action == "run_missing_hessians":
            # Once submitted, the first Hessian line's Cancel; dismissed, the button itself.
            if done:
                cancels = [
                    (line_id, hessian_action_id("cancel", role))
                    for line_id, role in HESSIAN_LINE_ROLES.items()
                ]
                line_id, cancel = next(
                    (
                        (line_id, cancel)
                        for line_id, cancel in cancels
                        if cancel in card.visible_action_ids()
                    ),
                    ("hessian", ""),
                )
                focused = card.focus_line_action(line_id, (cancel,) if cancel else ())
            else:
                # Dismissed: the button again; with nothing left to run it is gone, and the
                # focus stays where it is.
                focused = (
                    card.focus_line_action("hessian_batch", ("run_missing_hessians",))
                    or "run_missing_hessians" not in card.visible_action_ids()
                )
        else:
            line_id, verb = HESSIAN_ROW_ACTIONS[action]
            role = HESSIAN_LINE_ROLES[line_id]
            following = tuple(
                hessian_action_id(item, role) for item in _HESSIAN_NEXT_FOCUS.get(verb, ())
            )
            focused = card.focus_line_action(line_id, following if done else (action, *following))
        if not focused:
            card.scroll_area().setFocus()
        return done

    def run_missing_hessians(self, key: str) -> bool:
        """Submit a muon-only Hessian for each of hop ``key``'s missing Hessian lines, as one Run.

        Where the hop has more than one place to run, one question asks
        where; then Quantum Corrections submits them
        (``run_missing_muon_hessians``), asking its own pre-screen question
        for an unrelaxed saddle. Each source is checked again there and at
        acceptance against this hop's lines as they stand then, so one that
        is no longer missing, or is no longer this hop's (a reclassified
        site), is left out. Nothing that has a result or a job is run again.
        The status bar says what became of each in one sentence. Returns
        whether any was submitted.
        """

        owner = self._deps.muon_hessians
        projection = self.hop_projection(key)
        if owner is None or projection is None:
            return False
        offered = hessian_card_actions(projection).get("run_missing_hessians")
        missing = missing_hessian_lines(projection)
        if offered is None or not offered.enabled or not missing:
            self._context.status_message(
                "This hop's Hessians changed; the card shows them as they are now"
            )
            return False
        roles = {
            line.source_key: hessian_role_word(projection, line_id) for line_id, line in missing
        }
        # The geometry each was offered on: one relaxed again while a question is
        # open keeps its key, so the recheck compares geometries too.
        offered_geometry = {source_key: self._source_geometry(source_key) for source_key in roles}
        target: Literal["local", "cluster"] = "local"
        if self._deps.has_cluster_profiles():
            choice = workflow_table_utils.confirm_choice(
                self.dialog_parent(),
                "Run missing Hessians",
                f"Choose where to run {plural(len(missing), 'muon-only Hessian')}: "
                f"{listed([f'the {role}' for role in roles.values()])}.",
                choices=(
                    ("local", "Run locally"),
                    ("cluster", "Run on cluster"),
                    ("cancel", "Cancel"),
                ),
                default="cancel",
                escape="cancel",
            )
            if choice not in ("local", "cluster"):
                return False
            target = choice  # type: ignore[assignment]

        def _recheck(source_keys: Sequence[str]) -> dict[str, str]:
            # One look at the hop as it stands now for the whole batch.
            now = self.hop_projection(key)
            if now is None or now.is_stale or now.is_result_only:
                return {source_key: "the hop can no longer be run" for source_key in source_keys}
            lines = {line.source_key: line for _line_id, line in hessian_card_lines(now)}
            reasons: dict[str, str] = {}
            for source_key in source_keys:
                line = lines.get(source_key)
                if line is None:
                    reasons[source_key] = "no longer part of this hop"
                elif line.disposition is OwnerDisposition.INELIGIBLE:
                    reasons[source_key] = (
                        line.reason.rstrip(".").lower() if line.reason else "no longer eligible"
                    )
                elif line.disposition is not OwnerDisposition.MISSING:
                    reasons[source_key] = "no longer missing"
                elif self._source_geometry(source_key) != offered_geometry.get(source_key):
                    reasons[source_key] = "its geometry changed"
            return reasons

        outcomes = owner.run_missing_muon_hessians(list(roles), target=target, recheck=_recheck)
        self._context.status_message(hessian_batch_status(outcomes, roles))
        return any(item.outcome == "submitted" for item in outcomes)

    def _source_geometry(self, source_key: str) -> str | None:
        """The fingerprint of the geometry a Hessian of ``source_key`` would run on now."""

        candidate = phonon_source_candidate_by_key(
            self._context.document(), source_key, include_unrelaxed_transition_states=True
        )
        return phonon_source_geometry_fingerprint(candidate) if candidate is not None else None

    def _run_hessian_row_action(self, action: str, key: str) -> bool:
        owner = self._deps.muon_hessians
        projection = self.hop_projection(key)
        if owner is None or projection is None:
            return False
        line_id, verb = HESSIAN_ROW_ACTIONS[action]
        offered = hessian_card_actions(projection).get(action)
        line = dict(hessian_card_lines(projection)).get(line_id)
        current = (line.source_key, line.job_id) if line is not None else None
        if (
            offered is None
            or not offered.visible
            or line is None
            or current != self._card_hessian_binding.get(key, {}).get(line_id)
        ):
            self._context.status_message("This Hessian changed; the card shows it as it is now")
            return False
        source_key = line.source_key
        if verb == "show":
            if owner.show_row(source_key, line.job_id):
                return True
            self._context.status_message("Quantum Corrections does not list this Hessian's row")
            return False
        if verb in ("configure", "run_local", "run_cluster") and not owner.shows_row(
            source_key, line.job_id
        ):
            self._context.status_message(
                "Quantum Corrections does not show this Hessian's row; open it from that page"
            )
            return False
        if verb == "configure":
            return owner.configure_row(source_key, line.job_id)
        if verb in ("run_local", "run_cluster"):
            target: Literal["local", "cluster"] = "local" if verb == "run_local" else "cluster"
            return owner.run_row(source_key, target=target, job_id=line.job_id)
        job_id = line.job_id
        if job_id is None:
            return False
        if verb == "inspect":
            if owner.inspect_row_failure(source_key, job_id):
                return True
            self._context.status_message(
                "Quantum Corrections does not list this Hessian's job; inspect it from the "
                "Job Dashboard"
            )
            return False
        # cancel
        if not self._confirm_hessian_cancel(projection, line_id, line):
            return False
        if not owner.cancel_row_job(source_key, job_id):
            document = self._context.document()
            job = document.jobs.get(job_id) if document is not None else None
            if job is not None and job.status == JobStatus.ACTIVE:
                self._context.status_message(
                    "Quantum Corrections does not show this Hessian's job; cancel it from the "
                    "Job Dashboard"
                )
            else:
                self._context.status_message(
                    "The Hessian had already finished; nothing was cancelled"
                )
            return False
        return True

    def _confirm_hessian_cancel(
        self, projection: EnergyBarrierHopProjection, line_id: str, line: MuonHessianLine
    ) -> bool:
        """Ask before cancelling a Hessian, naming its site and the other hops that use it.

        A saddle's Hessian is used by every hop that links the transition
        state, an endpoint's by every hop that starts or ends at the site.
        """

        owner = self._deps.muon_hessians
        # The page's name carries its own quotes (``'8g · site 1' (positive muon)``).
        name = owner.site_name(line.source_key) if owner is not None else f"'{line.source_key}'"
        document = self._context.document()
        if line_id == "hessian":
            site_id = projection.link.site_id
            using = (
                hops_linking_transition_state(
                    document, self.active_definition(), self.path_definitions(), site_id
                )
                if site_id is not None
                else ()
            )
        else:
            using = hops_through_site(document, line.source_key)
        others = [hop for hop in using if hop != projection.key]
        hop_names = self._hop_names()
        names = [hop_names.get(hop, hop) for hop in others]
        if len(names) > _HOPS_NAMED:
            names = [*names[:_HOPS_NAMED], f"{len(names) - _HOPS_NAMED} more"]
        detail = (
            f"{plural(len(others), 'other hop uses', 'other hops use')} this Hessian and will "
            f"lose it too: {listed(names)}."
            if others
            else "The site stays in Quantum Corrections, where its Hessian can be run again."
        )
        return workflow_table_utils.confirm_destructive(
            self.dialog_parent(),
            "Cancel muon Hessian",
            f"Cancel the muon Hessian of {name}?",
            detail,
            accept_label="Cancel Hessian",
            reject_label=workflow_table_utils.DONT_CANCEL_TEXT,
        )

    def _band_name(self, key: str, band: EnergyBarrierCompletedNebCandidate) -> str:
        """The name the page gives the band of path ``key``: its row's hop, or its sites or job."""

        document = self._context.document()
        source = energy_barrier_neb_sources_by_job_id(document, self.definitions()).get(band.job.id)
        return self._hop_names().get(key) or energy_barrier_band_hop_name(document, band, source)

    def _completed_bands(self) -> dict[str, EnergyBarrierCompletedNebCandidate]:
        """Return each finished band under its path's key, or its result's without a path."""

        return completed_energy_barrier_bands_by_key(self._context.document(), self.definitions())

    def _hop_names(self) -> dict[str, str]:
        """Return each eligible path's name, as the page's rows and step card give it."""

        return energy_barrier_hop_names(self._context.document(), self.candidates())

    def _image_structure(self, job_label: str, image: TransitionStateImage) -> Structure:
        lattice = [list(vector) for vector in image.lattice_vectors]
        document = self._context.document()
        return Structure(
            label=f"{job_label} {image.label}",
            origin="energy_barriers_neb_preview",
            lattice_vectors=lattice,
            species=list(image.species),
            fractional_positions=[
                list(lattice_cart_to_frac(position, lattice))
                for position in image.cartesian_positions
            ],
            parent_structure_id=document.project.host_structure_id
            if document is not None
            else None,
            properties={
                "pbc": [True, True, True],
                "source_image_label": image.label,
                "reaction_coordinate": image.reaction_coordinate,
                "energy_eV": image.energy,
            },
        )

    # --- definitions and rows ---

    def task_farming_for_job(self, job: Job) -> tuple[bool, int | None] | None:
        """Return ``(farming_enabled, num_farms)`` for a NEB job."""

        if job.calc_type != NUDGED_ELASTIC_BAND_CALC_TYPE:
            return None
        return self.row_task_farming(job, self.definition_and_key_for_job)

    def ensure_definition(
        self, source_keys: Sequence[str], *, hold_record: bool = False
    ) -> CalculationDefinition | None:
        """Return the active NEB definition with the selected paths added, creating one if needed."""

        document = self._context.document()
        if document is None:
            return None
        neb_candidates = {candidate.key: candidate for candidate in self.neb_candidates()}
        candidates = [neb_candidates[key] for key in source_keys if key in neb_candidates]
        if not candidates:
            return None
        structure_ids = _source_ids(candidates, ("reactant_structure_id", "product_structure_id"))
        site_ids = _source_ids(candidates, ("reactant_site_id", "product_site_id"))
        definition = self.active_definition()
        if definition is not None:
            for structure_id in structure_ids:
                if structure_id not in definition.input_structure_ids:
                    definition.input_structure_ids.append(structure_id)
            for site_id in site_ids:
                if site_id not in definition.input_site_ids:
                    definition.input_site_ids.append(site_id)
            config = definition.parameters.setdefault("configuration", {})
            if isinstance(config, dict):
                config.setdefault("method", "NEB")
                config["sources"] = merge_serialized_sources(
                    config.get("sources", []),
                    serialize_energy_barrier_neb_sources(document, source_keys),
                    key_field="key",
                )
            return definition

        return self._context.project_service.register_nudged_elastic_band_definition(
            document,
            input_structure_ids=structure_ids,
            input_site_ids=site_ids,
            parameters={
                "method": "NEB",
                "sources": serialize_energy_barrier_neb_sources(document, source_keys),
            },
            output_directory=document.project_root / "files" / "energy_barriers_neb",
            **({"hold_record": self._held_records.append} if hold_record else {}),
        )

    def remove_labels_from_definition(
        self, definition: CalculationDefinition, labels: Collection[str]
    ) -> bool:
        document = self._context.document()
        if document is None:
            return False
        return remove_source_keys_from_definition(document, definition, labels)

    def remove_rows(self, labels: Iterable[str]) -> tuple[UUID, ...]:
        """Drop the paths ``labels`` name from the form state and every definition."""

        document = self._context.document()
        if document is None:
            return ()
        keys = set(labels)
        remove_generated_sources(document, keys)
        form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
        if isinstance(form_state, dict):
            form_rows = form_state.get("row_settings")
            if isinstance(form_rows, dict):
                for key in keys:
                    form_rows.pop(key, None)
                if not form_rows:
                    form_state.pop("row_settings", None)
        return tuple(
            definition.id
            for definition in self.path_definitions()
            if self.remove_labels_from_definition(definition, keys)
        )

    # --- path removal: the hooks of the base's ``remove_keys`` ---

    def removal_items(self, keys: Sequence[object]) -> list[JobCleanupItem]:
        """Return one item per job each path of ``keys`` is bound to, in the order given."""

        path_keys = [key for key in (str(raw).strip() for raw in keys) if key]
        if self._context.document() is None:
            return self.row_removal_items(path_keys, lambda _key: ())
        names = {row.key: row.hop for row in self._path_rows()}
        bound = self.jobs_for_removed_sources(path_keys)
        output_directory = self._context.definition_output_directory
        return self.row_removal_items(
            path_keys,
            lambda key: [
                (job, output_directory(definition) if definition is not None else None)
                for definition, job in bound.get(key, [])
            ],
            row_name=lambda key: names.get(key, key),
        )

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        """Save: a path that stays lost the jobs of ``cleaned``, which are gone from disk."""

        self.autosave_after_removal()

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop the paths ``removed`` from the form state and every definition, then save."""

        self.remove_rows(removed_row_keys(removed))
        self.autosave_after_removal()

    # --- configuration ---

    def configure_paths(self, keys: Iterable[object]) -> None:
        """Open the NEB dialog for the paths ``keys`` name, once each, and store what it accepts."""

        self.configure_sources(list(dict.fromkeys(str(key) for key in keys)))

    def confirm_configuration_change(
        self,
        keys: Sequence[str],
        result: SourceConfigureResult,
        extras: Mapping[str, object],
    ) -> bool:
        """Return ``True``: a path's completed result is never replaced by running it again."""

        return True

    def completed_jobs_to_run_again(self, plan: WorkflowSubmissionPlan) -> list[Job]:
        """Return none: a path never reads ``edited``, so no completed job starts again."""

        return []

    def dialog_parent(self) -> object:
        """Return the window the NEB dialog opens over."""

        return self._deps.dialog_parent()

    def run_configure_dialog(self, request: SourceConfigureRequest) -> SourceConfigureResult | None:
        """Run the NEB Configure dialog, with its farm count, on ``request``."""

        return run_source_configure_dialog(
            partial(
                NudgedElasticBandConfigDialog,
                specs=with_parameter_defaults(self.parameter_specs(), request.default_overrides),
                num_farms=request.num_farms,
                num_farms_mixed=request.num_farms_mixed,
                intro_text=request.intro_text,
                read_only=request.read_only,
                species_options=request.species_options,
                parent=self.dialog_parent(),
            ),
            request,
            extras=lambda dialog: (
                {"num_farms": dialog.num_farms()} if dialog.num_farms_edited() else {}
            ),
        )

    @staticmethod
    def parameter_specs() -> list[KeywordSpec]:
        """Return the NEB Configure dialog's parameter surface."""

        specs = build_workflow_parameter_surface(
            workflow_stage="energy_barriers",
            basic_names=_KEYWORD_NAMES,
        )
        return [
            replace(spec, unit=_FORCE_TOL_UNIT, default_value=_DEFAULT_FORCE_TOL)
            if spec.name == "tssearch_force_tol"
            else spec
            for spec in specs
        ]

    def _structure_has_spins(self, structure: Structure | None) -> bool:
        return structure is not None and has_nonzero_spins(
            self._context.project_service.structure_atomic_spins(structure)
        )

    def _reactant_job_for_source(
        self,
        candidate: EnergyBarrierSourceCandidate | None,
        source: Mapping[str, object] | None = None,
    ) -> Job | None:
        if candidate is not None:
            return candidate.reactant.job
        if source is None or (document := self._context.document()) is None:
            return None
        reactant_job_id = uuid_from_source(source, "reactant_job_id")
        if reactant_job_id is not None:
            job = document.jobs.get(reactant_job_id)
            if job is not None:
                return job
        reactant_run_id = uuid_from_source(source, "reactant_run_id")
        if reactant_run_id is not None:
            run = document.runs.get(reactant_run_id)
            if run is not None:
                return document.jobs.get(run.job_id)
        return None

    def _reactant_defaults_for_candidate(
        self,
        candidate: EnergyBarrierSourceCandidate | None,
        source_defaults_cache: dict[UUID, dict[str, object]] | None = None,
        *,
        source: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        reactant_job = self._reactant_job_for_source(candidate, source)
        if reactant_job is None:
            return {}
        reactant_job_id = reactant_job.id
        if source_defaults_cache is not None and reactant_job_id in source_defaults_cache:
            return source_defaults_cache[reactant_job_id]
        reactant_defaults = source_relaxation_parameter_values(
            reactant_job, self._context.job_output_directory
        )
        if source_defaults_cache is not None:
            source_defaults_cache[reactant_job_id] = reactant_defaults
        return reactant_defaults

    def _row_spin_default(
        self,
        reactant_defaults: Mapping[str, object],
        reactant_structure: Structure | None,
    ) -> bool | None:
        if "spin_polarized" in reactant_defaults:
            return bool(reactant_defaults["spin_polarized"])
        if self._structure_has_spins(reactant_structure):
            return True
        return None

    def _project_parameter_values(
        self, *, target_lattice: list[list[float]] | None = None
    ) -> dict[str, object]:
        document = self._context.document()
        if document is None:
            return {}
        return project_convergence_parameter_values(document.project, target_lattice=target_lattice)

    def row_configuration(
        self,
        definition: CalculationDefinition | None,
        key: str,
        *,
        target_lattice: list[list[float]] | None = None,
        source_candidate: EnergyBarrierSourceCandidate | None = None,
        source_defaults_cache: dict[UUID, dict[str, object]] | None = None,
        reactant_structure: Structure | None = None,
        source: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, object], tuple[str, ...], dict[str, object]]:
        """Return a path's effective ``(parameter values, advanced names, extras)``."""

        params, advanced, extras = workflow_row_configuration(definition, key)
        params = strip_legacy_energy_barrier_params(params)
        advanced = (
            *advanced,
            *(name for name in _ADD_PARAMETER_NEB_KEYWORDS if name in params),
        )
        values = self._project_parameter_values(target_lattice=target_lattice)
        candidate = (
            source_candidate
            if source_candidate is not None
            else next((candidate for candidate in self.candidates() if candidate.key == key), None)
        )
        effective_source = source
        if candidate is None and effective_source is None:
            neb_candidate = next(
                (item for item in self.neb_candidates() if item.key == key),
                None,
            )
            if neb_candidate is not None:
                effective_source = neb_candidate.source
        reactant_defaults = self._reactant_defaults_for_candidate(
            candidate, source_defaults_cache, source=effective_source
        )
        values.update(reactant_defaults)
        drop_explicit_conflicts(values, explicit_names=reactant_defaults)
        effective_reactant = (
            candidate.reactant.structure if candidate is not None else reactant_structure
        )
        if (
            effective_reactant is None
            and effective_source is not None
            and (document := self._context.document()) is not None
        ):
            effective_reactant = document.structures.get(
                uuid_from_source(effective_source, "reactant_structure_id")
            )
        spin_default = self._row_spin_default(reactant_defaults, effective_reactant)
        if "spin_polarized" not in values and spin_default is not None:
            values["spin_polarized"] = spin_default
        values.setdefault("tssearch_max_path_points", _DEFAULT_IMAGES)
        values.update(params)
        drop_explicit_conflicts(values, explicit_names=params)
        try:
            image_count = int(values.get("tssearch_max_path_points"))
        except (TypeError, ValueError):
            image_count = None
        if image_count is not None and image_count % 2 == 0:
            values["tssearch_max_path_points"] = image_count + 1
        return values, advanced, extras

    def configure_request(self, keys: Sequence[str]) -> SourceConfigureRequest | None:
        """Return what the NEB Configure dialog opens with for the paths ``keys`` name."""

        document = self._context.document()
        if document is None:
            return None
        neb_candidates = {candidate.key: candidate for candidate in self.neb_candidates()}
        candidates = [neb_candidates[key] for key in keys if key in neb_candidates]
        if not candidates:
            return None
        definition = self.active_definition()
        source_candidates = {candidate.key: candidate for candidate in self.candidates()}
        source_defaults_cache: dict[UUID, dict[str, object]] = {}
        values_by_key: list[dict[str, object]] = []
        defaults_by_key: list[dict[str, object]] = []
        row_default_overrides: list[dict[str, object]] = []
        advanced_names: set[str] = set()
        reactant_structures: list[Structure | None] = []
        num_farms_values: list[int] = []
        for candidate in candidates:
            reactant_structure = document.structures.get(
                uuid_from_source(candidate.source, "reactant_structure_id")
            )
            reactant_structures.append(reactant_structure)
            source_candidate = source_candidates.get(candidate.key)
            path = {
                "target_lattice": reactant_structure.lattice_vectors
                if reactant_structure is not None
                else None,
                "source_candidate": source_candidate,
                "source_defaults_cache": source_defaults_cache,
                "reactant_structure": reactant_structure,
                "source": candidate.source,
            }
            values, row_advanced_names, extras = self.row_configuration(
                definition, candidate.key, **path
            )
            values_by_key.append(without_unset_optional_bools(values))
            # The path with no settings of its own, which Reset goes back to.
            defaults_by_key.append(
                without_unset_optional_bools(self.row_configuration(None, candidate.key, **path)[0])
            )
            reactant_defaults = self._reactant_defaults_for_candidate(
                source_candidate, source_defaults_cache, source=candidate.source
            )
            spin_default = self._row_spin_default(reactant_defaults, reactant_structure)
            row_default_overrides.append(
                {"spin_polarized": spin_default} if spin_default is not None else {}
            )
            advanced_names.update(row_advanced_names)
            num_farms_values.append(num_farms_from_extras(extras))
        states = self.build_states()
        read_only = any(
            not workflow_row_state_is_configurable(states, candidate.key)
            and not self._is_only_saddle_stale(document, definition, candidate)
            for candidate in candidates
        )
        hop_names = self._hop_names()
        unnamed = {candidate.key for candidate in candidates} - hop_names.keys()
        if unnamed:
            sources = energy_barrier_neb_sources_by_job_id(document, self.definitions())
            for key, band in self._completed_bands().items():
                if key in unnamed:
                    hop_names[key] = energy_barrier_band_hop_name(
                        document, band, sources.get(band.job.id)
                    )
        paths = [
            _hop_heading(document, candidate, hop_names.get(candidate.key))
            for candidate in candidates
        ]
        default_overrides = shared_parameter_values(row_default_overrides)
        num_farms_mixed = len(set(num_farms_values)) > 1
        return SourceConfigureRequest(
            keys=tuple(candidate.key for candidate in candidates),
            row_values=tuple(values_by_key),
            advanced_names=frozenset(advanced_names),
            title="Inspect NEB parameters" if read_only else "Configure NEB parameters",
            intro_text=included_rows_text("paths", paths),
            intro_full_text=included_rows_text("paths", paths, every=True),
            read_only=read_only,
            num_farms=1 if num_farms_mixed else num_farms_values[0],
            num_farms_mixed=num_farms_mixed,
            species_options=merge_species_options(reactant_structures),
            default_overrides=default_overrides,
            row_defaults=tuple(defaults_by_key),
        )

    def apply_configuration(
        self,
        keys: Sequence[str],
        result: SourceConfigureResult,
        extras: Mapping[str, object],
    ) -> None:
        """Store an accepted NEB Configure dialog on every path ``keys`` name.

        Preserves each path's per-row saddle link extras (``saddle_site_id``,
        ``saddle_source_key``, ``saddle_stale_reason``) alongside the updated
        NEB parameters and task-farm count.
        """

        definition = self.ensure_definition(keys)
        if definition is None:
            return
        document = self._context.document()
        spin_reset = "spin_polarized" in result.reset_names
        check_spin_unset = (
            not spin_reset
            and "spin_polarized" not in result.values
            and "spin_polarized" not in result.untouched_mixed
        )
        need_candidates = spin_reset or check_spin_unset
        neb_candidates = (
            {candidate.key: candidate for candidate in self.neb_candidates()}
            if need_candidates
            else {}
        )
        source_candidates = (
            {candidate.key: candidate for candidate in self.candidates()} if need_candidates else {}
        )
        source_defaults_cache: dict[UUID, dict[str, object]] = {}
        for key in keys:
            # A parameter reset to each path's own default is no longer the path's own.
            row_values = {
                name: value
                for name, value in result.values.items()
                if name not in result.reset_names & result.untouched_mixed
            }
            if need_candidates and document is not None:
                neb_candidate = neb_candidates.get(key)
                reactant_structure = (
                    document.structures.get(
                        uuid_from_source(neb_candidate.source, "reactant_structure_id")
                    )
                    if neb_candidate is not None
                    else None
                )
                reactant_defaults = self._reactant_defaults_for_candidate(
                    source_candidates.get(key),
                    source_defaults_cache,
                    source=neb_candidate.source if neb_candidate is not None else None,
                )
                spin_default = self._row_spin_default(reactant_defaults, reactant_structure)
                if spin_reset:
                    if spin_default is not None:
                        row_values["spin_polarized"] = spin_default
                    else:
                        row_values.pop("spin_polarized", None)
                elif check_spin_unset and spin_default is not None:
                    row_values["spin_polarized"] = None
            _existing_params, _existing_adv, existing_extras = workflow_row_configuration(
                definition, key
            )
            merged_extras = {
                extra_key: existing_extras[extra_key]
                for extra_key in _SADDLE_EXTRA_KEYS
                if extra_key in existing_extras
            }
            if not merged_extras and document is not None:
                raw_sid, raw_skey, raw_stale = self._persisted_saddle_fields(document, None, key)
                if raw_sid is not None:
                    merged_extras["saddle_site_id"] = str(raw_sid)
                if raw_skey:
                    merged_extras["saddle_source_key"] = raw_skey
                if raw_stale:
                    merged_extras["saddle_stale_reason"] = raw_stale
                if merged_extras:
                    self._clear_external_saddle_links(document, key)
            if "num_farms" in existing_extras:
                merged_extras["num_farms"] = num_farms_from_extras(existing_extras)
            merged_extras.update(extras)
            payload = row_settings_payload(row_values, result.advanced_names, merged_extras)
            store_workflow_row_configuration(
                definition,
                key,
                batch_row_payload(
                    definition, key, payload, result.untouched_mixed - result.reset_names
                ),
            )
        self.refresh_view()
        self._context.persist_ui_state(
            failure_message="Energy Barriers NEB configuration was updated, but autosave failed."
        )

    # --- submission contract ---

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Validate the paths' endpoints, saddles, charge states and host match before submission."""

        document = self._context.document()
        if document is None:
            return True
        states = self.build_states()
        candidates_by_key = {candidate.key: candidate for candidate in self.neb_candidates()}
        sources_by_key = {
            candidate.key: candidate.source
            for candidate in energy_barrier_neb_source_candidates(document, include_stale=True)
        }
        for key in keys:
            key_str = str(key).strip()
            state = states.get(key_str)
            # A row with a job reads its job's state, so its own reason is checked too.
            source = sources_by_key.get(key_str)
            reason = (
                state.error_message
                if state is not None and state.status == "stale"
                else energy_barrier_source_stale_reason(document, source)
                if source is not None
                else ""
            )
            if reason or (state is not None and state.status == "stale"):
                self._deps.show_warning(
                    "Path cannot be submitted",
                    reason
                    or "One or more selected paths have stale endpoints or a stale linked saddle.",
                )
                return False
            if source is not None and self.is_ready(states, key_str):
                charge_problem = hop_charge_state_problem(document, source)
                if charge_problem:
                    heading = _hop_heading(
                        document, candidates_by_key[key_str], self._hop_names().get(key_str)
                    )
                    self._deps.show_warning(
                        "Path cannot be submitted", f"{heading}: {charge_problem}"
                    )
                    return False
        selected = [
            candidate
            for key in keys
            if (candidate := candidates_by_key.get(str(key).strip())) is not None
        ]
        return confirm_active_host(
            self._context.project_service,
            document,
            structure_ids=_source_ids(selected, ("reactant_structure_id", "product_structure_id")),
            site_ids=_source_ids(selected, ("reactant_site_id", "product_site_id")),
            handle_structure_mismatch=self._deps.handle_structure_host_mismatch,
            handle_site_mismatch=self._deps.handle_site_host_mismatch,
        )

    def build_states(self, *, saddles: HopSaddles | None = None) -> dict[str, RelaxationRunState]:
        """Return each generated path's NEB job state; stale unsubmitted paths read ``stale``."""

        document = self._context.document()
        states: dict[str, RelaxationRunState] = {}
        definition = self.active_definition()
        if saddles is None:
            saddles = HopSaddles(document, definition, self.path_definitions())
        for candidate in energy_barrier_neb_source_candidates(document, include_stale=True):
            job = self.job_for_neb_source_key(definition, candidate.key)
            if job is not None:
                states[candidate.key] = RelaxationRunState(
                    status=effective_row_status(job),
                    job_id=job.id,
                    job_label=job.label,
                    error_message=job.error_message,
                )
                continue
            endpoint_stale = energy_barrier_source_stale_reason(document, candidate.source)
            if endpoint_stale:
                states[candidate.key] = RelaxationRunState(
                    status="stale", error_message=endpoint_stale
                )
                continue
            _record, _saddle_cand, saddle_stale = saddles.resolve(candidate.key)
            if saddle_stale:
                states[candidate.key] = RelaxationRunState(
                    status="stale", error_message=saddle_stale
                )
                continue
            states[candidate.key] = RelaxationRunState(status="ready")
        return states

    def job_for_neb_source_key(
        self, definition: CalculationDefinition | None, key: str
    ) -> Job | None:
        """Return the NEB job ``definition`` binds to the path ``key``, if any."""

        return self.job_for_key(definition, key, calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE)

    def jobs_for_removed_sources(
        self, keys: Sequence[str]
    ) -> dict[str, list[tuple[CalculationDefinition | None, Job]]]:
        """Return, for each removed source of ``keys``, ``(definition, job)`` per job it is bound to."""

        document = self._context.document()
        if document is None:
            return {}
        bands = self._completed_bands()
        definitions = self.path_definitions()
        targets: dict[str, list[tuple[CalculationDefinition | None, Job]]] = {}
        seen: set[UUID] = set()
        for key in keys:
            found = targets.setdefault(key, [])
            for definition in definitions:
                mapping = definition.parameters.get("job_ids_by_label", {})
                raw_job_id = mapping.get(key) if isinstance(mapping, dict) else None
                if not isinstance(raw_job_id, str):
                    continue
                try:
                    job_id = UUID(raw_job_id)
                except ValueError:
                    continue
                job = document.jobs.get(job_id)
                if job is None or job.id in seen:
                    continue
                found.append((definition, job))
                seen.add(job.id)
            band = bands.get(key)
            if band is not None and band.job.id not in seen:
                found.append((None, band.job))
                seen.add(band.job.id)
        return targets

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        document = self._context.document()
        if document is None:
            return []
        selected: list[Job] = []
        seen: set[UUID] = set()
        str_keys = [str(key) for key in keys]
        for definition in self.definitions():
            for key in str_keys:
                job = self.job_for_neb_source_key(definition, key)
                if job is None or job.id in seen:
                    continue
                selected.append(job)
                seen.add(job.id)
        bands = self._completed_bands()
        for key in str_keys:
            band = bands.get(key)
            if band is not None and band.job.id not in seen:
                selected.append(band.job)
                seen.add(band.job.id)
        return selected

    def describe_rows(
        self, keys: list[object], *, also: Collection[UUID] = ()
    ) -> (
        tuple[CalculationDefinition | None, Path, list[tuple[str, JobSpec | None, Job | None]]]
        | None
    ):
        """Return the active NEB definition, output folder and expanded specs for ``keys``.

        Materialises TS-seeded ``POSITIONS_FRAC_INTERMEDIATE`` via
        :func:`seeded_intermediate_structure` when the path links a valid
        transition state, or ``Auto (IDPP)`` otherwise, and stamps snapshotted
        seed provenance onto each :class:`JobSpec`.
        """

        document = self._context.document()
        if document is None:
            return None
        str_keys = [str(key) for key in keys]
        candidates_by_key = {candidate.key: candidate for candidate in self.neb_candidates()}
        if not any(key in candidates_by_key for key in str_keys):
            return None
        definition = self.active_definition()
        output_root = self.planned_output_root(definition)
        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if output_root is None or host is None:
            return None

        source_candidates_by_key = {candidate.key: candidate for candidate in self.candidates()}
        source_defaults_cache: dict[UUID, dict[str, object]] = {}
        configs: list[NudgedElasticBandJobConfig] = []
        for key in str_keys:
            candidate = candidates_by_key.get(key)
            if candidate is None:
                continue
            if energy_barrier_source_stale_reason(
                document, candidate.source
            ) or hop_charge_state_problem(document, candidate.source):
                continue
            reactant_id = uuid_from_source(candidate.source, "reactant_structure_id")
            product_id = uuid_from_source(candidate.source, "product_structure_id")
            reactant_site_id = uuid_from_source(candidate.source, "reactant_site_id")
            product_site_id = uuid_from_source(candidate.source, "product_site_id")
            reactant_run_id = uuid_from_source(candidate.source, "reactant_run_id")
            product_run_id = uuid_from_source(candidate.source, "product_run_id")
            reactant_job_id = uuid_from_source(candidate.source, "reactant_job_id")
            product_job_id = uuid_from_source(candidate.source, "product_job_id")
            reactant_structure = (
                document.structures.get(reactant_id) if reactant_id is not None else None
            )
            product_structure = (
                document.structures.get(product_id) if product_id is not None else None
            )
            if reactant_structure is None or product_structure is None:
                continue

            saddle_record, saddle_candidate, saddle_stale = self._resolve_live_saddle(
                document, definition, key
            )
            if saddle_stale:
                continue

            charge_state = energy_barrier_path_charge_state(document, candidate.source)
            start_frac = fractional_triplet_from_source(candidate.source, "path_start_fractional")
            end_frac = fractional_triplet_from_source(candidate.source, "path_end_fractional")

            try:
                prepared = prepare_transition_state_structures(
                    pristine_structure=host,
                    reactant_structure=reactant_structure,
                    product_structure=product_structure,
                    reactant_anchor_fractional=start_frac,
                    product_anchor_fractional=end_frac,
                    charge_state=charge_state,
                )
                reactant_spec = structure_to_spec(prepared.reactant)
                product_block = _fractional_position_block(prepared.product)

                seeding_mode = "auto_idpp"
                seeded_saddle_site_id: str | None = None
                seeded_saddle_site_name: str | None = None
                seeded_saddle_run_id: str | None = None

                if saddle_record is not None:
                    seeded_saddle_site_id = str(saddle_record.id)
                    seeded_saddle_site_name = saddle_record.name
                    source_cand = source_candidates_by_key.get(key)
                    pristine_target = (
                        energy_barrier_path_preview_structure(document, source_cand)
                        if source_cand is not None
                        else prepared.reactant
                    )
                    target_super = self._target_saddle_supercell_fractional(
                        document,
                        pristine_target,
                        start_frac,
                        end_frac,
                        saddle_record,
                        saddle_candidate,
                        charge_state=charge_state,
                    )
                    relaxed_ts: Structure | None = None
                    if isinstance(
                        saddle_candidate, QuantumSourceCandidate
                    ) and _same_cell_and_species(prepared.reactant, saddle_candidate.structure):
                        relaxed_ts = saddle_candidate.structure
                        seeding_mode = "relaxed_ts"
                        seeded_saddle_run_id = str(saddle_candidate.run.id)
                    else:
                        seeding_mode = "unrelaxed_ts"
                    intermediate_structure = seeded_intermediate_structure(
                        prepared.reactant,
                        prepared.product,
                        ts_fractional=target_super,
                        relaxed_ts_structure=relaxed_ts,
                        pristine_structure=host,
                        start_fractional=start_frac,
                        end_fractional=end_frac,
                        charge_state=charge_state,
                    )
                else:
                    intermediate_structure = seeded_intermediate_structure(
                        prepared.reactant,
                        prepared.product,
                        start_fractional=start_frac,
                        end_fractional=end_frac,
                    )
                intermediate_block = _fractional_position_block(intermediate_structure)
                intermediate_spins = _atomic_spins_tuple(
                    intermediate_structure, fallback=reactant_spec.atomic_spins
                )
            except (EnergyBarrierError, StructureBridgeError, ValueError):
                continue

            values, _advanced_names, extras = self.row_configuration(
                definition,
                key,
                target_lattice=reactant_structure.lattice_vectors,
                source_candidate=source_candidates_by_key.get(key),
                source_defaults_cache=source_defaults_cache,
                reactant_structure=reactant_structure,
                source=candidate.source,
            )
            values = {
                name: value for name, value in values.items() if name not in {"task", "num_farms"}
            }
            try:
                overrides = build_workflow_settings_template(values)
            except ValueError:
                continue
            configs.append(
                NudgedElasticBandJobConfig(
                    source=NudgedElasticBandSource(
                        label=f"{str(candidate.source.get('label', '')).strip() or candidate.key}_neb",
                        reactant_structure=reactant_spec,
                        product_positions_frac=product_block,
                        charge_state=charge_state,
                        intermediate_positions_frac=intermediate_block,
                        product_atomic_spins=reactant_spec.atomic_spins,
                        intermediate_atomic_spins=intermediate_spins,
                        source_site_ids=tuple(
                            value
                            for value in (reactant_site_id, product_site_id)
                            if value is not None
                        ),
                        source_relaxation_run_ids=tuple(
                            value
                            for value in (reactant_run_id, product_run_id)
                            if value is not None
                        ),
                        source_relaxation_job_ids=(reactant_job_id, product_job_id),
                        path_length_ang=float_from_source(candidate.source, "path_length_ang"),
                        provenance={
                            "source_key": key,
                            "seeding_mode": seeding_mode,
                            "seeded_saddle_site_id": seeded_saddle_site_id,
                            "seeded_saddle_site_name": seeded_saddle_site_name,
                            "seeded_saddle_run_id": seeded_saddle_run_id,
                        },
                    ),
                    num_farms=num_farms_from_extras(extras),
                    cell_overrides=overrides.cell,
                    param_overrides=overrides.param,
                )
            )
        if not configs:
            return definition, output_root, []
        specs = expand_nudged_elastic_band_jobs(
            jobs=configs,
            name_prefix="barrier",
        )
        spec_by_key = {str(spec.provenance.get("source_key", "")): spec for spec in specs}
        rows = [
            (key, spec_by_key.get(key), self.job_for_neb_source_key(definition, key))
            for key in str_keys
        ]
        return definition, output_root, rows

    def write_jobs(
        self,
        keys: list[object],
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
    ) -> list[Job]:
        """Create/rewrite going NEB jobs and snapshot seed provenance per job id."""

        described = self.describe_rows(keys, also=run_again_ids)
        if described is None:
            if any(job_id in going for job_id in self._planned):
                raise ValueError("the rows' sources can no longer be read")
            return []
        _active, output_root, rows = described
        spec_by_key = {key: spec for key, spec, _existing in rows if spec is not None}
        collected = self.collect_row_writes(
            rows, output_root, going=going, run_again_ids=run_again_ids
        )
        if not collected.jobs:
            return []
        self.write_inputs(collected.writes)
        definition = self.ensure_definition(collected.keys, hold_record=True)
        if definition is None:
            raise ValueError("the rows' sources are no longer eligible")
        self.bind_planned(ensure_job_mapping(definition, self.mapping_name), collected.adopted)

        seed_map = ensure_job_mapping(definition, NEB_SEED_PROVENANCE_MAPPING)
        adopted_ids = {planned.job.id for planned in collected.adopted}
        for key, job in zip(collected.keys, collected.jobs, strict=True):
            spec = spec_by_key.get(key)
            if spec is None:
                continue
            snapshot = _seed_provenance_snapshot(spec.provenance)
            if job.id in adopted_ids:
                seed_map[str(job.id)] = snapshot
            else:
                self.when_going(job, partial(seed_map.__setitem__, str(job.id), snapshot))

        self.refresh_view()
        return dedupe_jobs(collected.jobs)

    def materialize(self, keys: list[object], *, save: bool = True) -> list[Job]:
        """Create the paths' NEB jobs now and save when ``save`` is true."""

        jobs = super().materialize(keys, save=save)
        if save:
            self.save_materialized(
                jobs,
                failure_message="Energy Barriers NEB jobs were generated, but autosave failed.",
            )
        return jobs

    # --- result contract ---

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Fail an NEB or transition-state job whose ``.ts`` is missing or unparseable."""

        if artifacts.ts_missing:
            expected_ts = (
                artifacts.ts_path.name
                if artifacts.ts_path is not None
                else f"{self._context.job_seed_name(job)}.ts"
            )
            return f"Expected CASTEP path output was not found: {expected_ts}"
        if artifacts.ts_error is not None:
            return f"Failed to parse CASTEP path output: {artifacts.ts_error}"
        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute the ``.ts`` payload and snapshotted seed provenance for a completed NEB job."""

        transition_state = artifacts.transition_state
        if transition_state is None:
            return ControllerResult()
        ts_path = artifacts.ts_path
        if ts_path is None:
            output_dir = self._context.job_output_directory(job)
            seed_name = self._context.job_seed_name(job)
            ts_path = None if output_dir is None else output_dir / f"{seed_name}.ts"
        payload: dict[str, object] = {
            BAND_FILE_KEY: (
                stored_result_file(ts_path, self._context.document().project_root)
                if ts_path is not None
                else ""
            ),
            "barrier_height_eV": transition_state.barrier_height_eV,
            "num_images": len(transition_state.images),
            "image_labels": [image.label for image in transition_state.images],
            "reaction_coordinates": [
                image.reaction_coordinate for image in transition_state.images
            ],
            "image_energies_eV": [image.energy for image in transition_state.images],
        }
        snapshot = self._job_seed_provenance(job.id)
        if snapshot:
            payload.update(snapshot)
        return ControllerResult(payload=payload)

    # --- view contract ---

    def refresh_after_dashboard(self, current_page: object, trace: PerfTrace) -> None:
        # A hidden window can be restored without reactivating its current route.
        self.refresh_view(current_page=current_page is self._view_getter(), trace=trace)

    def refresh_view(self, *, current_page: bool = True, trace: PerfTrace | None = None) -> None:
        """Re-render endpoints, Tab 1 explorer + saved TS table, and Tab 2 Paths table."""

        view = self._view_getter()
        if view is None:
            return
        document = self._context.document()
        if document is None:
            self._invalidate_ts_discovery(stop_timer=False)
            self._explorer_hops_signature = None
            self._explorer_hop_specs.clear()
            self._explorer_hop_sources.clear()
            self._applied_explorer_hop_state = None
            view.set_endpoints(
                reactant=None,
                product=None,
                has_project=False,
                has_eligible_endpoints=False,
            )
            view.set_path_symmetry_note("")
            view.set_magnetic_counterpart_notes(())
            view.set_sources([])
            view.set_hop_card(HopCardModel())
            view.transition_state_explorer.clear()
            return

        endpoint_rows = self.endpoint_rows()
        by_key = {row.key: row for row in endpoint_rows}
        reactant_key, product_key = selected_energy_barrier_endpoint_keys(
            document, [row.key for row in endpoint_rows]
        )
        state = energy_barrier_form_state(document)
        if endpoint_rows and (
            state.get("selected_reactant_key"),
            state.get("selected_product_key"),
        ) != (reactant_key, product_key):
            state["selected_reactant_key"] = reactant_key
            state["selected_product_key"] = product_key
            document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = state

        # Keep persisted selections valid even when presentation waits for on_show.
        if not current_page and not view.choose_dialog_open() and view.add_hops_dialog() is None:
            if self._ts_discovery_pending is not None or self._ts_discovery_active_key is not None:
                self._invalidate_ts_discovery()
            return

        view.set_endpoints(
            reactant=by_key.get(reactant_key),
            product=by_key.get(product_key),
            has_project=True,
            has_eligible_endpoints=bool(endpoint_rows),
            max_path_length_text=energy_barrier_max_path_length_text(document),
            preserve_edits=self._endpoint_document is document,
        )
        self._endpoint_document = document
        view.set_path_symmetry_note(self.path_symmetry_note(reactant_key))
        view.set_magnetic_counterpart_notes(
            self.magnetic_counterpart_notes(reactant_key, product_key)
        )

        with PerfTrace.detail(trace, "hop_rows"):
            candidates = self.candidates()
            names = energy_barrier_hop_names(document, candidates)
            self._card_shown = False
            view.set_sources(self._path_rows(candidates, names))
            if not self._card_shown:
                # The hop shown did not change, but what its card says may have.
                view.set_hop_card(self.hop_card(view.current_hop_key()))
        with PerfTrace.detail(trace, "hop_explorer"):
            self._refresh_explorer(view, document, candidates, names)

    def refresh_job_states(self) -> None:
        """Follow a job-state change: the Hops table's statuses and the card's job lines.

        The card shows other workflows' jobs (the saddle's relaxation, the muon
        Hessians), so it follows every sync while the page is shown; a hidden
        page catches up when it is shown. The endpoints and the explorer do not
        change with a job's state and wait for the full refresh.
        """

        view = self._view_getter()
        if view is None or self._context.document() is None or not view.isVisible():
            # A hidden page shows the jobs as they stand when it is next shown.
            return
        self._card_shown = False
        view.set_sources(self._path_rows())
        if not self._card_shown:
            view.set_hop_card(self.hop_card(view.current_hop_key()))

    def _refresh_explorer(
        self,
        view: EnergyBarriersWidget,
        document: ProjectDocument,
        candidates: Sequence[EnergyBarrierSourceCandidate],
        hop_names: dict[str, str],
    ) -> None:
        """Sync Tab 1's TransitionStateExplorerWidget lazily without parsing UEP or discovering hops."""

        explorer = view.transition_state_explorer
        host_id = document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        uep_spec = self._active_uep_source_spec(document, host)
        uep_sig = uep_spec.sig if uep_spec is not None else None
        uep_cached, cached_uep = self._cached_uep_field(uep_spec)

        hop_signature = (
            id(document),
            _host_symmetry_signature(host),
            uep_sig,
            tuple(
                (
                    cand.key,
                    hop_names.get(cand.key, cand.key),
                    cand.reactant.structure.id,
                    cand.product.structure.id,
                    tuple(round(float(v), 6) for v in cand.path.start_fractional),
                    tuple(round(float(v), 6) for v in cand.path.end_fractional),
                )
                for cand in candidates
            ),
        )
        # Each hop as it stands now (its endpoint runs can change with no new geometry),
        # for matching its candidates with the catalogue.
        self._explorer_hop_sources = {cand.key: cand for cand in candidates}
        if hop_signature != self._explorer_hops_signature:
            self._invalidate_ts_discovery(stop_timer=False)
            self._explorer_hops_signature = hop_signature
            self._explorer_hop_specs.clear()
            hops: list[ExplorerHopOption] = []
            # Only the hop the open window shows is matched with the catalogue now; any
            # other is matched when it is shown, and keeps meanwhile what it last had.
            shown_hop = explorer.selected_hop_key() if view.choose_dialog_open() else ""
            annotated_hop = ""
            annotated_signature: object = None
            for cand in candidates:
                try:
                    preview_structure = energy_barrier_path_preview_structure(document, cand)
                except ValueError:
                    preview_structure = None
                charge_state = charge_state_for_job(cand.reactant.job)
                # The UEP is offered for this hop or for none of its uses.
                uep_reason = uep_closed_reason(
                    uep_spec, charge_state, cand.reactant.structure.lattice_vectors
                )
                hop_uep_spec = None if uep_reason else uep_spec
                hop_uep = cached_uep if uep_cached and not uep_reason else None
                cached_discovery: TransitionStateDiscovery | None = None
                if host is not None and preview_structure is not None:
                    cache_key = self._ts_candidates_cache_key(
                        host=host,
                        reactant=cand.reactant.structure,
                        product=cand.product.structure,
                        start_fractional=cand.path.start_fractional,
                        end_fractional=cand.path.end_fractional,
                        charge_state=charge_state,
                        uep_sig=hop_uep_spec.sig if hop_uep_spec is not None else None,
                    )
                    self._explorer_hop_specs[cand.key] = _ExplorerHopDiscoverySpec(
                        hop_key=cand.key,
                        cache_key=cache_key,
                        host=host,
                        reactant=cand.reactant.structure,
                        product=cand.product.structure,
                        start_fractional=cand.path.start_fractional,
                        end_fractional=cand.path.end_fractional,
                        charge_state=charge_state,
                        uep_spec=hop_uep_spec,
                        uep_field=hop_uep,
                    )
                    cached_discovery = self._ts_candidates_cache.get(cache_key)
                cached_candidates: tuple[TransitionStateCandidate, ...] = ()
                cached_sites: dict[str, CatalogueSiteNote] = {}
                if cached_discovery is not None and cand.key == shown_hop:
                    cached_candidates, cached_sites, shown_matches = self._catalogue_annotated(
                        cand, cache_key, cached_discovery
                    )
                    annotated_hop = cand.key
                    annotated_signature = (shown_matches, _notes_signature(cached_sites))
                elif cached_discovery is not None:
                    held = self._annotated_ts_candidates.get(cache_key)
                    cached_candidates = held[1] if held is not None else cached_discovery.candidates
                label = f"{hop_names.get(cand.key, cand.key)} ({cand.path.length_ang:.2f} Å)"
                hops.append(
                    ExplorerHopOption(
                        key=cand.key,
                        label=label,
                        start_fractional=cand.path.start_fractional,
                        end_fractional=cand.path.end_fractional,
                        length_ang=cand.path.length_ang,
                        structure=preview_structure,
                        candidates=cached_candidates,
                        catalogue_sites=cached_sites,
                        hop_symmetry=(
                            cached_discovery.hop_symmetry if cached_discovery is not None else None
                        ),
                        symmetry_label=(
                            cached_discovery.symmetry_label if cached_discovery is not None else ""
                        ),
                        uep_field=hop_uep,
                        uep_unavailable=uep_reason,
                    )
                )
            explorer.set_hops(
                hops,
                structure=host,
                uep_field=cached_uep if uep_cached else None,
                update_uep_field=True,
            )
            selected_after_hops = explorer.selected_hop_key()
            if selected_after_hops and selected_after_hops == annotated_hop:
                sel_spec = self._explorer_hop_specs.get(selected_after_hops)
                if (
                    sel_spec is not None
                    and sel_spec.cache_key in self._ts_candidates_cache
                    and self._cached_uep_field(sel_spec.uep_spec)[0]
                ):
                    self._applied_explorer_hop_state = (
                        selected_after_hops,
                        sel_spec.cache_key,
                        sel_spec.uep_sig,
                        annotated_signature,
                    )

        if view.choose_dialog_open():
            selected_hop_key = explorer.selected_hop_key()
            if selected_hop_key:
                self._request_hop_candidates(selected_hop_key)

        explorer.set_saved_transition_states(self._saved_transition_state_rows(document))

    def _on_choose_dialog_opened(self) -> None:
        """Discover the explorer's hop's loci once the Choose transition state dialog shows."""

        view = self._view_getter()
        if view is None:
            return
        hop_key = view.transition_state_explorer.selected_hop_key()
        if hop_key:
            self._failed_discovery = None
            self._request_hop_candidates(hop_key)

    def _on_choose_dialog_closed(self) -> None:
        """Drop discovery the closed dialog asked for; a running search drains unseen."""

        # A newer generation makes whatever is queued or still running land as stale:
        # it is cached, but nothing is shown in the hidden explorer.
        self._ts_discovery_generation += 1
        self._ts_discovery_pending = None
        # Reopening asks afresh rather than waiting for the stale search.
        self._ts_discovery_active_key = None
        self._applied_explorer_hop_state = None

    def _retry_hop_candidates(self, hop_key: str) -> None:
        """Try discovering ``hop_key``'s loci again after a failure."""

        self._failed_discovery = None
        if (
            self._applied_explorer_hop_state is not None
            and self._applied_explorer_hop_state[0] == hop_key
        ):
            self._applied_explorer_hop_state = None
        self._request_hop_candidates(hop_key)

    def _on_explorer_hop_changed(self, hop_key: str) -> None:
        if not hop_key:
            return
        if (
            self._applied_explorer_hop_state is not None
            and self._applied_explorer_hop_state[0] != hop_key
        ):
            self._applied_explorer_hop_state = None
        view = self._view_getter()
        if view is None:
            return
        self._failed_discovery = None
        if view.choose_dialog_open():
            self._request_hop_candidates(hop_key)

    def _request_hop_candidates(self, hop_key: str) -> None:
        """Populate candidate loci (and lazy UEP field) for ``hop_key`` from cache or off-thread."""

        spec = self._explorer_hop_specs.get(hop_key)
        view = self._view_getter()
        if spec is None or view is None:
            return
        explorer = view.transition_state_explorer
        uep_cached, cached_uep = self._cached_uep_field(spec.uep_spec)
        cached = self._ts_candidates_cache.get(spec.cache_key)
        flagged = self._hop_failure_text(hop_key, "")
        if flagged:
            # Add hops found this hop invalid: no transition state is offered for it,
            # which is a state of the hop, not a search that failed. It takes the place
            # of a failure or a search under way.
            if self._failed_discovery is not None and self._failed_discovery[0] == hop_key:
                self._failed_discovery = None
            explorer.set_hop_unavailable(hop_key, flagged)
            self._applied_explorer_hop_state = None
            return
        if self._failed_discovery == (hop_key, spec.cache_key):
            # The explorer still says why; asking again waits for Retry.
            return
        if cached is not None and uep_cached:
            # The catalogue matches are made afresh: the catalogue changes on its own.
            candidates, sites, matches = self._catalogue_annotated(
                self._explorer_hop_sources.get(hop_key), spec.cache_key, cached
            )
            state_sig = (hop_key, spec.cache_key, spec.uep_sig, (matches, _notes_signature(sites)))
            # A hop no longer stale or flagged shows its candidates again, though they
            # are the ones it last showed.
            still_unavailable = bool(
                getattr(explorer, "unavailable_reason_for", lambda _key: "")(hop_key)
            )
            if self._applied_explorer_hop_state == state_sig and not still_unavailable:
                return
            if hasattr(explorer, "set_hop_candidates"):
                explorer.set_hop_candidates(
                    hop_key,
                    candidates,
                    hop_symmetry=cached.hop_symmetry,
                    symmetry_label=cached.symmetry_label,
                    uep_field=cached_uep,
                    update_uep_field=True,
                    catalogue_sites=sites,
                )
            self._applied_explorer_hop_state = state_sig
            return

        if self._ts_discovery_timer is None:
            # Non-Qt test double without an event loop: run synchronously for this single hop.
            loaded_uep = cached_uep
            if not uep_cached and spec.uep_spec is not None:
                loaded_uep = _load_uep_field_from_spec(spec.uep_spec)
                self._remember_uep_field(spec.uep_spec.sig, loaded_uep)
            run_spec = replace(spec, uep_field=loaded_uep, needs_uep_load=False)
            discovered, failure = self._discover_hop_candidates_sync(run_spec)
            if failure or discovered is None:
                explorer.set_hop_discovery_failed(hop_key, self._hop_failure_text(hop_key, failure))
                self._applied_explorer_hop_state = None
                self._failed_discovery = (hop_key, spec.cache_key)
                return
            candidates, sites, matches = self._catalogue_annotated(
                self._explorer_hop_sources.get(hop_key), spec.cache_key, discovered
            )
            if hasattr(explorer, "set_hop_candidates"):
                explorer.set_hop_candidates(
                    hop_key,
                    candidates,
                    hop_symmetry=discovered.hop_symmetry,
                    symmetry_label=discovered.symmetry_label,
                    uep_field=loaded_uep,
                    update_uep_field=True,
                    catalogue_sites=sites,
                )
            self._applied_explorer_hop_state = (
                hop_key,
                spec.cache_key,
                spec.uep_sig,
                (matches, _notes_signature(sites)),
            )
            return

        if (
            self._ts_discovery_in_flight
            and self._ts_discovery_pending is None
            and self._ts_discovery_active_key == (hop_key, spec.cache_key)
        ):
            if not self._ts_discovery_timer.isActive():
                self._ts_discovery_timer.start()
            return
        if (
            self._ts_discovery_pending is not None
            and self._ts_discovery_pending.spec.cache_key == spec.cache_key
            and self._ts_discovery_pending.spec.hop_key == hop_key
        ):
            if not self._ts_discovery_timer.isActive():
                self._ts_discovery_timer.start()
            return
        self._ts_discovery_generation += 1
        generation = self._ts_discovery_generation
        if hasattr(explorer, "set_hop_discovering"):
            explorer.set_hop_discovering(hop_key, True)
        run_spec = replace(
            spec,
            uep_field=cached_uep if uep_cached else None,
            needs_uep_load=not uep_cached and spec.uep_spec is not None,
        )
        self._ts_discovery_pending = _TsDiscoveryRequest(generation=generation, spec=run_spec)
        if not self._ts_discovery_in_flight:
            self._dispatch_pending_ts_discovery()
        elif not self._ts_discovery_timer.isActive():
            self._ts_discovery_timer.start()

    def _dispatch_pending_ts_discovery(self) -> None:
        request = self._ts_discovery_pending
        self._ts_discovery_pending = None
        if (
            request is None
            or request.generation != self._ts_discovery_generation
            or self._ts_discovery_in_flight
        ):
            return
        if request.spec.needs_uep_load and request.spec.uep_spec is not None:
            uep_cached, cached_uep = self._cached_uep_field(request.spec.uep_spec)
            if uep_cached:
                request = replace(
                    request,
                    spec=replace(request.spec, uep_field=cached_uep, needs_uep_load=False),
                )
        self._ts_discovery_in_flight = True
        self._ts_discovery_active_key = (request.spec.hop_key, request.spec.cache_key)
        if self._ts_discovery_timer is not None and not self._ts_discovery_timer.isActive():
            self._ts_discovery_timer.start()
        worker = threading.Thread(
            target=_ts_discovery_worker_entry,
            args=(request, self._ts_discovery_mailbox),
            name="mufinder-ts-discovery",
            daemon=True,
        )
        self._ts_discovery_thread = worker
        worker.start()

    def _hop_failure_text(self, hop_key: str, failure: str) -> str:
        """Say why a hop's loci cannot be found: a hop Add hops found invalid says so, and so
        does a hop with a site reclassified as a transition state."""

        document = self._context.document()
        if document is not None:
            for source in energy_barrier_generated_sources(document):
                if str(source.get("key", "")).strip() == hop_key:
                    explanation = invalid_hop_explanation(str(source.get("stale_reason") or ""))
                    if explanation:
                        return explanation
                    break
            # A hop that reads stale because a site of it is now a transition state is
            # no hop to search; one with an NEB job or band keeps it, as its row does.
            projection = self.hop_projection(hop_key)
            if (
                projection is not None
                and projection.stale_reason == STALE_RECLASSIFIED_TO_TRANSITION_STATE_REASON
            ):
                return STALE_HOP_CHOOSER_TEXT
        return failure

    def _poll_ts_discovery_mailbox(self) -> None:
        items = self._ts_discovery_mailbox.drain()
        if not items:
            if not self._ts_discovery_in_flight and self._ts_discovery_pending is not None:
                self._dispatch_pending_ts_discovery()
            elif (
                not self._ts_discovery_in_flight
                and self._ts_discovery_pending is None
                and self._ts_discovery_timer is not None
            ):
                self._ts_discovery_timer.stop()
            return
        view = self._view_getter()
        explorer = view.transition_state_explorer if view is not None else None
        for item in items:
            self._ts_discovery_in_flight = False
            self._ts_discovery_active_key = None
            if item.uep_loaded and item.uep_sig is not None:
                self._remember_uep_field(item.uep_sig, item.uep_field)
            flagged = self._hop_failure_text(item.hop_key, "")
            if flagged:
                # Add hops flagged the hop while it was searched: its state wins over
                # whatever the search found or why it failed.
                if item.discovery is not None and not item.failure:
                    self._remember_ts_candidates(item.cache_key, item.discovery)
                if item.generation == self._ts_discovery_generation and explorer is not None:
                    explorer.set_hop_unavailable(item.hop_key, flagged)
                    self._applied_explorer_hop_state = None
                continue
            if item.failure or item.discovery is None:
                # A failure is not an empty answer: nothing is cached, and Retry asks again.
                if item.generation == self._ts_discovery_generation and explorer is not None:
                    explorer.set_hop_discovery_failed(
                        item.hop_key, self._hop_failure_text(item.hop_key, item.failure)
                    )
                    self._applied_explorer_hop_state = None
                    self._failed_discovery = (item.hop_key, item.cache_key)
                continue
            self._remember_ts_candidates(item.cache_key, item.discovery)
            if (
                item.generation == self._ts_discovery_generation
                and explorer is not None
                and hasattr(explorer, "set_hop_candidates")
                # A hop no longer shown is matched and shown from the cache when it is.
                and explorer.selected_hop_key() == item.hop_key
            ):
                candidates, sites, matches = self._catalogue_annotated(
                    self._explorer_hop_sources.get(item.hop_key), item.cache_key, item.discovery
                )
                explorer.set_hop_candidates(
                    item.hop_key,
                    candidates,
                    hop_symmetry=item.discovery.hop_symmetry,
                    symmetry_label=item.discovery.symmetry_label,
                    uep_field=item.uep_field,
                    update_uep_field=True,
                    catalogue_sites=sites,
                )
                self._applied_explorer_hop_state = (
                    item.hop_key,
                    item.cache_key,
                    item.uep_sig,
                    (matches, _notes_signature(sites)),
                )
        if self._ts_discovery_pending is not None:
            self._dispatch_pending_ts_discovery()
        elif not self._ts_discovery_in_flight and self._ts_discovery_timer is not None:
            self._ts_discovery_timer.stop()

    def wait_for_ts_discovery(self, timeout_ms: int = 30_000) -> bool:
        """Wait deterministically for any in-flight TS discovery worker and apply its results."""

        deadline = time.monotonic() + max(0.0, float(timeout_ms) / 1000.0)
        while self._ts_discovery_in_flight or self._ts_discovery_pending is not None:
            thread = self._ts_discovery_thread
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._poll_ts_discovery_mailbox()
                return not self._ts_discovery_in_flight and self._ts_discovery_pending is None
            if thread is not None and thread.is_alive():
                thread.join(timeout=min(0.05, remaining))
                self._poll_ts_discovery_mailbox()
            else:
                self._poll_ts_discovery_mailbox()
                if self._ts_discovery_in_flight and self._ts_discovery_pending is None:
                    time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
        self._poll_ts_discovery_mailbox()
        return True

    def _invalidate_ts_discovery(self, *, stop_timer: bool = False) -> None:
        """Invalidate pending/in-flight TS discovery; keep polling while a worker is draining."""

        self._ts_discovery_generation += 1
        self._ts_discovery_pending = None
        self._ts_discovery_active_key = None
        self._applied_explorer_hop_state = None
        if self._ts_discovery_timer is not None:
            if stop_timer or not self._ts_discovery_in_flight:
                if self._ts_discovery_timer.isActive():
                    self._ts_discovery_timer.stop()
            elif not self._ts_discovery_timer.isActive():
                self._ts_discovery_timer.start()

    def cancel_ts_discovery(self) -> None:
        """Invalidate any pending or in-flight TS discovery request and stop polling on disposal."""

        self._invalidate_ts_discovery(stop_timer=True)

    def _saved_transition_state_rows(
        self, document: ProjectDocument
    ) -> list[SavedTransitionStateRow]:
        """Build view-model rows for Tab 1's ``Saved transition states`` table."""

        host_id = document.project.host_structure_id
        records = [
            record
            for record in stopping_sites(document)
            if record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            and (host_id is None or record.host_structure_id in (None, host_id))
        ]
        if not records:
            return []

        charges = {canonical_charge_state(r.charge_state) for r in records}
        show_charge = len({c for c in charges if c}) > 1
        held = self._transition_states_held_by_running_nebs(document)
        relax_rows_by_job = muon_relaxation_rows_by_job(document)
        newest_phonons = newest_phonon_results(document)
        # Every phonon source, found once for the table rather than once per row.
        phonon_sources = {
            source.key: source
            for source in eligible_phonon_source_candidates(
                document, include_unrelaxed_transition_states=True
            )
        }
        input_owners = JobInputOwners(document, self._context.job_output_directory)
        rows: list[SavedTransitionStateRow] = []

        for record in records:
            readout = saved_transition_state_readout(
                document,
                record,
                relax_rows_by_job=relax_rows_by_job,
                newest_phonons=newest_phonons,
                candidates=phonon_sources,
            )
            charge_state = readout.charge_state
            muon_site = (
                document.sites.get(record.representative_site_id)
                if record.representative_site_id is not None
                else None
            )
            ts_meta = (
                transition_state_metadata_for_charge(muon_site, charge_state)
                if muon_site is not None
                else {}
            )
            label = record.name
            if show_charge:
                label = f"{label} · {muon_charge_state_label(charge_state)}"
            locus_text = _saved_ts_locus_text(ts_meta, record)

            candidate = readout.candidate
            actions = saved_transition_state_actions(document, readout)
            relax_text = relaxation_status_text(readout.relaxation)

            # ΔE (meV) against comparable reference endpoint in the same charge state.
            delta_e_text = NO_VALUE_TEXT
            delta_e_note = ""
            if isinstance(candidate, QuantumSourceCandidate):
                ref_endpoint = self._reference_endpoint_for_charge(
                    document,
                    charge_state,
                    target_candidate=candidate,
                    input_owners=input_owners,
                )
                if ref_endpoint is not None and candidate.total_energy_eV is not None:
                    comp = compare_relaxation_comparability(
                        document,
                        (ref_endpoint, candidate),
                        output_directory=self._context.job_output_directory,
                        input_owners=input_owners,
                    )
                    if (
                        comp.comparable
                        and ref_endpoint.total_energy_eV is not None
                        and math.isfinite(float(candidate.total_energy_eV))
                        and math.isfinite(float(ref_endpoint.total_energy_eV))
                    ):
                        delta_ev = float(candidate.total_energy_eV) - float(
                            ref_endpoint.total_energy_eV
                        )
                        delta_e_text = f"{round(delta_ev * MEV_PER_EV):+d}"
                        ref_name = site_record_names(document, [ref_endpoint]).get(
                            ref_endpoint.key, ref_endpoint.site.label
                        )
                        delta_e_note = f"ΔE relative to {ref_name}"
                    elif comp.reasons:
                        delta_e_note = f"ΔE incomparable: {'; '.join(comp.reasons)}"

            # Pre-constraint |F_μ| readout.
            force_text = _saved_ts_force_text(readout)

            # Hessian verdict and ZPE (meV).
            hessian_text = NO_VALUE_TEXT
            hessian_verdict_kind = ""
            hessian_is_warning = False
            zpe_text = NO_VALUE_TEXT
            has_completed_hessian = False
            hessian_detail = ""

            assessment = readout.hessian
            if assessment is not None:
                has_completed_hessian = True
                zpe_state = assessment.source_state
                verdict = assessment.verdict
                zpe_mark = (
                    "earlier"
                    if zpe_state is PhononZpeSource.EARLIER
                    else ("unconfirmed" if zpe_state is PhononZpeSource.UNCONFIRMED else "")
                )
                symmetry_held = readout.hessian_line is not None and (
                    readout.hessian_line.muon_held_by_symmetry
                )
                hessian_text, hessian_is_warning = _format_hessian_verdict(
                    verdict, zpe_mark=zpe_mark, held_by_symmetry=symmetry_held
                )
                hessian_verdict_kind = verdict.kind.value
                verdict_status, verdict_detail = hessian_verdict_wording(
                    verdict,
                    held_by_symmetry=symmetry_held,
                    earlier_geometry=zpe_state is PhononZpeSource.EARLIER,
                )
                if zpe_mark:
                    # As the card says it: the words are of the geometry the Hessian read.
                    verdict_status = f"{verdict_status} ({zpe_mark} geometry)"
                hessian_detail = "\n".join(
                    text for text in (verdict_status, verdict_detail) if text
                )
                if readout.zpe_eV is not None:
                    zpe_val = f"{round(readout.zpe_eV * MEV_PER_EV):d}"
                    zpe_text = f"{zpe_val} ({zpe_mark})" if zpe_mark else zpe_val
            elif readout.phonon_job_state in (JobStatus.ACTIVE, JobStatus.ENDED):
                hessian_text = readout.phonon_job_status

            tooltip_lines = [
                f"{record.name} ({muon_charge_state_label(charge_state)})",
                f"Locus: {locus_text}",
                f"Position (host frac): ({record.fractional_position[0]:.4f}, "
                f"{record.fractional_position[1]:.4f}, {record.fractional_position[2]:.4f})",
                f"Relaxation: {relax_text}",
            ]
            if delta_e_note:
                tooltip_lines.append(delta_e_note)
            if force_text != NO_VALUE_TEXT:
                tooltip_lines.append(f"|F_μ|: {force_text} eV/Å")
            if hessian_detail:
                tooltip_lines.append(f"Hessian: {hessian_detail}")
            if record.notes.strip():
                tooltip_lines.append(f"Notes: {record.notes.strip()}")

            rows.append(
                SavedTransitionStateRow(
                    site_id=str(record.id),
                    label=label,
                    locus=locus_text,
                    relaxation=relax_text,
                    delta_energy_mev=delta_e_text,
                    muon_force_ev_per_a=force_text,
                    hessian=hessian_text,
                    zpe_mev=zpe_text,
                    is_relaxed=readout.is_relaxed,
                    is_converged_neb_peak=isinstance(candidate, UnrelaxedTransitionStateSource)
                    and candidate.is_converged_neb_peak,
                    can_stage_relaxation=actions.can_stage,
                    stage_unavailable_reason=actions.stage_unavailable_reason,
                    has_completed_hessian=has_completed_hessian,
                    hessian_verdict_kind=hessian_verdict_kind,
                    can_mark_as_stopping_site=actions.can_mark,
                    can_nudge_off_ridge=actions.can_nudge,
                    hessian_is_warning=hessian_is_warning,
                    tooltip="\n".join(tooltip_lines),
                    held_reason=HELD_BY_RUNNING_NEB_TOOLTIP if record.id in held else "",
                )
            )
        return rows

    def _path_rows(
        self,
        candidates: Sequence[EnergyBarrierSourceCandidate] | None = None,
        names: dict[str, str] | None = None,
    ) -> list[EnergyBarrierSourceRow]:
        """Return a row per eligible path and per finished band without one, by site pair."""

        document = self._context.document()
        if document is None:
            return []
        definition = self.active_definition()
        saddles = HopSaddles(document, definition, self.path_definitions())
        states = self.build_states(saddles=saddles)
        bands = self._completed_bands()
        if candidates is None:
            candidates = self.candidates()
        if names is None:
            names = energy_barrier_hop_names(document, candidates)
        raw_sources_by_key = {
            str(source.get("key", "")).strip(): source
            for source in energy_barrier_generated_sources(document)
        }
        input_owners = JobInputOwners(document, self._context.job_output_directory)
        rows: list[EnergyBarrierSourceRow] = []
        lengths: dict[str, float | None] = {}
        # The pair as the Hop column names it (catalogue names), before any direction.
        pairs = energy_barrier_pair_names(document, candidates)
        for candidate in candidates:
            lengths[candidate.key] = candidate.path.length_ang
            band = bands.get(candidate.key)
            raw_source = raw_sources_by_key.get(candidate.key, {})
            endpoint_stale = (
                "" if band is not None else energy_barrier_source_stale_reason(document, raw_source)
            )
            job = self.job_for_neb_source_key(definition, candidate.key)
            if job is not None:
                endpoint_stale = ""
            # A hop with a job or band keeps its status, but still says why Add hops
            # found it is not a hop, since that is why it cannot be submitted again.
            stored_reason = str(raw_source.get("stale_reason") or "")
            invalid_note = (
                stored_reason if not endpoint_stale and is_add_hops_reason(stored_reason) else ""
            )
            base_status = getattr(states.get(candidate.key), "status", "ready") or "ready"
            rows.append(
                self._build_path_row(
                    document=document,
                    saddles=saddles,
                    key=candidate.key,
                    hop=names[candidate.key],
                    length_ang=candidate.path.length_ang,
                    base_status=base_status,
                    definition=definition,
                    candidate=candidate,
                    band=band,
                    endpoint_stale_reason=endpoint_stale,
                    has_job=job is not None or band is not None,
                    invalid_note=invalid_note,
                    input_owners=input_owners,
                )
            )
        result_only: list[EnergyBarrierSourceRow] = []
        sources = energy_barrier_neb_sources_by_job_id(document, self.definitions())
        for key, band in bands.items():
            if key in names:
                continue
            source = sources.get(band.job.id)
            # The hop's Add hops flag, wherever it is still held, as the step card has it.
            held = (
                raw_sources_by_key.get(key)
                or source
                or energy_barrier_neb_path_source_for_result(document, band.result)
                or {}
            )
            held_reason = str(held.get("stale_reason") or "")
            result_only.append(
                self._build_path_row(
                    document=document,
                    saddles=saddles,
                    key=key,
                    hop=energy_barrier_band_hop_name(document, band, source),
                    length_ang=(
                        float_from_source(source, "path_length_ang") if source is not None else None
                    ),
                    base_status=job_status_word(band.job),
                    definition=definition,
                    candidate=None,
                    band=band,
                    endpoint_stale_reason="",
                    has_job=True,
                    invalid_note=held_reason if is_add_hops_reason(held_reason) else "",
                )
            )
            lengths[key] = (
                float_from_source(source, "path_length_ang") if source is not None else None
            )

        # By site pair, then shorter hops of a pair first, then the full name (its
        # direction); bands whose hop is no longer generated follow the hops, in the
        # same order.
        def by_site_pair(row: EnergyBarrierSourceRow) -> tuple[object, ...]:
            return (
                natural_sort_key(pairs.get(row.key, row.hop)),
                lengths.get(row.key) or math.inf,
                natural_sort_key(row.hop),
                row.key,
            )

        return sorted(rows, key=by_site_pair) + sorted(result_only, key=by_site_pair)

    def _build_path_row(
        self,
        *,
        document: ProjectDocument,
        saddles: HopSaddles,
        key: str,
        hop: str,
        length_ang: float | None,
        base_status: str,
        definition: CalculationDefinition | None,
        candidate: EnergyBarrierSourceCandidate | None,
        band: EnergyBarrierCompletedNebCandidate | None,
        endpoint_stale_reason: str,
        has_job: bool,
        invalid_note: str = "",
        input_owners: JobInputOwners | None = None,
    ) -> EnergyBarrierSourceRow:
        """Assemble one ``Paths`` table row with saddle link, direct/NEB barriers, and tooltips."""

        farms_count, configured = energy_barrier_row_farms(definition, key)
        data = band.result.data if band is not None and isinstance(band.result.data, dict) else {}

        live_link = saddles.resolve(key)
        live_record, live_candidate, saddle_stale_reason = live_link
        seed_prov = self._band_seed_provenance(document, band) if band is not None else {}

        # Determine Saddle / seed display text without ever relabelling completed bands.
        saddle_seed_text = _AUTO_IDPP_LABEL
        distinct_live_note = ""
        if band is not None:
            mode = str(seed_prov.get("seeding_mode") or "").strip()
            recorded_seed = (
                _snapshotted_seed_name(document, seed_prov)
                if mode in ("relaxed_ts", "unrelaxed_ts")
                else _AUTO_IDPP_LABEL
            )
            recorded_saddle_id = str(seed_prov.get("seeded_saddle_site_id") or "").strip()
            if live_record is not None and (
                mode not in ("relaxed_ts", "unrelaxed_ts")
                or str(live_record.id) != recorded_saddle_id
            ):
                live_label = (
                    f"{live_record.name}, stale" if saddle_stale_reason else live_record.name
                )
                saddle_seed_text = f"{recorded_seed} (linked: {live_label})"
                distinct_live_note = (
                    f"Live linked saddle: {live_record.name} ({saddle_stale_reason})"
                    if saddle_stale_reason
                    else f"Live linked saddle: {live_record.name}"
                )
            elif saddle_stale_reason:
                saddle_seed_text = f"{recorded_seed} (linked: stale)"
                distinct_live_note = f"Live linked saddle is stale: {saddle_stale_reason}"
            else:
                saddle_seed_text = recorded_seed
        elif live_record is not None:
            saddle_seed_text = (
                f"{live_record.name} (stale)" if saddle_stale_reason else live_record.name
            )
        elif saddle_stale_reason:
            saddle_seed_text = "Missing saddle (stale)"

        # Evaluate barriers via evaluate_path_barriers when endpoints are live.
        forward_text = NO_VALUE_TEXT
        forward_zpe_text = NO_VALUE_TEXT
        reverse_text = NO_VALUE_TEXT
        delta_text = NO_VALUE_TEXT
        method = ""
        tooltip_lines: list[str] = []
        if distinct_live_note:
            tooltip_lines.append(distinct_live_note)
        inspector_rev_parts: list[str] = [saddle_seed_text]

        images = self._band_images(band.result) if band is not None else None
        can_promote_peak = band_has_strict_interior_peak(images)

        # An active NEB job keeps its own status, and so its Cancel, whatever has gone
        # stale under it; the row is stale once the job is no longer active.
        row_state = energy_barrier_hop_row_state(
            base_status,
            endpoint_stale_reason=endpoint_stale_reason,
            saddle_stale_reason=saddle_stale_reason,
            has_band=band is not None,
        )
        status_text = row_state.status
        if endpoint_stale_reason:
            tooltip_lines.append(f"Stale path: {endpoint_stale_reason}")
        elif invalid_note:
            tooltip_lines.append(invalid_note)
        elif saddle_stale_reason and band is None:
            tooltip_lines.append(f"Linked saddle is stale: {saddle_stale_reason}")
        inspector_rev_parts.extend([status_text, endpoint_stale_reason, saddle_stale_reason])

        summary: PathBarrierSummary | None = None
        saddle_held = False
        if candidate is not None and not endpoint_stale_reason:
            eff_record, eff_candidate, eff_stale = (
                energy_barrier_band_saddle(
                    document,
                    definition,
                    saddles.path_definitions,
                    key,
                    seed_prov,
                    live_link=live_link,
                )
                if band is not None
                else (live_record, live_candidate, saddle_stale_reason)
            )
            effective_saddle = None if eff_stale else eff_candidate
            # The saddle verdict reads the current relaxation, and so does its constraint.
            saddle_held = relaxation_held_muon_by_symmetry(document, effective_saddle)
            if band is not None or effective_saddle is not None:
                summary = evaluate_path_barriers(
                    document,
                    reactant=candidate.reactant,
                    product=candidate.product,
                    saddle=effective_saddle,
                    neb_result=band.result if band is not None else None,
                    neb_images=images,
                    output_directory=self._context.job_output_directory,
                    input_owners=input_owners,
                )

            if band is not None and summary is not None and summary.neb_peak is not None:
                neb_eval = summary.neb_peak
                fwd_ev = neb_eval.classical_forward_eV
                rev_ev = neb_eval.classical_reverse_eV
                delta_ev = neb_eval.endpoint_delta_eV
                if fwd_ev is None:
                    fwd_ev, rev_ev, delta_ev = neb_barrier_energies(data)
                method = METHOD_NEB
                forward_text = format_energy_mev(fwd_ev, signed=True)
                reverse_text = format_energy_mev(rev_ev, signed=True)
                delta_text = format_energy_mev(delta_ev, signed=True)
                forward_zpe_text = _format_quantum_barrier_cell(neb_eval)
                seed_phrase = _seed_provenance_phrase(document, seed_prov)
                if seed_phrase:
                    tooltip_lines.append(f"NEB band: {seed_phrase}")
                tooltip_lines.extend(
                    _barrier_tooltip_lines(neb_eval, prefix="NEB", held_by_symmetry=saddle_held)
                )
                if summary.geometries_differ and summary.direct_saddle is not None:
                    tooltip_lines.extend(
                        _barrier_tooltip_lines(
                            summary.direct_saddle,
                            prefix="Direct saddle",
                            held_by_symmetry=saddle_held,
                        )
                    )
                if eff_record is not None and not eff_stale:
                    inspector_rev_parts.append(str(eff_record.id))
            elif band is None and summary is not None and summary.direct_saddle is not None:
                direct = summary.direct_saddle
                # The card's rule (the hop projection's): an endpoint relaxed again since
                # the hop was generated no longer gives this hop's direct barrier.
                rerun = endpoint_rerun_reasons(document, candidate.reactant, candidate.product)
                tooltip_lines.extend(rerun)
                if not rerun and direct.comparable and direct.classical_forward_eV is not None:
                    method = METHOD_DIRECT
                    forward_text = format_energy_mev(direct.classical_forward_eV, signed=True)
                    reverse_text = format_energy_mev(direct.classical_reverse_eV, signed=True)
                    delta_text = format_energy_mev(direct.endpoint_delta_eV, signed=True)
                    forward_zpe_text = _format_quantum_barrier_cell(direct)
                if not rerun:
                    tooltip_lines.extend(
                        _barrier_tooltip_lines(
                            direct, prefix="Direct saddle", held_by_symmetry=saddle_held
                        )
                    )
                if eff_record is not None:
                    inspector_rev_parts.append(str(eff_record.id))
        elif band is not None:
            fwd_ev, rev_ev, delta_ev = neb_barrier_energies(data)
            method = METHOD_NEB if fwd_ev is not None else ""
            forward_text = format_energy_mev(fwd_ev, signed=True)
            reverse_text = format_energy_mev(rev_ev, signed=True)
            delta_text = format_energy_mev(delta_ev, signed=True)
            seed_phrase = _seed_provenance_phrase(document, seed_prov)
            if seed_phrase:
                tooltip_lines.append(f"NEB band: {seed_phrase}")

        if delta_text != NO_VALUE_TEXT and not any("Endpoint ΔE" in line for line in tooltip_lines):
            tooltip_lines.append(f"Endpoint ΔE: {delta_text}")
        ts_file = str(data.get("transition_state_file", ""))
        if ts_file:
            tooltip_lines.append(f"Trajectory file: {ts_file}")

        inspector_rev_parts.extend([forward_text, forward_zpe_text, reverse_text, method])
        return EnergyBarrierSourceRow(
            key=key,
            hop=hop,
            path_length="" if length_ang is None else f"{length_ang:.4g} Å",
            status=status_text,
            saddle_seed=saddle_seed_text,
            farms=farm_count_label(farms_count),
            barrier_forward=forward_text,
            barrier_forward_zpe=forward_zpe_text,
            barrier_reverse=reverse_text,
            delta_energy=delta_text,
            method=method,
            band_key=band.key if band is not None else "",
            transition_state_file=ts_file,
            configured=configured,
            stale=row_state.stale,
            stale_reason=endpoint_stale_reason or saddle_stale_reason,
            saddle_stale=row_state.saddle_stale,
            has_linked_saddle=live_record is not None or bool(saddle_stale_reason),
            can_promote_peak=can_promote_peak,
            has_job=has_job,
            tooltip="\n".join(dict.fromkeys(line for line in tooltip_lines if line)),
            inspector_revision="|".join(inspector_rev_parts),
        )

    # --- internal helpers for TS, saddles, phonons, and UEP ---

    def _transition_states_held_by_running_nebs(self, document: ProjectDocument) -> set[UUID]:
        """The transition states an active NEB job of any definition depends on.

        Nothing may reclassify or remove one of these until the job ends: the one rule for
        the card, the explorer and the mutation points alike.
        """

        return transition_states_held_by_active_nebs(
            document, self.definitions(), self.path_definitions()
        )

    def _refuse_if_held_by_running_neb(
        self, document: ProjectDocument, record: StoppingSite
    ) -> bool:
        """Warn and return ``True`` when a running NEB job uses ``record``."""

        if record.id not in self._transition_states_held_by_running_nebs(document):
            return False
        self._deps.show_warning("NEB job running", HELD_BY_RUNNING_NEB_TOOLTIP)
        return True

    def _transition_state_record(
        self, document: ProjectDocument, site_id_str: str
    ) -> StoppingSite | None:
        parsed_id = uuid_or_none(site_id_str)
        if parsed_id is None:
            return None
        record = document.stopping_sites.get(parsed_id)
        if record is None or record.origin_kind != STOPPING_SITE_TRANSITION_STATE_ORIGIN:
            return None
        return record

    def _reference_endpoint_for_charge(
        self,
        document: ProjectDocument,
        charge_state: str,
        *,
        target_candidate: QuantumSourceCandidate | None = None,
        preferred_supercell_matrix: Sequence[Sequence[int]] | None = None,
        input_owners: JobInputOwners | None = None,
    ) -> QuantumSourceCandidate | None:
        """Return the saved reactant if its charge and calculation match, else lowest comparable."""

        picker_endpoints = [
            cand
            for cand in self._picker_endpoint_candidates(document)
            if charge_state_for_job(cand.job) == charge_state
        ]
        endpoints = picker_endpoints or [
            cand
            for cand in eligible_energy_barrier_endpoint_candidates(document)
            if charge_state_for_job(cand.job) == charge_state
        ]
        if not endpoints:
            return None

        def _is_comparable(cand: QuantumSourceCandidate) -> bool:
            if target_candidate is None:
                return True
            return compare_relaxation_comparability(
                document,
                (cand, target_candidate),
                output_directory=self._context.job_output_directory,
                input_owners=input_owners,
            ).comparable

        saved_reactant_key = str(
            energy_barrier_form_state(document).get("selected_reactant_key", "")
        ).strip()
        if saved_reactant_key:
            for cand in endpoints:
                if cand.key == saved_reactant_key:
                    if _is_comparable(cand):
                        return cand
                    break

        pool = endpoints
        if target_candidate is not None:
            comparable = [cand for cand in endpoints if _is_comparable(cand)]
            if comparable:
                pool = comparable
        elif preferred_supercell_matrix is not None:
            host_id = document.project.host_structure_id
            host = document.structures.get(host_id) if host_id is not None else None
            if host is not None:
                same_cell = [
                    cand
                    for cand in endpoints
                    if integer_supercell_matrix(
                        host.lattice_vectors, cand.structure.lattice_vectors
                    )
                    == list(list(row) for row in preferred_supercell_matrix)
                ]
                if same_cell:
                    pool = same_cell

        finite = [
            cand
            for cand in pool
            if cand.total_energy_eV is not None and math.isfinite(float(cand.total_energy_eV))
        ]
        if finite:
            return min(finite, key=lambda item: float(item.total_energy_eV))  # type: ignore[arg-type]
        return pool[0]

    def _phonon_job_for_source_key(self, document: ProjectDocument, source_key: str) -> Job | None:
        """Return any active or historical Quantum Corrections phonon job for ``source_key``."""

        _definition, job, _result = find_phonon_job_for_source_key(document, source_key)
        return job

    def _phonon_result_for_source_key(
        self, document: ProjectDocument, source_key: str
    ) -> Result | None:
        """Return the newest completed phonon result across active and historical definitions."""

        _definition, _job, result = find_phonon_job_for_source_key(
            document, source_key, completed_results=newest_phonon_results(document)
        )
        return result

    def _current_phonon_result_for_saddle(
        self,
        document: ProjectDocument,
        record: StoppingSite,
        saddle_candidate: PhononSourceCandidate | None,
    ) -> Result | None:
        """Return ``record``'s completed phonon result only when it confirms the current geometry."""

        if not record.source_key:
            return None
        phonon_def, phonon_job, phonon_result = find_phonon_job_for_source_key(
            document, record.source_key, completed_results=newest_phonon_results(document)
        )
        if phonon_result is None or phonon_job is None:
            return None
        candidate = (
            saddle_candidate
            if saddle_candidate is not None
            else phonon_source_candidate_by_key(
                document, record.source_key, include_unrelaxed_transition_states=True
            )
        )
        assessment = evaluate_transition_state_hessian(
            candidate, phonon_def, phonon_job, phonon_result
        )
        if assessment.source_state is not PhononZpeSource.CURRENT:
            return None
        return phonon_result

    def _parsed_phonon_for_result(
        self, document: ProjectDocument, result: Result
    ) -> PhononCalculation | None:
        try:
            phonon_path = resolve_result_file(result, PHONON_FILE_KEY, document.project_root)
            if phonon_path is None:
                return None
            stat = phonon_path.stat()
        except (OSError, ResultFileNotFoundError):
            return None
        cache_key = (str(phonon_path), stat.st_mtime_ns, stat.st_size)
        cached = self._phonon_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            parsed = parse_phonon_path(phonon_path)
        except (OSError, PhononParseError, ValueError):
            return None
        if len(self._phonon_cache) >= _CACHE_MAX_SIZE:
            self._phonon_cache.clear()
        self._phonon_cache[cache_key] = parsed
        return parsed

    def _band_images(self, result: Result) -> list[TransitionStateImage] | None:
        document = self._context.document()
        if document is None:
            return None
        try:
            ts_path = resolve_result_file(result, BAND_FILE_KEY, document.project_root)
            if ts_path is None:
                return None
            stat = ts_path.stat()
        except (OSError, ResultFileNotFoundError):
            return None
        cache_key = (str(ts_path), stat.st_mtime_ns, stat.st_size)
        cached = self._ts_file_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            images = list(parse_transition_state_file(ts_path).images)
        except (OSError, TransitionStateParseError, ValueError):
            return None
        if len(self._ts_file_cache) >= _CACHE_MAX_SIZE:
            self._ts_file_cache.clear()
        self._ts_file_cache[cache_key] = images
        return images

    def _persisted_saddle_fields(
        self,
        document: ProjectDocument | None,
        definition: CalculationDefinition | None,
        key: str,
    ) -> tuple[object, str, str]:
        """Read ``(saddle_site_id, saddle_source_key, saddle_stale_reason)`` across all stores."""

        return energy_barrier_saddle_link_fields(document, definition, self.path_definitions(), key)

    def _clear_external_saddle_links(self, document: ProjectDocument, key: str) -> None:
        """Remove saddle-link keys for ``key`` from form ``row_settings`` and serialized sources."""

        form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
        if isinstance(form_state, dict):
            form_rows = form_state.get("row_settings")
            if isinstance(form_rows, dict):
                entry = form_rows.get(key)
                if isinstance(entry, dict):
                    for extra_key in _SADDLE_EXTRA_KEYS:
                        entry.pop(extra_key, None)
                    if not _row_settings_entry_has_content(entry):
                        form_rows.pop(key, None)
                if not form_rows:
                    form_state.pop("row_settings", None)
            form_sources = form_state.get("generated_sources")
            if isinstance(form_sources, list):
                for source in form_sources:
                    if isinstance(source, dict) and str(source.get("key", "")).strip() == key:
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            source.pop(extra_key, None)

        for path_def in self.path_definitions():
            config = path_def.parameters.get("configuration")
            raw_sources = config.get("sources") if isinstance(config, dict) else None
            if isinstance(raw_sources, list):
                for source in raw_sources:
                    if isinstance(source, dict) and str(source.get("key", "")).strip() == key:
                        for extra_key in _SADDLE_EXTRA_KEYS:
                            source.pop(extra_key, None)

    def _resolve_live_saddle(
        self,
        document: ProjectDocument | None,
        definition: CalculationDefinition | None,
        key: str,
    ) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
        """Return ``(record, candidate, stale_reason)`` for path ``key``'s live saddle link."""

        return resolve_energy_barrier_saddle_link(
            document, definition, self.path_definitions(), key
        )

    def _is_only_saddle_stale(
        self,
        document: ProjectDocument,
        definition: CalculationDefinition | None,
        candidate: EnergyBarrierNebCandidate,
    ) -> bool:
        if self.job_for_neb_source_key(definition, candidate.key) is not None:
            return False
        if energy_barrier_source_stale_reason(document, candidate.source):
            return False
        _record, _cand, saddle_stale = self._resolve_live_saddle(
            document, definition, candidate.key
        )
        return bool(saddle_stale)

    def _job_seed_provenance(self, job_id: UUID) -> dict[str, object]:
        return energy_barrier_job_seed_provenance(self.path_definitions(), job_id)

    def _band_seed_provenance(
        self,
        document: ProjectDocument | None,
        band: EnergyBarrierCompletedNebCandidate,
    ) -> dict[str, object]:
        """Return the snapshotted seed provenance of a completed NEB band."""

        return energy_barrier_band_seed_provenance(document, band, self.path_definitions())

    def _effective_saddle_for_band(
        self,
        document: ProjectDocument,
        definition: CalculationDefinition | None,
        key: str,
        seed_prov: Mapping[str, object],
    ) -> tuple[StoppingSite | None, PhononSourceCandidate | None, str]:
        """Return the saddle to evaluate ZPE/geometry against for a completed NEB band."""

        return energy_barrier_band_saddle(
            document, definition, self.path_definitions(), key, seed_prov
        )

    def _target_saddle_supercell_fractional(
        self,
        document: ProjectDocument,
        supercell_structure: Structure,
        start_fractional: Sequence[float],
        end_fractional: Sequence[float],
        record: StoppingSite,
        saddle_candidate: PhononSourceCandidate | None,
        *,
        charge_state: str | None = None,
    ) -> tuple[float, float, float] | None:
        """Find the spin-aware pristine-symmetry image of ``record`` nearest the hop."""

        host_id = record.host_structure_id or document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if host is None:
            return None
        seed_super = _ts_supercell_fractional(
            document,
            host,
            supercell_structure,
            record,
            saddle_candidate,
        )
        if seed_super is None:
            return None
        if charge_state is None:
            charge_state = record.charge_state
        try:
            super_lat = lattice_matrix(
                supercell_structure.lattice_vectors, error=EnergyBarrierError
            )
            start_u, end_u = unwrapped_hop_endpoints(start_fractional, end_fractional, super_lat)
            mid_super = 0.5 * (start_u + end_u)
            best_pos, _rot = nearest_symmetry_image(
                host,
                supercell_structure,
                seed_super,
                mid_super,
                charge_state=charge_state,
            )
        except EnergyBarrierError:
            return None
        return (float(best_pos[0]), float(best_pos[1]), float(best_pos[2]))

    def _imaginary_mode_angle_for_hop(
        self,
        document: ProjectDocument,
        supercell_structure: Structure,
        start_fractional: Sequence[float],
        end_fractional: Sequence[float],
        record: StoppingSite,
        saddle_candidate: PhononSourceCandidate | None,
        *,
        charge_state: str | None = None,
    ) -> float | None:
        """Angle in [0, 90]° between the linked TS's leading imaginary mode and the hop chord."""

        phonon_result = self._current_phonon_result_for_saddle(document, record, saddle_candidate)
        if phonon_result is None:
            return None
        phonon = self._parsed_phonon_for_result(document, phonon_result)
        if phonon is None:
            return None
        imag_vectors, _freqs = _imaginary_muon_modes(phonon)
        if not imag_vectors:
            return None
        try:
            super_lat = lattice_matrix(
                supercell_structure.lattice_vectors, error=EnergyBarrierError
            )
            hop_vec = hop_cartesian_vector(start_fractional, end_fractional, super_lat)
            start_u, end_u = unwrapped_hop_endpoints(start_fractional, end_fractional, super_lat)
            mid_super = 0.5 * (start_u + end_u)
            rotated = self._rotate_mode_to_target(
                document,
                supercell_structure,
                record,
                saddle_candidate,
                imag_vectors[0],
                mid_super,
                charge_state=charge_state,
                phonon=phonon,
            )
            return imaginary_mode_tangent_angle_deg(rotated, hop_vec)
        except EnergyBarrierError:
            return None

    def _imaginary_mode_angle_for_band(
        self,
        document: ProjectDocument,
        images: Sequence[TransitionStateImage],
        record: StoppingSite,
        saddle_candidate: PhononSourceCandidate | None,
        *,
        charge_state: str | None = None,
    ) -> float | None:
        """Angle in [0, 90]° between the linked TS's leading imaginary mode and the NEB peak tangent."""

        phonon_result = self._current_phonon_result_for_saddle(document, record, saddle_candidate)
        if phonon_result is None:
            return None
        phonon = self._parsed_phonon_for_result(document, phonon_result)
        if phonon is None:
            return None
        imag_vectors, _freqs = _imaginary_muon_modes(phonon)
        if not imag_vectors:
            return None
        try:
            peak_idx, peak_image = strict_interior_neb_peak(images)
        except ValueError:
            return None
        prev_image = images[peak_idx - 1]
        next_image = images[peak_idx + 1]
        muon_idx = _ts_image_muon_index(peak_image)
        if muon_idx is None:
            return None
        try:
            lattice = lattice_matrix(peak_image.lattice_vectors, error=EnergyBarrierError)
            prev_frac = np.asarray(
                lattice_cart_to_frac(prev_image.cartesian_positions[muon_idx], lattice), dtype=float
            )
            next_frac = np.asarray(
                lattice_cart_to_frac(next_image.cartesian_positions[muon_idx], lattice), dtype=float
            )
            peak_frac = np.asarray(
                lattice_cart_to_frac(peak_image.cartesian_positions[muon_idx], lattice), dtype=float
            )
            band_tangent = np.asarray(nearest_image_delta(next_frac, prev_frac, lattice)) @ lattice
            peak_struct = self._image_structure("peak", peak_image)
            rotated = self._rotate_mode_to_target(
                document,
                peak_struct,
                record,
                saddle_candidate,
                imag_vectors[0],
                peak_frac,
                charge_state=charge_state,
                phonon=phonon,
            )
            return imaginary_mode_tangent_angle_deg(rotated, band_tangent)
        except (EnergyBarrierError, IndexError, ValueError):
            return None

    def _rotate_mode_to_target(
        self,
        document: ProjectDocument,
        target_structure: Structure,
        record: StoppingSite,
        saddle_candidate: PhononSourceCandidate | None,
        mode_cart: np.ndarray,
        target_frac: np.ndarray,
        *,
        charge_state: str | None = None,
        phonon: PhononCalculation | None = None,
    ) -> np.ndarray:
        """Rotate ``mode_cart`` by the spin-aware symmetry operation mapping the TS onto ``target_frac``.

        Uses ``phonon``'s own drift-corrected muon position when provided so
        modes computed on another symmetry image rotate cleanly into the target
        frame, and preserves complex eigenvector phase for purely imaginary
        Gamma modes.
        """

        host_id = record.host_structure_id or document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if host is None:
            return mode_cart
        phonon_struct = structure_from_phonon_calculation(phonon) if phonon is not None else None
        seed_super = _ts_supercell_fractional(
            document,
            host,
            target_structure,
            record,
            saddle_candidate,
            source_structure=phonon_struct,
        )
        if seed_super is None:
            return mode_cart
        if charge_state is None:
            charge_state = record.charge_state
        lattice = lattice_matrix(target_structure.lattice_vectors, error=EnergyBarrierError)
        _pos, rotation = nearest_symmetry_image(
            host,
            target_structure,
            seed_super,
            target_frac,
            charge_state=charge_state,
        )
        if np.allclose(rotation, np.eye(3), atol=1e-6):
            return mode_cart
        r_cart = np.linalg.inv(lattice) @ rotation.T @ lattice
        vec = np.asarray(mode_cart)
        if np.iscomplexobj(vec):
            return vec.astype(np.complex128) @ r_cart
        return vec.astype(float) @ r_cart

    def _hop_tangent_in_ts_frame(
        self,
        document: ProjectDocument,
        record: StoppingSite,
        *,
        hop_key: str = "",
        strict: bool = False,
    ) -> np.ndarray | None:
        """Return ``hop_key``'s tangent (else the explorer's hop's) rotated into ``record``'s frame.

        Without such a hop it falls back to a hop linking ``record``, the first
        hop, then the hop the record was made from; ``strict`` returns
        ``None`` instead, so the direction is ``hop_key``'s or none.
        """

        view = self._view_getter()
        active_hop_key = hop_key or (
            view.transition_state_explorer.selected_hop_key() if view is not None else ""
        )
        candidates = self.candidates()
        chosen = next((c for c in candidates if c.key == active_hop_key), None)
        if chosen is None and strict:
            return None
        if chosen is None:
            # Prefer a path linked to this saddle, else the first generated path.
            definition = self.active_definition()
            for cand in candidates:
                linked, _sc, _stale = self._resolve_live_saddle(document, definition, cand.key)
                if linked is not None and linked.id == record.id:
                    chosen = cand
                    break
        if chosen is None and candidates:
            chosen = candidates[0]

        if chosen is not None:
            try:
                structure = energy_barrier_path_preview_structure(document, chosen)
                lattice = lattice_matrix(structure.lattice_vectors, error=EnergyBarrierError)
                hop_vec = hop_cartesian_vector(
                    chosen.path.start_fractional, chosen.path.end_fractional, lattice
                )
                start_u, end_u = unwrapped_hop_endpoints(
                    chosen.path.start_fractional, chosen.path.end_fractional, lattice
                )
                mid_super = 0.5 * (start_u + end_u)
                # Rotate hop tangent from hop frame back into TS frame via R_cart^T.
                host_id = record.host_structure_id or document.project.host_structure_id
                host = document.structures.get(host_id) if host_id is not None else None
                if host is not None:
                    candidate = phonon_source_candidate_by_key(
                        document, record.source_key, include_unrelaxed_transition_states=True
                    )
                    seed_super = _ts_supercell_fractional(
                        document, host, structure, record, candidate
                    )
                    if seed_super is not None:
                        _pos, rotation = nearest_symmetry_image(
                            host,
                            structure,
                            seed_super,
                            mid_super,
                            charge_state=record.charge_state,
                        )
                        if not np.allclose(rotation, np.eye(3), atol=1e-6):
                            r_cart = np.linalg.inv(lattice) @ rotation.T @ lattice
                            return np.asarray(hop_vec, dtype=float) @ r_cart.T
                return np.asarray(hop_vec, dtype=float)
            except (EnergyBarrierError, ValueError):
                if strict:
                    return None

        # Fallback: stored hop endpoints from TS creation metadata.
        muon_site = (
            document.sites.get(record.representative_site_id)
            if record.representative_site_id is not None
            else None
        )
        charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
        ts_meta = (
            transition_state_metadata_for_charge(muon_site, charge_state)
            if muon_site is not None
            else {}
        )
        raw_start = ts_meta.get("hop_start_fractional")
        raw_end = ts_meta.get("hop_end_fractional")
        host_id = record.host_structure_id or document.project.host_structure_id
        host = document.structures.get(host_id) if host_id is not None else None
        if (
            host is not None
            and isinstance(raw_start, Sequence)
            and isinstance(raw_end, Sequence)
            and len(raw_start) == 3
            and len(raw_end) == 3
        ):
            try:
                lat = lattice_matrix(host.lattice_vectors, error=EnergyBarrierError)
                matrix = coerce_supercell_matrix(ts_meta.get("supercell_matrix"))
                if matrix is not None:
                    lat = np.asarray(matrix, dtype=float) @ lat
                return np.asarray(hop_cartesian_vector(raw_start, raw_end, lat), dtype=float)
            except EnergyBarrierError:
                return None
        return None

    @staticmethod
    def _ts_candidates_cache_key(
        *,
        host: Structure,
        reactant: Structure,
        product: Structure,
        start_fractional: tuple[float, float, float],
        end_fractional: tuple[float, float, float],
        charge_state: str | None,
        uep_sig: object,
    ) -> tuple[object, ...]:
        return (
            _host_symmetry_signature(host),
            reactant.id,
            product.id,
            tuple(round(float(c), 8) for c in start_fractional),
            tuple(round(float(c), 8) for c in end_fractional),
            spin_policy_for_charge_state(charge_state),
            uep_sig,
        )

    def _remember_ts_candidates(
        self,
        cache_key: tuple[object, ...],
        discovered: TransitionStateDiscovery,
    ) -> None:
        if len(self._ts_candidates_cache) >= _CACHE_MAX_SIZE:
            self._ts_candidates_cache.clear()
            self._annotated_ts_candidates.clear()
            self._catalogue_geometry_cache.clear()
        self._ts_candidates_cache[cache_key] = discovered

    def _catalogue_annotated(
        self,
        hop: EnergyBarrierSourceCandidate | None,
        cache_key: tuple[object, ...],
        discovery: TransitionStateDiscovery,
    ) -> tuple[
        tuple[TransitionStateCandidate, ...], dict[str, CatalogueSiteNote], tuple[object, ...]
    ]:
        """``discovery``'s candidates with the catalogue's sites added and matched, the
        matched sites' notes and a signature of what the catalogue changed, as the
        catalogue stands now.

        The same candidates are returned while the positions, methods and matches stay
        the same, so the explorer keeps its selection when only a site's note changes.
        """

        document = self._context.document()
        if document is None or hop is None:
            return discovery.candidates, {}, ()
        matched = transition_state_catalogue_matches(
            document,
            hop,
            discovery,
            output_directory=self._context.job_output_directory,
            geometry_cache=self._catalogue_geometry_cache,
            cache_key=cache_key,
        )
        matches = tuple(
            (
                candidate.fractional_position,
                candidate.generating_methods,
                candidate.catalogue_matches,
            )
            for candidate in matched.candidates
        )
        previous = self._annotated_ts_candidates.get(cache_key)
        if previous is not None and previous[0] == matches:
            candidates = previous[1]
        else:
            candidates = matched.candidates
            self._annotated_ts_candidates[cache_key] = (matches, candidates)
        notes = {key: catalogue_site_note(readout) for key, readout in matched.sites.items()}
        return candidates, notes, matches

    def _discover_hop_candidates_sync(
        self, spec: _ExplorerHopDiscoverySpec
    ) -> tuple[TransitionStateDiscovery | None, str]:
        """Return the hop's discovery and ``""``, or ``None`` and why discovery failed (not cached)."""

        cached = self._ts_candidates_cache.get(spec.cache_key)
        if cached is not None:
            return cached, ""
        try:
            discovered = _enumerate_hop_candidates(spec, spec.uep_field)
        except Exception as exc:  # noqa: BLE001 - shown in the explorer with Retry
            return None, _discovery_failure_text(exc)
        self._remember_ts_candidates(spec.cache_key, discovered)
        return discovered, ""

    def _active_uep_source_spec(
        self, document: ProjectDocument, host: Structure | None
    ) -> _UepSourceSpec | None:
        """Locate the latest completed UEP source files for ``host`` without reading them."""

        if host is None:
            return None
        candidates: list[tuple[Job, Path, Path, Path | None, Structure]] = []
        for job in document.jobs.values():
            if job.workflow_stage != WorkflowStage.UEP or job.calc_type != UEP_SOURCE_CALC_TYPE:
                continue
            if job.status != JobStatus.COMPLETED:
                continue
            source_id = uep_source_structure_id(document, job.id)
            if not _structure_belongs_to_host(document, source_id, host.id):
                continue
            folder = self._context.job_output_directory(job)
            if folder is None or not folder.is_dir():
                continue
            seed = self._context.job_seed_name(job)
            den_path = folder / f"{seed}.den_fmt"
            castep_path = folder / f"{seed}.castep"
            cell_path = folder / f"{seed}.cell"
            if den_path.is_file() and castep_path.is_file():
                candidates.append(
                    (
                        job,
                        den_path,
                        castep_path,
                        cell_path if cell_path.is_file() else None,
                        document.structures[source_id],
                    )
                )
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0].completed_at or item[0].created_at, reverse=True)
        job, den_path, castep_path, cell_path, source = candidates[0]
        try:
            den_stat = den_path.stat()
            castep_stat = castep_path.stat()
        except OSError:
            return None
        sig = (
            str(host.id),
            str(job.id),
            str(den_path),
            den_stat.st_mtime_ns,
            den_stat.st_size,
            castep_stat.st_mtime_ns,
            _uep_cell_mtime(cell_path),
        )
        return _UepSourceSpec(
            sig=sig,
            den_path=den_path,
            castep_path=castep_path,
            cell_path=cell_path,
            source_lattice=_uep_source_lattice(cell_path, source),
        )

    def _cached_uep_field(self, spec: _UepSourceSpec | None) -> tuple[bool, UepField | None]:
        """Return ``(is_cached, field)`` for ``spec`` without performing disk I/O."""

        if spec is None:
            return True, None
        with self._uep_cache_lock:
            if self._uep_field_cache is not None and self._uep_field_cache[0] == spec.sig:
                return True, self._uep_field_cache[1]
        return False, None

    def _remember_uep_field(self, sig: object, field: UepField | None) -> None:
        with self._uep_cache_lock:
            self._uep_field_cache = (sig, field)

    def _active_uep_field(
        self, document: ProjectDocument, host: Structure | None
    ) -> tuple[UepField | None, object]:
        """Load and cache the latest completed UEP source field for the active ``host``, if present."""

        spec = self._active_uep_source_spec(document, host)
        if spec is None:
            return None, None
        cached, field = self._cached_uep_field(spec)
        if cached:
            return field, spec.sig
        field = _load_uep_field_from_spec(spec)
        self._remember_uep_field(spec.sig, field)
        return field, spec.sig


# --- module-level helpers ------------------------------------------------------


def _row_settings_entry_has_content(entry: Mapping[str, object]) -> bool:
    params = entry.get("parameter_values")
    advanced = entry.get("added_advanced")
    if isinstance(params, Mapping) and params:
        return True
    if isinstance(advanced, Sequence) and not isinstance(advanced, (str, bytes)) and advanced:
        return True
    return any(
        key not in {"parameter_values", "added_advanced"}
        and value is not None
        and str(value).strip()
        for key, value in entry.items()
    )


def _seed_provenance_snapshot(provenance: Mapping[str, object]) -> dict[str, object]:
    return {
        "seeding_mode": str(provenance.get("seeding_mode") or "auto_idpp"),
        "seeded_saddle_site_id": provenance.get("seeded_saddle_site_id"),
        "seeded_saddle_site_name": provenance.get("seeded_saddle_site_name"),
        "seeded_saddle_run_id": provenance.get("seeded_saddle_run_id"),
    }


def _snapshotted_seed_name(
    document: ProjectDocument | None, seed_prov: Mapping[str, object]
) -> str:
    mode = str(seed_prov.get("seeding_mode") or "").strip()
    if mode not in ("relaxed_ts", "unrelaxed_ts"):
        return ""
    recorded_name = str(seed_prov.get("seeded_saddle_site_name") or "").strip()
    if recorded_name:
        return recorded_name
    site_id = uuid_or_none(seed_prov.get("seeded_saddle_site_id"))
    if document is not None and site_id is not None:
        record = document.stopping_sites.get(site_id)
        if record is not None and record.name.strip():
            return record.name.strip()
    return "Transition state"


def _seed_provenance_phrase(
    document: ProjectDocument | None, seed_prov: Mapping[str, object]
) -> str:
    mode = str(seed_prov.get("seeding_mode") or "").strip()
    if mode in ("relaxed_ts", "unrelaxed_ts"):
        name = _snapshotted_seed_name(document, seed_prov)
        suffix = " (unrelaxed)" if mode == "unrelaxed_ts" else ""
        return f"seeded from {name}{suffix}"
    if mode == "auto_idpp":
        return f"seeded from {_AUTO_IDPP_LABEL}"
    return ""


def _format_quantum_barrier_cell(evaluation: BarrierEvaluation) -> str:
    if evaluation.quantum_forward_eV is None:
        return NO_VALUE_TEXT
    text = format_energy_mev(evaluation.quantum_forward_eV, signed=True)
    has_caveat = bool(
        evaluation.mixed_zpe_scopes
        or evaluation.uses_unrelaxed_saddle_zpe
        or evaluation.zpe_exceeds_classical_forward
        or evaluation.provenance_notes
    )
    return f"{text}*" if has_caveat else text


def _barrier_summary_fragments(evaluation: BarrierEvaluation) -> list[str]:
    parts: list[str] = []
    if evaluation.classical_forward_eV is not None:
        parts.append(f"Forward {format_energy_mev(evaluation.classical_forward_eV)}")
    if evaluation.quantum_forward_eV is not None:
        parts.append(f"Fwd + ΔZPE {_format_quantum_barrier_cell(evaluation)}")
    if evaluation.classical_reverse_eV is not None:
        parts.append(f"Reverse {format_energy_mev(evaluation.classical_reverse_eV)}")
    if evaluation.quantum_reverse_eV is not None:
        parts.append(f"Rev + ΔZPE {format_energy_mev(evaluation.quantum_reverse_eV)}")
    return parts


def _barrier_tooltip_lines(
    evaluation: BarrierEvaluation,
    *,
    prefix: str,
    held_by_symmetry: bool = False,
) -> list[str]:
    lines: list[str] = []
    if evaluation.classical_forward_eV is not None:
        fwd = format_energy_mev(evaluation.classical_forward_eV)
        rev = format_energy_mev(evaluation.classical_reverse_eV)
        lines.append(f"{prefix}: Forward {fwd}, Reverse {rev}")
    if evaluation.quantum_forward_eV is not None or evaluation.quantum_reverse_eV is not None:
        q_fwd = format_energy_mev(evaluation.quantum_forward_eV)
        q_rev = format_energy_mev(evaluation.quantum_reverse_eV)
        lines.append(f"{prefix} + ΔZPE: Forward {q_fwd}, Reverse {q_rev}")
    if evaluation.zpe_exceeds_classical_forward:
        lines.append("Note: harmonic ZPE exceeds classical forward barrier (negative Fwd + ΔZPE).")
    if evaluation.zpe_exceeds_classical_reverse:
        lines.append("Note: harmonic ZPE exceeds classical reverse barrier (negative Rev + ΔZPE).")
    if evaluation.saddle_verdict is not None:
        wording = hessian_verdict_wording(
            evaluation.saddle_verdict, held_by_symmetry=held_by_symmetry
        )
        lines.append(f"Saddle Hessian: {wording[0]}")
    lines.extend(evaluation.incomparability_reasons)
    lines.extend(evaluation.provenance_notes)
    return lines


def _saved_ts_force_text(readout: SavedTransitionStateReadout) -> str:
    """Return the ``|F_μ|`` cell for a saved transition state, in eV/Å."""

    force = readout.muon_force_eV_per_A
    if force is not None:
        return f"{force:.3f}"
    if readout.muon_force_constraint == "symmetry":
        return "n/a (sym)"
    if readout.muon_force_constraint == "fixed":
        return "n/a (fixed)"
    return NO_VALUE_TEXT


def _format_hessian_verdict(
    verdict: HessianSaddleVerdict,
    *,
    zpe_mark: str = "",
    held_by_symmetry: bool = False,
) -> tuple[str, bool]:
    """Return ``(cell_text, is_warning)``: the saved table's short Hessian verdict.

    A short count in the words of the step card's Hessian line
    (:func:`~mufinder.app.workflow_controllers.energy_barrier_card.hessian_verdict_wording`):
    a Hessian whose geometry is not shown to be stationary reads ``(pre-screen)``.
    """

    if hessian_is_pre_screen(verdict, held_by_symmetry=held_by_symmetry):
        near_zero = verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0
        spectrum_missing = "incomplete_full_spectrum" in verdict.flags
        if near_zero:
            text = f"near-zero (pre-screen) {WARNING_MARK}"
        elif verdict.host_imaginary_count > 0 and not spectrum_missing:
            text = f"host instability (pre-screen) {WARNING_MARK}"
        else:
            # Without the full-cell spectrum only the muon modes were counted.
            count = verdict.muon_morse_index if spectrum_missing else verdict.total_morse_index
            mark = f" {WARNING_MARK}" if pre_screen_warns(verdict) else ""
            text = f"{count} imag (pre-screen){mark}"
        if zpe_mark:
            text = f"{text} ({zpe_mark})"
        return text, True
    if verdict.kind is HessianVerdictKind.FIRST_ORDER_SADDLE:
        text = (
            "1 imag (muon)" if verdict.phonon_scope == PHONON_SCOPE_MUON_ONLY else "1 imag (full)"
        )
    elif verdict.kind is HessianVerdictKind.NEAR_ZERO_MODE:
        text = f"near-zero mode {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.HOST_INSTABILITY:
        text = f"host instability {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.LOCAL_MINIMUM:
        text = f"0 imag {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.HIGHER_ORDER_SADDLE:
        text = f"{verdict.muon_morse_index} imag {WARNING_MARK}"
    elif verdict.kind is HessianVerdictKind.CONVERGED_NEB_PEAK:
        text = verdict.label
    else:
        text = hessian_verdict_wording(verdict, held_by_symmetry=held_by_symmetry)[0]
    if zpe_mark:
        text = f"{text} ({zpe_mark})"
    return text, bool(verdict.is_warning or zpe_mark)


def _saved_ts_locus_text(ts_meta: Mapping[str, object], record: StoppingSite) -> str:
    origin = str(ts_meta.get("origin") or "").strip()
    if origin == "neb_peak":
        return "NEB peak"
    if origin == "ridge_nudge":
        return "Ridge nudge"
    raw_dim = ts_meta.get("locus_dimension")
    sym = str(ts_meta.get("site_symmetry_symbol") or "").strip()
    sym_suffix = f" ({sym})" if sym and sym != "1" else ""
    if isinstance(raw_dim, int) and not isinstance(raw_dim, bool):
        if raw_dim == 0:
            return f"0D point{sym_suffix}"
        if raw_dim == 1:
            return f"1D line{sym_suffix}"
        if raw_dim == 2:
            return f"2D mirror{sym_suffix}"
        return "3D general"
    if record.wyckoff_label:
        return f"Wyckoff {record.wyckoff_label}"
    return "3D general"


def _structure_muon_raw_fractional(structure: Structure) -> np.ndarray | None:
    """Return ``structure``'s single muon position as stored, or ``None``."""

    muon_indices = [idx for idx, sp in enumerate(structure.species) if is_muon_label(sp)]
    if len(muon_indices) != 1:
        return None
    muon_frac = np.asarray(structure.fractional_positions[muon_indices[0]], dtype=float)
    if muon_frac.shape != (3,) or not np.all(np.isfinite(muon_frac)):
        return None
    return muon_frac


def _structure_muon_own_fractional(structure: Structure) -> np.ndarray | None:
    """Return ``structure``'s single muon position, wrapped, in its own frame."""

    muon_frac = _structure_muon_raw_fractional(structure)
    if muon_frac is None:
        return None
    return np.asarray(wrap_fractional(muon_frac, snap_tolerance=1e-9), dtype=float)


def _structure_muon_supercell_fractional(
    host: Structure, structure: Structure
) -> np.ndarray | None:
    """Return ``structure``'s drift-corrected muon position in its own supercell fractional frame."""

    muon_frac = _structure_muon_raw_fractional(structure)
    if muon_frac is None:
        return None
    return np.asarray(
        wrap_fractional(muon_frac - cell_host_drift(host, structure), snap_tolerance=1e-9),
        dtype=float,
    )


def _ts_supercell_fractional(
    document: ProjectDocument,
    host: Structure,
    target_structure: Structure,
    record: StoppingSite,
    saddle_candidate: PhononSourceCandidate | None,
    *,
    source_structure: Structure | None = None,
) -> np.ndarray | None:
    """Return the TS's drift-corrected muon position in ``target_structure``'s supercell frame.

    Preserves the magnetic sublattice on AFM supercells instead of folding through the
    1×1×1 chemical host cell: prefers ``source_structure`` (e.g. a parsed ``.phonon``
    file) or ``saddle_candidate.structure`` when its supercell matrix matches
    ``target_structure``, then stored ``supercell_fractional_position`` metadata, and
    only falls back to ``_ts_host_fractional(...) @ inv(target_matrix)``.
    """

    target_matrix = integer_supercell_matrix(host.lattice_vectors, target_structure.lattice_vectors)
    if target_matrix is None:
        return None
    for candidate_struct in (
        source_structure,
        saddle_candidate.structure if saddle_candidate is not None else None,
    ):
        if candidate_struct is None:
            continue
        struct_matrix = integer_supercell_matrix(
            host.lattice_vectors, candidate_struct.lattice_vectors
        )
        if struct_matrix == target_matrix:
            direct = _structure_muon_supercell_fractional(host, candidate_struct)
            if direct is not None:
                return direct

    muon_site = (
        document.sites.get(record.representative_site_id)
        if record.representative_site_id is not None
        else None
    )
    if muon_site is not None:
        charge_state = canonical_charge_state(record.charge_state) or POSITIVE_MUON_CHARGE_STATE
        ts_meta = transition_state_metadata_for_charge(muon_site, charge_state)
        meta_matrix = coerce_supercell_matrix(ts_meta.get("supercell_matrix"))
        raw_super = ts_meta.get("supercell_fractional_position")
        if (
            meta_matrix is not None
            and [list(row) for row in meta_matrix] == target_matrix
            and isinstance(raw_super, Sequence)
            and not isinstance(raw_super, (str, bytes))
            and len(raw_super) == 3
        ):
            try:
                super_arr = np.asarray([float(v) for v in raw_super], dtype=float)
            except (TypeError, ValueError):
                super_arr = None
            if super_arr is not None and np.all(np.isfinite(super_arr)):
                folded = np.asarray(
                    wrap_fractional(
                        super_arr @ np.asarray(target_matrix, dtype=float), snap_tolerance=1e-9
                    ),
                    dtype=float,
                )
                rec_wrapped = np.asarray(
                    wrap_fractional(
                        np.asarray(record.fractional_position, dtype=float), snap_tolerance=1e-9
                    ),
                    dtype=float,
                )
                diff = folded - rec_wrapped
                diff = diff - np.round(diff)
                if float(np.max(np.abs(diff))) <= 1e-4:
                    return np.asarray(wrap_fractional(super_arr, snap_tolerance=1e-9), dtype=float)

    host_frac = _ts_host_fractional(host, record, saddle_candidate)
    return np.asarray(host_frac, dtype=float) @ np.linalg.inv(
        np.asarray(target_matrix, dtype=float)
    )


def _ts_host_fractional(
    host: Structure,
    record: StoppingSite,
    candidate: PhononSourceCandidate | None,
) -> tuple[float, float, float]:
    if isinstance(candidate, QuantumSourceCandidate):
        try:
            return drift_free_muon_host_fractional(host, candidate.structure)
        except (MuonDistortionError, ValueError):
            pass
    return (
        float(record.fractional_position[0]),
        float(record.fractional_position[1]),
        float(record.fractional_position[2]),
    )


def _structure_belongs_to_host(
    document: ProjectDocument,
    structure_id: UUID | None,
    host_id: UUID,
) -> bool:
    """Return True when ``structure_id`` is ``host_id`` or derived from it via parent links."""

    if structure_id is None or structure_id not in document.structures:
        return False
    current: UUID | None = structure_id
    seen: set[UUID] = set()
    while current is not None and current not in seen:
        if current == host_id:
            return True
        seen.add(current)
        structure = document.structures.get(current)
        if structure is None:
            return False
        current = structure.parent_structure_id
    return False


def _same_cell_and_species(lhs: Structure, rhs: Structure) -> bool:
    if len(lhs.species) != len(rhs.species):
        return False
    if Counter(str(s).strip() for s in lhs.species) != Counter(str(s).strip() for s in rhs.species):
        return False
    return bool(
        np.allclose(
            np.asarray(lhs.lattice_vectors, dtype=float),
            np.asarray(rhs.lattice_vectors, dtype=float),
            atol=1e-4,
        )
    )


def _atomic_spins_tuple(
    structure: Structure, *, fallback: tuple[float, ...] | None
) -> tuple[float, ...] | None:
    raw = structure.properties.get("atomic_spins")
    if (
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes))
        and len(raw) == len(structure.species)
    ):
        try:
            return tuple(float(v) for v in raw)
        except (TypeError, ValueError):
            pass
    return fallback


def _imaginary_muon_modes(
    phonon: PhononCalculation,
) -> tuple[list[np.ndarray], list[float]]:
    """Return Cartesian eigenvectors and signed frequencies (cm⁻¹) of imaginary muon modes."""

    try:
        muon_idx = phonon.atom_index_for_species("H:mu") - 1
        gamma = phonon.gamma_point()
        selected = select_muon_modes(phonon)
    except (PhononParseError, ValueError):
        return [], []

    imag: list[tuple[float, np.ndarray]] = []
    for mode in selected:
        freq = float(mode.frequency_cm)
        if freq < -NEAR_ZERO_FREQUENCY_CM:
            vec = gamma.eigenvectors[mode.mode_index - 1, muon_idx, :]
            imag.append((freq, np.asarray(vec)))
    imag.sort(key=lambda item: item[0])
    return [vec for _freq, vec in imag], [freq for freq, _vec in imag]


def _ts_image_muon_index(image: TransitionStateImage) -> int | None:
    for idx, species in enumerate(image.species):
        text = str(species).strip().casefold()
        if text == "h:mu" or text.endswith(":mu"):
            return idx
    return None


def _hop_heading(
    document: ProjectDocument,
    candidate: EnergyBarrierNebCandidate,
    hop_name: str | None,
) -> str:
    """Return the hop as the Hops table's Hop cell names it, with its length, in single quotes."""

    length_ang = float_from_source(candidate.source, "path_length_ang")
    length = "" if length_ang is None else f" · {length_ang:.4g} Å"
    if hop_name is None or not hop_name.strip():
        names = energy_barrier_source_site_labels(document, candidate.source)
        if names is None:
            return f"Unnamed hop{length}"
        hop_name = f"{names[0]} → {names[1]}"
    return f"'{hop_name}{length}'"


def _source_ids(
    candidates: Sequence[EnergyBarrierNebCandidate], fields: Sequence[str]
) -> list[UUID]:
    """Return the ids ``fields`` hold across ``candidates``' sources, once each, in order."""

    return list(
        dict.fromkeys(
            value
            for candidate in candidates
            for field in fields
            if (value := uuid_from_source(candidate.source, field)) is not None
        )
    )


def _fractional_position_block(structure: Structure) -> PositionBlock:
    """Return a structure's positions as a fractional block."""

    rows = [
        AtomicPosition(str(species), tuple(float(value) for value in fractional))
        for species, fractional in zip(
            structure.species, structure.fractional_positions, strict=True
        )
    ]
    return PositionBlock(positions=tuple(rows), unit="frac")


def _parse_max_path_length(text: str) -> float | None:
    """Return the typed maximum path length; blank means none. Raise ``ValueError`` when not positive."""

    normalized = str(text).strip()
    if not normalized:
        return None
    value = float(normalized)
    if value <= 0.0:
        raise ValueError("Maximum path length must be greater than zero.")
    return value


def _endpoint_energy_suffix(relative_energy_ev: float | None) -> str:
    """Return a site's energy above its comparable minimum for its label; none at the minimum."""

    if not relative_energy_ev:
        return ""
    return f" ({format_energy_mev(relative_energy_ev, signed=True)})"


__all__ = [
    "EnergyBarriersController",
    "EnergyBarriersDeps",
    "NEB_SEED_PROVENANCE_MAPPING",
    "MAGNETIC_COUNTERPART_TOOLTIP",
    "magnetic_counterpart_note",
    "path_symmetry_note_text",
    "PathPreview",
]
