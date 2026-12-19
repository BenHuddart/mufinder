"""Muon-relaxation workflow controller.

Owns the submit → materialize → result → refresh cycle for the CASTEP muon
structural relaxations (both charge states: positive muon and muonium) on top of
:class:`~mufinder.app.workflow_controllers.relaxation.RelaxationController`.

Beyond the shared relaxation machinery, it implements:

- :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.pre_submit_check`,
  validating that every staged site matches the active host structure before any
  submission plan is built (a refusal is silent beyond the mismatch-resolution
  dialog itself);
- :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.submission_groups`,
  splitting a mixed job list into per-charge-state groups, submitted
  positive-muon group first and then muonium;
- :meth:`MuonRelaxationController.validate_artifacts`, extending the shared
  relaxation checks (geometry convergence and a fresh ``-out.cell``) to require
  an ``H:mu`` position in the relaxed cell;
- :meth:`MuonRelaxationController.build_result`, contributing the relaxed
  lattice payload, the muon's final fractional position in both supercell and
  host coordinates, the derived relaxed
  :class:`~mufinder.domain.models.Structure`, and the source
  :class:`~mufinder.domain.models.MuonSite` update
  (``status``/``relaxation_run_id``/``total_energy_eV``/``relaxed_fractional_position``).

The controller also owns binding active dashboard jobs to unmapped rows,
staging generated sites as rows (:meth:`MuonRelaxationController.stage_sites`),
and the row-removal steps that read or change its rows (returning sites no row
lists any more to ``generated`` and refreshing Relaxation Analysis). What it
needs from the main window arrives through :class:`MuonRelaxationDeps`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
from pathlib import Path
from typing import Literal
from uuid import UUID

import numpy as np
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget

from mufinder.domain.charge_states import charge_qualified_row_key
from mufinder.castep_io.cell_parser import CellParseError, parse_cell_file
from mufinder.castep_io.input_diff import with_exclusive_partners
from mufinder.castep_io.output_parser import CastepResult, force_unit_to_ev_per_a
from mufinder.castep_io.schema import canonical_keyword_name
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.charge_states import MUON_RELAXATION_JOB_PREFIXES, canonical_charge_state
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    Job,
    MuonSite,
    Result,
    Structure,
    site_transition_state_charges,
)
from mufinder.domain.text import plural
from mufinder.persistence.codec import float_or_none, float_triplet_or_none, uuid_list, uuid_or_none
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.kpoint_grids import supercell_lattice_vectors
from mufinder.science.lattice import (
    lattice_frac_to_cart,
    nearest_image_distance,
    wrap_fractional,
)
from mufinder.science.muon_distortion import (
    MuonDistortionError,
    analyze_host_frame_muon_geometry,
    host_frame_muon_fractional,
    supercell_host_centroid_shift_fractional,
)
from mufinder.science.relaxation_analysis import muon_fractional_position_from_cell
from mufinder.science.supercell_matching import detect_supercell_matrix_from_lattices
from mufinder.services.definition_mappings import (
    LABEL_MAPPING,
    ensure_job_mapping,
    relaxation_mapping_job_priority,
    remove_labels_from_definition,
    sync_equivalent_mappings,
)
from mufinder.services.generation_runs import staged_charge_states_by_site
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_file_cleanup import JobCleanupItem, JobCleanupOutcome
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_service import (
    SiteHostMismatch,
    muon_relaxation_input_site_ids,
)
from mufinder.services.quantum_results import DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
from mufinder.services.relaxation_import import seed_is_usable
from mufinder.services.site_generation_service import unstage_sites
from mufinder.services.site_relaxations import record_site_relaxation, site_relaxation_rows
from mufinder.services.source_candidates import (
    MuonRelaxationRowJob,
    coerce_fractional_triplet,
    completed_muon_relaxation_sources,
    site_key_charge_state,
)
from mufinder.workflow import StructureBridgeError
from mufinder.workflow.muon_site import (
    ACTIVE_MUON_RELAXATION_DEFINITION_KEY,
    MUON_RELAXATION_DEFINITION_CALC_TYPE,
)
from mufinder.workflow.naming import JobNameTooLongError
from mufinder.workflow.types import JobSpec

from mufinder.app import workflow_table_utils
from mufinder.app.adapter_common import (
    AdapterExpansion,
    coerce_supercell_matrix,
    find_keyword_spec,
    is_identity_supercell,
)
from mufinder.app.muon_generation_support import MuonChargeStateDialog
from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
from mufinder.app.relaxation_adapter import (
    MUON_RELAXATION_CALC_TYPES,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    expand_muon_relaxation_jobs,
    is_muon_relaxation_calc_type,
    muon_charge_state_label,
    muon_charge_state_prefix,
    muon_relaxation_calc_type,
    preview_muon_symmetry_locus,
    resolve_muon_row_constraint,
    spin_polarized_changes_symmetry_locus,
)
from mufinder.app.relaxation_types import (
    MUON_CONSTRAINT_LABELS,
    VALID_MUON_CONSTRAINTS,
    MuonConstraintMode,
    MuonRelaxationConfig,
    MuonRelaxationRow,
    RelaxationRunState,
    SupercellMatrix,
    constraint_continue_note,
)
from mufinder.app.workflow_config_codecs import (
    coerce_constraint_anchor_fingerprint,
    coerce_constraint_normals,
    coerce_muon_constraint,
    deserialize_muon_relaxation_config,
    muon_relaxation_row_key,
    muon_relaxation_row_signature,
    serialize_muon_relaxation_config,
    stored_row_keys,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    PlannedJob,
    WorkflowControllerContext,
    dedupe_jobs,
    upsert_job_derived_structure,
)
from mufinder.app.workflow_controllers.relaxation import (
    RelaxationController,
    RelaxationDeps,
)
from mufinder.app.workflow_submission import workflow_row_state_is_ready


#: The definition mapping that holds each row's job seed name.
SEED_NAME_MAPPING = "job_seed_names_by_label"

#: Recognised charge-state prefixes in ``"{prefix}:{label}"`` row keys.
_MUON_KEY_PREFIXES = frozenset(MUON_RELAXATION_JOB_PREFIXES.values())

#: Workflow-owned parameters stripped from inherited reference dicts when staging a TS.
_STAGING_CONTROLLED_KEYWORDS = frozenset(
    {
        "task",
        "write_cell_structure",
        "charge",
        "fix_all_cell",
        "fix_com",
        "ionic_constraints",
    }
)


def _force_tol_to_ev_per_a(raw: object) -> float | None:
    """Convert a ``geom_force_tol`` scalar or ``ValueWithUnit`` into eV/Å."""

    unit: str | None = None
    numeric: float | None = None
    if isinstance(raw, ValueWithUnit):
        numeric = float_or_none(raw.value)
        unit = raw.unit
    elif isinstance(raw, Mapping):
        numeric = float_or_none(raw.get("value"))
        raw_unit = raw.get("unit")
        unit = str(raw_unit) if raw_unit is not None else None
    elif isinstance(raw, str):
        parts = raw.strip().split()
        if parts:
            numeric = float_or_none(parts[0])
            unit = parts[1] if len(parts) > 1 else None
    else:
        numeric = float_or_none(raw)
    if numeric is None or not math.isfinite(numeric) or numeric <= 0.0:
        return None
    scale = force_unit_to_ev_per_a(unit)
    if scale is None:
        return None
    return numeric * scale


def _split_muon_key(key: str) -> tuple[str | None, str]:
    """Split a muon row key into ``(charge_prefix, label)``, or ``(None, key)`` for a bare key.

    Only recognised charge-state prefixes split the key, so a bare legacy label
    containing ``:`` (such as ``"Site:2"``) stays intact and
    ``"positivemuon:"`` yields an empty label ``""``.
    """

    prefix, sep, label = key.partition(":")
    if sep and prefix in _MUON_KEY_PREFIXES:
        return prefix, label
    return None, key


def _without_imported_rows(config: MuonRelaxationConfig) -> MuonRelaxationConfig:
    """Return ``config`` with imported rows dropped.

    Job expansion must never see them. An imported row carries the parameters
    its run actually used, recovered from third-party output rather than
    authored against the current schema, so expansion can legitimately reject a
    value — and both callers turn that into a silent empty result. Since
    expansion is all-or-nothing over the whole configuration, one such row would
    take every *native* row's submission down with it.

    Dropping them costs nothing: an imported row already owns a COMPLETED job
    and is barred from submission, so it has no job to materialise and no
    ``.param`` worth previewing.
    """

    if not any(row.imported for row in config.rows):
        return config
    return replace(config, rows=tuple(row for row in config.rows if not row.imported))


def _muon_relaxation_selection_matches(row: MuonRelaxationRow, selection: str) -> bool:
    """Return whether a raw selection value targets ``row``.

    Selections are either charge-qualified (``"{prefix}:{label}"``) or bare
    labels; a bare label matches the row regardless of charge state.
    """

    selection = str(selection)
    prefix, separator, label = selection.partition(":")
    if separator:
        return prefix == muon_charge_state_prefix(row.charge_state) and label == row.label
    return selection == row.label


def _fold_supercell_fractional_to_host(
    position: tuple[float, float, float],
    matrix: SupercellMatrix | None,
) -> tuple[float, float, float]:
    """Fold a supercell fractional position back into host-cell coordinates."""

    # A supercell fractional row vector times the supercell matrix is the host position.
    host_position = position if matrix is None else lattice_frac_to_cart(position, matrix)
    return tuple(wrap_fractional(host_position))  # type: ignore[return-value]


def _names_a_folder_here(seed: object) -> bool:
    """Return whether a saved seed names a folder inside the charge folder it is read from.

    A saved seed can hold anything, including ``..`` or an absolute path, and inputs are never
    written where such a name leads.
    """

    return isinstance(seed, str) and seed_is_usable(seed) and Path(seed).name == seed


def _job_submission_sort_key(job: Job) -> float:
    """The time a job was first sent off: submitted, else started, else completed."""

    for stamp in (job.submitted_at, job.started_at, job.completed_at):
        if stamp is not None:
            return stamp.timestamp()
    return 0.0


@dataclass(frozen=True)
class MuonRelaxationDeps(RelaxationDeps):
    """What the muon-relaxation controller needs from the main window.

    Extends :class:`~mufinder.app.workflow_controllers.relaxation.RelaxationDeps`
    with muon-specific callbacks: ``handle_site_host_mismatch`` asks whether to
    switch the active host when sites were generated for another one;
    ``dialog_parent`` parents the charge-state dialog and the staging messages;
    ``refresh_generation_table`` rebuilds the Generation page's table after
    sites are staged or returned to ``generated`` by a removal;
    ``show_staged_sites`` refreshes the other pages that list sites and rows
    after sites are staged, then shows the Relaxations page;
    ``refresh_relaxation_analysis`` brings the Relaxation Analysis page up to
    date after configurations, form-state changes, and row removals.
    """

    handle_site_host_mismatch: Callable[[SiteHostMismatch], bool]
    dialog_parent: Callable[[], QWidget]
    show_staged_sites: Callable[[], None]
    refresh_relaxation_analysis: Callable[[], None]
    refresh_generation_table: Callable[[], None]


class MuonRelaxationController(RelaxationController):
    """Controller for the muon structural-relaxation workflow."""

    calc_types = frozenset(MUON_RELAXATION_CALC_TYPES.values())
    stage = WorkflowStage.MUON_RELAXATION
    definition_calc_type = MUON_RELAXATION_DEFINITION_CALC_TYPE
    active_key = ACTIVE_MUON_RELAXATION_DEFINITION_KEY
    form_state_key = "muon_relaxation_form"
    output_folder = "muon_relaxation"
    no_host_message = "Load a host structure before generating muon-relaxation jobs."
    setup_invalid_title = "Muon relaxation setup invalid"
    configured_job_noun = "muon relaxation job"
    parameters_autosave_failure = "Muon relaxation parameters were updated, but autosave failed."
    continuation_autosave_failure = "Muon relaxation jobs were generated, but autosave failed."
    form_parameter_key = "parameter_values"
    refuse_imported_continuation = True
    removal_autosave_failure = "Muon relaxation rows were removed, but autosave failed."
    no_ready_message = "Only configured muon-relaxation rows that are ready, failed, stopped or cancelled can be submitted."
    deserialize_config = staticmethod(deserialize_muon_relaxation_config)
    serialize_config = staticmethod(serialize_muon_relaxation_config)
    row_signature = staticmethod(muon_relaxation_row_signature)
    row_mapping_names = (LABEL_MAPPING, SEED_NAME_MAPPING)

    _deps: MuonRelaxationDeps
    _view: MuonRelaxationWidget

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: MuonRelaxationDeps,
        view: MuonRelaxationWidget,
    ) -> None:
        super().__init__(context, deps, view)

    # --- shared RelaxationController template hooks ---

    def _expand_for_host(
        self,
        document: ProjectDocument,
        host: Structure,
        config: MuonRelaxationConfig,
    ) -> AdapterExpansion:
        return expand_muon_relaxation_jobs(
            host_structure=host,
            config=config,
            project_cutoff_energy=document.project.recommended_cutoff_energy,
            project_kpoint_grid=document.project.recommended_kpoint_grid,
            project_kpoint_reference_lattice=document.project.recommended_kpoint_lattice,
            project_xc_functional=document.project.recommended_xc_functional,
            seed_structures=document.structures,
        )

    def _register_definition_callable(self) -> Callable[..., CalculationDefinition]:
        return self._context.project_service.register_muon_relaxation_definition

    def _sync_definition_for_read(self, definition: CalculationDefinition) -> None:
        super()._sync_definition_for_read(definition)
        self.sync_active_dashboard_jobs(definition)

    def _job_for_row(self, definition: CalculationDefinition, row: MuonRelaxationRow) -> Job | None:
        return self.job_for_label(definition, row.label, row.charge_state)

    def _enrich_row_state(
        self,
        state: RelaxationRunState,
        document: ProjectDocument,
        row: MuonRelaxationRow,
        result: Result | None,
    ) -> RelaxationRunState:
        del document
        base_constraint = replace(
            state,
            ran_muon_constraint=row.muon_constraint,
            ran_constraint_locus_summary=row.constraint_locus_summary,
        )
        if result is None or not isinstance(result.data, dict):
            return base_constraint
        host_frame_pos = coerce_fractional_triplet(
            result.data.get("muon_final_fractional_position_host_frame")
        )
        raw_host_pos = coerce_fractional_triplet(
            result.data.get("muon_final_fractional_position_host")
        )
        return replace(
            base_constraint,
            final_fractional_position=(
                host_frame_pos if host_frame_pos is not None else raw_host_pos
            ),
            unconstrained_muon_force_eV_per_A=float_or_none(
                result.data.get("unconstrained_muon_force_eV_per_A")
            ),
            geom_force_tol_eV_per_A=float_or_none(result.data.get("geom_force_tol_eV_per_A")),
            host_frame_muon_fractional=host_frame_pos,
            host_centroid_shift_fractional=coerce_fractional_triplet(
                result.data.get("host_centroid_shift_fractional")
            ),
            host_centroid_shift_ang=float_or_none(result.data.get("host_centroid_shift_ang")),
            muon_excursion_ang=float_or_none(result.data.get("muon_excursion_ang")),
            max_host_displacement_ang=float_or_none(result.data.get("max_host_displacement_ang")),
        )

    def _form_row_matches_key(self, row: Mapping[str, object], row_key: str) -> bool:
        label = str(row.get("label", "")).strip()
        prefix = muon_charge_state_prefix(str(row.get("charge_state", "")))
        return f"{prefix}:{label}" == row_key

    def _config_for_expansion(
        self, definition: CalculationDefinition
    ) -> MuonRelaxationConfig | None:
        config = deserialize_muon_relaxation_config(definition.parameters.get("configuration", {}))
        return _without_imported_rows(config) if config is not None else None

    def _spec_key(self, spec: JobSpec) -> str:
        return (
            f"{muon_charge_state_prefix(str(spec.provenance.get('charge_state', '')))}"
            f":{spec.provenance.get('label', '')}"
        )

    def _after_rows_changed(self) -> None:
        self._deps.refresh_relaxation_analysis()

    def _sync_active_host_to_view(self) -> None:
        view = self._current_view()
        if view is None:
            return
        document = self._context.document()
        host_setter = getattr(view, "set_host_structure", None)
        if callable(host_setter):
            host_setter(self.source_structure())
        setter = getattr(view, "set_active_host_id", None)
        if not callable(setter):
            return
        host_id = document.project.host_structure_id if document is not None else None
        host_site_ids = (
            frozenset(
                site.id for site in document.sites.values() if site.source_structure_id == host_id
            )
            if document is not None and host_id is not None
            else None
        )
        site_host_ids = (
            {
                str(site.id): str(site.source_structure_id)
                for site in document.sites.values()
                if site.source_structure_id is not None
            }
            if document is not None
            else None
        )
        setter(host_id, host_site_ids=host_site_ids, site_host_ids=site_host_ids)

    def _completed_analysis_row_keys(self) -> frozenset[str]:
        document = self._context.document()
        if document is None:
            return frozenset()
        host = self._context.project_service.active_host_structure(document)
        if host is None:
            return frozenset()
        rows: list[MuonRelaxationRowJob] = []
        for definition in self.definitions():
            if host.id not in definition.input_structure_ids:
                continue
            config = deserialize_muon_relaxation_config(
                definition.parameters.get("configuration", {})
            )
            if config is None:
                continue
            rows.extend(
                (
                    row.label,
                    row.charge_state,
                    row.site_id,
                    self.job_for_label(definition, row.label, row.charge_state),
                )
                for row in config.rows
            )
        sources = completed_muon_relaxation_sources(
            document,
            rows,
            run_for_job=self._context.run_for_job,
            total_energy_for_job=self._context.total_energy_for_job,
        )
        return frozenset(
            charge_qualified_row_key(source.charge_state, source.job_label) for source in sources
        )

    def refresh_view(self) -> None:
        view = self._current_view()
        if view is None:
            super().refresh_view()
            return
        self._sync_active_host_to_view()
        super().refresh_view()
        setter = getattr(view, "set_completed_analysis_row_keys", None)
        if callable(setter):
            setter(self._completed_analysis_row_keys())

    def store_form_state(self, state: dict) -> None:
        self._sync_active_host_to_view()
        super().store_form_state(state)

    def _drop_recorded_cell_blocks(self, row: MuonRelaxationRow) -> tuple[str, ...]:
        blocks: list[str] = []
        if "species_mass" not in row.parameter_values and "species_mass" not in row.added_advanced:
            blocks.append("species_mass")
        # Drop IONIC_CONSTRAINTS only when the workflow itself generated it;
        # preserve user-authored IONIC_CONSTRAINTS on "free" and imported rows.
        if row.workflow_owns_ionic_constraints:
            blocks.append("ionic_constraints")
        return tuple(blocks)

    def _drop_recorded_cell_scalars(self, row: MuonRelaxationRow) -> tuple[str, ...]:
        if row.workflow_owns_ionic_constraints:
            return ("fix_com",)
        return ()

    def _finalize_configured_config(
        self,
        document: ProjectDocument,
        host: Structure,
        config: MuonRelaxationConfig,
        expansion: AdapterExpansion,
    ) -> MuonRelaxationConfig:
        del host
        spec_by_key = {self._spec_key(spec): spec for spec in expansion.jobs}
        updated_rows: list[MuonRelaxationRow] = []
        resolved_by_key: dict[str, MuonRelaxationRow] = {}
        changed = False
        for row in config.rows:
            if row.imported:
                updated_rows.append(row)
                continue
            key = muon_relaxation_row_key(row)
            spec = spec_by_key.get(key)
            if spec is None:
                updated_rows.append(row)
                continue
            prov = spec.provenance
            if bool(prov.get("workflow_owns_ionic_constraints")):
                enriched = replace(
                    row,
                    muon_constraint=coerce_muon_constraint(
                        prov.get("muon_constraint", row.muon_constraint)
                    ),
                    constraint_normals_cartesian=coerce_constraint_normals(
                        prov.get("constraint_normals_cartesian")
                    ),
                    constraint_locus_summary=str(prov.get("constraint_locus_summary", "") or ""),
                    constraint_anchor_fingerprint=coerce_constraint_anchor_fingerprint(
                        prov.get("constraint_anchor_fingerprint")
                    ),
                    workflow_owns_ionic_constraints=True,
                )
            elif row.muon_constraint == "free" and (
                row.constraint_normals_cartesian
                or row.constraint_locus_summary
                or row.constraint_anchor_fingerprint is not None
                or row.workflow_owns_ionic_constraints
            ):
                enriched = replace(
                    row,
                    constraint_normals_cartesian=(),
                    constraint_locus_summary="",
                    constraint_anchor_fingerprint=None,
                    workflow_owns_ionic_constraints=False,
                )
            else:
                enriched = row
            if enriched != row:
                changed = True
                resolved_by_key[key] = enriched
            updated_rows.append(enriched)

        if not changed:
            return config
        final_config = replace(config, rows=tuple(updated_rows))
        self._mirror_resolved_constraints_into_form(document, resolved_by_key)
        return final_config

    def _mirror_resolved_constraints_into_form(
        self,
        document: ProjectDocument,
        resolved_by_key: Mapping[str, MuonRelaxationRow],
    ) -> None:
        if not resolved_by_key:
            return
        state = self._view.collect_state()
        if not isinstance(state, dict):
            return
        raw_rows = state.get("rows")
        if not isinstance(raw_rows, list):
            return
        updated_rows: list[object] = []
        any_changed = False
        for raw_row in raw_rows:
            if not isinstance(raw_row, dict):
                updated_rows.append(raw_row)
                continue
            label = str(raw_row.get("label", "")).strip()
            charge = str(raw_row.get("charge_state", POSITIVE_MUON_CHARGE_STATE))
            key = charge_qualified_row_key(charge, label)
            resolved = resolved_by_key.get(key)
            if resolved is None:
                updated_rows.append(raw_row)
                continue
            entry = dict(raw_row)
            if resolved.workflow_owns_ionic_constraints or resolved.muon_constraint != "free":
                entry["muon_constraint"] = resolved.muon_constraint
                entry["constraint_normals_cartesian"] = [
                    [float(c) for c in vec] for vec in resolved.constraint_normals_cartesian
                ]
                entry["constraint_locus_summary"] = resolved.constraint_locus_summary
                entry["constraint_anchor_fingerprint"] = resolved.constraint_anchor_fingerprint
                entry["workflow_owns_ionic_constraints"] = bool(
                    resolved.workflow_owns_ionic_constraints
                )
            else:
                for field_name in (
                    "muon_constraint",
                    "constraint_normals_cartesian",
                    "constraint_locus_summary",
                    "constraint_anchor_fingerprint",
                    "workflow_owns_ionic_constraints",
                ):
                    entry.pop(field_name, None)
            updated_rows.append(entry)
            any_changed = True
        if not any_changed:
            return
        updated_state = {**state, "rows": updated_rows}
        prev = self._handling_form_state
        self._handling_form_state = True
        try:
            self._view.set_form_state(updated_state)
            normalized = self._view.collect_state()
            if isinstance(normalized, dict):
                document.ui_state[self.form_state_key] = normalized
        finally:
            self._handling_form_state = prev

    def _active_host_for_definition(
        self, definition: CalculationDefinition | None
    ) -> Structure | None:
        document = self._context.document()
        if document is not None and definition is not None and definition.input_structure_ids:
            host = document.structures.get(definition.input_structure_ids[0])
            if host is not None:
                return host
        return self.source_structure()

    def update_row_parameters(
        self,
        key: object,
        parameter_values: Mapping[str, object],
        added_advanced: Sequence[str] | None = None,
        *,
        as_shown: bool = False,
    ) -> bool:
        """Rewrite one row's CASTEP parameters, refusing edits that alter a locked symmetry locus."""

        definition = self.active_definition()
        if definition is None:
            return False
        row_key = str(key)
        row = self._active_row_for_key(row_key)
        if row is None:
            return False
        if (
            row.muon_constraint == "symmetry"
            and row.workflow_owns_ionic_constraints
            and row.constraint_anchor_fingerprint is not None
        ):
            host = self._active_host_for_definition(definition)
            if host is not None:
                stored = self._view.row_values_to_store(row_key, parameter_values)
                candidate_values = dict(parameter_values) if stored is None else dict(stored)
                candidate_row = replace(row, parameter_values=candidate_values)
                try:
                    document = self._context.document()
                    resolve_muon_row_constraint(
                        host,
                        candidate_row,
                        seed_structures=document.structures if document is not None else None,
                    )
                except ValueError:
                    return False
        return super().update_row_parameters(
            key, parameter_values, added_advanced, as_shown=as_shown
        )

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None:
        seed = super().continue_relaxation_dialog_seed(key)
        if seed is None:
            return None
        row = self._active_row_for_key(str(key))
        if row is None:
            return seed
        shown = self.shown_row(str(key))
        changed = shown is not None and shown.muon_constraint != row.muon_constraint
        if changed:
            # A constraint changed on the page and not run since is the one a
            # continuation would write (or refuse), so the dialog describes it.
            row = shown
        enriched = dict(seed)
        enriched["constraint_note"] = constraint_continue_note(
            row.muon_constraint, row.constraint_locus_summary, changed=changed
        )
        if row.muon_constraint != "free" or row.workflow_owns_ionic_constraints:
            locked = dict(enriched.get("locked_values") or {})  # type: ignore[arg-type]
            locked["fix_com"] = "FALSE (managed by 'Muon constraint')"
            locked["ionic_constraints"] = "Managed by 'Muon constraint'"
            raw_params = enriched.get("parameter_values")
            cleaned_params: dict[str, object] | None = (
                {
                    name: val
                    for name, val in raw_params.items()
                    if str(name) not in ("fix_com", "ionic_constraints")
                }
                if isinstance(raw_params, Mapping)
                else None
            )
            if row.muon_constraint == "symmetry":
                document = self._context.document()
                host = self._active_host_for_definition(self.active_definition())
                if host is not None and spin_polarized_changes_symmetry_locus(
                    host,
                    row,
                    seed_structures=document.structures if document is not None else None,
                ):
                    spin_val = (
                        cleaned_params.get("spin_polarized")
                        if cleaned_params is not None and "spin_polarized" in cleaned_params
                        else row.parameter_values.get("spin_polarized")
                    )
                    spin_label = "FALSE" if spin_val is False else "TRUE"
                    locked["spin_polarized"] = f"{spin_label} (locked by 'Muon constraint')"
                    if (
                        cleaned_params is not None
                        and "spin_polarized" not in cleaned_params
                        and spin_val is False
                    ):
                        cleaned_params["spin_polarized"] = False
                elif str(locked.get("spin_polarized", "")).endswith(
                    "(locked by 'Muon constraint')"
                ):
                    locked.pop("spin_polarized", None)
            enriched["locked_values"] = locked
            if cleaned_params is not None:
                enriched["parameter_values"] = cleaned_params
        return enriched

    def _active_row_for_key(self, row_key: str) -> MuonRelaxationRow | None:
        definition = self.active_definition()
        if definition is None:
            return None
        config = deserialize_muon_relaxation_config(definition.parameters.get("configuration", {}))
        if config is None:
            return None
        return next(
            (row for row in config.rows if muon_relaxation_row_key(row) == row_key),
            None,
        )

    def job_for_label(
        self,
        definition: CalculationDefinition | None,
        label: str,
        charge_state: str | None = None,
    ) -> Job | None:
        """Return the muon-relaxation job ``definition`` binds to one row.

        With a ``charge_state`` the charge-qualified ``"{prefix}:{label}"`` key
        is tried first and must hold a job of that charge state's calc type.
        The bare ``label`` key, kept by definitions written before rows were
        charge-qualified, accepts a job of any muon-relaxation calc type.
        """

        if charge_state:
            job = self.job_for_key(
                definition,
                charge_qualified_row_key(charge_state, label),
                calc_type=muon_relaxation_calc_type(charge_state),
            )
            if job is not None:
                return job
        job = self.job_for_key(definition, label)
        if job is None or not is_muon_relaxation_calc_type(job.calc_type):
            return None
        return job

    def job_for_mapping_value(self, key: str, raw_job_id: str) -> Job | None:
        """Return the muon-relaxation job ``raw_job_id`` names, when it fits ``key``.

        A charge-qualified ``key`` (``"{prefix}:{label}"``) needs a job of that
        charge state's calc type and an unknown prefix fits none; a bare label
        fits a job of any muon-relaxation calc type.
        """

        document = self._context.document()
        if document is None:
            return None
        try:
            job_id = UUID(str(raw_job_id))
        except ValueError:
            return None
        job = document.jobs.get(job_id)
        if job is None or not is_muon_relaxation_calc_type(job.calc_type):
            return None
        prefix, separator, _label = str(key).partition(":")
        if not separator:
            return job
        if prefix == muon_charge_state_prefix(POSITIVE_MUON_CHARGE_STATE):
            expected = muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE)
        elif prefix == muon_charge_state_prefix(MUONIUM_CHARGE_STATE):
            expected = muon_relaxation_calc_type(MUONIUM_CHARGE_STATE)
        else:
            return None
        return job if job.calc_type == expected else None

    # --- definition maintenance ---

    def sync_mappings(self, definition: CalculationDefinition) -> None:
        """Copy job bindings and seed names into ``definition`` from equivalent definitions.

        Rows are keyed ``"{prefix}:{label}"``; a source's bare-label key, from
        before rows were charge-qualified, is read as its row's qualified key.
        A row carries over when its signature is unchanged and its job exists and
        fits the key's charge state (:meth:`job_for_mapping_value`), whatever its
        status: the page's Run configures a new definition before it submits when
        its configuration changed, so
        a ``defined`` row keeps its job and folder rather than gaining another.
        Candidates rank by
        :func:`~mufinder.services.definition_mappings.relaxation_mapping_job_priority`,
        and a winner's ``job_seed_names_by_label`` entry travels with it.
        """

        document = self._context.document()
        if document is None:
            return

        def accept_job(key: str, raw_job_id: str) -> bool:
            return self.job_for_mapping_value(key, raw_job_id) is not None

        sync_equivalent_mappings(
            document,
            self.definitions(),
            definition,
            deserialize=deserialize_muon_relaxation_config,
            signatures=lambda config: {
                muon_relaxation_row_key(row): muon_relaxation_row_signature(row)
                for row in config.rows
            },
            priority=relaxation_mapping_job_priority,
            accept_job=accept_job,
            legacy_keys=lambda config: {
                row.label: muon_relaxation_row_key(row)
                for row in config.rows
                if ":" not in row.label
            },
            seed_mapping_name=SEED_NAME_MAPPING,
        )

    def row_key_matcher(self, labels: Collection[str]) -> Callable[[object], bool]:
        """Match a mapping key to removed rows across both key spellings.

        A key matches when it is one of ``labels``, when it is charge-qualified
        and its label is a bare entry of ``labels``, or when it is a bare label
        and ``labels`` holds a charge-qualified key for it.
        """

        unqualified_labels = {label for label in labels if _split_muon_key(label)[0] is None}
        full_key_labels = {
            rest
            for label in labels
            for prefix, rest in (_split_muon_key(label),)
            if prefix is not None
        }

        def matches(key: object) -> bool:
            if not isinstance(key, str):
                return False
            prefix, rest = _split_muon_key(key)
            return (
                key in labels
                or (prefix is not None and rest in unqualified_labels)
                or (prefix is None and rest in full_key_labels)
            )

        return matches

    def config_row_key(self, row: MuonRelaxationRow) -> str:
        """Return a configuration row's charge-qualified key (``"{prefix}:{label}"``)."""

        return muon_relaxation_row_key(row)

    def label_for_key(self, key: str) -> str:
        """Return the label of a charge-qualified row key, or ``key`` for a bare legacy key."""

        return _split_muon_key(key)[1]

    def binding_fits(self, key: str, raw_job_id: object) -> bool:
        """Return whether ``raw_job_id`` names a job of ``key``'s charge state.

        A charge-qualified ``key`` (recognised by :func:`_split_muon_key`)
        requires a job of that charge state's calc type
        (:meth:`job_for_mapping_value`); a bare legacy key (including one
        containing ``:``) fits any live muon-relaxation job.
        """

        prefix, _label = _split_muon_key(key)
        if prefix is not None:
            return self.job_for_mapping_value(key, str(raw_job_id)) is not None
        job = self._bound_job(raw_job_id)
        return job is not None and is_muon_relaxation_calc_type(job.calc_type)

    def key_shares_scope(self, key: str, other_key: str) -> bool:
        """Return whether ``key`` and ``other_key`` belong to the same charge-state tab.

        Positive-muon and muonium jobs write under separate charge-state
        prefixes and folders, so charge-qualified keys only share a seed space
        when their prefixes match. A bare legacy key has no recognised prefix
        and is assigned to a tab by its job's calc type (:meth:`binding_fits`).
        """

        prefix, _label = _split_muon_key(key)
        other_prefix, _other_label = _split_muon_key(other_key)
        if prefix is not None and other_prefix is not None:
            return prefix == other_prefix
        return True

    def remove_labels_from_definition(
        self, definition: CalculationDefinition, labels: Collection[str]
    ) -> bool:
        """Drop the rows ``labels`` name, and their job and seed-name bindings.

        A row goes when its qualified key is in ``labels`` or its label is a
        bare entry of ``labels``. Mapping keys go by :meth:`row_key_matcher`,
        except a bare legacy key matched only by a charge-qualified label is
        kept when it still binds a live job of the other charge state
        (:meth:`binding_fits`).
        """

        document = self._context.document()
        if document is None:
            return False
        label_set = set(labels)
        unqualified_labels = {label for label in label_set if _split_muon_key(label)[0] is None}
        matchers = [(label, self.row_key_matcher({label})) for label in label_set]
        raw_job_mapping = definition.parameters.get(LABEL_MAPPING, {})
        job_mapping = dict(raw_job_mapping) if isinstance(raw_job_mapping, dict) else {}

        def key_matches(key: str) -> bool:
            if not any(matches(key) for _label, matches in matchers):
                return False
            if key in label_set or _split_muon_key(key)[0] is not None:
                return True
            raw_job_id = job_mapping.get(key)
            if raw_job_id is None or self._bound_job(raw_job_id) is None:
                return True
            return any(
                matches(key) and self.binding_fits(label, raw_job_id) for label, matches in matchers
            )

        return remove_labels_from_definition(
            document,
            definition,
            labels,
            deserialize=deserialize_muon_relaxation_config,
            serialize=serialize_muon_relaxation_config,
            active_key=self.active_key,
            row_matches=lambda row: (
                muon_relaxation_row_key(row) in label_set or row.label in unqualified_labels
            ),
            key_matches=key_matches,
            mapping_names=(LABEL_MAPPING, SEED_NAME_MAPPING),
        )

    def configured_site_ids(self, configuration: Mapping[str, object]) -> list[UUID]:
        """Return each row's site, as the definition registered from ``configuration`` records."""

        return muon_relaxation_input_site_ids(configuration)

    def sync_active_dashboard_jobs(self, definition: CalculationDefinition) -> None:
        """Bind each row of ``definition`` with no usable job to its active job, if any.

        A row whose mapped job still fits its key keeps it. Otherwise an
        ``active`` muon-relaxation job with the row's label and charge state's
        calc type is bound, the highest by
        :func:`~mufinder.services.definition_mappings.relaxation_mapping_job_priority`
        and then the latest sent off, so a job running from the dashboard stays
        on its row. A removed row's job waiting for its cancellation is never
        bound again, nor is a job any definition of the page binds to another
        row key (a renamed row's, whose old label another row may have taken);
        a binding by a bare legacy key the row answers to does not count.
        """

        document = self._context.document()
        if document is None:
            return
        config = deserialize_muon_relaxation_config(definition.parameters.get("configuration", {}))
        if config is None:
            return

        mapping = ensure_job_mapping(definition)
        # A job another row binds is that row's, though its label names this one:
        # a renamed row keeps its job, and its old label may go to another row.
        keys_by_job: dict[str, set[str]] = {}
        for other in self.row_definitions():
            other_mapping = other.parameters.get(self.mapping_name, {})
            for bound_key, raw_job_id in (
                other_mapping.items() if isinstance(other_mapping, dict) else ()
            ):
                if isinstance(bound_key, str):
                    keys_by_job.setdefault(str(raw_job_id), set()).add(bound_key)
        for row in config.rows:
            key = muon_relaxation_row_key(row)
            existing = mapping.get(key)
            if isinstance(existing, str) and self.job_for_mapping_value(key, existing) is not None:
                continue

            expected_calc_type = muon_relaxation_calc_type(row.charge_state)
            key_matches = self.row_key_matcher({key})
            candidates = [
                job
                for job in document.jobs.values()
                if job.workflow_stage == WorkflowStage.MUON_RELAXATION
                and job.calc_type == expected_calc_type
                and job.label == row.label
                and job.status == JobStatus.ACTIVE
                # A removed row's job waiting for its cancel belongs to no row.
                and not self._context.job_file_cleanup.awaits_removal(job.id)
                and all(key_matches(bound) for bound in keys_by_job.get(str(job.id), ()))
            ]
            if not candidates:
                continue

            job = max(
                candidates,
                key=lambda candidate: (
                    relaxation_mapping_job_priority(document, str(candidate.id)),
                    _job_submission_sort_key(candidate),
                ),
            )
            mapping[key] = str(job.id)
            keys_by_job.setdefault(str(job.id), set()).add(key)

    def definition_and_row_for_job(
        self, job: Job
    ) -> tuple[CalculationDefinition | None, MuonRelaxationRow | None]:
        """Return the definition and row ``job`` is bound to, or ``(None, None)``."""

        if self._context.document() is None:
            return None, None
        for definition in self.definitions():
            config = deserialize_muon_relaxation_config(
                definition.parameters.get("configuration", {})
            )
            if config is None:
                continue
            for row in config.rows:
                candidate = self.job_for_label(definition, row.label, row.charge_state)
                if candidate is not None and candidate.id == job.id:
                    return definition, row
        return None, None

    # --- staging and site tracking ---

    def _existing_staged_pairs(self, document: ProjectDocument) -> set[tuple[UUID, str]]:
        """Return ``(site_id, charge_state)`` pairs already listed on the page or any definition."""

        pairs: set[tuple[UUID, str]] = {
            (site_id, charge_state)
            for site_id, charge_states in staged_charge_states_by_site(document).items()
            for charge_state in charge_states
        }
        view_state = self._view.collect_state()
        raw_rows = view_state.get("rows", []) if isinstance(view_state, Mapping) else []
        if isinstance(raw_rows, list):
            for row in raw_rows:
                if not isinstance(row, Mapping):
                    continue
                site_id = uuid_or_none(row.get("site_id"))
                if site_id is None:
                    continue
                charge = (
                    canonical_charge_state(row.get("charge_state")) or POSITIVE_MUON_CHARGE_STATE
                )
                pairs.add((site_id, charge))
        return pairs

    def stage_sites(self, raw_site_ids: object) -> None:
        """Stage generated sites as relaxation rows in the charge states the user picks.

        The sites must match the active host; a mismatch asks to switch hosts
        first. The charge-state dialog then picks the charge states. Pairs
        ``(site, charge_state)`` not yet staged are added without warning; when
        one or more requested pairs already exist, ``confirm_choice`` offers
        ``Skip existing`` (default/Escape) vs ``Create duplicate rows``.
        """

        parent = self._deps.dialog_parent()
        document = self._context.document()
        if document is None:
            QMessageBox.information(parent, "No project", "Create or open a project first.")
            return
        site_ids = list(dict.fromkeys(uuid_list(raw_site_ids)))
        if not site_ids:
            return
        project_service = self._context.project_service
        mismatch = project_service.validate_sites_match_active_host(document, site_ids)
        if mismatch is not None:
            if not self._deps.handle_site_host_mismatch(mismatch):
                return
            mismatch = project_service.validate_sites_match_active_host(document, site_ids)
            if mismatch is not None:
                return
        dialog = MuonChargeStateDialog(site_count=len(site_ids), parent=parent)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        charge_states = dialog.selected_charge_states()
        stageable_sites = [
            site
            for site_id in site_ids
            if (site := document.sites.get(site_id)) is not None
            and site.status in {"generated", "candidate", "staged"}
        ]
        if not stageable_sites:
            QMessageBox.information(
                parent,
                "No generated sites",
                "Select one or more generated muon sites that have not already been staged.",
            )
            return

        requested_pairs = [
            (site, charge_state) for site in stageable_sites for charge_state in charge_states
        ]
        existing_pairs = self._existing_staged_pairs(document)
        already_staged_pairs = [
            pair for pair in requested_pairs if (pair[0].id, pair[1]) in existing_pairs
        ]
        missing_pairs = [
            pair for pair in requested_pairs if (pair[0].id, pair[1]) not in existing_pairs
        ]
        skipped_count = 0
        if already_staged_pairs:
            if not missing_pairs:
                if len(already_staged_pairs) == 1:
                    site_only, charge_only = already_staged_pairs[0]
                    prompt_text = (
                        f"'{site_only.label}' is already staged for "
                        f"{muon_charge_state_label(charge_only)}."
                    )
                else:
                    prompt_text = (
                        f"All {plural(len(already_staged_pairs), 'requested relaxation row')} "
                        "are already staged."
                    )
                prompt_detail = (
                    "Skip existing rows to leave the relaxations table unchanged, or create "
                    "duplicate rows alongside them."
                )
            else:
                prompt_text = (
                    f"{plural(len(already_staged_pairs), 'requested relaxation row is', 'requested relaxation rows are')} "
                    "already staged."
                )
                prompt_detail = (
                    f"Skip existing rows to stage only the {plural(len(missing_pairs), 'remaining row')}, "
                    "or create duplicate rows alongside the existing ones."
                )
            choice = workflow_table_utils.confirm_choice(
                parent,
                "Already staged",
                prompt_text,
                (("skip", "Skip existing"), ("duplicate", "Create duplicate rows")),
                default="skip",
                escape="skip",
                detail=prompt_detail,
            )
            if choice != "duplicate":
                if not missing_pairs:
                    self._context.status_message(
                        f"Skipped {plural(len(already_staged_pairs), 'existing relaxation row')}; "
                        "nothing new to stage"
                    )
                    return
                pairs_to_stage = missing_pairs
                skipped_count = len(already_staged_pairs)
            else:
                pairs_to_stage = requested_pairs
        else:
            pairs_to_stage = requested_pairs

        stage_site_ids = list(dict.fromkeys(site.id for site, _charge in pairs_to_stage))
        staged = project_service.stage_generated_sites(document, stage_site_ids)
        staged_by_id = {site.id: site for site in staged}
        staged_pairs = [
            (staged_by_id[site.id], charge_state)
            for site, charge_state in pairs_to_stage
            if site.id in staged_by_id
        ]
        if not staged_pairs:
            QMessageBox.information(
                parent,
                "No generated sites",
                "Select one or more generated muon sites that have not already been staged.",
            )
            return
        self._sync_active_host_to_view()

        def row_payload(site: object) -> dict[str, object]:
            return {
                "id": str(site.id),
                "label": site.label,
                "fractional_position": list(site.initial_fractional_position),
                "method": site.generation_method or "",
            }

        staged_sites_ordered = [
            staged_by_id[site_id] for site_id in dict.fromkeys(site.id for site, _ in staged_pairs)
        ]
        used_charge_states = tuple(
            charge_state
            for charge_state in charge_states
            if any(pair_charge == charge_state for _site, pair_charge in staged_pairs)
        )
        actual_pairs = [(site.id, pair_charge) for site, pair_charge in staged_pairs]
        cartesian_pairs = [
            (site.id, pair_charge)
            for site in staged_sites_ordered
            for pair_charge in used_charge_states
        ]
        if actual_pairs == cartesian_pairs:
            self._view.add_staged_sites(
                [row_payload(site) for site in staged_sites_ordered],
                charge_states=used_charge_states,
            )
        else:
            for charge_state in used_charge_states:
                charge_rows = [
                    row_payload(site)
                    for site, pair_charge in staged_pairs
                    if pair_charge == charge_state
                ]
                if charge_rows:
                    self._view.add_staged_sites(charge_rows, charge_states=(charge_state,))
        self._context.persist_ui_state(
            failure_message="Muon sites were staged, but autosave failed."
        )
        self._deps.refresh_generation_table()
        self._deps.refresh_journal_view()
        self._deps.show_staged_sites()
        if skipped_count:
            self._context.status_message(
                f"Staged {plural(len(staged_pairs), 'muon relaxation row')}; "
                f"skipped {plural(skipped_count, 'existing row')}"
            )
        else:
            charge_label = " and ".join(
                muon_charge_state_label(charge_state) for charge_state in used_charge_states
            )
            self._context.status_message(
                f"Staged {plural(len(staged_sites_ordered), 'muon relaxation position')} "
                f"for {charge_label}"
            )

    def stage_transition_state(
        self,
        site: MuonSite | UUID | str,
        *,
        charge_state: str | None = None,
        supercell_matrix: SupercellMatrix | None = None,
        parameter_values: Mapping[str, object] | None = None,
        added_advanced: Sequence[str] = (),
        muon_constraint: MuonConstraintMode | None = None,
        show_page: bool = True,
    ) -> str | None:
        """Stage a transition-state site in ``Muon Sites > Relaxations``.

        Pre-fills the row in the matching charge-state tab with the reference
        ``supercell_matrix``, inherited convergence parameters (overlaid with
        any explicit ``parameter_values``), and the appropriate
        ``muon_constraint`` (``"symmetry"`` for 0D/1D/2D loci, ``"fixed"`` for
        general 3D positions or spin-broken symmetry, unless explicitly
        overridden). Returns the staged row key ``"{prefix}:{label}"``, or
        ``None`` if aborted.
        """

        parent = self._deps.dialog_parent()
        document = self._context.document()
        if document is None:
            QMessageBox.information(parent, "No project", "Create or open a project first.")
            return None

        site_uuid = site.id if isinstance(site, MuonSite) else uuid_or_none(site)
        target_site = document.sites.get(site_uuid) if site_uuid is not None else None
        if target_site is None:
            site_desc = f"'{site.label}' ({site.id})" if isinstance(site, MuonSite) else repr(site)
            raise ValueError(f"Transition-state site {site_desc} is not in the active project.")

        project_service = self._context.project_service
        mismatch = project_service.validate_sites_match_active_host(document, [target_site.id])
        if mismatch is not None:
            if not self._deps.handle_site_host_mismatch(mismatch):
                return None
            mismatch = project_service.validate_sites_match_active_host(document, [target_site.id])
            if mismatch is not None:
                return None

        resolved_charge: str
        if charge_state is not None:
            canonical = canonical_charge_state(charge_state)
            if canonical is None:
                raise ValueError(f"Unsupported muon charge state {charge_state!r}.")
            resolved_charge = canonical
        else:
            inferred = site_key_charge_state(document, target_site)
            if inferred is None:
                ts_charges = site_transition_state_charges(target_site)
                inferred = ts_charges[0] if ts_charges else POSITIVE_MUON_CHARGE_STATE
            resolved_charge = inferred

        self._sync_active_host_to_view()
        host = self.source_structure()
        self._sync_project_defaults_to_view(document, host)

        initial_pos, seed_structure, meta_supercell = self._resolve_transition_state_seed(
            document,
            target_site,
            host,
            resolved_charge,
        )

        resolved_supercell: SupercellMatrix | None
        if supercell_matrix is not None:
            resolved_supercell = coerce_supercell_matrix(supercell_matrix)
            if resolved_supercell is None:
                raise ValueError(f"Invalid supercell matrix: {supercell_matrix!r}")
        elif meta_supercell is not None:
            resolved_supercell = meta_supercell
        else:
            default_matrix_fn = getattr(self._view, "default_supercell_matrix", None)
            resolved_supercell = default_matrix_fn() if callable(default_matrix_fn) else None
        if is_identity_supercell(resolved_supercell):
            resolved_supercell = None

        target_lattice: list[list[float]] | None = None
        if host is not None and host.lattice_vectors:
            if is_identity_supercell(resolved_supercell):
                target_lattice = [list(vec) for vec in host.lattice_vectors]
            else:
                assert resolved_supercell is not None
                target_lattice = [
                    [float(v) for v in vec]
                    for vec in supercell_lattice_vectors(host.lattice_vectors, resolved_supercell)
                ]

        # Store only explicit caller overrides on the staged row (not implicit
        # project defaults), matching ``stage_sites`` so ``relaxation_calculation_key``
        # compares TS and equilibrium relaxations on equal footing and changing the
        # row's supercell dynamically rescales the inherited project k-point grid.
        explicit_params: dict[str, object] = {}
        if parameter_values is not None:
            for raw_name, raw_val in parameter_values.items():
                spec = find_keyword_spec(str(raw_name))
                canonical_name = (
                    canonical_keyword_name(spec.file, spec.name)
                    if spec is not None
                    else str(raw_name).strip().lower()
                )
                if canonical_name in _STAGING_CONTROLLED_KEYWORDS:
                    continue
                for partner in with_exclusive_partners({canonical_name}) - {canonical_name}:
                    explicit_params.pop(partner, None)
                explicit_params[canonical_name] = raw_val

        cleaned_advanced = [
            str(name) for name in added_advanced if str(name) not in _STAGING_CONTROLLED_KEYWORDS
        ]

        matching_seed_id: UUID | None = None
        if seed_structure is not None and target_lattice is not None:
            seed_lat = np.asarray(seed_structure.lattice_vectors, dtype=float)
            target_lat_arr = np.asarray(target_lattice, dtype=float)
            if (
                seed_lat.shape == (3, 3)
                and target_lat_arr.shape == (3, 3)
                and np.allclose(seed_lat, target_lat_arr, atol=1e-3)
            ):
                matching_seed_id = seed_structure.id

        spin_pol_val = explicit_params.get("spin_polarized")
        spin_pol_arg = spin_pol_val if isinstance(spin_pol_val, bool) else None

        resolved_mode: MuonConstraintMode
        if muon_constraint is not None:
            if muon_constraint not in VALID_MUON_CONSTRAINTS:
                raise ValueError(f"Unsupported muon constraint mode {muon_constraint!r}.")
            resolved_mode = muon_constraint
        elif host is not None:
            preview = preview_muon_symmetry_locus(
                host,
                initial_fractional_position=initial_pos,
                supercell_matrix=resolved_supercell,
                charge_state=resolved_charge,
                spin_polarized=spin_pol_arg,
                label=target_site.label,
            )
            resolved_mode = "symmetry" if preview.is_constrainable else "fixed"
        else:
            resolved_mode = "fixed"

        constraint_normals: list[list[float]] = []
        constraint_summary = ""
        constraint_fingerprint: str | None = None
        owns_constraints = False
        if host is not None and resolved_mode != "free":
            probe_row = MuonRelaxationRow(
                site_id=target_site.id,
                label=target_site.label,
                initial_fractional_position=initial_pos,
                charge_state=resolved_charge,
                supercell_matrix=resolved_supercell,
                parameter_values=dict(explicit_params),
                added_advanced=tuple(cleaned_advanced),
                muon_constraint=resolved_mode,
                seed_structure_id=matching_seed_id,
            )
            try:
                resolved_constraint = resolve_muon_row_constraint(
                    host, probe_row, seed_structures=document.structures
                )
            except ValueError:
                if muon_constraint is not None or resolved_mode != "symmetry":
                    raise
                # A genuinely asymmetrically distorted seed structure that cannot
                # be orbit-averaged falls back cleanly to fixed-muon mode when
                # the constraint was auto-selected.
                resolved_mode = "fixed"
                resolved_constraint = resolve_muon_row_constraint(
                    host,
                    replace(probe_row, muon_constraint="fixed"),
                    seed_structures=document.structures,
                )
            constraint_normals = [
                [float(c) for c in vec] for vec in resolved_constraint.constraint_normals_cartesian
            ]
            constraint_summary = resolved_constraint.locus_summary
            constraint_fingerprint = resolved_constraint.anchor_fingerprint
            owns_constraints = resolved_constraint.workflow_owns_ionic_constraints

        if target_site.status in {"generated", "candidate", "staged"}:
            project_service.stage_generated_sites(document, [target_site.id])

        payload: dict[str, object] = {
            "id": str(target_site.id),
            "label": target_site.label,
            "fractional_position": list(initial_pos),
            "method": target_site.generation_method or "transition_state",
            "supercell_matrix": (
                [list(line) for line in resolved_supercell]
                if resolved_supercell is not None
                else None
            ),
            "parameter_values": explicit_params,
            "added_advanced": cleaned_advanced,
            "muon_constraint": resolved_mode,
            "constraint_normals_cartesian": constraint_normals,
            "constraint_locus_summary": constraint_summary,
            "constraint_anchor_fingerprint": constraint_fingerprint,
            "workflow_owns_ionic_constraints": owns_constraints,
            **(
                {"seed_structure_id": str(matching_seed_id)} if matching_seed_id is not None else {}
            ),
        }
        before_keys = self._form_row_keys()
        self._view.add_staged_sites([payload], charge_states=(resolved_charge,))
        after_keys = self._form_row_keys()
        new_keys = [key for key in after_keys if key not in before_keys]
        staged_key = (
            new_keys[-1]
            if new_keys
            else charge_qualified_row_key(resolved_charge, target_site.label)
        )
        focus_row = getattr(self._view, "focus_charge_state_row", None)
        if callable(focus_row):
            focus_row(resolved_charge, staged_key)

        updated_state = self._view.collect_state()
        if isinstance(updated_state, dict):
            document.ui_state[self.form_state_key] = updated_state
        self._context.persist_ui_state(
            failure_message="Transition-state site was staged, but autosave failed."
        )
        self._deps.refresh_generation_table()
        self._deps.refresh_journal_view()
        if show_page:
            self._deps.show_staged_sites()
        self._context.status_message(
            f"Staged transition state '{target_site.label}' for "
            f"{muon_charge_state_label(resolved_charge)} "
            f"({MUON_CONSTRAINT_LABELS[resolved_mode].lower()})"
        )
        return staged_key

    # --- one row by its key, for a page that drives it from elsewhere ---
    #
    # The Energy Barriers step card stages, configures, runs, cancels and
    # inspects a transition state's relaxation through these. Each acts on one
    # row of this page as the page's own controls do, through the same dialogs,
    # checks and confirmations, and leaves the row as the page would.

    def _site_row_keys(self, site_id: UUID, charge_state: str) -> list[str]:
        """The keys of the rows staging ``site_id`` in ``charge_state``: the page's, then stored."""

        document = self._context.document()
        keys: list[str] = []
        if (view := self._current_view()) is not None:
            view_state: object = view.collect_state()
        else:
            view_state = (
                document.ui_state.get(self.form_state_key, {}) if document is not None else {}
            )
        raw_rows = view_state.get("rows", []) if isinstance(view_state, Mapping) else []
        for row in raw_rows if isinstance(raw_rows, list) else []:
            if not isinstance(row, Mapping) or uuid_or_none(row.get("site_id")) != site_id:
                continue
            row_charge = canonical_charge_state(row.get("charge_state")) or (
                POSITIVE_MUON_CHARGE_STATE
            )
            label = str(row.get("label") or "").strip()
            if row_charge == charge_state and label:
                keys.append(charge_qualified_row_key(charge_state, label))
        if document is not None:
            stored, _jobs = site_relaxation_rows(document, site_id, charge_state)
            keys.extend(row.row_key for row in stored)
        return list(dict.fromkeys(keys))

    def stage_transition_state_row(
        self,
        site: MuonSite | UUID | str,
        *,
        charge_state: str,
        supercell_matrix: SupercellMatrix | None = None,
        parameter_values: Mapping[str, object] | None = None,
    ) -> str | None:
        """Return the row that relaxes transition state ``site`` in ``charge_state``, staging one if none.

        A row already staging the site in that charge state, on the page or
        in any definition, is returned as it is: nothing is inserted or
        overwritten. Otherwise the site is staged as
        :meth:`stage_transition_state` stages it, with ``supercell_matrix`` and
        ``parameter_values`` as its settings, without showing the page, and
        saved. ``None`` when staging was abandoned.
        """

        site_uuid = site.id if isinstance(site, MuonSite) else uuid_or_none(site)
        charge = canonical_charge_state(charge_state)
        if site_uuid is None or charge is None:
            raise ValueError(f"Cannot stage {site!r} in charge state {charge_state!r}.")
        existing = self._site_row_keys(site_uuid, charge)
        if existing:
            return existing[0]
        staged = self.stage_transition_state(
            site_uuid,
            charge_state=charge,
            supercell_matrix=supercell_matrix,
            parameter_values=parameter_values,
            show_page=False,
        )
        self.refresh_view()
        return staged

    def configure_row(self, key: str) -> bool:
        """Open row ``key``'s ``Configure…`` dialog over the window, as the row's own button does.

        Accepting stores the row's parameters on the page and saves; dismissing
        changes nothing. Returns whether it was accepted; ``False`` for a row
        the page does not list.
        """

        if not self._view.configure_row(key, parent=self._deps.dialog_parent()):
            return False
        self._context.persist_ui_state(failure_message=self.parameters_autosave_failure)
        return True

    def run_row(self, key: str, *, target: Literal["local", "cluster"]) -> bool:
        """Run row ``key`` on ``target`` as the page's ``Run local`` / ``Run on cluster`` does.

        The page's checks first (each warns), then :meth:`configure`, then
        :meth:`submit` for that row alone, with the submission dialog the
        target shows. Jobs and folders are made only once it is accepted.
        Returns whether anything was submitted.
        """

        if not self.store_shown_configuration([key]):
            return False
        self.submit([key], target=target)
        # The page's state after a run, as its run buttons leave it.
        self.store_form_state(self._view.collect_state())
        return self._last_submit_dispatched

    def remove_row(self, key: str, *, note: str = "") -> bool:
        """Remove row ``key`` as its remove button does, after the page's confirmation.

        The question shows over the main window, its detail ending with
        ``note``. Refused (``False``, nothing asked) when a definition binds
        ``key`` to a job of another site: the removal would take that job too.
        Returns whether the row went.
        """

        site_id = self.row_site(key)
        if site_id is None or self._key_holds_another_sites_job(key, site_id):
            return False
        return self._view.remove_row(key, parent=self._deps.dialog_parent(), note=note)

    def _key_holds_another_sites_job(self, key: str, site_id: UUID) -> bool:
        """Whether any definition binds ``key`` to a job of a site other than ``site_id``."""

        if self._context.document() is None:
            return False
        for definition in self.definitions():
            config = deserialize_muon_relaxation_config(
                definition.parameters.get("configuration", {})
            )
            for row in config.rows if config is not None else ():
                if muon_relaxation_row_key(row) != key or row.site_id == site_id:
                    continue
                if self.job_for_label(definition, row.label, row.charge_state) is not None:
                    return True
        return False

    def _row_job_now(self, key: str, job_id: UUID) -> Job | None:
        """Job ``job_id`` while row ``key`` is still bound to it, else ``None``."""

        document = self._context.document()
        job = document.jobs.get(job_id) if document is not None else None
        if job is None:
            return None
        _definition, row = self.definition_and_row_for_job(job)
        if row is None or muon_relaxation_row_key(row) != key:
            return None
        return job

    def cancel_row_job(self, key: str, job_id: UUID) -> bool:
        """Cancel job ``job_id`` while row ``key`` is bound to it and it is queued or running.

        Through the window's cancellation, as the row menu's ``Cancel`` once
        confirmed; the caller confirms. Returns whether cancellation was asked
        for; ``False`` for a job that ended or a row bound to another job.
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
        if [item.id for item in self.jobs_for_keys([key])] != [job.id]:
            return False
        self._view.inspect_failed_requested.emit([key])
        return True

    def row_site(self, key: str) -> UUID | None:
        """The site the page's row ``key`` relaxes, or ``None`` when the page lists no such row."""

        if (view := self._current_view()) is not None:
            state: object = view.collect_state()
        else:
            document = self._context.document()
            state = document.ui_state.get(self.form_state_key, {}) if document is not None else {}
        for row in state.get("rows", []) if isinstance(state, Mapping) else []:
            if not isinstance(row, Mapping) or not str(row.get("label") or "").strip():
                continue
            charge = canonical_charge_state(row.get("charge_state")) or POSITIVE_MUON_CHARGE_STATE
            if charge_qualified_row_key(charge, str(row["label"]).strip()) == key:
                return uuid_or_none(row.get("site_id"))
        return None

    def row_run_settings(self, key: str) -> dict[str, object] | None:
        """The cut-off, basis precision and k-points the page's row ``key`` would run with.

        Resolved as submitting the row resolves them (the row's values over the
        workflow and project defaults, k-points scaled to its supercell), by
        expanding its job without writing any input. A setting the resolved
        inputs do not give is left out; ``None`` when the page lists no such
        row or it cannot be expanded.
        """

        document = self._context.document()
        host = self.source_structure()
        config = self.form_config()
        if document is None or host is None or config is None:
            return None
        rows = tuple(row for row in config.rows if self.config_row_key(row) == key)
        if len(rows) != 1 or rows[0].imported:
            return None
        try:
            expansion = self._expand_for_host(document, host, replace(config, rows=rows))
        except (ValueError, StructureBridgeError, JobNameTooLongError):
            return None
        if len(expansion.jobs) != 1:
            return None
        spec = expansion.jobs[0]
        settings: dict[str, object] = {
            name: assignment.value
            for assignment in spec.param_file.keywords
            if (name := canonical_keyword_name("param", assignment.name))
            in ("cut_off_energy", "basis_precision")
            and assignment.value is not None
        }
        if spec.cell_file.kpoint_mp_grid is not None:
            settings["kpoint_mp_grid"] = tuple(spec.cell_file.kpoint_mp_grid)
        if spec.cell_file.kpoint_mp_spacing is not None:
            settings["kpoint_mp_spacing"] = spec.cell_file.kpoint_mp_spacing
        return settings

    def show_row(self, key: str) -> bool:
        """Show this page with row ``key`` selected in its charge state's tab.

        Returns whether the page lists the row.
        """

        self._deps.show_staged_sites()
        prefix, _, _label = key.partition(":")
        charge = {name: state for state, name in MUON_RELAXATION_JOB_PREFIXES.items()}.get(
            prefix, POSITIVE_MUON_CHARGE_STATE
        )
        self._view.focus_charge_state_row(charge, key)
        return self._view.has_row(key)

    def _sync_project_defaults_to_view(
        self, document: ProjectDocument, host: Structure | None
    ) -> None:
        view = self._current_view()
        if view is None:
            return
        set_host_lattice = getattr(view, "set_host_lattice", None)
        if host is not None and host.lattice_vectors and callable(set_host_lattice):
            set_host_lattice([list(vec) for vec in host.lattice_vectors])
        set_defaults = getattr(view, "set_project_defaults", None)
        if callable(set_defaults):
            raw_grid = document.project.recommended_kpoint_grid
            kpoint_grid = (
                (int(raw_grid[0]), int(raw_grid[1]), int(raw_grid[2]))
                if isinstance(raw_grid, (list, tuple)) and len(raw_grid) == 3
                else None
            )
            set_defaults(
                cutoff_energy=document.project.recommended_cutoff_energy,
                kpoint_grid=kpoint_grid,
                kpoint_reference_lattice=document.project.recommended_kpoint_lattice,
                xc_functional=document.project.recommended_xc_functional,
            )

    def _resolve_transition_state_seed(
        self,
        document: ProjectDocument,
        site: MuonSite,
        host: Structure | None,
        charge_state: str,
    ) -> tuple[tuple[float, float, float], Structure | None, SupercellMatrix | None]:
        """Resolve ``(host_fractional_position, seed_structure, supercell_matrix)`` for ``charge_state``.

        Follows the same ``transition_state.by_charge[charge_state]`` precedence
        as ``stopping_sites`` and ``source_candidates`` so an in-place ridge
        nudge on a dual-charge site stages that charge state's nudged seed
        position and structure rather than the other charge state's coordinates.
        """

        raw_meta = site.properties.get("transition_state")
        base_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        by_charge = base_meta.get("by_charge")
        per_charge = by_charge.get(charge_state) if isinstance(by_charge, Mapping) else None
        meta: Mapping[str, object] = (
            {**base_meta, **per_charge} if isinstance(per_charge, Mapping) else base_meta
        )
        meta_supercell = coerce_supercell_matrix(meta.get("supercell_matrix"))

        seed_id = uuid_or_none(meta.get("seed_structure_id"))
        raw_seed = document.structures.get(seed_id) if seed_id is not None else None
        seed_structure = (
            raw_seed
            if raw_seed is not None and any(is_muon_label(sp) for sp in raw_seed.species)
            else None
        )

        seed_site_frac = float_triplet_or_none(meta.get("seed_site_fractional"))
        unchanged = True
        if (
            seed_structure is not None
            and seed_site_frac is not None
            and site.relaxation_run_id is None
        ):
            current_site_frac = float_triplet_or_none(site.initial_fractional_position)
            if current_site_frac is not None:
                delta = np.asarray(current_site_frac, dtype=float) - np.asarray(
                    seed_site_frac, dtype=float
                )
                delta = delta - np.round(delta)
                unchanged = float(np.max(np.abs(delta))) <= 1e-7

        if not unchanged:
            seed_structure = None

        if seed_structure is not None and meta_supercell is None and host is not None:
            detection = detect_supercell_matrix_from_lattices(
                host.lattice_vectors, seed_structure.lattice_vectors
            )
            if detection.is_supercell:
                meta_supercell = detection.matrix

        if seed_structure is not None and host is not None:
            try:
                host_pos = host_frame_muon_fractional(host, seed_structure)
                return host_pos, seed_structure, meta_supercell
            except (MuonDistortionError, ValueError):
                pass

        if seed_site_frac is not None and (
            site.relaxation_run_id is not None or isinstance(per_charge, Mapping)
        ):
            wrapped = wrap_fractional(seed_site_frac)
            return (
                (float(wrapped[0]), float(wrapped[1]), float(wrapped[2])),
                seed_structure,
                meta_supercell,
            )

        return (
            (
                float(site.initial_fractional_position[0]),
                float(site.initial_fractional_position[1]),
                float(site.initial_fractional_position[2]),
            ),
            seed_structure,
            meta_supercell,
        )

    def _form_row_keys(self) -> list[str]:
        state = self._view.collect_state()
        raw_rows = state.get("rows", []) if isinstance(state, Mapping) else []
        keys: list[str] = []
        if isinstance(raw_rows, list):
            for entry in raw_rows:
                if not isinstance(entry, Mapping):
                    continue
                label = str(entry.get("label", "")).strip()
                charge = str(entry.get("charge_state", POSITIVE_MUON_CHARGE_STATE))
                if label:
                    keys.append(charge_qualified_row_key(charge, label))
        return keys

    def site_ids_for_removed_rows(
        self, definitions: Sequence[CalculationDefinition], labels: Collection[str]
    ) -> set[UUID]:
        """Return the sites the rows ``labels`` name hold, in the saved form and ``definitions``."""

        document = self._context.document()
        if document is None:
            return set()

        key_matches = self.row_key_matcher(labels)
        site_ids: set[UUID] = set()

        def collect_from_rows(rows: object) -> None:
            if not isinstance(rows, list):
                return
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if not any(key_matches(key) for key in stored_row_keys(row)):
                    continue
                site_id = uuid_or_none(row.get("site_id"))
                if site_id is not None:
                    site_ids.add(site_id)

        state = document.ui_state.get("muon_relaxation_form", {})
        if isinstance(state, dict):
            collect_from_rows(state.get("rows", []))

        for definition in definitions:
            config = definition.parameters.get("configuration", {})
            if isinstance(config, dict):
                collect_from_rows(config.get("rows", []))

        return site_ids

    # --- row removal (the base's remove_keys; LabelledRowController's hooks) ---

    def removed_row_label(self, key: str) -> str:
        """Name a row by its label and charge state, as its tab does."""

        prefix, _, label = key.rpartition(":")
        charge = {name: state for state, name in MUON_RELAXATION_JOB_PREFIXES.items()}.get(prefix)
        return f"{label} ({muon_charge_state_label(charge)})" if charge else key

    def removal_archive_root(self, job: Job, job_dir: Path) -> Path:
        """Keep a job in a charge-state folder's moved files in that folder."""

        if job_dir.parent.name in set(MUON_RELAXATION_JOB_PREFIXES.values()):
            return job_dir.parent
        return super().removal_archive_root(job, job_dir)

    def clean_up_removed_rows(
        self,
        items: Sequence[JobCleanupItem],
        *,
        rows_alongside: int = 0,
        table_rows: Callable[[JobCleanupItem], int] | None = None,
    ) -> JobCleanupOutcome:
        """Clean up as the base does, then refresh the Relaxation Analysis page if a job went.

        A relaxation job that leaves the project leaves every analysis holding
        it, clearing that analysis's grouping and its Muon Sites summary pin
        (``JobFileCleanup``). The summary and the pages that list pinned sites
        are not on show during a removal; each refreshes as it is shown.
        """

        outcome = super().clean_up_removed_rows(
            items, rows_alongside=rows_alongside, table_rows=table_rows
        )
        if outcome.cleaned:
            self._deps.refresh_relaxation_analysis()
        return outcome

    def drop_labelled_rows(self, keys: Collection[str]) -> bool:
        """Drop the rows, then return the sites no row lists any more to ``generated``.

        The Generation page is rebuilt whenever a removed row referenced a site,
        so both full unstaging and charge-state removal update its ``State``
        column immediately. Returns whether an unstaged site is in the saved
        project.
        """

        site_ids = self.site_ids_for_removed_rows(self.definitions(), keys)
        super().drop_labelled_rows(keys)
        unstaged = self.unstage_unlisted_sites(site_ids)
        if unstaged or site_ids:
            self._deps.refresh_generation_table()
        document = self._context.document()
        return (
            unstaged
            and document is not None
            and any(
                self._context.project_service.is_saved(document, "sites", site_id)
                for site_id in site_ids
            )
        )

    def listed_site_ids(self) -> set[UUID]:
        """Return every site a row lists, in the saved form or any muon-relaxation definition."""

        document = self._context.document()
        if document is None:
            return set()
        site_ids: set[UUID] = set()

        def collect(rows: object) -> None:
            if not isinstance(rows, list):
                return
            for row in rows:
                if not isinstance(row, dict):
                    continue
                site_id = uuid_or_none(row.get("site_id"))
                if site_id is not None:
                    site_ids.add(site_id)

        state = document.ui_state.get("muon_relaxation_form", {})
        if isinstance(state, dict):
            collect(state.get("rows", []))
        for definition in self.definitions():
            config = definition.parameters.get("configuration", {})
            if isinstance(config, dict):
                collect(config.get("rows", []))
        return site_ids

    def unstage_unlisted_sites(self, site_ids: Collection[UUID]) -> bool:
        """Return the staged ``site_ids`` no row lists any more to ``generated``.

        Records ``unstage_muon_relaxation_sites`` provenance when any site
        changes and returns whether any site changed; see
        :func:`~mufinder.services.site_generation_service.unstage_sites`.
        """

        document = self._context.document()
        if document is None:
            return False
        outcome = unstage_sites(document, site_ids, still_listed=self.listed_site_ids())
        if not outcome.sites:
            return False
        append = getattr(self._context.project_service, "append_provenance", None)
        if callable(append):
            for record in outcome.provenance:
                try:
                    append(document, record)
                except OSError as exc:
                    self._context.show_warning(
                        "Journal update failed",
                        f"Muon sites were returned to generated, but the journal entry "
                        f"could not be written: {exc}",
                    )
                    break
        self._deps.refresh_journal_view()
        return True

    # --- submission contract ---

    def is_ready(self, states: Mapping[object, object], key: object) -> bool:
        """A row is ready when its own key — or, for a bare label, any
        charge-qualified key ending in ``":{label}"`` — is ready by the shared
        :func:`~mufinder.app.workflow_submission.workflow_row_state_is_ready`.
        """

        if workflow_row_state_is_ready(states, key):
            return True
        if ":" in str(key):
            return False
        suffix = f":{key}"
        return any(
            workflow_row_state_is_ready(states, candidate_key)
            for candidate_key in states
            if str(candidate_key).endswith(suffix)
        )

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Validate all staged muon-relaxation sites match the active host.

        Returns True if the submission should proceed (no mismatch, or the
        user resolved the mismatch by switching hosts). Returns False if the
        preceding ``configure`` failed, the user cancelled, or the mismatch
        could not be resolved.
        """

        if not super().pre_submit_check(keys):
            return False
        document = self._context.document()
        if document is None:
            return True
        definition = self.active_definition()
        if definition is None or not definition.input_site_ids:
            return True
        mismatch = self._context.project_service.validate_sites_match_active_host(
            document, definition.input_site_ids
        )
        return mismatch is None or self._deps.handle_site_host_mismatch(mismatch)

    def submission_groups(self, jobs: list[Job]) -> list[tuple[list[Job], dict[str, object]]]:
        """Split jobs into per-charge-state groups, positive muon first.

        Jobs are grouped by charge-state calc_type, and each non-empty group is
        submitted separately through the backend with no extra kwargs. Jobs with
        a non-muon calc_type are dropped.
        """

        # The submission coordinator's plan already dedupes ``jobs`` by id
        # (``submission_plan`` returns ``tuple(self._dedupe_jobs(jobs))``), so no
        # id-dedupe is repeated here.
        grouped: dict[str, list[Job]] = {}
        for job in jobs:
            grouped.setdefault(job.calc_type, []).append(job)
        return [
            (grouped[calc_type], {})
            for calc_type in (
                MUON_RELAXATION_CALC_TYPES["positive_muon"],
                MUON_RELAXATION_CALC_TYPES["muonium"],
            )
            if grouped.get(calc_type)
        ]

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        document = self._context.document()
        if document is None:
            return []
        definition = self.active_definition()
        if definition is None:
            return []
        self.sync_mappings(definition)
        self.sync_active_dashboard_jobs(definition)
        config = deserialize_muon_relaxation_config(definition.parameters.get("configuration", {}))
        if config is None:
            return []
        selected: list[Job] = []
        seen: set[UUID] = set()
        wanted = {str(key) for key in keys}
        for row in config.rows:
            if not any(_muon_relaxation_selection_matches(row, selection) for selection in wanted):
                continue
            job = self.job_for_label(definition, row.label, row.charge_state)
            if job is None or job.id in seen:
                continue
            selected.append(job)
            seen.add(job.id)
        return selected

    def describe_rows(
        self, keys: list[object], *, also: Collection[UUID] = ()
    ) -> (
        tuple[
            CalculationDefinition,
            Path,
            list[tuple[str, MuonRelaxationRow, JobSpec | None, Job | None]],
        ]
        | None
    ):
        """Return the active definition, its output folder and each selected row's spec and job.

        Imported rows are left out, and every selected row counts (``also``
        adds nothing). A job running from the dashboard is bound to its row
        first, as every read of the rows does (``jobs_for_keys``), so no row
        plans a second one. See
        :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.active_expansion`.
        """

        document = self._context.document()
        definition = self.active_definition() if document is not None else None
        if document is None or definition is None:
            return None
        self.sync_mappings(definition)
        self.sync_active_dashboard_jobs(definition)

        def deserialize(payload: object) -> MuonRelaxationConfig | None:
            config = deserialize_muon_relaxation_config(payload)
            return _without_imported_rows(config) if config is not None else None

        prepared = self.active_expansion(deserialize, self._expand_jobs)
        if prepared is None:
            return None
        definition, output_root, config, expansion = prepared
        spec_by_key = {self._spec_key(spec): spec for spec in expansion.jobs}
        wanted = {str(key) for key in keys}
        rows = [
            (
                muon_relaxation_row_key(row),
                row,
                spec_by_key.get(muon_relaxation_row_key(row)),
                self.job_for_label(definition, row.label, row.charge_state),
            )
            for row in config.rows
            if any(_muon_relaxation_selection_matches(row, selection) for selection in wanted)
        ]
        return definition, output_root, rows

    def plan_jobs(self, keys: list[object]) -> list[Job]:
        """Return each selected row's job, planning one for a row that has none; nothing changes.

        A new row's job is labelled with the row's label and planned in its
        charge-state folder, under the spec's name or a free one.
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
        for key, row, spec, existing in rows:
            if existing is not None:
                self.plan_rewrite(existing, spec)
                jobs.append(existing)
            elif spec is not None:
                jobs.append(
                    self.plan_new_job(
                        spec,
                        output_root / muon_charge_state_prefix(row.charge_state),
                        key,
                        calc_type=muon_relaxation_calc_type(row.charge_state),
                        definition=definition,
                        label=row.label,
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
        """Create the planned jobs and rewrite the defined ones, of the rows ``going`` names.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.write_jobs`.
        A row's existing job is rewritten in its saved seed folder (or the
        spec's name) unless another job uses it, and the seed map follows once
        the job goes ahead (:meth:`when_going`); a new job's seed is its planned
        folder's name.
        """

        document = self._context.document()
        described = self.describe_rows(keys)
        if document is None or described is None:
            if any(job_id in going for job_id in self._planned):
                raise ValueError("the rows' configuration can no longer be read")
            return []
        definition, output_root, rows = described
        stored_seeds = definition.parameters.get("job_seed_names_by_label", {})
        if not isinstance(stored_seeds, dict):
            stored_seeds = {}
        writes: list[tuple[JobSpec, Path]] = []
        seeds: list[tuple[Job, str, str]] = []
        adopted: list[PlannedJob] = []
        jobs: list[Job] = []
        for key, row, spec, existing in rows:
            charge_root = output_root / muon_charge_state_prefix(row.charge_state)
            if existing is not None:
                if existing.id not in going:
                    continue
                jobs.append(existing)
                rewrite = existing.status == JobStatus.DEFINED or existing.id in run_again_ids
                if not rewrite or spec is None:
                    continue
                saved_seed = stored_seeds.get(key, stored_seeds.get(row.label))
                if isinstance(saved_seed, str):
                    saved_seed = saved_seed.strip()
                name = saved_seed if _names_a_folder_here(saved_seed) else spec.name
                if self.job_may_write_folder(existing, charge_root / name):
                    writes.append((replace(spec, name=name), charge_root))
                    seeds.append((existing, key, name))
                continue
            planned = self.planned_for_key(key)
            if planned is None or planned.job.id not in going:
                continue
            writes.append((planned.spec, planned.folder.parent))
            adopted.append(planned)
            jobs.append(planned.job)
        self.write_inputs(writes)
        mapping = ensure_job_mapping(definition)
        seed_mapping = ensure_job_mapping(definition, "job_seed_names_by_label")
        for existing, key, name in seeds:
            self.when_going(existing, partial(seed_mapping.__setitem__, key, name))
        for planned in adopted:
            mapping[planned.key] = str(self.adopt_planned(planned).id)
            seed_mapping[planned.key] = planned.folder.name
        return dedupe_jobs(jobs)

    def materialize(self, keys: list[object], *, save: bool = True) -> list[Job]:
        """Create the rows' jobs now and save (when ``save`` is true), as continuing a relaxation needs.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.materialize`.
        """

        jobs = super().materialize(keys, save=save)
        if save:
            self.save_materialized(
                jobs, failure_message="Muon relaxation jobs were generated, but autosave failed."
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
        """Fail a muon relaxation with no fresh ``-out.cell`` or no muon in it.

        Applies :meth:`RelaxationController.validate_artifacts` first, then
        looks for the ``H:mu`` position in the carried relaxed cell (no second
        disk read).
        """

        failure = super().validate_artifacts(job, parsed, run, artifacts)
        if failure is not None:
            return failure
        relaxed = artifacts.relaxed_cell
        if relaxed is None or muon_fractional_position_from_cell(relaxed) is None:
            seed_name = self._context.job_seed_name(job)
            return f"Expected H:mu muon position was not found in {seed_name}-out.cell."
        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute lattice/muon-position payload, derived structure, and the
        source-site mutation for a completed muon-relaxation job.

        :meth:`validate_artifacts` has already accepted the completion (the
        ``-out.cell`` exists, parses, belongs to this run and contains an
        ``H:mu`` position), so the carried ``artifacts.relaxed_cell`` is present
        and muonated on this success path.
        The file is parsed **once** on the runner worker thread; this controller
        consumes the carried cell rather than re-reading disk.

        Mutating the source :class:`~mufinder.domain.models.MuonSite`
        (``status``/``relaxation_run_id``/``total_energy_eV`` and the host-cell
        ``relaxed_fractional_position``) is a
        sanctioned document side effect (see the ``ControllerResult``
        docstring). Output files are **not** contributed here: the call site
        already passes ``_output_files_for_job(job)`` for every job.

        The derived structure is created on first completion and **refreshed in
        place** on every later one, so a continued job keeps a single, stable
        structure id — see
        :func:`~mufinder.app.workflow_controllers.base.upsert_job_derived_structure`.
        The site fields are rewritten from the same completion, so they and the
        structure always describe the same run.
        """

        document = self._context.document()
        if document is None:
            return ControllerResult()

        relaxed = artifacts.relaxed_cell
        if relaxed is None or artifacts.lattice_abc is None:
            return ControllerResult()
        lattice_a, lattice_b, lattice_c = artifacts.lattice_abc

        payload: dict[str, object] = {
            "lattice_a": lattice_a,
            "lattice_b": lattice_b,
            "lattice_c": lattice_c,
        }

        definition, row = self.definition_and_row_for_job(job)
        if definition is None:
            definition = self.active_definition()
        final_supercell_position = muon_fractional_position_from_cell(relaxed)
        if final_supercell_position is None:
            # build_result runs only on the validated success path:
            # validate_artifacts fails muon-less cells before dispatch reaches
            # build_result. Fail loudly if that contract is violated.
            raise ValueError(
                "Muon-relaxation build_result requires a relaxed cell containing "
                "the muon; validate_artifacts must reject muon-less cells first."
            )
        final_host_position = _fold_supercell_fractional_to_host(
            final_supercell_position,
            row.supercell_matrix if row is not None else None,
        )
        payload["muon_final_fractional_position_supercell"] = list(final_supercell_position)
        payload["muon_final_fractional_position_host"] = list(final_host_position)
        payload["unconstrained_muon_force_eV_per_A"] = (
            float(parsed.unconstrained_muon_force_eV_per_A)
            if parsed.unconstrained_muon_force_eV_per_A is not None
            else None
        )
        if parsed.unconstrained_muon_force_vector_eV_per_A is not None:
            payload["unconstrained_muon_force_vector_eV_per_A"] = [
                float(component) for component in parsed.unconstrained_muon_force_vector_eV_per_A
            ]
        payload["geom_force_tol_eV_per_A"] = self._effective_geom_force_tol_ev_per_a(
            document, job, row
        )
        if row is not None and (
            row.muon_constraint != "free" or row.workflow_owns_ionic_constraints
        ):
            payload["muon_constraint"] = row.muon_constraint
            payload["constraint_locus_summary"] = row.constraint_locus_summary
            payload["workflow_owns_ionic_constraints"] = bool(row.workflow_owns_ionic_constraints)

        parent_structure_id = (
            definition.input_structure_ids[0]
            if definition is not None and definition.input_structure_ids
            else None
        )
        relaxed_structure = upsert_job_derived_structure(
            self._context.project_service,
            document,
            job,
            origin="muon_relaxation",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            relaxed=relaxed,
            parent_structure_id=parent_structure_id,
        )

        host_frame_position: tuple[float, float, float] | None = None
        host = (
            document.structures.get(parent_structure_id)
            if parent_structure_id is not None
            else None
        )
        if host is not None:
            try:
                geometry = analyze_host_frame_muon_geometry(host, relaxed_structure)
            except (MuonDistortionError, ValueError):
                geometry = None
            if geometry is not None:
                shift_frac = geometry.host_centroid_shift_fractional
                host_frame_position = geometry.host_frame_muon_fractional
                payload["host_centroid_shift_fractional"] = [float(c) for c in shift_frac]
                payload["host_centroid_shift_ang"] = geometry.host_centroid_shift_ang
                payload["muon_final_fractional_position_host_frame"] = [
                    float(c) for c in host_frame_position
                ]
                if geometry.host_displacements_ang.size:
                    payload["max_host_displacement_ang"] = geometry.max_host_displacement_ang
                seed_super, seed_structure = self._submitted_supercell_muon_seed(
                    document, job, host, row, geometry.supercell_matrix
                )
                if seed_super is not None:
                    direct_shift_super = (
                        supercell_host_centroid_shift_fractional(seed_structure, relaxed_structure)
                        if seed_structure is not None
                        else None
                    )
                    if direct_shift_super is not None:
                        shift_super = np.asarray(direct_shift_super, dtype=float)
                    else:
                        inv_matrix = np.linalg.inv(
                            np.asarray(geometry.supercell_matrix, dtype=float)
                        )
                        shift_super = np.asarray(shift_frac, dtype=float) @ inv_matrix
                    final_super_corr = (
                        np.asarray(final_supercell_position, dtype=float) - shift_super
                    )
                    supercell_lattice = np.asarray(relaxed_structure.lattice_vectors, dtype=float)
                    payload["muon_excursion_ang"] = float(
                        nearest_image_distance(
                            seed_super,
                            final_super_corr,
                            supercell_lattice,
                        )
                    )

        # ``run`` is the run this completion belongs to — every submission mints
        # a fresh CalculationRun (``JobExecutionController._create_active_run``),
        # so a continued job's re-completion advances the site's link to the new
        # run rather than leaving it on the superseded one.
        # A site relaxed in both charge states stays linked to the charge state
        # it was first relaxed in; the other relaxation is found through its row.
        site = document.sites.get(row.site_id) if row is not None else None
        if site is not None:
            record_site_relaxation(
                document,
                site,
                run,
                job,
                total_energy_eV=parsed.total_energy,
                fractional_position=(
                    host_frame_position if host_frame_position is not None else final_host_position
                ),
            )

        return ControllerResult(
            payload=payload,
            derived_structure_ids=[relaxed_structure.id],
        )

    def _submitted_supercell_muon_seed(
        self,
        document: ProjectDocument,
        job: Job,
        host: Structure,
        row: MuonRelaxationRow | None,
        supercell_matrix: SupercellMatrix,
    ) -> tuple[tuple[float, float, float] | None, Structure | None]:
        """Return ``(seed_supercell_fractional, seed_structure)`` for ``job``.

        Reads the submitted ``<seed>.cell`` from disk first (when it belongs to
        ``job``) so any pre-submission symmetry snap or symmetrised host
        geometry is preserved for exact supercell-metric drift removal. Falls
        back to resolving the row's seed structure or mapping
        ``row.initial_fractional_position`` into the supercell.
        """

        output_dir = self._context.job_output_directory(job)
        if output_dir is not None:
            seed = self._context.job_seed_name(job)
            cell_path = output_dir / f"{seed}.cell"
            if cell_path.is_file() and self._disk_inputs_belong_to_job(
                document, job, output_dir, seed
            ):
                try:
                    parsed_seed = parse_cell_file(cell_path, geometry_only=True)
                except CellParseError:
                    parsed_seed = None
                if parsed_seed is not None:
                    seed_muon = muon_fractional_position_from_cell(parsed_seed)
                    if seed_muon is not None:
                        seed_detection = detect_supercell_matrix_from_lattices(
                            host.lattice_vectors, parsed_seed.lattice_vectors
                        )
                        if (
                            seed_detection.is_supercell
                            and seed_detection.matrix == supercell_matrix
                        ):
                            seed_structure = Structure(
                                label="seed",
                                origin="input",
                                lattice_vectors=[list(vec) for vec in parsed_seed.lattice_vectors],
                                species=list(parsed_seed.species),
                                fractional_positions=[
                                    list(pos) for pos in parsed_seed.fractional_positions
                                ],
                            )
                            return seed_muon, seed_structure

        if row is None:
            return None, None
        if row.muon_constraint == "symmetry" or row.seed_structure_id is not None:
            try:
                resolved = resolve_muon_row_constraint(
                    host, row, seed_structures=document.structures
                )
            except ValueError:
                resolved = None
            if resolved is not None:
                resolved_detection = detect_supercell_matrix_from_lattices(
                    host.lattice_vectors, resolved.structure.lattice_vectors
                )
                if (
                    resolved_detection.is_supercell
                    and resolved_detection.matrix == supercell_matrix
                ):
                    return resolved.muon_supercell_fractional, resolved.structure

        wrapped = np.mod(np.asarray(row.initial_fractional_position, dtype=float), 1.0)
        if is_identity_supercell(supercell_matrix):
            return (float(wrapped[0]), float(wrapped[1]), float(wrapped[2])), None
        super_pos = wrapped @ np.linalg.inv(np.asarray(supercell_matrix, dtype=float))
        return (
            (float(super_pos[0] % 1.0), float(super_pos[1] % 1.0), float(super_pos[2] % 1.0)),
            None,
        )

    def _effective_geom_force_tol_ev_per_a(
        self,
        document: ProjectDocument,
        job: Job,
        row: MuonRelaxationRow | None,
    ) -> float:
        """Return the effective ``GEOM_FORCE_TOL`` in eV/Å for ``job``/``row``."""

        raw_tol: object = None
        output_dir = self._context.job_output_directory(job)
        if output_dir is not None:
            seed = self._context.job_seed_name(job)
            if self._disk_inputs_belong_to_job(document, job, output_dir, seed):
                parsed_param = self._read_cached_param_inputs(output_dir / f"{seed}.param")
                if parsed_param is not None:
                    param_values, _errors = parsed_param
                    raw_tol = param_values.get("geom_force_tol")
        if raw_tol is None and row is not None:
            for name, value in row.parameter_values.items():
                spec = find_keyword_spec(str(name))
                canonical = (
                    canonical_keyword_name(spec.file, spec.name)
                    if spec is not None
                    else str(name).strip().lower()
                )
                if canonical == "geom_force_tol":
                    raw_tol = value
                    break
        converted = _force_tol_to_ev_per_a(raw_tol)
        return converted if converted is not None else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A


__all__ = ["MuonRelaxationController", "MuonRelaxationDeps"]
