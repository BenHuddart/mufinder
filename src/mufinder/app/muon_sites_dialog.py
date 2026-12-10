"""The ``Site catalogue``: every muon stopping site of the project, with where it came from.

:class:`MuonSitesDialog` lists the active host's
:class:`~mufinder.domain.models.StoppingSite` records in a sortable table, with
filters above it (a search box, ``Kind``, ``Charge``, ``Analysis`` and
``Pinned only``), a count line and ``Clear filters``. Beside the table the
selected site is shown in the host cell (with spheres for stopping sites and
diamonds for transition states), with a facts panel: its kind, where it came
from (and for transition states its symmetry locus, relaxation stage,
pre-constraint ``|F_μ|``, Hessian verdict and ZPE), how its relaxations were
found, what its representative relaxation ran with, its position, the downstream
rows that use it (each a link that closes the dialog and opens that page at the
row) and its notes. ``Rename…``, or editing the ``Site`` cell, renames a site,
and ``Mark as transition state`` / ``Mark as stopping site`` reclassifies
eligible sites after confirmation. A stale site is greyed, with the reason in
the facts panel. With no sites the dialog says so and offers ``Go to Muon Sites →``.

The rows, the filter predicate and the stored filters come from
:mod:`mufinder.services.stopping_sites`; this module lays them out. The dialog
neither pins nor unpins. The 3D view is created after the dialog's first
paint. While open it follows site records that finishing jobs change, and in
browse mode it stores the filters only when the user changed them.

**Select mode.** A page opens the dialog to choose sites with
:func:`choose_sites` and a
:class:`~mufinder.services.stopping_sites.SiteSelectionRequest`: the title is
the request's prompt, a leading check-box column chooses sites (any number, or
one), every pinned site the page can use and does not list yet starts ticked,
and ``Can be used here`` (on) hides the sites the page cannot use; with it off
they are greyed, the reason in their tooltip, and cannot be ticked. The accept
button counts the chosen sites (``Add 2 sites``); ``Cancel`` changes nothing.
In select mode the dialog renames nothing, keeps its notes read-only, offers
no ``Used in`` links and neither reads nor stores the browse filters.

:class:`SiteCatalogueController` opens the dialog from ``View > Site
catalogue…`` (Ctrl+L), the navigator's ``Site catalogue…`` button and the
project home's ``Muon sites found`` table, saves what the dialog changed and
opens the page a link names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import run_guarded_action
from mufinder.app.cell_survey_widget import CellSurveyWidget
from mufinder.app.eliding_label import ElidingComboBox
from mufinder.app.fact_card import FactCard
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    controls_scroll_area,
    form_spacing,
    make_empty_state_label,
    muted_text_brush,
    style_hint_text,
    style_section_title,
    style_warning_text,
)
from mufinder.app.viewer_dialog import StructureViewerDialog
from mufinder.app.workflow_table_utils import create_workflow_table, table_natural_width
from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE, canonical_charge_state
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    SITE_KIND_TRANSITION_STATE,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    STOPPING_SITE_UEP_ORIGIN,
    MuonSite,
    SiteKind,
    StoppingSite,
    magnetic_field_row_owner,
)
from mufinder.domain.text import format_whole_mev, plural
from mufinder.persistence.codec import float_or_none, uuid_or_none
from mufinder.science.lattice import minimum_image_distance_matrix
from mufinder.science.spglib_compat import (
    SYMMETRY_TOLERANCE_ANG,
    operation_images,
    spglib_cell,
    symmetry_operations,
)
from mufinder.science.wyckoff_analysis import project_to_symmetry_locus, wyckoff_label_for_position
from mufinder.services.magnetic_field_results import UNRELAXED_SITE_NOTE
from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    active_host_structure,
)
from mufinder.services.project_summary import latest_run_for_job
from mufinder.services.quantum_results import evaluate_hessian_saddle_verdict
from mufinder.services.source_candidates import (
    ENERGY_BARRIERS_FORM_STATE_KEY,
    PhononZpeSource,
    UnrelaxedTransitionStateSource,
    charge_state_for_job,
    eligible_quantum_source_candidates,
    energy_barrier_generated_sources,
    muon_relaxation_rows_by_job,
    newest_results_for_calc_type,
    phonon_result_source_state,
    phonon_source_candidate_by_key,
    relaxed_site_job_keys,
    relaxed_site_row_keys,
    site_charge_state_relaxation_jobs,
    site_key_charge_state,
)
from mufinder.services.stopping_sites import (
    SITE_CATALOGUE_COLUMNS,
    STOPPING_SITE_NOT_ACCEPTED_REASON,
    TRANSITION_STATE_NOT_ACCEPTED_REASON,
    SiteBrowserRow,
    SiteCatalogueFilter,
    SiteCatalogueKind,
    SiteSelectionRequest,
    chosen_source_keys,
    preselected_sites,
    rename_stopping_site,
    set_site_notes,
    set_stopping_site_kind,
    site_browser_rows,
    site_catalogue_choices,
    site_catalogue_count_text,
    site_catalogue_filter,
    site_catalogue_sort_key,
    site_catalogue_survey_layer,
    site_relaxed_with_text,
    site_selection_reason,
    site_use_link_text,
    stopping_sites_state,
    store_site_catalogue_filter,
)
from mufinder.services.zpe_ranking import phonon_job_for_row
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
)
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

if TYPE_CHECKING:
    from mufinder.app.page_registry import PageRegistry
    from mufinder.app.workflow_controllers.base import WorkflowControllerContext

#: The dialog's title.
SITE_CATALOGUE_TITLE = "Site catalogue"
#: What the dialog says when the project has no sites.
EMPTY_TEXT = (
    "This project has no muon sites yet. A site is listed here once a UEP search is "
    "grouped or a muon relaxation completes, and each distinct site once relaxations are grouped."
)
GO_TO_MUON_SITES_TEXT = "Go to Muon Sites →"
#: The route of the Muon Sites page the empty state links to.
MUON_SITES_ROUTE = "muon_sites"
#: What the facts panel says when no site is shown.
NO_SITE_SHOWN_TEXT = "No site matches the filters."
NO_USE_TEXT = "No workflow uses this site yet."
PINNED_ONLY_TEXT = "Pinned only"
#: The select-mode filter that hides the sites the calling page cannot use.
CAN_BE_USED_HERE_TEXT = "Can be used here"
NOTHING_PINNED_TIP = "No site is pinned to the Muon Sites summary, so every site is shown."
TRANSITION_STATE_PINNED_TIP = "Transition states are never pinned to the Muon Sites summary."
MARK_AS_TRANSITION_STATE_TEXT = "Mark as transition state"
MARK_AS_STOPPING_SITE_TEXT = "Mark as stopping site"
#: How often, in milliseconds, the open catalogue looks for sites changed by finishing jobs.
REFRESH_INTERVAL_MS = 1000
#: The key that opens the catalogue (Cmd+L on macOS).
OPEN_SHORTCUT = QKeySequence(Qt.Modifier.CTRL | Qt.Key.Key_L)

_KIND_CHOICES: tuple[tuple[SiteCatalogueKind, str], ...] = (
    ("all", "All"),
    ("stopping_sites", "Stopping sites"),
    ("transition_states", "Transition states"),
)
_LOCUS_DIMENSION_LABELS: dict[int, str] = {
    0: "0D point",
    1: "1D line",
    2: "2D mirror",
    3: "3D general",
}
_TS_STAGE_LABELS: dict[str, str] = {
    "relaxed": "Relaxed",
    "staged": "Staged",
    "unrelaxed": "Unrelaxed",
}

_SITE_COLUMN = 0
_ANALYSIS_COLUMN = 5
_LINK_TEXT_PROPERTY = "siteCatalogueLinkText"
_SITE_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 51
#: Characters the search box, the filter combo boxes and the Analysis column keep room
#: for; a longer entry is shortened with an ellipsis and given whole in its tooltip.
_SEARCH_CHARACTERS = 16
_COMBO_CHARACTERS = 12
_ANALYSIS_CHARACTERS = 22
#: Characters the Site column keeps when the table is at its narrowest; a longer name
#: is shortened with an ellipsis.
_SITE_CHARACTERS = 12
#: The size the dialog opens at, in the same unit, and never less than
#: ``_DEFAULT_SIZE``: the facts panel then shows a site's facts and its first
#: ``Used in`` links without scrolling.
_DEFAULT_SIZE_LINES = (64, 44)
_DEFAULT_SIZE = (1240, 860)
#: The narrowest the 3D view and the facts panel go, in line heights: room for the
#: view's controls on one row and for the facts beside their captions.
_RIGHT_COLUMN_LINES = 26
#: The shortest the facts panel goes, in line heights: the site's title and several facts.
_FACTS_MINIMUM_LINES = 12


def _cell_texts(row: SiteBrowserRow) -> tuple[str, ...]:
    return (
        row.name,
        row.charge_label,
        row.wyckoff_label or "—",
        # The column header carries the unit.
        format_whole_mev(row.relative_energy_ev, missing="—").removesuffix(" meV"),
        # A stale site counts no members.
        "—" if row.member_count is None else str(row.member_count),
        row.analysis_name,
        "Yes" if row.pinned else "No",
    )


def _record_muon_site(document: ProjectDocument, record: StoppingSite) -> MuonSite | None:
    if record.representative_site_id is not None:
        site = document.sites.get(record.representative_site_id)
        if site is not None:
            return site
    if record.source_key:
        site_id = uuid_or_none(record.source_key.partition(":")[0])
        if site_id is not None and site_id in document.sites:
            return document.sites[site_id]
    if record.representative_job_id is not None:
        run = latest_run_for_job(document, record.representative_job_id)
        if run is not None:
            for site in document.sites.values():
                if site.relaxation_run_id == run.id:
                    return site
    return None


def _ts_metadata_for_record(site: MuonSite | None, charge_state: str) -> Mapping[str, object]:
    if site is None:
        return {}
    raw = site.properties.get("transition_state")
    if not isinstance(raw, Mapping):
        return {}
    canonical = canonical_charge_state(charge_state)
    nested = raw.get(canonical) if canonical else None
    if isinstance(nested, Mapping):
        return nested
    return raw


def _format_locus_dimension(dimension: int, site_symmetry: str | None = None) -> str:
    base = _LOCUS_DIMENSION_LABELS.get(dimension, "3D general")
    symbol = str(site_symmetry or "").strip()
    if dimension < 3 and symbol and symbol != "1":
        return f"{base} ({symbol})"
    return base


def _transition_state_locus_text(document: ProjectDocument, record: StoppingSite) -> str:
    site = _record_muon_site(document, record)
    meta = _ts_metadata_for_record(site, record.charge_state)
    ts_origin = str(
        record.grouping.get("ts_origin")
        or meta.get("origin")
        or (site.generation_method if site is not None else "")
        or ""
    ).strip()
    if ts_origin == "neb_peak":
        return "NEB interior peak"

    raw_dim = meta.get("locus_dimension")
    site_sym = meta.get("site_symmetry") or meta.get("site_symmetry_symbol")
    if (
        isinstance(raw_dim, int)
        and not isinstance(raw_dim, bool)
        and raw_dim in _LOCUS_DIMENSION_LABELS
    ):
        return _format_locus_dimension(
            raw_dim, str(site_sym) if isinstance(site_sym, str) else None
        )

    raw_label = meta.get("locus_label")
    if isinstance(raw_label, str) and raw_label.strip():
        return raw_label.strip()

    host_id = record.host_structure_id or document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    if host is None:
        return "—"

    host_cell = spglib_cell(host)
    ops = (
        symmetry_operations(host_cell, symprec=SYMMETRY_TOLERANCE_ANG)
        if host_cell is not None
        else None
    )
    if host_cell is None or ops is None:
        return "3D general"
    lattice = host_cell[0]
    rotations, translations = ops
    position = np.asarray(record.fractional_position, dtype=float)
    images = np.mod(operation_images(position, rotations, translations), 1.0)
    distances = minimum_image_distance_matrix(images, [position], lattice).reshape(-1)
    stabiliser = [
        (rotations[idx], translations[idx])
        for idx, dist in enumerate(distances)
        if float(dist) <= SYMMETRY_TOLERANCE_ANG
    ]
    locus = project_to_symmetry_locus(position, stabiliser, lattice) if stabiliser else None
    if locus is None or locus.dimension not in _LOCUS_DIMENSION_LABELS:
        return "3D general"
    symbol: str | None = None
    if locus.dimension < 3:
        match = wyckoff_label_for_position(host, position)
        if match.matched and match.site_symmetry_symbol:
            symbol = match.site_symmetry_symbol
    return _format_locus_dimension(locus.dimension, symbol)


def _transition_state_provenance_facts(
    document: ProjectDocument, record: StoppingSite
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return ``(identity_facts, hessian_facts)`` for a transition-state ``FactCard``."""

    ts_stage = str(record.grouping.get("ts_stage") or "unrelaxed").strip()
    stage_label = _TS_STAGE_LABELS.get(ts_stage, ts_stage.capitalize() or "Unrelaxed")
    locus_text = _transition_state_locus_text(document, record)

    relax_force: float | None = None
    relax_tol: float | None = None
    muon_constraint = ""
    if record.representative_job_id is not None:
        entry = muon_relaxation_rows_by_job(document).get(record.representative_job_id)
        if isinstance(entry, Mapping):
            muon_constraint = str(entry.get("muon_constraint") or "").strip().lower()
        run = latest_run_for_job(document, record.representative_job_id)
        relax_result = (
            document.results.get(run.result_id)
            if run is not None and run.result_id is not None
            else None
        )
        if relax_result is not None and isinstance(relax_result.data, Mapping):
            raw_force = float_or_none(relax_result.data.get("unconstrained_muon_force_eV_per_A"))
            if raw_force is not None and math.isfinite(raw_force):
                relax_force = float(raw_force)
            raw_tol = float_or_none(relax_result.data.get("geom_force_tol_eV_per_A"))
            if raw_tol is not None and math.isfinite(raw_tol) and raw_tol > 0.0:
                relax_tol = float(raw_tol)

    phonon_force: float | None = None
    hessian_text = "Not run"
    zpe_text = "—"
    if record.source_key:
        newest_phonons, _standalone = newest_results_for_calc_type(
            document, QUANTUM_PHONON_CALC_TYPE, require_mapping_data=True
        )
        active_quantum = active_definition(
            document, WorkflowStage.QUANTUM_CORRECTIONS, calc_type=QUANTUM_PHONON_SET_CALC_TYPE
        )
        quantum_defs = [active_quantum] if active_quantum is not None else []
        for definition in document.calculations.values():
            if (
                definition.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
                and definition.calc_type == QUANTUM_PHONON_SET_CALC_TYPE
                and definition is not active_quantum
            ):
                quantum_defs.append(definition)
        matched_def = None
        matched_job = None
        for definition in quantum_defs:
            job = phonon_job_for_row(document, definition, record.source_key)
            if job is not None and job.status == JobStatus.COMPLETED and job.id in newest_phonons:
                matched_def = definition
                matched_job = job
                break
        if matched_job is not None:
            phonon_result = newest_phonons[matched_job.id]
            phonon_data = phonon_result.data if isinstance(phonon_result.data, Mapping) else {}
            raw_pf = float_or_none(phonon_data.get("unconstrained_muon_force_eV_per_A"))
            if raw_pf is not None and math.isfinite(raw_pf):
                phonon_force = float(raw_pf)
            candidate = phonon_source_candidate_by_key(
                document, record.source_key, include_unrelaxed_transition_states=True
            )
            result_is_unrelaxed = bool(
                phonon_data.get("source_unrelaxed_transition_state")
                or phonon_data.get("unrelaxed_estimate")
            )
            source_state = (
                phonon_result_source_state(candidate, matched_def, matched_job, phonon_result)
                if candidate is not None
                else PhononZpeSource.CURRENT
            )
            verdict = evaluate_hessian_saddle_verdict(
                phonon_data,
                is_unrelaxed=(
                    isinstance(candidate, UnrelaxedTransitionStateSource) or result_is_unrelaxed
                ),
                unconstrained_muon_force_eV_per_A=relax_force if phonon_force is None else None,
                force_tolerance_eV_per_A=relax_tol,
            )
            zpe_val = float_or_none(phonon_data.get("muon_zpe_total_eV"))
            zpe_formatted = format_whole_mev(zpe_val, missing="—")
            if source_state is PhononZpeSource.EARLIER:
                hessian_text = f"{verdict.label} (earlier geometry)"
                zpe_text = f"{zpe_formatted} (earlier geometry)" if zpe_val is not None else "—"
            elif source_state is PhononZpeSource.UNCONFIRMED:
                hessian_text = f"{verdict.label} (unconfirmed geometry)"
                zpe_text = f"{zpe_formatted} (unconfirmed geometry)" if zpe_val is not None else "—"
            else:
                hessian_text = verdict.label
                zpe_text = zpe_formatted

    effective_force = relax_force if relax_force is not None else phonon_force
    if effective_force is not None:
        force_text = f"{effective_force:.3f} eV/Å"
    elif muon_constraint == "symmetry":
        force_text = "n/a (symmetry-constrained)"
    elif muon_constraint == "fixed":
        force_text = "n/a (fixed muon)"
    else:
        force_text = "n/a"

    return (
        [
            ("Kind", "Transition state"),
            ("Symmetry locus", locus_text),
            ("Relaxation", stage_label),
            ("Pre-constraint |F_μ|", force_text),
        ],
        [
            ("Hessian", hessian_text),
            ("ZPE", zpe_text),
        ],
    )


def _reclassification_state(
    document: ProjectDocument, row: SiteBrowserRow | None
) -> tuple[SiteKind | None, str, bool, str]:
    """Return ``(target_kind, button_label, enabled, tooltip)`` for ``row``."""

    if row is None:
        return None, MARK_AS_TRANSITION_STATE_TEXT, False, ""
    record = document.stopping_sites.get(row.site_id)
    if record is None:
        return None, MARK_AS_TRANSITION_STATE_TEXT, False, ""
    if record.origin_kind == STOPPING_SITE_UEP_ORIGIN:
        return (
            None,
            MARK_AS_TRANSITION_STATE_TEXT,
            False,
            "UEP electrostatic-potential minima cannot be reclassified.",
        )
    is_ts = record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
    label = MARK_AS_STOPPING_SITE_TEXT if is_ts else MARK_AS_TRANSITION_STATE_TEXT
    target_kind: SiteKind = SITE_KIND_STOPPING_SITE if is_ts else SITE_KIND_TRANSITION_STATE
    if record.stale_reason:
        return None, label, False, "Stale site records cannot be reclassified."
    muon_site = _record_muon_site(document, record)
    if muon_site is None:
        return None, label, False, "This site has no underlying muon site record to reclassify."
    if is_ts:
        rep_job = (
            document.jobs.get(record.representative_job_id)
            if record.representative_job_id is not None
            else None
        )
        charge_state = (
            canonical_charge_state(record.charge_state)
            or charge_state_for_job(rep_job)
            or site_key_charge_state(document, muon_site)
            or POSITIVE_MUON_CHARGE_STATE
        )
        has_relaxed = any(
            cand.site.id == muon_site.id and charge_state_for_job(cand.job) == charge_state
            for cand in eligible_quantum_source_candidates(document)
        )
        if not has_relaxed:
            return (
                None,
                label,
                False,
                "Relax this transition state before marking it as a stopping site.",
            )
        return (
            target_kind,
            label,
            True,
            "Reclassify this transition state as an equilibrium stopping site.",
        )
    return (
        target_kind,
        label,
        True,
        "Reclassify this stopping site as a transition state.",
    )


def _reclassification_impact_detail(
    document: ProjectDocument, record: StoppingSite, target_kind: SiteKind
) -> str:
    """Describe workspaces, summary pins, and unsubmitted rows affected by reclassification."""

    parts = ["Its custom name and notes are kept."]
    muon_site = _record_muon_site(document, record)
    rep_job = (
        document.jobs.get(record.representative_job_id)
        if record.representative_job_id is not None
        else None
    )
    charge_state = (
        canonical_charge_state(record.charge_state)
        or charge_state_for_job(rep_job)
        or (site_key_charge_state(document, muon_site) if muon_site is not None else None)
        or POSITIVE_MUON_CHARGE_STATE
    )

    submitted_barrier_keys: set[str] = set()
    for definition in document.calculations.values():
        if definition.workflow_stage != WorkflowStage.ENERGY_BARRIERS:
            continue
        mapping = definition.parameters.get("job_ids_by_label")
        if isinstance(mapping, Mapping):
            for key, raw_job_id in mapping.items():
                job_id = uuid_or_none(raw_job_id)
                if job_id is not None and job_id in document.jobs:
                    submitted_barrier_keys.add(str(key).strip())

    if target_kind == SITE_KIND_TRANSITION_STATE:
        detach_job_ids: set[UUID] = set()
        if record.representative_job_id is not None:
            detach_job_ids.add(record.representative_job_id)
        if muon_site is not None:
            charge_row_job = (
                site_charge_state_relaxation_jobs(document).get(muon_site.id, {}).get(charge_state)
            )
            if charge_row_job is not None:
                detach_job_ids.add(charge_row_job.id)
        affected_workspaces = [
            workspace
            for workspace in document.analysis_workspaces.values()
            if workspace.id == record.workspace_id or bool(detach_job_ids & set(workspace.job_ids))
        ]
        affected_ids = {workspace.id for workspace in affected_workspaces}
        cleared_pins = [
            pin_charge
            for pin_charge, payload in muon_sites_summary_snapshots(document).items()
            if isinstance(payload, Mapping)
            and uuid_or_none(payload.get("workspace_id")) in affected_ids
        ]
        if affected_workspaces and cleared_pins:
            parts.append(
                f"This detaches the site from {plural(len(affected_workspaces), 'analysis workspace')} "
                "and clears the pinned Muon Sites summary for it."
            )
        elif affected_workspaces:
            parts.append(
                f"This detaches the site from {plural(len(affected_workspaces), 'analysis workspace')} "
                "and clears any grouping there."
            )

        unsubmitted_rows = 0
        for definition in document.calculations.values():
            if definition.workflow_stage != WorkflowStage.HYPERFINE_COUPLING:
                continue
            with_job = relaxed_site_job_keys(document, definition)
            if (
                record.source_key in relaxed_site_row_keys(document, definition)
                and record.source_key not in with_job
            ):
                unsubmitted_rows += 1
        for mf_row in document.magnetic_field_rows.values():
            if mf_row.stopping_site_id != record.id:
                continue
            owner = magnetic_field_row_owner(mf_row.id)
            has_result = any(
                isinstance(res.data, Mapping) and res.data.get("owner") == owner
                for res in document.results.values()
            )
            if not has_result:
                unsubmitted_rows += 1
        barrier_sources: list[Mapping[str, object]] = list(
            energy_barrier_generated_sources(document)
        )
        for definition in document.calculations.values():
            if (
                definition.workflow_stage == WorkflowStage.ENERGY_BARRIERS
                and definition.calc_type
                in (NUDGED_ELASTIC_BAND_SET_CALC_TYPE, TRANSITION_STATE_SEARCH_SET_CALC_TYPE)
            ):
                config = definition.parameters.get("configuration")
                raw_sources = config.get("sources") if isinstance(config, Mapping) else None
                if isinstance(raw_sources, list):
                    barrier_sources.extend(
                        entry for entry in raw_sources if isinstance(entry, Mapping)
                    )
        for source in barrier_sources:
            path_key = str(source.get("key", "")).strip()
            if path_key in submitted_barrier_keys:
                continue
            uses_endpoint = (
                uuid_or_none(source.get("reactant_job_id")) in detach_job_ids
                or uuid_or_none(source.get("product_job_id")) in detach_job_ids
                or (
                    muon_site is not None
                    and (
                        uuid_or_none(source.get("reactant_site_id")) == muon_site.id
                        or uuid_or_none(source.get("product_site_id")) == muon_site.id
                    )
                )
            )
            if uses_endpoint:
                unsubmitted_rows += 1
        if unsubmitted_rows:
            parts.append(
                f"{plural(unsubmitted_rows, 'unsubmitted downstream row')} using this site as an "
                "equilibrium stopping site will be marked stale; completed results are kept."
            )
        else:
            parts.append("Completed downstream results are kept.")
        return " ".join(parts)

    # Reclassifying transition_state -> stopping_site.
    unsubmitted_saddles = 0
    seen_paths: set[str] = set()
    form_state = document.ui_state.get(ENERGY_BARRIERS_FORM_STATE_KEY)
    row_settings_list: list[Mapping[str, object]] = []
    if isinstance(form_state, Mapping) and isinstance(form_state.get("row_settings"), Mapping):
        row_settings_list.append(form_state["row_settings"])
    for definition in document.calculations.values():
        if definition.workflow_stage == WorkflowStage.ENERGY_BARRIERS and definition.calc_type in (
            NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
            TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
        ):
            config = definition.parameters.get("configuration")
            if isinstance(config, Mapping) and isinstance(config.get("row_settings"), Mapping):
                row_settings_list.append(config["row_settings"])
    for row_settings in row_settings_list:
        for raw_path_key, entry in row_settings.items():
            if not isinstance(entry, Mapping):
                continue
            path_key = str(raw_path_key).strip()
            if path_key in submitted_barrier_keys or path_key in seen_paths:
                continue
            if uuid_or_none(entry.get("saddle_site_id")) == record.id or (
                record.source_key
                and str(entry.get("saddle_source_key") or "").strip() == record.source_key
            ):
                seen_paths.add(path_key)
                unsubmitted_saddles += 1
    for source in energy_barrier_generated_sources(document):
        path_key = str(source.get("key", "")).strip()
        if path_key in submitted_barrier_keys or path_key in seen_paths:
            continue
        if uuid_or_none(source.get("saddle_site_id")) == record.id or (
            record.source_key
            and str(source.get("saddle_source_key") or "").strip() == record.source_key
        ):
            seen_paths.add(path_key)
            unsubmitted_saddles += 1
    if unsubmitted_saddles:
        parts.append(
            f"{plural(unsubmitted_saddles, 'unsubmitted Energy Barriers saddle link')} to this "
            "site will be marked stale; completed NEB results are kept."
        )
    else:
        parts.append("It will move to the stopping-site pool as an ungrouped relaxation.")
    return " ".join(parts)


@dataclass(frozen=True)
class SiteChoice:
    """What the Site catalogue gave back in select mode.

    ``keys`` are the chosen sites' source keys, each once, in table order;
    empty when the dialog was cancelled. ``requested_route`` is the page the
    empty state's link asked for, ``""`` when none.
    """

    keys: tuple[str, ...] = ()
    requested_route: str = ""


class MuonSitesDialog(StructureViewerDialog):
    """The ``Site catalogue``, to browse the sites or, with ``select``, to choose some.

    ``relaxed_with`` returns the ``Relaxed with`` fact of a row (it reads the
    relaxation's files, so it is asked only for the row shown). After the
    dialog finishes, :attr:`changed` says whether a name, notes or the filters
    changed, and :attr:`requested_route` names the page a link asked for, as
    ``(route, row key, row label)``. In select mode :meth:`chosen_keys` gives
    the chosen sites.
    """

    def __init__(
        self,
        document: ProjectDocument,
        *,
        site_id: UUID | None = None,
        relaxed_with: Callable[[SiteBrowserRow], str] | None = None,
        select: SiteSelectionRequest | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._select = select
        # The check-box column comes first in select mode; the site's columns follow.
        self._offset = 1 if select is not None else 0
        self._chosen: list[UUID] = []
        # The source each ticked site named when ticked: a reload never swaps it.
        self._chosen_sources: dict[UUID, str] = {}
        self.setWindowTitle(select.prompt if select is not None else SITE_CATALOGUE_TITLE)
        self.setObjectName("siteCatalogueDialog")
        self._document = document
        self._relaxed_with = relaxed_with or (lambda _row: "—")
        self._relaxed_with_cache: dict[UUID, str] = {}
        self._ts_provenance_cache: dict[
            UUID, tuple[list[tuple[str, str]], list[tuple[str, str]]]
        ] = {}
        self._rows: list[SiteBrowserRow] = []
        self._shown: list[SiteBrowserRow] = []
        self._sort: tuple[int, bool] | None = None
        self._filling = False
        self._notes_site_id: UUID | None = None
        self.changed = False
        self.requested_route: tuple[str, str, str] | None = None

        layout = QVBoxLayout(self)
        self._stack = QStackedWidget(self)
        layout.addWidget(self._stack, 1)
        self._stack.addWidget(self._build_catalogue())
        self._stack.addWidget(self._build_empty_state())

        buttons = QDialogButtonBox(self)
        self.rename_button = buttons.addButton("Rename…", QDialogButtonBox.ButtonRole.ActionRole)
        self.rename_button.setToolTip("Give the selected site a name of your own.")
        self.rename_button.clicked.connect(self._rename_selected)
        self.reclassify_button = buttons.addButton(
            MARK_AS_TRANSITION_STATE_TEXT, QDialogButtonBox.ButtonRole.ActionRole
        )
        self.reclassify_button.setAccessibleName(MARK_AS_TRANSITION_STATE_TEXT)
        self.reclassify_button.clicked.connect(self._reclassify_selected)
        self.accept_button: QPushButton | None = None
        if select is None:
            self.close_button = buttons.addButton(QDialogButtonBox.StandardButton.Close)
            self.close_button.setDefault(True)
        else:
            self.close_button = buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
            self.accept_button = buttons.addButton(
                select.accept_label(0), QDialogButtonBox.ButtonRole.AcceptRole
            )
            self.accept_button.setDefault(True)
            buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        # No explicit minimum size: the layout sets it from what its widgets need, so
        # it follows the font in use and the dialog can never squeeze a control.
        line = self.fontMetrics().height()
        self.resize(
            max(_DEFAULT_SIZE[0], _DEFAULT_SIZE_LINES[0] * line),
            max(_DEFAULT_SIZE[1], _DEFAULT_SIZE_LINES[1] * line),
        )

        self._reload_rows()
        # Select mode starts from the request's accepted kinds and never stores them, so
        # the pinned sites it ticks are the ones it shows and browse preferences stay untouched.
        if select is None:
            self._filter = site_catalogue_filter(document, self._rows)
        else:
            self._filter = SiteCatalogueFilter(
                pinned_only=select.accepted_kinds != "transition_states",
                kind=select.accepted_kinds,
            )
        if select is not None:
            self._choose(preselected_sites(document, self._rows, select))
        # Only a filter the user changes is stored, so a visit that changes nothing saves
        # nothing; an edit is compared with the stored filter, not this visit's opening one.
        self._opening_filter = self._filter
        if site_id is not None and not any(
            row.site_id == site_id for row in self._filtered(self._filter)
        ):
            # Opened at a site the filters hide: show every site, so it is there.
            self._filter = self._filter.cleared()
        self._filter_edited = False
        self._show_filter(self._filter)
        self._apply_filters(select=site_id)

        # A relaxation that completes, resets or is removed while the catalogue is open
        # changes the sites; the catalogue follows, keeping the filters and selection.
        self._sites_state = stopping_sites_state(document)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(REFRESH_INTERVAL_MS)
        self._refresh_timer.timeout.connect(self.refresh_if_changed)

    # --- building -------------------------------------------------------------------

    def _build_catalogue(self) -> QWidget:
        page = QWidget(self)
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACING.lg)

        left = QVBoxLayout()
        left.setSpacing(form_spacing())
        filters = QHBoxLayout()
        filters.setSpacing(form_spacing())
        self.search_edit = QLineEdit(page)
        self.search_edit.setPlaceholderText("Search…")
        self.search_edit.setAccessibleName("Search sites")
        self.search_edit.setToolTip("Search the site names, Wyckoff labels and analysis names.")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(
            self.search_edit.fontMetrics().averageCharWidth() * _SEARCH_CHARACTERS
        )
        self.search_edit.textChanged.connect(self._on_filters_changed)
        filters.addWidget(self.search_edit, 1)
        self.kind_combo = self._labelled_combo(page, filters, "Kind")
        self._populate_kind_combo()
        self.charge_combo = self._labelled_combo(page, filters, "Charge")
        self.analysis_combo = self._labelled_combo(page, filters, "Analysis")
        left.addLayout(filters)

        counts = QHBoxLayout()
        counts.setSpacing(form_spacing())
        self.pinned_only_box = QCheckBox(PINNED_ONLY_TEXT, page)
        self.pinned_only_box.setToolTip("Show only the sites pinned to the Muon Sites summary.")
        self.pinned_only_box.toggled.connect(self._on_filters_changed)
        counts.addWidget(self.pinned_only_box)
        self.can_be_used_box = QCheckBox(CAN_BE_USED_HERE_TEXT, page)
        self.can_be_used_box.setChecked(True)
        self.can_be_used_box.setToolTip(
            "Show only the sites this page can use. Off: the others are greyed, with the "
            "reason in their tooltip."
        )
        self.can_be_used_box.toggled.connect(lambda _checked: self._apply_filters())
        self.can_be_used_box.setVisible(self._select is not None)
        counts.addWidget(self.can_be_used_box)
        counts.addStretch(1)
        self.count_label = QLabel(page)
        style_hint_text(self.count_label)
        counts.addWidget(self.count_label)
        self.clear_filters_button = QPushButton("Clear filters", page)
        self.clear_filters_button.setToolTip("Show every site.")
        self.clear_filters_button.clicked.connect(self._clear_filters)
        counts.addWidget(self.clear_filters_button)
        left.addLayout(counts)

        self.table = create_workflow_table(
            (self._select.verb, *SITE_CATALOGUE_COLUMNS)
            if self._select is not None
            else SITE_CATALOGUE_COLUMNS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            editable=True,
            default_resize_mode=QHeaderView.ResizeMode.ResizeToContents,
            stretch_last_section=False,
            accessible_name="Site Catalogue",
        )
        self.table.setParent(page)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(self._site_column, QHeaderView.ResizeMode.Stretch)
        # A long analysis name is shortened in its cell, whole in the tooltip, so the
        # table never scrolls sideways for it.
        header.setSectionResizeMode(self._analysis_column, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(
            self._analysis_column,
            self.table.fontMetrics().averageCharWidth() * _ANALYSIS_CHARACTERS,
        )
        if self._select is not None:
            # Space ticks the current row's site, whichever cell has the focus.
            self.table.installEventFilter(self)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(False)
        header.sectionClicked.connect(self._sort_by)
        self.table.itemSelectionChanged.connect(self._show_selected)
        self.table.itemChanged.connect(self._on_item_changed)
        left.addWidget(self.table, 1)
        row.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(form_spacing())
        self.survey = CellSurveyWidget(
            page, caption="The site in the host cell", viewer_name="Site Catalogue Structure"
        )
        self.hold_viewer(self.survey)
        # The viewer is built after the first paint, last in the Tab chain until reordered.
        self.survey.viewer_created.connect(lambda: set_screen_tab_order(self))
        right_width = _RIGHT_COLUMN_LINES * self.fontMetrics().height()
        self.survey.setMinimumWidth(right_width)
        right.addWidget(self.survey, 1)
        self.facts_area = controls_scroll_area(page)
        self.facts_area.setWidgetResizable(True)
        # The facts wrap or shorten to the panel's width: it scrolls only up and down.
        self.facts_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.facts_area.setMinimumWidth(right_width)
        self.facts_area.setMinimumHeight(_FACTS_MINIMUM_LINES * self.fontMetrics().height())
        self.facts_area.viewport().installEventFilter(self)
        facts = QWidget(self.facts_area)
        facts_layout = QVBoxLayout(facts)
        facts_layout.setContentsMargins(0, 0, 0, 0)
        facts_layout.setSpacing(form_spacing())
        self.site_title = QLabel(facts)
        style_section_title(self.site_title)
        self.site_title.setTextFormat(Qt.TextFormat.PlainText)
        self.site_title.setWordWrap(True)
        # A word longer than the panel is cut at its edge rather than widening the panel.
        self.site_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        facts_layout.addWidget(self.site_title)
        self.stale_label = QLabel(facts)
        style_warning_text(self.stale_label)
        self.stale_label.setWordWrap(True)
        self.stale_label.setTextFormat(Qt.TextFormat.PlainText)
        facts_layout.addWidget(self.stale_label)
        self.warning_label = QLabel(facts)
        style_warning_text(self.warning_label)
        self.warning_label.setWordWrap(True)
        self.warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.warning_label.hide()
        facts_layout.addWidget(self.warning_label)
        self.estimate_label = QLabel(UNRELAXED_SITE_NOTE, facts)
        style_hint_text(self.estimate_label)
        self.estimate_label.setWordWrap(True)
        self.estimate_label.setTextFormat(Qt.TextFormat.PlainText)
        self.estimate_label.hide()
        facts_layout.addWidget(self.estimate_label)
        self.fact_card = FactCard(accessible_name="Site Facts", parent=facts)
        facts_layout.addWidget(self.fact_card)
        used_in = QLabel("Used in", facts)
        style_hint_text(used_in)
        facts_layout.addWidget(used_in)
        self._links_layout = QVBoxLayout()
        self._links_layout.setSpacing(SPACING.xs)
        facts_layout.addLayout(self._links_layout)
        self.no_use_label = QLabel(NO_USE_TEXT, facts)
        self.no_use_label.setObjectName("cardBody")
        facts_layout.addWidget(self.no_use_label)
        self.link_buttons: list[QPushButton] = []
        notes_label = QLabel("Notes", facts)
        style_hint_text(notes_label)
        facts_layout.addWidget(notes_label)
        self.notes_edit = QPlainTextEdit(facts)
        self.notes_edit.setAccessibleName("Site notes")
        self.notes_edit.setPlaceholderText("Notes on this site")
        self.notes_edit.setTabChangesFocus(True)
        # Choosing sites changes nothing else, so the notes are only read there.
        self.notes_edit.setReadOnly(self._select is not None)
        self.notes_edit.setFixedHeight(self.notes_edit.fontMetrics().lineSpacing() * 5)
        self.notes_edit.textChanged.connect(self._on_notes_changed)
        notes_label.setBuddy(self.notes_edit)
        facts_layout.addWidget(self.notes_edit)
        facts_layout.addStretch(1)
        self.facts_area.setWidget(facts)
        right.addWidget(self.facts_area, 1)
        row.addLayout(right, 2)
        return page

    def _populate_kind_combo(self) -> None:
        """Populate ``Kind`` choices and grey out ineligible kinds in select mode."""

        accepted = self._select.accepted_kinds if self._select is not None else "all"
        with QSignalBlocker(self.kind_combo):
            self.kind_combo.clear()
            model = self.kind_combo.model()
            for value, text in _KIND_CHOICES:
                self.kind_combo.addItem(text, value)
                index = self.kind_combo.count() - 1
                disabled_reason = ""
                if accepted == "stopping_sites" and value == "transition_states":
                    disabled_reason = TRANSITION_STATE_NOT_ACCEPTED_REASON
                elif accepted == "transition_states" and value == "stopping_sites":
                    disabled_reason = STOPPING_SITE_NOT_ACCEPTED_REASON
                tooltip = disabled_reason or text
                self.kind_combo.setItemData(index, tooltip, Qt.ItemDataRole.ToolTipRole)
                if isinstance(model, QStandardItemModel):
                    item = model.item(index)
                    if item is not None:
                        item.setEnabled(not disabled_reason)
                        item.setToolTip(tooltip)
        self.kind_combo.setToolTip(self.kind_combo.currentText())

    def _labelled_combo(self, parent: QWidget, layout: QHBoxLayout, caption: str) -> QComboBox:
        label = QLabel(caption, parent)
        combo = ElidingComboBox(parent)
        combo.setAccessibleName(caption)
        # A long entry is shortened, not let widen the filter bar; the tooltip has it whole.
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(_COMBO_CHARACTERS)
        combo.currentTextChanged.connect(combo.setToolTip)
        label.setBuddy(combo)
        combo.currentIndexChanged.connect(self._on_filters_changed)
        layout.addWidget(label)
        layout.addWidget(combo)
        return combo

    def _build_empty_state(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        self.empty_label = make_empty_state_label(EMPTY_TEXT, parent=page)
        layout.addWidget(self.empty_label)
        self.go_to_muon_sites_button = QPushButton(GO_TO_MUON_SITES_TEXT, page)
        self.go_to_muon_sites_button.setObjectName("overviewActionButton")
        self.go_to_muon_sites_button.clicked.connect(
            lambda: self._request_route(MUON_SITES_ROUTE, "", "")
        )
        layout.addWidget(self.go_to_muon_sites_button, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)
        return page

    # --- rows -----------------------------------------------------------------------

    def rows(self) -> list[SiteBrowserRow]:
        """Every site listed, shown or not, in the catalogue's order."""

        return list(self._rows)

    def shown_rows(self) -> list[SiteBrowserRow]:
        """The sites the table shows, top to bottom."""

        return list(self._shown)

    def selected_row(self) -> SiteBrowserRow | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        return self._shown[index] if 0 <= index < len(self._shown) else None

    def select_site(self, site_id: UUID) -> bool:
        """Select the shown site ``site_id``; ``False`` when it is not shown."""

        for index, row in enumerate(self._shown):
            if row.site_id == site_id:
                self.table.selectRow(index)
                self.table.scrollToItem(self.table.item(index, _SITE_COLUMN))
                return True
        return False

    def current_filter(self) -> SiteCatalogueFilter:
        return self._filter

    @property
    def _site_column(self) -> int:
        return _SITE_COLUMN + self._offset

    @property
    def _analysis_column(self) -> int:
        return _ANALYSIS_COLUMN + self._offset

    def selection_reason(self, row: SiteBrowserRow) -> str:
        """In select mode, why the calling page cannot use ``row``'s site; ``""`` when it can."""

        if self._select is None:
            return ""
        return site_selection_reason(self._document, row, self._select)

    def chosen_sites(self) -> list[UUID]:
        """The sites ticked in select mode, in the catalogue's order."""

        chosen = set(self._chosen)
        return [row.site_id for row in self._rows if row.site_id in chosen]

    def _source_key(self, site_id: UUID) -> str:
        record = self._document.stopping_sites.get(site_id) if self._document is not None else None
        return record.source_key if record is not None else ""

    def _choose(self, site_ids: Sequence[UUID]) -> None:
        """Make ``site_ids`` the ticked sites.

        Each keeps the source it named when it was ticked; a newly ticked site
        takes the one its record names now.
        """

        self._chosen = list(site_ids)
        self._chosen_sources = {
            site_id: self._chosen_sources.get(site_id) or self._source_key(site_id)
            for site_id in self._chosen
        }

    def _choice_is_valid(self, site_id: UUID, rows: dict[UUID, SiteBrowserRow]) -> bool:
        """Whether ticked ``site_id`` can still be used, for the source it was ticked for."""

        return (
            site_id in rows
            and not self.selection_reason(rows[site_id])
            and self._source_key(site_id) == self._chosen_sources.get(site_id)
        )

    def _keep_valid_choices(self) -> None:
        """Untick a site the reload made unusable, or whose record now names another source.

        The page is given the source the user ticked, never a different one.
        """

        rows = {row.site_id: row for row in self._rows}
        self._choose([site_id for site_id in self._chosen if self._choice_is_valid(site_id, rows)])

    def chosen_keys(self) -> list[str]:
        """The source keys of the sites ticked in select mode, each once.

        Read against the project as it is now: a ticked site that can no
        longer be used, or whose record names another source than the one
        ticked, gives none.
        """

        rows = {row.site_id: row for row in self._rows}
        return chosen_source_keys(
            self._document,
            [site_id for site_id in self.chosen_sites() if self._choice_is_valid(site_id, rows)],
        )

    def set_chosen(self, site_id: UUID, chosen: bool) -> None:
        """Tick or untick ``site_id`` in select mode; a site the page cannot use stays unticked.

        With ``one``, ticking a site unticks the others.
        """

        if self._select is None:
            return
        row = next((item for item in self._rows if item.site_id == site_id), None)
        if row is None or (chosen and self.selection_reason(row)):
            return
        if chosen and not self._select.many:
            self._choose([site_id])
        elif chosen and site_id not in self._chosen:
            self._choose([*self._chosen, site_id])
        elif not chosen:
            self._choose([item for item in self._chosen if item != site_id])
        self._refresh_checks()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        # Only a shown catalogue follows the sites.
        self._refresh_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        self._refresh_timer.stop()
        super().hideEvent(event)

    def refresh_if_changed(self) -> bool:
        """Reload the rows when a site record changed since they were read; ``True`` if so.

        Nothing reloads while a name is being edited in the table.
        """

        state = stopping_sites_state(self._document)
        if state == self._sites_state:
            return False
        if self.table.state() == QAbstractItemView.State.EditingState:
            return False
        self._sites_state = state
        selected = self.selected_row()
        had_rows = bool(self._rows)
        self._relaxed_with_cache.clear()
        self._ts_provenance_cache.clear()
        if self._select is not None:
            self._select.refresh_reason()
        self._reload_rows()
        if self._select is not None:
            self._keep_valid_choices()
        if not had_rows and self._rows and not self._filter_edited and self._select is None:
            # The first sites: the stored filters were never read against any. Select
            # mode keeps its default filters, so a saved search never hides a site there.
            self._filter = site_catalogue_filter(self._document, self._rows)
            self._opening_filter = self._filter
        # A charge state or analysis whose last site went shows "All", and filters as it.
        fitted = self._filter.fitted_to(self._rows)
        if self._select is not None and self._filter.kind == self._select.accepted_kinds:
            fitted = SiteCatalogueFilter(
                search=fitted.search,
                charge_state=fitted.charge_state,
                analysis=fitted.analysis,
                pinned_only=fitted.pinned_only,
                kind=self._select.accepted_kinds,
            )
        self._filter = fitted
        self._show_filter(self._filter)
        self._apply_filters(select=selected.site_id if selected is not None else None)
        return True

    def _reload_rows(self) -> None:
        self._rows = site_browser_rows(self._document)
        self._stack.setCurrentIndex(0 if self._rows else 1)
        browse_has_rows = bool(self._rows) and self._select is None
        self.rename_button.setVisible(browse_has_rows)
        self.reclassify_button.setVisible(browse_has_rows)
        charges, analyses = site_catalogue_choices(self._rows)
        for combo, choices in ((self.charge_combo, charges), (self.analysis_combo, analyses)):
            current = combo.currentData()
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItem("All", "")
                for value, text in choices:
                    combo.addItem(text, value)
                    combo.setItemData(combo.count() - 1, text, Qt.ItemDataRole.ToolTipRole)
                index = combo.findData(current) if current is not None else 0
                combo.setCurrentIndex(max(index, 0))
            combo.setToolTip(combo.currentText())

    def _any_pinned(self) -> bool:
        return any(row.pinned for row in self._rows)

    def _filtered(self, site_filter: SiteCatalogueFilter) -> list[SiteBrowserRow]:
        any_pinned = self._any_pinned()
        usable_only = self._select is not None and self.can_be_used_box.isChecked()
        return [
            row
            for row in self._rows
            if site_filter.matches(row, any_pinned=any_pinned)
            and not (usable_only and self.selection_reason(row))
        ]

    # --- filters --------------------------------------------------------------------

    def _sync_pinned_only_box(self, site_filter: SiteCatalogueFilter) -> None:
        any_pinned = self._any_pinned()
        is_ts_only = site_filter.kind == "transition_states"
        enabled = any_pinned and not is_ts_only
        with QSignalBlocker(self.pinned_only_box):
            self.pinned_only_box.setChecked(site_filter.pinned_only and enabled)
        self.pinned_only_box.setEnabled(enabled)
        if is_ts_only:
            self.pinned_only_box.setToolTip(TRANSITION_STATE_PINNED_TIP)
        elif any_pinned:
            self.pinned_only_box.setToolTip("Show only the sites pinned to the Muon Sites summary.")
        else:
            self.pinned_only_box.setToolTip(NOTHING_PINNED_TIP)

    def _show_filter(self, site_filter: SiteCatalogueFilter) -> None:
        """Put ``site_filter`` in the controls without announcing it."""

        with (
            QSignalBlocker(self.search_edit),
            QSignalBlocker(self.kind_combo),
            QSignalBlocker(self.charge_combo),
            QSignalBlocker(self.analysis_combo),
        ):
            self.search_edit.setText(site_filter.search)
            self.kind_combo.setCurrentIndex(max(self.kind_combo.findData(site_filter.kind), 0))
            self.charge_combo.setCurrentIndex(
                max(self.charge_combo.findData(site_filter.charge_state), 0)
            )
            self.analysis_combo.setCurrentIndex(
                max(self.analysis_combo.findData(site_filter.analysis), 0)
            )
        for combo in (self.kind_combo, self.charge_combo, self.analysis_combo):
            combo.setToolTip(combo.currentText())
        self._sync_pinned_only_box(site_filter)

    def _on_filters_changed(self, *_args: object) -> None:
        pinned_only = (
            self.pinned_only_box.isChecked()
            if self.pinned_only_box.isEnabled()
            else self._filter.pinned_only
        )
        raw_kind = str(self.kind_combo.currentData() or "all")
        kind: SiteCatalogueKind = (
            raw_kind if raw_kind in ("all", "stopping_sites", "transition_states") else "all"
        )  # type: ignore[assignment]
        self._filter = SiteCatalogueFilter(
            search=self.search_edit.text(),
            charge_state=str(self.charge_combo.currentData() or ""),
            analysis=str(self.analysis_combo.currentData() or ""),
            pinned_only=pinned_only,
            kind=kind,
        )
        self._sync_pinned_only_box(self._filter)
        self._filter_edited = True
        self._apply_filters()

    def _filter_is_active(self) -> bool:
        site_filter = self._filter
        return bool(
            site_filter.search.strip()
            or site_filter.kind != "all"
            or site_filter.charge_state
            or site_filter.analysis
            or (
                site_filter.kind != "transition_states"
                and site_filter.pinned_only
                and self._any_pinned()
            )
            or (self._select is not None and self.can_be_used_box.isChecked())
        )

    def _clear_filters(self) -> None:
        self._filter = self._filter.cleared()
        self._filter_edited = True
        self._show_filter(self._filter)
        with QSignalBlocker(self.can_be_used_box):
            self.can_be_used_box.setChecked(False)
        self._apply_filters()

    def _apply_filters(self, *, select: UUID | None = None) -> None:
        selected = self.selected_row()
        keep = select if select is not None else (selected.site_id if selected else None)
        shown = self._filtered(self._filter)
        if self._sort is not None:
            column, descending = self._sort
            shown.sort(key=lambda row: site_catalogue_sort_key(row, column), reverse=descending)
        self._shown = shown
        self._fill_table()
        self._refresh_accept_button()
        self.count_label.setText(site_catalogue_count_text(len(shown), len(self._rows)))
        self.clear_filters_button.setEnabled(self._filter_is_active())
        self.survey.set_survey(
            active_host_structure(self._document), site_catalogue_survey_layer(shown)
        )
        if not (keep is not None and self.select_site(keep)) and shown:
            self.table.selectRow(0)
        self._show_selected()

    def _fill_table(self) -> None:
        self._filling = True
        try:
            with QSignalBlocker(self.table):
                self.table.clearSelection()
                self.table.setRowCount(len(self._shown))
                for index, row in enumerate(self._shown):
                    reason = self.selection_reason(row)
                    if self._select is not None:
                        self.table.setItem(index, 0, self._check_item(row, reason))
                    for column, text in enumerate(_cell_texts(row)):
                        item = QTableWidgetItem(text)
                        item.setData(_SITE_ID_ROLE, row.site_id)
                        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                        if column == _SITE_COLUMN and self._select is None:
                            flags |= Qt.ItemFlag.ItemIsEditable
                        item.setFlags(flags)
                        tips = [text] if column == _ANALYSIS_COLUMN else []
                        if reason:
                            item.setForeground(muted_text_brush())
                            tips.append(reason)
                        elif row.stale_reason:
                            item.setForeground(muted_text_brush())
                            tips.append(f"Stale: {row.stale_reason}")
                        if row.warning_text:
                            tips.append(row.warning_text)
                        if tips:
                            item.setToolTip("\n".join(tips))
                        self.table.setItem(index, column + self._offset, item)
        finally:
            self._filling = False
        self._fit_table_width()

    def _check_item(self, row: SiteBrowserRow, reason: str) -> QTableWidgetItem:
        """The select-mode check box of ``row``: greyed, with the reason, when it cannot be chosen."""

        item = QTableWidgetItem("")
        item.setData(_SITE_ID_ROLE, row.site_id)
        item.setCheckState(
            Qt.CheckState.Checked if row.site_id in self._chosen else Qt.CheckState.Unchecked
        )
        if reason:
            # Selectable, so the row still shows its facts, but not enabled: never ticked.
            item.setFlags(Qt.ItemFlag.ItemIsSelectable)
            item.setToolTip(reason)
        else:
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
        item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{self._select.verb} {row.name}")
        return item

    def _refresh_checks(self) -> None:
        self._filling = True
        try:
            with QSignalBlocker(self.table):
                for index, row in enumerate(self._shown):
                    item = self.table.item(index, 0)
                    if item is not None:
                        item.setCheckState(
                            Qt.CheckState.Checked
                            if row.site_id in self._chosen
                            else Qt.CheckState.Unchecked
                        )
        finally:
            self._filling = False
        self._refresh_accept_button()

    def _refresh_accept_button(self) -> None:
        if self._select is None or self.accept_button is None:
            return
        count = len(self.chosen_keys())
        self.accept_button.setText(self._select.accept_label(count))
        self.accept_button.setEnabled(count > 0)

    def _fit_table_width(self) -> None:
        """Keep the table wide enough for every column, the Site column shortened.

        The table then never scrolls sideways, however small the dialog.
        """

        site = self.table.fontMetrics().averageCharWidth() * _SITE_CHARACTERS
        site = max(site, self.table.horizontalHeader().minimumSectionSize())
        self.table.setMinimumWidth(
            table_natural_width(self.table, shortened={self._site_column: site})
        )

    def _sort_by(self, column: int) -> None:
        column -= self._offset
        if column < 0:
            # The check-box column does not sort.
            return
        descending = self._sort is not None and self._sort == (column, False)
        self._sort = (column, descending)
        header = self.table.horizontalHeader()
        header.setSortIndicatorShown(True)
        header.setSortIndicator(
            column + self._offset,
            Qt.SortOrder.DescendingOrder if descending else Qt.SortOrder.AscendingOrder,
        )
        self._apply_filters()

    # --- the selected site ----------------------------------------------------------

    def _sync_reclassify_button(self, row: SiteBrowserRow | None) -> None:
        _target, label, enabled, tooltip = _reclassification_state(self._document, row)
        self.reclassify_button.setText(label)
        self.reclassify_button.setAccessibleName(label)
        self.reclassify_button.setEnabled(enabled and self._select is None)
        self.reclassify_button.setToolTip(tooltip)

    def _show_selected(self) -> None:
        row = self.selected_row()
        index = self._shown.index(row) if row is not None else None
        self.survey.highlight_marker(index)
        self.rename_button.setEnabled(row is not None)
        self._sync_reclassify_button(row)
        self.notes_edit.setEnabled(row is not None)
        for button in self.link_buttons:
            # Out of the panel at once: a deferred delete of a button made before a
            # modal loop started waits until that loop ends.
            self._links_layout.removeWidget(button)
            button.hide()
            button.setParent(None)
            button.deleteLater()
        self.link_buttons = []
        if row is None:
            self.site_title.setText("")
            self.stale_label.hide()
            self.warning_label.hide()
            self.estimate_label.hide()
            self.fact_card.set_message(NO_SITE_SHOWN_TEXT)
            self.no_use_label.hide()
            with QSignalBlocker(self.notes_edit):
                self.notes_edit.setPlainText("")
            self._notes_site_id = None
            set_screen_tab_order(self)
            return
        self.site_title.setText(row.name)
        self.stale_label.setText(
            f"This site is stale. {row.stale_reason}" if row.stale_reason else ""
        )
        self.stale_label.setVisible(bool(row.stale_reason))
        self.warning_label.setText(row.warning_text)
        self.warning_label.setVisible(bool(row.warning_text))
        is_uep = row.origin_kind == STOPPING_SITE_UEP_ORIGIN
        is_ts = row.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        self.estimate_label.setVisible(is_uep)
        record = self._document.stopping_sites.get(row.site_id)
        groups = [list(group) for group in row.facts]
        if is_ts and record is not None:
            provenance = self._ts_provenance_cache.get(row.site_id)
            if provenance is None:
                provenance = _transition_state_provenance_facts(self._document, record)
                self._ts_provenance_cache[row.site_id] = provenance
            identity_facts, hessian_facts = provenance
            groups[0] = list(identity_facts)
            groups.insert(1, list(hessian_facts))
            if record.grouping.get("ts_stage") == "relaxed":
                relaxed_with = self._relaxed_with_cache.get(row.site_id)
                if relaxed_with is None:
                    relaxed_with = self._relaxed_with(row)
                    self._relaxed_with_cache[row.site_id] = relaxed_with
                groups.insert(3, [("Relaxed with", relaxed_with)])
        else:
            if groups:
                groups[0] = [("Kind", "Stopping site"), *groups[0]]
            else:
                groups.append([("Kind", "Stopping site")])
            if not is_uep:
                relaxed_with = self._relaxed_with_cache.get(row.site_id)
                if relaxed_with is None:
                    relaxed_with = self._relaxed_with(row)
                    self._relaxed_with_cache[row.site_id] = relaxed_with
                groups.insert(2, [("Relaxed with", relaxed_with)])
        self.fact_card.set_groups(groups)
        for use in row.uses:
            text = site_use_link_text(use)
            button = QPushButton(self.facts_area.widget())
            button.setProperty(_LINK_TEXT_PROPERTY, text)
            button.setAccessibleName(text)
            button.setObjectName("overviewActionButton")
            button.setToolTip("Close the catalogue and open this row on its page.")
            # Choosing sites opens no other page.
            button.setEnabled(self._select is None)
            button.clicked.connect(
                lambda _checked=False, use=use: self._request_route(
                    use.route, use.row_key, use.label
                )
            )
            self._links_layout.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
            self.link_buttons.append(button)
        self._fit_link_texts()
        self.no_use_label.setVisible(not row.uses)
        record = self._document.stopping_sites.get(row.site_id)
        notes = record.notes if record is not None else ""
        if self._notes_site_id != row.site_id or self.notes_edit.toPlainText() != notes:
            # The same site's unchanged notes are left alone, keeping an edit's caret and undo.
            with QSignalBlocker(self.notes_edit):
                self.notes_edit.setPlainText(notes)
        self._notes_site_id = row.site_id
        set_screen_tab_order(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API.
        if watched is self.facts_area.viewport() and event.type() == QEvent.Type.Resize:
            self._fit_link_texts()
        if (
            watched is self.table
            and self._select is not None
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Space
            and self.table.state() != QAbstractItemView.State.EditingState
        ):
            row = self.selected_row()
            if row is not None:
                self.set_chosen(row.site_id, row.site_id not in self._chosen)
            return True
        return super().eventFilter(watched, event)

    def _fit_link_texts(self) -> None:
        """Shorten each ``Used in`` link to the facts panel's width, whole in its tooltip."""

        width = self.facts_area.viewport().width()
        for button in self.link_buttons:
            text = str(button.property(_LINK_TEXT_PROPERTY) or "")
            metrics = button.fontMetrics()
            shown = button.text().replace("&&", "&")
            chrome = button.sizeHint().width() - metrics.horizontalAdvance(shown)
            fitted = metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, max(width - chrome, 0))
            # A literal "&" in a row's label is not a mnemonic.
            button.setText(fitted.replace("&", "&&"))
            button.setToolTip(
                text if fitted != text else "Close the catalogue and open this row on its page."
            )

    def _on_notes_changed(self) -> None:
        row = self.selected_row()
        if row is not None and set_site_notes(
            self._document, row.site_id, self.notes_edit.toPlainText()
        ):
            self.changed = True

    # --- renaming -------------------------------------------------------------------

    def _rename_selected(self) -> None:
        row = self.selected_row()
        if row is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "Rename site",
            "Name (leave empty for the default name):",
            QLineEdit.EchoMode.Normal,
            row.name,
        )
        if accepted:
            self.rename(row.site_id, name)

    def rename(self, site_id: UUID, name: str) -> None:
        """Rename site ``site_id``; an empty name restores its default name."""

        if rename_stopping_site(self._document, site_id, name):
            self.changed = True
        self._relaxed_with_cache.pop(site_id, None)
        self._ts_provenance_cache.pop(site_id, None)
        self._sites_state = stopping_sites_state(self._document)
        self._reload_rows()
        self._apply_filters(select=site_id)

    # --- reclassifying --------------------------------------------------------------

    def _reclassify_selected(self) -> None:
        row = self.selected_row()
        if row is None or self._select is not None:
            return
        target_kind, label, enabled, _tooltip = _reclassification_state(self._document, row)
        if not enabled or target_kind is None:
            return
        record = self._document.stopping_sites.get(row.site_id)
        if record is None:
            return
        noun = (
            "a transition state" if target_kind == SITE_KIND_TRANSITION_STATE else "a stopping site"
        )
        detail = _reclassification_impact_detail(self._document, record, target_kind)
        if not workflow_table_utils.confirm_destructive(
            self,
            label,
            f"Mark '{row.name}' as {noun}?",
            detail,
            accept_label=label,
        ):
            return
        run_guarded_action(
            f"reclassifying '{row.name}'",
            self.reclassify,
            row.site_id,
            target_kind,
            parent=self,
        )

    def reclassify(self, site_id: UUID, target_kind: SiteKind) -> bool:
        """Reclassify site ``site_id`` to ``target_kind`` and refresh the catalogue and survey."""

        outcome = set_stopping_site_kind(self._document, site_id, target_kind)
        if outcome.changed:
            self.changed = True
        self._relaxed_with_cache.clear()
        self._ts_provenance_cache.clear()
        self._sites_state = stopping_sites_state(self._document)
        self._reload_rows()
        self._filter = self._filter.fitted_to(self._rows)
        self._show_filter(self._filter)
        self._apply_filters(select=site_id)
        return outcome.changed

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        site_id = item.data(_SITE_ID_ROLE)
        if not isinstance(site_id, UUID):
            return
        if self._select is not None and item.column() == 0:
            self.set_chosen(site_id, item.checkState() == Qt.CheckState.Checked)
        elif self._select is None and item.column() == _SITE_COLUMN:
            self.rename(site_id, item.text())

    # --- leaving --------------------------------------------------------------------

    def _request_route(self, route: str, row_key: str, label: str) -> None:
        self.requested_route = (route, row_key, label)
        self.accept()

    def done(self, result: int) -> None:  # noqa: D401 - Qt API override.
        """Store the filters, then finish."""

        self._refresh_timer.stop()
        if (
            self._select is None
            and self._filter_edited
            and self._filter != self._opening_filter
            and store_site_catalogue_filter(self._document, self._filter)
        ):
            self.changed = True
        super().done(result)


def choose_sites(
    document: ProjectDocument,
    request: SiteSelectionRequest,
    *,
    relaxed_with: Callable[[SiteBrowserRow], str] | None = None,
    parent: QWidget | None = None,
) -> SiteChoice:
    """Open the Site catalogue in select mode for ``request`` and return what was chosen.

    Kept as a module-level function so tests replace it instead of driving a
    modal dialog; callers look it up on the module at call time.
    """

    dialog = MuonSitesDialog(document, relaxed_with=relaxed_with, select=request, parent=parent)
    try:
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        route = dialog.requested_route
        keys = tuple(dialog.chosen_keys()) if accepted and route is None else ()
    finally:
        dialog.deleteLater()
    return SiteChoice(keys, route[0] if route is not None else "")


class SiteCatalogueController(QObject):
    """Open the Site catalogue, save what it changed and open the page a link asks for.

    ``open_action`` is ``View > Site catalogue…`` (Ctrl+L), enabled while a
    project is open. ``context`` gives the open project, saves it, reports in
    the status bar and finds a relaxation's files. ``show_page`` opens a
    navigator route, and the page ``pages.widget_for`` returns for it selects
    a link's row (``select_rows_for_keys``). ``on_changed``, when given, runs
    after saving whenever the dialog reports changes so open pages refresh at
    once.
    """

    def __init__(
        self,
        window: QWidget,
        context: WorkflowControllerContext,
        show_page: Callable[[str], bool],
        pages: PageRegistry,
        *,
        on_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._context = context
        self._show_page = show_page
        self._pages = pages
        self._on_changed = on_changed
        self.open_action = QAction("&Site catalogue…", window)
        self.open_action.setShortcut(OPEN_SHORTCUT)
        self.open_action.setToolTip("Browse every muon site of the project.")
        self.open_action.setEnabled(False)
        self.open_action.triggered.connect(lambda: self.open())

    def set_project_open(self, project_open: bool) -> None:
        self.open_action.setEnabled(project_open)

    def open(self, site_id: object = None) -> None:
        """Open the catalogue, at ``site_id`` when it is a site's id."""

        run_guarded_action("opening the Site catalogue", self._open, site_id, parent=self._window)

    def _open(self, site_id: object) -> None:
        document = self._context.document()
        if document is None:
            return
        dialog = MuonSitesDialog(
            document,
            site_id=site_id if isinstance(site_id, UUID) else None,
            relaxed_with=lambda row: site_relaxed_with_text(
                document, row, self._context.job_output_directory
            ),
            parent=self._window,
        )
        try:
            dialog.exec()
            changed, requested = dialog.changed, dialog.requested_route
        finally:
            dialog.deleteLater()
        if changed:
            self._context.persist_ui_state(
                failure_message="The Site catalogue's changes were not saved"
            )
            if self._on_changed is not None:
                self._on_changed()
        if requested is not None:
            self.open_route(*requested)

    def open_route(self, route: str, row_key: str, label: str) -> None:
        """Open ``route``'s page, with the row ``row_key`` selected when it has one."""

        if not self._show_page(route) or not row_key:
            return
        select: Callable[[Sequence[object]], bool] | None = getattr(
            self._pages.widget_for(route), "select_rows_for_keys", None
        )
        if select is None or not select([row_key]):
            self._context.status_message(f"{label or 'The site'} has no row on this page now")


__all__ = [
    "CAN_BE_USED_HERE_TEXT",
    "EMPTY_TEXT",
    "GO_TO_MUON_SITES_TEXT",
    "MARK_AS_STOPPING_SITE_TEXT",
    "MARK_AS_TRANSITION_STATE_TEXT",
    "MuonSitesDialog",
    "OPEN_SHORTCUT",
    "SITE_CATALOGUE_TITLE",
    "SiteCatalogueController",
    "SiteChoice",
    "TRANSITION_STATE_PINNED_TIP",
    "choose_sites",
]
