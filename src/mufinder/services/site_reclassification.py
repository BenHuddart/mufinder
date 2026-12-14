"""Reclassifying a catalogued site between stopping sites and transition states.

What a site offers (:func:`site_reclassification_offer`) and what the confirmation
says it changes (:func:`site_reclassification_impact`), worded once for every page
that offers it: the Site catalogue and the Energy Barriers ``Choose transition
state`` window. The change itself is :func:`~mufinder.services.stopping_sites.set_stopping_site_kind`,
and its dry run :func:`~mufinder.services.stopping_sites.preview_stopping_site_kind_change`.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    SITE_KIND_TRANSITION_STATE,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    SiteKind,
)
from mufinder.domain.text import plural
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import energy_barrier_mutable_source_lists
from mufinder.services.stopping_sites import (
    SiteKindChangePreview,
    preview_stopping_site_kind_change,
    stopping_site_by_key,
)

#: The Site catalogue's button, and its confirmation's, for a stopping site.
MARK_AS_TRANSITION_STATE_TEXT = "Mark as transition state"
#: The same for a transition state.
MARK_AS_STOPPING_SITE_TEXT = "Mark as stopping site"
#: Why a transition state that has not been relaxed cannot be marked as a stopping site.
RELAX_BEFORE_MARKING_TEXT = "Relax this transition state before marking it as a stopping site."
#: Why a stale record cannot be reclassified.
STALE_SITE_REFUSAL_TEXT = "Stale site records cannot be reclassified."

#: The page each downstream row of a preview is on, by its prefix.
_ROW_PAGES = {
    "hyperfine_coupling": "Hyperfine Coupling",
    "magnetic_fields": "Magnetic Fields",
    "energy_barriers": "Energy Barriers",
    "energy_barriers_saddle": "Energy Barriers",
}


@dataclass(frozen=True, slots=True)
class SiteReclassificationOffer:
    """Whether a catalogued site can be reclassified now, and to what.

    ``target_kind`` is the kind it would become, ``None`` when it cannot change;
    ``label`` names the action (:data:`MARK_AS_TRANSITION_STATE_TEXT` or
    :data:`MARK_AS_STOPPING_SITE_TEXT`); ``tooltip`` says what it does, or why it
    cannot be done. ``preview`` is the dry run, when one was made.
    """

    target_kind: SiteKind | None
    label: str
    enabled: bool
    tooltip: str
    preview: SiteKindChangePreview | None = None


def site_reclassification_offer(
    document: ProjectDocument, site_id: UUID | None
) -> SiteReclassificationOffer:
    """What reclassifying the Site catalogue's record ``site_id`` offers now.

    A stopping site offers to become a transition state and a transition state a
    stopping site; a stale record, a UEP minimum or an unrelaxed transition state
    cannot change, and the tooltip says why.
    """

    record = document.stopping_sites.get(site_id) if site_id is not None else None
    if record is None:
        return SiteReclassificationOffer(None, MARK_AS_TRANSITION_STATE_TEXT, False, "")
    is_ts = record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
    label = MARK_AS_STOPPING_SITE_TEXT if is_ts else MARK_AS_TRANSITION_STATE_TEXT
    target_kind: SiteKind = SITE_KIND_STOPPING_SITE if is_ts else SITE_KIND_TRANSITION_STATE
    if record.stale_reason:
        return SiteReclassificationOffer(None, label, False, STALE_SITE_REFUSAL_TEXT)
    preview = preview_stopping_site_kind_change(document, record.id, target_kind)
    if not preview.can_change:
        if is_ts and record.grouping.get("ts_stage") != "relaxed":
            reason = RELAX_BEFORE_MARKING_TEXT
        else:
            reason = preview.reason or "This site cannot be reclassified."
        return SiteReclassificationOffer(None, label, False, reason, preview)
    tooltip = (
        "Reclassify this transition state as an equilibrium stopping site."
        if is_ts
        else "Reclassify this stopping site as a transition state."
    )
    return SiteReclassificationOffer(target_kind, label, True, tooltip, preview)


@dataclass(frozen=True, slots=True)
class SiteReclassificationImpact:
    """What a confirmation says reclassifying a site changes.

    ``detail`` is the box's text, in sentences; ``names`` lists what it changes by
    name, one per line, for the box's details.
    """

    detail: str
    names: str


def _quoted(names: tuple[str, ...] | list[str]) -> str:
    return ", ".join(f"'{name}'" for name in names)


def _hop_names(document: ProjectDocument, keys: tuple[str, ...]) -> dict[str, str]:
    """The Energy Barriers hops ``keys`` as the page names them, else by their stored labels."""

    if not keys:
        return {}
    names = energy_barrier_hop_names(document)
    labels: dict[str, str] = {}
    for sources in energy_barrier_mutable_source_lists(document):
        for source in sources:
            if isinstance(source, dict):
                key = str(source.get("key", "")).strip()
                labels.setdefault(key, str(source.get("label", "")).strip())
    return {key: names.get(key) or labels.get(key) or "Unnamed hop" for key in keys}


def _row_names(document: ProjectDocument, preview: SiteKindChangePreview) -> list[str]:
    """Each unsubmitted downstream row the change marks stale, as its page names it."""

    record = document.stopping_sites.get(preview.site_id)
    hop_names = _hop_names(
        document,
        tuple(
            row.partition(":")[2]
            for row in preview.affected_unsubmitted_rows
            if row.startswith("energy_barriers")
        ),
    )
    lines: list[str] = []
    for row in preview.affected_unsubmitted_rows:
        prefix, _, key = row.partition(":")
        page = _ROW_PAGES.get(prefix, prefix)
        if prefix.startswith("energy_barriers"):
            name = hop_names.get(key, key)
        elif prefix == "magnetic_fields":
            field_row = next(
                (r for r in document.magnetic_field_rows.values() if str(r.id) == key), None
            )
            name = (field_row.label.strip() if field_row is not None else "") or "Unnamed row"
        else:
            site = stopping_site_by_key(document, key)
            name = (site or record).name if (site or record) is not None else key
        lines.append(f"{page}: '{name}'")
    return lines


def site_reclassification_impact(
    document: ProjectDocument,
    preview: SiteKindChangePreview,
    *,
    shown_hop_key: str = "",
) -> SiteReclassificationImpact:
    """Word what ``preview`` says reclassifying its site changes, for the confirmation.

    The detail names the analysis workspaces the site leaves, the groupings cleared
    with their sibling sites, the pinned summaries cleared and counts the
    downstream rows marked stale; ``names`` lists the sibling sites, the rows (hops
    by their names) and the Energy Barriers hops that read stale. With
    ``shown_hop_key``, the hop a window shows, the detail says when that hop
    itself goes stale.
    """

    parts = ["Its custom name and notes are kept."]
    names: list[str] = []
    hop_names = _hop_names(
        document, tuple(key for key in (*preview.stale_hop_keys, shown_hop_key) if key)
    )
    if preview.target_kind == SITE_KIND_TRANSITION_STATE:
        workspaces = preview.detached_workspace_names
        grouped = preview.cleared_grouped_workspace_names
        pins = tuple(
            dict.fromkeys(muon_charge_state_label(charge) for charge in preview.cleared_pin_charges)
        )
        clauses: list[str] = []
        if workspaces:
            clauses.append(
                f"detaches the site from {plural(len(workspaces), 'analysis workspace')} "
                f"({_quoted(workspaces)})"
            )
        if grouped:
            clauses.append(
                f"clears the entire {'grouping' if len(grouped) == 1 else 'groupings'} "
                f"(including sibling sites) in {_quoted(grouped)}"
            )
        if pins:
            clauses.append(f"clears the pinned Muon Sites summary for the {' and '.join(pins)}")
        if clauses:
            joined = (
                clauses[0]
                if len(clauses) == 1
                else f"{', '.join(clauses[:-1])}{',' if len(clauses) > 2 else ''} and {clauses[-1]}"
            )
            parts.append(f"This {joined}.")
        siblings = preview.sibling_site_names
        if siblings:
            parts.append(
                f"{plural(len(siblings), 'sibling site loses', 'sibling sites lose')} "
                "the grouping; custom names and notes are kept."
            )
            names.append(f"Sibling sites: {_quoted(siblings)}")
        affected = len(preview.affected_unsubmitted_rows)
        if affected:
            parts.append(
                f"{plural(affected, 'unsubmitted downstream row')} using this site as an "
                "equilibrium stopping site will be marked stale; completed results are kept."
            )
        else:
            parts.append("Completed downstream results are kept.")
        stale_hop_reason = "a hop needs a stopping site at each end"
    else:
        affected = len(preview.affected_unsubmitted_rows)
        if affected:
            parts.append(
                f"{plural(affected, 'unsubmitted Energy Barriers saddle link')} to this "
                "site will be marked stale; completed NEB results are kept."
            )
        else:
            parts.append("It will move to the stopping-site pool as an ungrouped relaxation.")
        stale_hop_reason = "a hop's saddle must be a transition state"
    names.extend(f"Marked stale: {line}" for line in _row_names(document, preview))
    if preview.stale_hop_keys:
        names.append(
            "Hops that read stale: "
            + _quoted([hop_names.get(key, key) for key in preview.stale_hop_keys])
        )
    if shown_hop_key and shown_hop_key in preview.stale_hop_keys:
        parts.append(
            f"The hop shown, '{hop_names.get(shown_hop_key, shown_hop_key)}', will go stale: "
            f"{stale_hop_reason}."
        )
    return SiteReclassificationImpact(detail=" ".join(parts), names="\n".join(names))


__all__ = [
    "MARK_AS_STOPPING_SITE_TEXT",
    "MARK_AS_TRANSITION_STATE_TEXT",
    "RELAX_BEFORE_MARKING_TEXT",
    "STALE_SITE_REFUSAL_TEXT",
    "SiteReclassificationImpact",
    "SiteReclassificationOffer",
    "site_reclassification_impact",
    "site_reclassification_offer",
]
