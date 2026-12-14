"""Reclassifying a catalogued site between stopping sites and transition states.

What a site offers (:func:`site_reclassification_offer`) and what the confirmation
says it changes (:func:`site_reclassification_impact`), worded once for every page
that offers it: the Site catalogue and the Energy Barriers ``Choose transition
state`` window. The change itself is :func:`~mufinder.services.stopping_sites.set_stopping_site_kind`,
and its dry run :func:`~mufinder.services.stopping_sites.preview_stopping_site_kind_change`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from uuid import UUID

from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import (
    SITE_KIND_STOPPING_SITE,
    SITE_KIND_TRANSITION_STATE,
    STOPPING_SITE_CLUSTER_ORIGIN,
    STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
    STOPPING_SITE_TRANSITION_STATE_ORIGIN,
    SiteKind,
    StoppingSite,
)
from mufinder.domain.text import plural
from mufinder.services.energy_barrier_hops import (
    completed_energy_barrier_bands_by_key,
    energy_barrier_hop_keeps_status,
    energy_barrier_hop_stale_reason,
    energy_barrier_neb_definitions,
    resolve_energy_barrier_saddle_link,
)
from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
from mufinder.services.energy_barrier_names import energy_barrier_hop_names
from mufinder.services.project_document import ProjectDocument, active_definition
from mufinder.services.source_candidates import (
    energy_barrier_generated_sources,
    energy_barrier_mutable_source_lists,
    float_from_source,
)
from mufinder.workflow.energy_barriers import TRANSITION_STATE_SEARCH_SET_CALC_TYPE
from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE
from mufinder.services.stopping_sites import (
    RelaxedSiteRow,
    SiteKindChangeOutcome,
    SiteKindChangePreview,
    preview_stopping_site_kind_change,
    relaxed_site_rows,
    simulated_stopping_site_kind_change,
)

#: The Site catalogue's button, and its confirmation's, for a stopping site.
MARK_AS_TRANSITION_STATE_TEXT = "Mark as transition state"
#: The same for a transition state.
MARK_AS_STOPPING_SITE_TEXT = "Mark as stopping site"
#: Why a transition state that has not been relaxed cannot be marked as a stopping site.
RELAX_BEFORE_MARKING_TEXT = "Relax this transition state before marking it as a stopping site."
#: Why a stale record cannot be reclassified.
STALE_SITE_REFUSAL_TEXT = "Stale site records cannot be reclassified."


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


def _hop_labels(document: ProjectDocument, keys: Iterable[str]) -> dict[str, str]:
    """The Energy Barriers hops ``keys`` as the Hops table names them, with their lengths.

    The page's name (its site pair, and its direction where two hops share a pair),
    else the hop's stored label, then ``· <length> Å``, as the Hop cell shows it.
    """

    keys = [key for key in dict.fromkeys(keys) if key]
    if not keys:
        return {}
    names = energy_barrier_hop_names(document)
    sources: dict[str, Mapping[str, object]] = {}
    for source_list in energy_barrier_mutable_source_lists(document):
        for source in source_list:
            if isinstance(source, dict):
                sources.setdefault(str(source.get("key", "")).strip(), source)
    labels: dict[str, str] = {}
    for key in keys:
        source = sources.get(key, {})
        name = names.get(key) or str(source.get("label", "")).strip() or "Unnamed hop"
        length = float_from_source(source, "path_length_ang") if source else None
        labels[key] = name if length is None else f"{name} · {length:.4g} Å"
    return labels


def _stale_hops(document: ProjectDocument) -> dict[str, str]:
    """Each generated hop's key and the stale reason its row reads, for those that read one."""

    definition, definitions = energy_barrier_neb_definitions(document)
    bands = completed_energy_barrier_bands_by_key(document, definitions)
    stale: dict[str, str] = {}
    for source in energy_barrier_generated_sources(document):
        key = str(source.get("key", "")).strip()
        reason = energy_barrier_hop_stale_reason(
            document, source, definition=definition, definitions=definitions, bands=bands
        )
        if key and reason:
            stale[key] = reason
    return stale


@dataclass(frozen=True, slots=True)
class _DownstreamRow:
    page: str
    key: str
    name: str
    #: How its status changes, ``"ready → failed"``, where the page shows one.
    change: str = ""


def _hyperfine_rows(document: ProjectDocument) -> dict[str, RelaxedSiteRow]:
    """The Hyperfine Coupling page's rows from its active definition, as it lists them."""

    definition = active_definition(
        document, WorkflowStage.HYPERFINE_COUPLING, calc_type=HYPERFINE_SET_CALC_TYPE
    )
    return {row.key: row for row in relaxed_site_rows(document, definition)}


def _saddle_stale(document: ProjectDocument) -> dict[str, tuple[bool, str]]:
    """Each generated hop's saddle link: whether it names a record, and the stale reason
    its row reads for it (none for a hop that keeps its status)."""

    definition, definitions = energy_barrier_neb_definitions(document)
    bands = completed_energy_barrier_bands_by_key(document, definitions)
    path_definitions = [
        candidate
        for candidate in document.calculations.values()
        if candidate.workflow_stage == WorkflowStage.ENERGY_BARRIERS
        and candidate.calc_type == TRANSITION_STATE_SEARCH_SET_CALC_TYPE
    ] + list(definitions)
    links: dict[str, tuple[bool, str]] = {}
    for source in energy_barrier_generated_sources(document):
        key = str(source.get("key", "")).strip()
        if not key:
            continue
        record, _candidate, reason = resolve_energy_barrier_saddle_link(
            document, definition, path_definitions, key
        )
        if reason and energy_barrier_hop_keeps_status(
            document, key, definition=definition, definitions=definitions, bands=bands
        ):
            reason = ""
        links[key] = (record is not None, reason)
    return links


@dataclass(frozen=True, slots=True)
class _DownstreamChanges:
    """The downstream rows a change touches, each once, as their pages read them."""

    stale: list[_DownstreamRow]
    recovered: list[_DownstreamRow]
    changed: list[_DownstreamRow]
    lost: list[_DownstreamRow]
    #: How many Energy Barriers rows carry each hop label, before the change.
    hop_label_counts: dict[str, int]


def _downstream_changes(
    before: ProjectDocument, after: ProjectDocument, outcome: SiteKindChangeOutcome
) -> _DownstreamChanges:
    """The downstream rows that read stale, no longer read stale, change status or lose
    their site.

    Every row of every compared page is read before and after the change by its
    page's own rules, in both directions, so every row is counted once, on whichever
    site it uses: the reclassified site or a sibling ungrouped with it.
    """

    stale: dict[tuple[str, str], _DownstreamRow] = {}
    recovered: dict[tuple[str, str], _DownstreamRow] = {}
    changed: dict[tuple[str, str], _DownstreamRow] = {}
    lost: dict[tuple[str, str], _DownstreamRow] = {}

    hyperfine_before = _hyperfine_rows(before)
    hyperfine_after = _hyperfine_rows(after)
    for key, was in hyperfine_before.items():
        now = hyperfine_after.get(key)
        row = _DownstreamRow("Hyperfine Coupling", key, was.name)
        if now is None:
            lost[(row.page, key)] = row
        elif now.stale_reason and not was.stale_reason:
            stale[(row.page, key)] = row
        elif was.stale_reason and not now.stale_reason:
            recovered[(row.page, key)] = row

    for row_id, field_row in before.magnetic_field_rows.items():
        after_row = after.magnetic_field_rows.get(row_id)
        if after_row is None:
            continue
        name = field_row.label.strip() or "Unnamed row"
        site_id = field_row.stopping_site_id
        if (
            site_id is not None
            and site_id in before.stopping_sites
            and site_id not in after.stopping_sites
        ):
            lost[("Magnetic Fields", str(row_id))] = _DownstreamRow(
                "Magnetic Fields", str(row_id), name
            )
            continue
        was = magnetic_field_row_status_detail(before, field_row)
        now = magnetic_field_row_status_detail(after, after_row)
        if was.status != now.status:
            change = f"{was.status} → {now.status}"
            changed[("Magnetic Fields", str(row_id))] = _DownstreamRow(
                "Magnetic Fields", str(row_id), name, change
            )

    endpoints_before = _stale_hops(before)
    endpoints_after = _stale_hops(after)
    saddles_before = _saddle_stale(before)
    saddles_after = _saddle_stale(after)
    all_keys = list(dict.fromkeys([*saddles_before, *saddles_after]))

    def reads_stale(endpoints: dict[str, str], saddles: dict, key: str) -> bool:
        return bool(endpoints.get(key)) or bool(saddles.get(key, (False, ""))[1])

    labels = _hop_labels(before, all_keys)
    for key in all_keys:
        row = _DownstreamRow("Energy Barriers", key, labels[key])
        linked_before = saddles_before.get(key, (False, ""))[0]
        if linked_before and not saddles_after.get(key, (False, ""))[0]:
            lost[(row.page, key)] = row
            continue
        was_stale = reads_stale(endpoints_before, saddles_before, key)
        now_stale = reads_stale(endpoints_after, saddles_after, key)
        if now_stale and not was_stale:
            stale[(row.page, key)] = row
        elif was_stale and not now_stale:
            recovered[(row.page, key)] = row
    # Saddle links held only in NEB definitions, with no generated hop to read: the
    # change marks those of hops without a job stale.
    held_elsewhere = [
        row.partition(":")[2]
        for row in outcome.marked_stale_rows
        if row.startswith("energy_barriers_saddle:") and row.partition(":")[2] not in labels
    ]
    for key, label in _hop_labels(before, held_elsewhere).items():
        stale[("Energy Barriers", key)] = _DownstreamRow("Energy Barriers", key, label)
    for item in lost:
        stale.pop(item, None)
        recovered.pop(item, None)
        changed.pop(item, None)
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    return _DownstreamChanges(
        list(stale.values()),
        list(recovered.values()),
        list(changed.values()),
        list(lost.values()),
        counts,
    )


def _row_lines(
    heading: str, rows: list[_DownstreamRow], hop_label_counts: Mapping[str, int]
) -> list[str]:
    """One line for each row. Rows a page names alike (hops with one site pair and
    length) share a line that counts them, out of how many the page names so."""

    counts: dict[tuple[str, str, str], int] = {}
    for row in rows:
        item = (row.page, row.name, row.change)
        counts[item] = counts.get(item, 0) + 1
    lines = []
    for (page, name, change), count in counts.items():
        status = f": {change}" if change else ""
        named_so = hop_label_counts.get(name, count) if page == "Energy Barriers" else count
        if named_so > count:
            noun = "hop" if named_so == 1 else "hops"
            lines.append(f"{heading}: {page}: {count} of {named_so} {noun} named '{name}'{status}")
        elif count > 1:
            noun = "hops" if page == "Energy Barriers" else "rows"
            lines.append(f"{heading}: {page}: '{name}' ({count} {noun}){status}")
        else:
            lines.append(f"{heading}: {page}: '{name}'{status}")
    return lines


def _siblings_sentence(siblings: list[tuple[StoppingSite, StoppingSite]]) -> str:
    """Say that ``siblings`` (each before and after) leave the grouping as the same sites."""

    count = len(siblings)
    one = count == 1
    custom = sum(1 for old, _new in siblings if old.name_is_custom)
    renamed = sum(1 for old, new in siblings if new.name != old.name)
    kept = ["notes", "the rows that use it"]
    if custom == count:
        kept.insert(0, "custom name")
    elif custom:
        kept.insert(1, "any custom name")
    sentence = (
        f"{plural(count, 'sibling site loses', 'sibling sites lose')} the grouping and "
        f"{'becomes an ungrouped relaxation' if one else 'become ungrouped relaxations'}, "
        f"{'keeping' if one else 'each keeping'} its {', '.join(kept[:-1])} and {kept[-1]}"
    )
    if renamed == count:
        sentence += (
            "; it takes the default name of an ungrouped relaxation"
            if one
            else "; they take the default names of ungrouped relaxations"
        )
    elif renamed:
        sentence += (
            f"; {renamed} without a custom name "
            f"{'takes' if renamed == 1 else 'take'} the default name of an ungrouped relaxation"
        )
    return sentence


def site_reclassification_impact(
    document: ProjectDocument,
    preview: SiteKindChangePreview,
    *,
    shown_hop_key: str = "",
) -> SiteReclassificationImpact:
    """Word what reclassifying ``preview``'s site would really change, for the confirmation.

    The change is made on a copy of the project
    (:func:`~mufinder.services.stopping_sites.simulated_stopping_site_kind_change`)
    and the copy compared with ``document``, so the words follow what happens: the
    site's own name, the analysis workspaces it leaves, the groupings and summary
    pins cleared, the sibling sites that become ungrouped relaxations (the same sites,
    with their notes, custom names and rows), any site record removed, the other sites
    renamed, and the downstream rows that read stale or lose their site. ``names``
    lists them, each once, for the box's details. With ``shown_hop_key``, the hop a
    window shows, the detail says when that hop itself goes stale.
    """

    record = document.stopping_sites.get(preview.site_id)
    if record is None:
        return SiteReclassificationImpact(detail="", names="")
    after, outcome = simulated_stopping_site_kind_change(
        document, preview.site_id, preview.target_kind
    )
    after_record = after.stopping_sites.get(preview.site_id)
    parts: list[str] = []
    names: list[str] = []

    new_name = after_record.name if after_record is not None else record.name
    if record.name_is_custom or new_name == record.name:
        parts.append(
            "Its custom name and notes are kept."
            if record.name_is_custom
            else "Its name and notes are kept."
        )
    else:
        parts.append(f"It takes the default name '{new_name}'; its notes are kept.")

    # Records the change removes.
    replaced = [
        old
        for old_id, old in document.stopping_sites.items()
        if old_id != record.id and old_id not in after.stopping_sites
    ]
    # Sibling sites the change ungroups: the same records, now ungrouped relaxations.
    siblings = [
        (old, after.stopping_sites[old_id])
        for old_id, old in document.stopping_sites.items()
        if old_id != record.id
        and old_id in after.stopping_sites
        and old.origin_kind == STOPPING_SITE_CLUSTER_ORIGIN
        and after.stopping_sites[old_id].origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
    ]
    sibling_ids = {old.id for old, _new in siblings}
    renamed = [
        (old, after.stopping_sites[old_id])
        for old_id, old in document.stopping_sites.items()
        if old_id != record.id
        and old_id not in sibling_ids
        and old_id in after.stopping_sites
        and after.stopping_sites[old_id].name != old.name
    ]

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
            pin_clause = (
                "; site names taken from that summary revert to their defaults" if pins else ""
            )
            parts.append(f"This {joined}{pin_clause}.")
    else:
        # Not an undo of becoming a transition state.
        parts.append(
            "It returns as an ungrouped relaxation and does not rejoin its analysis "
            "workspaces, grouping or pinned summary; sibling sites keep the names they "
            "have now."
        )

    if siblings:
        parts.append(f"{_siblings_sentence(siblings)}.")
        for old, new in siblings:
            names.append(
                f"Sibling site '{old.name}' → '{new.name}'"
                if new.name != old.name
                else f"Sibling site '{old.name}' keeps its name"
            )

    # Records the change removes: a stale sibling no row uses, or a sibling whose
    # relaxation another analysis still groups or another sibling stands for.
    if replaced:
        parts.append(
            f"{plural(len(replaced), 'other site record is', 'other site records are')} "
            "removed with the groupings cleared."
        )
    for old in replaced:
        # A record standing for the same relaxation may carry them on (a handed-on id).
        heirs = [
            new
            for new in after.stopping_sites.values()
            if old.representative_job_id is not None
            and new.representative_job_id == old.representative_job_id
        ]
        lost_parts = [
            text
            for text, flag in (
                (
                    "custom name",
                    old.name_is_custom
                    and not any(new.name_is_custom and new.name == old.name for new in heirs),
                ),
                (
                    "notes",
                    bool(old.notes.strip()) and not any(new.notes == old.notes for new in heirs),
                ),
            )
            if flag
        ]
        line = f"Removed site record '{old.name}'"
        if lost_parts:
            line += f" ({' and '.join(lost_parts)} not carried over)"
        names.append(line)

    renumbered = [
        (old, new)
        for old, new in renamed
        if old.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN and not old.name_is_custom
    ]
    other_renamed = [pair for pair in renamed if pair not in renumbered]
    if renumbered:
        parts.append(
            "Default transition-state names are numbered in order, relaxed first and then "
            f"by energy, so {plural(len(renumbered), 'other transition state is', 'other transition states are')} "
            "renumbered."
        )
    if other_renamed:
        parts.append(f"{plural(len(other_renamed), 'other site is', 'other sites are')} renamed.")
    names.extend(f"Renamed '{old.name}' → '{new.name}'" for old, new in renamed)

    downstream = _downstream_changes(document, after, outcome)
    counts = []
    if downstream.stale:
        counts.append(
            plural(len(downstream.stale), "downstream row reads", "downstream rows read") + " stale"
        )
    if downstream.recovered:
        counts.append(
            plural(
                len(downstream.recovered),
                "downstream row no longer reads",
                "downstream rows no longer read",
            )
            + " stale"
        )
    if downstream.changed:
        counts.append(
            plural(len(downstream.changed), "downstream row changes", "downstream rows change")
            + " status"
        )
    if downstream.lost:
        counts.append(
            plural(
                len(downstream.lost),
                "downstream row loses its site",
                "downstream rows lose their site",
            )
        )
    if counts:
        joined = counts[0] if len(counts) == 1 else f"{', '.join(counts[:-1])} and {counts[-1]}"
        parts.append(f"{joined}; completed results are kept.")
    else:
        parts.append("Completed downstream results are kept.")
    label_counts = downstream.hop_label_counts
    names.extend(_row_lines("Reads stale", downstream.stale, label_counts))
    names.extend(_row_lines("No longer reads stale", downstream.recovered, label_counts))
    names.extend(_row_lines("Changes status", downstream.changed, label_counts))
    names.extend(_row_lines("Loses its site", downstream.lost, label_counts))

    if shown_hop_key and shown_hop_key in {
        row.key for row in downstream.stale if row.page == "Energy Barriers"
    }:
        label = _hop_labels(document, [shown_hop_key])[shown_hop_key]
        parts.append(
            f"The hop shown, '{label}', will go stale: a hop needs a stopping site at each end."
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
