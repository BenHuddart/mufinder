"""The muon sites the Magnetic Fields page offers, and their relaxed structures.

A site comes from one of three sources.
:data:`~mufinder.services.magnetic_field_results.UEP_SITE_SOURCE` sites are UEP
cluster sites generated into the project and the cluster representatives of
each UEP batch analysis; they are unrelaxed, so fields there are estimates
(:data:`~mufinder.services.magnetic_field_results.UNRELAXED_SITE_NOTE`). :data:`RELAXATION_SITE_SOURCE` sites are the
cluster representatives of the relaxation-analysis workspaces, by default only
those pinned to the Muon Sites summary; each can carry the relaxed structure
of its representative for the muon-induced distortion correction.
:data:`CUSTOM_SITE_SOURCE` is a fractional position typed in by the user.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
from uuid import UUID

import numpy as np

from mufinder.domain.models import Structure
from mufinder.persistence.codec import (
    float_triplet,
    float_triplet_or_none,
    int_or_none,
    uuid_or_none,
)
from mufinder.science.lattice import (
    fractional_to_cartesian,
    minimum_image_delta,
)
from mufinder.services.analysis_workspaces import analysis_workspaces
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_PAGE_OWNER,
    UEP_SITE_SOURCE,
    magnetic_field_owner_form,
)
from mufinder.services.muon_sites_summary import pinned_sites_by_representative
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.project_summary import magnetic_field_workspaces
from mufinder.services.uep_results import uep_batch_searches
from mufinder.services.uep_grouping import (
    uep_result_host_position,
    uep_search_lattice,
    uep_source_structure_id,
)
from mufinder.services.site_generation_service import uep_site_coordinate_warning

#: The source of a relaxation-analysis cluster representative.
RELAXATION_SITE_SOURCE = "relaxation_clustering"
#: The source of a fractional position typed in by the user.
CUSTOM_SITE_SOURCE = "custom"

#: Minimum-image fractional distance tolerance for matching periodic-equivalent UEP positions.
_UEP_POSITION_TOLERANCE = 1e-6

_LEGACY_UEP_LABEL_RE = re.compile(r"^uep\s+(?:cluster|site)(?:\s+(\d+.*))?$", re.IGNORECASE)
_LEGACY_CLUSTER_LABEL_RE = re.compile(r"^cluster\s+(\d+.*)$", re.IGNORECASE)

#: Generation methods of the stored UEP cluster sites the page offers. A site that
#: an older project stored as ``uep_batch_cluster`` is not offered.
UEP_CLUSTER_SITE_METHODS = frozenset({"uep_cluster", "uep_cluster_member"})

_SOURCE_LABELS = {
    UEP_SITE_SOURCE: "UEP sites (unrelaxed estimate)",
    RELAXATION_SITE_SOURCE: "Structural relaxation clustering",
    CUSTOM_SITE_SOURCE: "Custom",
}


@dataclass(frozen=True, slots=True)
class MagneticMuonSiteOption:
    """Muon-site option selected for magnetic-field calculation."""

    source: str
    label: str
    fractional_position: tuple[float, float, float]
    cartesian_position: tuple[float, float, float] | None = None
    cluster_label: str | None = None
    source_label: str | None = None
    distortion_structure_id: UUID | None = None
    properties: dict[str, object] | None = None
    include_distortion: bool = False


def site_source_label(source: str) -> str:
    """Return the name of a site source as the page shows it."""

    return _SOURCE_LABELS.get(source, source.replace("_", " ").title())


def normalize_uep_site_label(label: str) -> str:
    """Normalise legacy ``UEP cluster N`` / ``UEP Site N`` labels to ``UEP site N``."""

    text = str(label).strip()
    match = _LEGACY_UEP_LABEL_RE.match(text)
    if match is None:
        return text
    suffix = match.group(1)
    return f"UEP site {suffix}" if suffix else "UEP site"


def normalize_uep_cluster_label(cluster_label: str | None) -> str | None:
    """Normalise a legacy UEP ``Cluster N`` label to ``Site N`` for display."""

    if not cluster_label:
        return cluster_label
    text = str(cluster_label).strip()
    match = _LEGACY_CLUSTER_LABEL_RE.match(text)
    if match is None:
        return text
    return f"Site {match.group(1)}"


def _generated_uep_site_label(raw_label: str | None) -> str:
    normalized = normalize_uep_site_label(raw_label or "UEP site") or "UEP site"
    if normalized.lower().startswith("generated "):
        return normalized
    return f"Generated {normalized}"


def _periodic_positions_close(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    *,
    tolerance: float = _UEP_POSITION_TOLERANCE,
) -> bool:
    if not all(math.isfinite(value) for value in (*left, *right)):
        return False
    delta = minimum_image_delta(left, right)
    return math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2) <= tolerance


def _uep_source_job_id(properties: Mapping[str, object] | None) -> str | None:
    if not isinstance(properties, Mapping):
        return None
    raw = properties.get("source_job_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(raw, UUID):
        return str(raw)
    source_key = properties.get("uep_source_key")
    if isinstance(source_key, str) and ":" in source_key:
        prefix = source_key.split(":", 1)[0].strip()
        if uuid_or_none(prefix) is not None:
            return prefix
    return None


def _site_name(option: MagneticMuonSiteOption) -> str:
    """An option's label, a site saved as ``UEP cluster N`` naming today's ``UEP site N``."""

    if option.source == UEP_SITE_SOURCE:
        return normalize_uep_site_label(option.label)
    return option.label


def same_muon_site(left: MagneticMuonSiteOption, right: MagneticMuonSiteOption) -> bool:
    """Whether two options name the same site: same source and label, and the same position."""

    return (
        left.source == right.source
        and _site_name(left) == _site_name(right)
        and np.allclose(left.fractional_position, right.fractional_position, atol=1e-8)
    )


def matching_muon_site_index(
    options: Sequence[MagneticMuonSiteOption], target: MagneticMuonSiteOption | None
) -> int | None:
    """Return the index in ``options`` matching ``target``, or ``None`` when none matches.

    Matches by exact source, normalised label and position first (requiring the same
    ``source_job_id`` when a saved UEP selection records one); if no exact match
    exists for a saved UEP selection (for example after regrouping renumbered the
    site), falls back to matching by source job and periodic-equivalent host-cell
    fractional position within ``1e-6``.
    """

    if target is None:
        return None
    target_job_id = (
        _uep_source_job_id(target.properties) if target.source == UEP_SITE_SOURCE else None
    )
    for index, option in enumerate(options):
        if not same_muon_site(option, target):
            continue
        if target_job_id is not None and _uep_source_job_id(option.properties) != target_job_id:
            continue
        return index
    if target.source == UEP_SITE_SOURCE and target_job_id is not None:
        for index, option in enumerate(options):
            if (
                option.source == UEP_SITE_SOURCE
                and _uep_source_job_id(option.properties) == target_job_id
                and _periodic_positions_close(
                    option.fractional_position, target.fractional_position
                )
            ):
                return index
    return None


def site_cartesian_position(
    fractional: tuple[float, float, float], structure: Structure
) -> tuple[float, float, float]:
    """Return a fractional site position of ``structure`` in Cartesian ångström."""

    cart = fractional_to_cartesian(fractional, structure.lattice_vectors)
    return (float(cart[0]), float(cart[1]), float(cart[2]))


def distortion_structure(
    document: ProjectDocument | None, site: MagneticMuonSiteOption
) -> Structure | None:
    """Return the relaxed structure a site's distortion correction uses, or ``None`` when it is gone."""

    if document is None or site.distortion_structure_id is None:
        return None
    return document.structures.get(site.distortion_structure_id)


def muon_site_options(
    document: ProjectDocument | None,
    host_structure: Structure | None,
    source: str,
    *,
    pinned_only: bool = False,
) -> list[MagneticMuonSiteOption]:
    """Return the sites of one source; ``pinned_only`` applies to relaxation clusters."""

    if document is None or host_structure is None:
        return []
    if source == UEP_SITE_SOURCE:
        return uep_cluster_muon_site_options(document, host_structure)
    if source == RELAXATION_SITE_SOURCE:
        return relaxation_cluster_muon_site_options(
            document, host_structure, pinned_only=pinned_only
        )
    return []


def default_muon_site(
    document: ProjectDocument | None, host_structure: Structure | None
) -> MagneticMuonSiteOption | None:
    """Return the site a fresh page starts at, or ``None`` when the project has none.

    The lowest-energy site pinned to the Muon Sites summary comes first, then
    the first relaxation cluster, then the first UEP site.
    """

    if document is None or host_structure is None:
        return None
    for options in (
        relaxation_cluster_muon_site_options(document, host_structure, pinned_only=True),
        relaxation_cluster_muon_site_options(document, host_structure),
        uep_cluster_muon_site_options(document, host_structure),
    ):
        if options:
            return options[0]
    return None


def uep_cluster_muon_site_options(
    document: ProjectDocument,
    host_structure: Structure,
) -> list[MagneticMuonSiteOption]:
    """Return live UEP batch-search sites plus shifted or orphaned generated UEP sites.

    A batch representative takes its optimised position in the host cell
    (:func:`uep_result_host_position`), else the cluster's representative position.
    A generated UEP :class:`~mufinder.domain.models.MuonSite` is included only when its
    source search is gone or its host-cell fractional position is not periodic-equivalent
    within ``1e-6`` to any live batch-search option from that same
    source job, disambiguated as ``Generated <label>``. Sorted by source, cluster and label.
    """

    options: list[MagneticMuonSiteOption] = []
    seen: set[str] = set()
    live_positions_by_job: dict[str, list[tuple[float, float, float]]] = {}

    for search in uep_batch_searches(document):
        raw_job_id = search.source_job_id
        source_job_label = _job_label(document, raw_job_id, fallback="UEP source")
        batch_results = search.results
        summary = search.grouping
        if not isinstance(summary, Mapping):
            continue
        clusters = summary.get("clusters")
        if not isinstance(clusters, (list, tuple)):
            continue
        lattice = uep_search_lattice(document, host_structure, raw_job_id)
        for cluster in clusters:
            if not isinstance(cluster, dict):
                continue
            representative_index = int_or_none(cluster.get("representative_index"))
            cluster_index = int_or_none(cluster.get("cluster_index"))
            if representative_index is None or not (0 <= representative_index < len(batch_results)):
                continue
            result = batch_results[representative_index]
            if not isinstance(result, dict):
                continue
            fractional = uep_result_host_position(result, lattice) or float_triplet_or_none(
                cluster.get("representative_fractional_position")
            )
            if fractional is None or not all(math.isfinite(value) for value in fractional):
                continue
            cartesian = site_cartesian_position(fractional, host_structure)
            key = f"uep:{raw_job_id}:{cluster_index}:{representative_index}"
            if key in seen:
                continue
            seen.add(key)
            live_positions_by_job.setdefault(str(raw_job_id), []).append(fractional)
            options.append(
                MagneticMuonSiteOption(
                    source=UEP_SITE_SOURCE,
                    label=f"UEP site {cluster_index if cluster_index is not None else len(options) + 1}",
                    source_label=str(source_job_label),
                    cluster_label="-" if cluster_index is None else f"Site {cluster_index}",
                    fractional_position=fractional,
                    cartesian_position=cartesian,
                    properties={
                        "source_job_id": str(raw_job_id),
                        "cluster": dict(cluster),
                        "representative": dict(result),
                    },
                )
            )

    for site in document.sites.values():
        if site.generation_method not in UEP_CLUSTER_SITE_METHODS:
            continue
        fractional = float_triplet(site.initial_fractional_position)
        cartesian = float_triplet(site.initial_cartesian_position)
        if not all(math.isfinite(value) for value in (*fractional, *cartesian)):
            continue
        source_job_id = _uep_source_job_id(site.properties)
        live_positions = live_positions_by_job.get(source_job_id) if source_job_id else None
        if live_positions and any(
            _periodic_positions_close(fractional, live_position) for live_position in live_positions
        ):
            continue
        key = f"site:{site.id}"
        seen.add(key)
        options.append(
            MagneticMuonSiteOption(
                source=UEP_SITE_SOURCE,
                label=_generated_uep_site_label(site.label),
                source_label="Generated UEP site",
                cluster_label=_cluster_label_from_properties(site.properties),
                fractional_position=fractional,
                cartesian_position=cartesian,
                properties={
                    **site.properties,
                    "generated_site_id": str(site.id),
                    "coordinate_warning": uep_site_coordinate_warning(site),
                },
            )
        )

    return sorted(
        options,
        key=lambda option: (option.source_label or "", option.cluster_label or "", option.label),
    )


def _uep_host_position_from_source(
    document: ProjectDocument,
    host_structure: Structure,
    properties: Mapping[str, object],
) -> tuple[float, float, float] | None:
    """Return a saved UEP result's host-cell fractional position while its source exists."""

    result = properties.get("representative")
    if not isinstance(result, Mapping):
        return None
    job_id = uuid_or_none(properties.get("source_job_id"))
    if job_id is None or job_id not in document.jobs:
        return None
    source_id = uep_source_structure_id(document, job_id)
    if source_id is None or source_id not in document.structures:
        return None
    return uep_result_host_position(result, uep_search_lattice(document, host_structure, job_id))


def uep_site_in_host_cell(
    document: ProjectDocument,
    host_structure: Structure,
    site: MagneticMuonSiteOption,
) -> MagneticMuonSiteOption:
    """Return a saved site with a UEP result's position in the host cell.

    A selection saved from a supercell job holds the job cell's fractional position,
    which is converted from the source job's lattice while that job and its source
    structure are still in the project. Once either is gone, the selection keeps its
    stored host-cell position. A generated site keeps its position and refreshes its
    coordinate warning from the project. Other selections without a result keep their
    position.
    """

    properties = site.properties or {}
    result = properties.get("representative")
    if site.source != UEP_SITE_SOURCE:
        return site
    if not isinstance(result, Mapping):
        generated_site_id = uuid_or_none(properties.get("generated_site_id"))
        if generated_site_id is not None:
            stored = document.sites.get(generated_site_id)
            if stored is not None and stored.generation_method in UEP_CLUSTER_SITE_METHODS:
                return replace(
                    site,
                    properties={
                        **properties,
                        "coordinate_warning": uep_site_coordinate_warning(stored),
                    },
                )
        for stored in document.sites.values():
            if stored.generation_method in UEP_CLUSTER_SITE_METHODS and (
                stored.label == site.label or _generated_uep_site_label(stored.label) == site.label
            ):
                return replace(
                    site,
                    properties={
                        **properties,
                        "coordinate_warning": uep_site_coordinate_warning(stored),
                    },
                )
        return site
    fractional = _uep_host_position_from_source(document, host_structure, properties)
    if fractional is None:
        return site
    return replace(
        site,
        fractional_position=fractional,
        cartesian_position=site_cartesian_position(fractional, host_structure),
    )


def repair_saved_uep_site_selections(document: ProjectDocument) -> bool:
    """Rewrite any saved UEP selection whose position still holds job-cell coordinates.

    Checks the Magnetic Fields page form and every saved workspace form in
    ``document.ui_state`` while the selection's source job and source structure
    are still in the project, so a later source removal or autosave keeps the
    repaired host-cell position. Selections already at their host-cell position
    are left untouched. Returns whether any saved form changed.
    """

    host = active_host_structure(document)
    if host is None:
        return False
    forms: list[dict[str, object]] = []
    page_form = magnetic_field_owner_form(document, MAGNETIC_FIELD_PAGE_OWNER)
    if isinstance(page_form, dict):
        forms.append(page_form)
    for workspace in magnetic_field_workspaces(document):
        workspace_id = str(workspace.get("id", "")).strip()
        if not workspace_id:
            continue
        workspace_form = magnetic_field_owner_form(document, workspace_id)
        if isinstance(workspace_form, dict):
            forms.append(workspace_form)
    changed = False
    for form in forms:
        raw_site = form.get("selected_muon_site")
        if not isinstance(raw_site, Mapping):
            continue
        if str(raw_site.get("source", "")).strip() != UEP_SITE_SOURCE:
            continue
        stored_fractional = float_triplet_or_none(raw_site.get("fractional_position"))
        if stored_fractional is None:
            continue
        properties = raw_site.get("properties")
        if not isinstance(properties, Mapping):
            continue
        fractional = _uep_host_position_from_source(document, host, properties)
        if fractional is None:
            continue
        cartesian = site_cartesian_position(fractional, host)
        stored_cartesian = float_triplet_or_none(raw_site.get("cartesian_position"))
        if (
            np.allclose(stored_fractional, fractional, rtol=0.0, atol=1e-12)
            and stored_cartesian is not None
            and np.allclose(stored_cartesian, cartesian, rtol=0.0, atol=1e-12)
        ):
            continue
        form["selected_muon_site"] = {
            **raw_site,
            "fractional_position": list(fractional),
            "cartesian_position": list(cartesian),
        }
        changed = True
    return changed


def relaxation_cluster_muon_site_options(
    document: ProjectDocument,
    host_structure: Structure,
    *,
    pinned_only: bool = False,
) -> list[MagneticMuonSiteOption]:
    """Return the relaxation-analysis cluster representatives as muon-site options.

    With ``pinned_only`` only the clusters pinned to the Muon Sites summary are
    returned, labelled by Wyckoff label and cluster, in charge-state then
    energy-rank order; a live cluster matches a pin by workspace and
    representative relaxation job. Otherwise every workspace's clusters, sorted
    by name.
    """

    pinned = pinned_sites_by_representative(document) if pinned_only else {}
    ranks = {key: order for order, key in enumerate(pinned)}
    pinned_options: list[tuple[int, MagneticMuonSiteOption]] = []
    options: list[MagneticMuonSiteOption] = []
    for workspace in analysis_workspaces(document):
        workspace_name = (
            str(workspace.get("name", "Relaxation analysis")).strip() or "Relaxation analysis"
        )
        clustering = workspace.get("clustering")
        result = clustering.get("result") if isinstance(clustering, dict) else None
        if not isinstance(result, dict):
            continue
        clusters = result.get("clusters")
        if not isinstance(clusters, (list, tuple)):
            continue
        for cluster in clusters:
            if not isinstance(cluster, dict):
                continue
            fractional = float_triplet_or_none(cluster.get("representative_fractional_position"))
            if fractional is None:
                continue
            cluster_index = int_or_none(cluster.get("cluster_index"))
            job_id = uuid_or_none(cluster.get("representative_job_id"))
            # A pin names its cluster's representative relaxation, which survives
            # re-clustering; the cluster index does not.
            pinned_key = (str(workspace.get("id", "")), job_id)
            if pinned_only and pinned_key not in pinned:
                continue
            structure_id = _distorted_structure_id_for_job(document, job_id)
            cartesian = float_triplet_or_none(
                cluster.get("representative_cartesian_position_ang")
            ) or site_cartesian_position(fractional, host_structure)
            option = MagneticMuonSiteOption(
                source=RELAXATION_SITE_SOURCE,
                label=f"{workspace_name} cluster {cluster_index if cluster_index is not None else len(options) + 1}",
                source_label=workspace_name,
                cluster_label="-" if cluster_index is None else f"Cluster {cluster_index}",
                fractional_position=fractional,
                cartesian_position=cartesian,
                distortion_structure_id=structure_id,
                properties={"workspace": dict(workspace), "cluster": dict(cluster)},
            )
            if pinned_only:
                # The label stays the workspace/cluster name so a saved selection
                # still matches; the Cluster column carries the summary label.
                option = replace(option, cluster_label=pinned[pinned_key].label)
                pinned_options.append((ranks[pinned_key], option))
            options.append(option)
    if pinned_only:
        return [option for _rank, option in sorted(pinned_options, key=lambda item: item[0])]
    return sorted(
        options,
        key=lambda option: (option.source_label or "", option.cluster_label or "", option.label),
    )


def site_source_job_ids(properties: Mapping[str, object] | None) -> tuple[UUID, ...]:
    """The jobs a site's position comes from, read from its ``properties``.

    A UEP site names its UEP job (``source_job_id``) and a relaxation cluster
    its representative relaxation (the cluster's ``representative_job_id``); a
    custom site names none. Works on an option's properties and on a saved
    ``selected_muon_site``'s.
    """

    if not isinstance(properties, Mapping):
        return ()
    cluster = properties.get("cluster")
    candidates = (
        properties.get("source_job_id"),
        cluster.get("representative_job_id") if isinstance(cluster, Mapping) else None,
    )
    ids: list[UUID] = []
    for raw in candidates:
        job_id = uuid_or_none(raw)
        if job_id is not None and job_id not in ids:
            ids.append(job_id)
    return tuple(ids)


def _cluster_label_from_properties(properties: dict[str, object]) -> str | None:
    cluster = properties.get("cluster_index")
    if cluster is None:
        return None
    # A site made from a retired clustering keeps reading as what it was made from.
    return (
        f"Site {cluster}"
        if properties.get("clustering_method") == "symmetry_distance"
        else f"Cluster {cluster}"
    )


def _distorted_structure_id_for_job(document: ProjectDocument, job_id: UUID | None) -> UUID | None:
    if job_id is None:
        return None
    for run in document.runs.values():
        if run.job_id != job_id or run.result_id is None:
            continue
        result = document.results.get(run.result_id)
        if result is None:
            continue
        for structure_id in result.derived_structure_ids:
            if structure_id in document.structures:
                return structure_id
    return None


def _job_label(document: ProjectDocument, raw_job_id: object, *, fallback: str) -> str:
    job_id = uuid_or_none(raw_job_id)
    if job_id is None:
        return fallback
    job = document.jobs.get(job_id)
    return job.label if job is not None and job.label else fallback


__all__ = [
    "CUSTOM_SITE_SOURCE",
    "MagneticMuonSiteOption",
    "RELAXATION_SITE_SOURCE",
    "UEP_CLUSTER_SITE_METHODS",
    "default_muon_site",
    "distortion_structure",
    "matching_muon_site_index",
    "muon_site_options",
    "normalize_uep_cluster_label",
    "normalize_uep_site_label",
    "relaxation_cluster_muon_site_options",
    "repair_saved_uep_site_selections",
    "same_muon_site",
    "site_cartesian_position",
    "site_source_job_ids",
    "site_source_label",
    "uep_cluster_muon_site_options",
    "uep_site_in_host_cell",
]
