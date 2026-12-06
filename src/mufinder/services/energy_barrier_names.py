"""How the Energy Barriers page names its generated paths.

A path is named by its endpoints' site names joined by an arrow
(``"4c · site 1 → 4d · site 2"``), the charge state added when the page lists
more than one, and the hop direction added where it tells same-named paths
apart. The Energy Barriers controller titles its rows with
:func:`energy_barrier_hop_names`, and the Site catalogue names its links to
those rows with it, so both read the same.

Layering: this lives in ``mufinder.services``; it imports ``domain``,
``science`` and other services, never Qt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from mufinder.domain.models import Job
from mufinder.science.energy_barriers import hop_cartesian_vector, hop_direction_label
from mufinder.services.muon_sites_summary import (
    ENERGY_BARRIERS_SCOPE,
    DownstreamSiteScope,
    downstream_site_scope,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import (
    EnergyBarrierSourceCandidate,
    QuantumSourceCandidate,
    charge_state_for_job,
    charge_state_label_for_job,
    eligible_energy_barrier_source_candidates,
    eligible_quantum_source_candidates,
)


def more_than_one_charge_state(candidates: Iterable[QuantumSourceCandidate]) -> bool:
    """Whether ``candidates`` relaxed in more than one muon charge state."""

    return len({charge_state_for_job(candidate.job) for candidate in candidates}) > 1


def charged_label(label: str, job: Job, show_charge: bool) -> str:
    """Return ``label``, naming ``job``'s charge state when the page holds more than one."""

    return f"{label} · {charge_state_label_for_job(job)}" if show_charge else label


def _hop_direction(document: ProjectDocument, candidate: EnergyBarrierSourceCandidate) -> str:
    """Name a hop's direction in the host's axes, or its endpoint cell's without a host."""

    host_id = document.project.host_structure_id
    host = document.structures.get(host_id) if host_id is not None else None
    lattice = candidate.reactant.structure.lattice_vectors
    return hop_direction_label(
        hop_cartesian_vector(
            candidate.path.start_fractional, candidate.path.end_fractional, lattice
        ),
        host.lattice_vectors if host is not None else lattice,
        either_sense=candidate.reactant.key == candidate.product.key,
    )


def energy_barrier_hop_names(
    document: ProjectDocument | None,
    candidates: Sequence[EnergyBarrierSourceCandidate] | None = None,
    scope: DownstreamSiteScope | None = None,
) -> dict[str, str]:
    """Return each eligible path's name by its key, as the Energy Barriers page gives it.

    The endpoints use the endpoint pickers' site labels. Paths that would share
    a name also give the hop direction when it tells them apart. ``candidates``
    and ``scope`` default to the page's own: every eligible generated path and
    the Energy Barriers site scope.
    """

    if document is None:
        return {}
    if candidates is None:
        candidates = eligible_energy_barrier_source_candidates(document)
    if scope is None:
        scope = downstream_site_scope(document, ENERGY_BARRIERS_SCOPE)
    show_charge = more_than_one_charge_state(
        [
            *scope.scoped_candidates(eligible_quantum_source_candidates(document)),
            *(candidate.reactant for candidate in candidates),
        ]
    )
    names = {
        candidate.key: charged_label(
            f"{scope.hop_site_name(candidate.reactant)} → {scope.hop_site_name(candidate.product)}",
            candidate.reactant.job,
            show_charge,
        )
        for candidate in candidates
    }
    same_named: dict[str, list[EnergyBarrierSourceCandidate]] = {}
    for candidate in candidates:
        same_named.setdefault(names[candidate.key], []).append(candidate)
    for name, group in same_named.items():
        if len(group) < 2:
            continue
        directions = {candidate.key: _hop_direction(document, candidate) for candidate in group}
        if len(set(directions.values())) > 1:
            for key, direction in directions.items():
                names[key] = f"{name} {direction}"
    return names


__all__ = [
    "charged_label",
    "energy_barrier_hop_names",
    "more_than_one_charge_state",
]
