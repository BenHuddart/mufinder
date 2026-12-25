"""Whether a photo is still what the project says, and bringing it up to date.

A photo's scene is a copy. Each of its sources names a record of the project and holds a
digest of that record's geometry, so a structure that was renamed is the same and one whose
atoms moved is not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import json
from uuid import UUID

import numpy as np

from mufinder.domain.enums import WorkflowStage
from mufinder.persistence.codec import uuid_or_none
from mufinder.domain.models import Structure
from mufinder.domain.photos import (
    PhotoAtom,
    PhotoEdits,
    PhotoScene,
    PhotoSource,
    PhotoState,
    Vector,
)
from mufinder.science.ase_bridge import is_muon_label
from mufinder.science.lattice import cartesian_to_fractional, nearest_image_deltas
from mufinder.science.photo_update import (
    NewAtoms,
    carried_edits,
    with_places,
    with_structure,
    with_undistorted,
)
from mufinder.science.relaxation_analysis import analyze_displacements, undistorted_positions
from mufinder.science.spglib_compat import species_element_symbol
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_document import definitions_for_stage
from mufinder.services.project_summary import latest_run_for_job
from mufinder.services.project_summary import muon_relaxation_row_jobs
from mufinder.services.source_candidates import completed_muon_relaxation_sources
from mufinder.services.supercell_assets import structure_atomic_spins
from mufinder.workflow.muon_site import MUON_RELAXATION_DEFINITION_CALC_TYPE

#: How far what is drawn may be from its record, in Å, and still be a copy of it.
_SAME = 1e-3
_STRUCTURES = ("structure", "undistorted")

#: Gives atoms of some species their symbol, colour and radius.
Looks = Callable[[Sequence[str]], Sequence[PhotoAtom]]


@dataclass(frozen=True, slots=True)
class SourceCheck:
    """How a photo stands to its sources.

    ``can_update`` is whether something would change if it was updated; ``unlinked`` is how
    many of its atoms have no source.
    """

    state: PhotoState
    can_update: bool = False
    unlinked: int = 0


@dataclass(frozen=True, slots=True)
class PhotoUpdate:
    """A scene brought up to date, its edits, and what of them had to be left out."""

    scene: PhotoScene
    edits: PhotoEdits
    lost: tuple[str, ...]


class PhotoSources:
    """The records of a project as they are now. Make a new one for each look at them."""

    def __init__(self, document: ProjectDocument) -> None:
        self._document = document
        self._digests: dict[tuple[str, str, bool], str | None] = {}
        self._relaxed: dict[UUID, Vector] | None = None

    def linked(self, scene: PhotoScene) -> PhotoScene:
        """``scene`` with a digest of each of its sources.

        A source that is not in the project is dropped, and so is one that the scene does
        not show as it is, such as a frame of a vibration.
        """

        atoms = {atom.key.name: atom for atom in scene.atoms}
        sources = [
            replace(source, digest=self._digest(source) or "")
            for source in (self._with_spins(source, atoms) for source in scene.sources)
            if self._shown_as_it_is(source, [atoms[name] for name in source.atoms], scene)
        ]
        if not any(source.kind == "structure" for source in sources):
            sources = [source for source in sources if source.kind != "undistorted"]
        return replace(scene, sources=tuple(sources))

    def check(self, sources: Sequence[PhotoSource], atoms: int = 0) -> SourceCheck:
        """How a photo of so many ``atoms`` stands to its ``sources``."""

        linked = {name for source in sources for name in source.atoms}
        unlinked = max(atoms - len(linked), 0)
        if not sources:
            return SourceCheck(PhotoState.NOT_LINKED, unlinked=unlinked)
        gone = [source for source in sources if self._digest(source) is None]
        changed = self._changed(sources)
        if gone:
            state = PhotoState.SOURCE_DELETED
        else:
            state = PhotoState.OUT_OF_DATE if changed else PhotoState.CURRENT
        return SourceCheck(state, bool(changed), unlinked)

    def updated(self, scene: PhotoScene, edits: PhotoEdits, looks: Looks) -> PhotoUpdate:
        """``scene`` and ``edits`` as they are with the project's geometry of today.

        Sources that are gone leave what was made from them as it is. Raises ``ValueError``
        if the undistorted structure no longer matches the relaxed one.
        """

        old = scene
        changed = {(source.kind, source.id) for source in self._changed(scene.sources)}
        renamed: dict[str, str | None] = {}
        names: dict[tuple[str, str], tuple[str, ...]] = {}
        by_kind = {source.kind: source for source in scene.sources}
        host, before = by_kind.get("structure"), by_kind.get("undistorted")
        if host is not None and any(kind in _STRUCTURES for kind, _id in changed):
            structure = self._structure(host)
            assert structure is not None
            scene, relaxed, renamed = with_structure(
                scene, host.atoms, _new_atoms(structure, looks, spins=host.spins)
            )
            names[host.kind, host.id] = relaxed
            if before is not None:
                comparison = self._structure(before)
                assert comparison is not None
                # The positions do not depend on where the muon is.
                result = analyze_displacements(
                    relaxed_structure=structure,
                    comparison_structure=comparison,
                    muon_fractional_position=(0.0, 0.0, 0.0),
                )
                undistorted = undistorted_positions(structure, result, comparison.id)
                scene, layer, became = with_undistorted(
                    scene, relaxed, undistorted, looks(undistorted.species), renamed
                )
                names[before.kind, before.id] = layer
                renamed |= became
        scene = with_places(
            scene,
            {
                name: place
                for source in scene.sources
                if source.kind not in _STRUCTURES and (place := self._place(source)) is not None
                for name in source.atoms
            },
        )
        edits, lost = carried_edits(edits, renamed, old, scene)
        sources = tuple(
            replace(
                source,
                atoms=names.get((source.kind, source.id), source.atoms),
                digest=self._digest(source) or "",
            )
            # The atoms of both structures are named afresh even if only one has changed.
            if (source.kind, source.id) in changed or (source.kind, source.id) in names
            else source
            for source in scene.sources
        )
        return PhotoUpdate(replace(scene, sources=sources), edits, lost)

    def _changed(self, sources: Sequence[PhotoSource]) -> list[PhotoSource]:
        """Those that can be copied again and would come out different.

        A relaxed structure and the undistorted one beside it need each other.
        """

        whole = all(
            self._digest(source) is not None for source in sources if source.kind in _STRUCTURES
        )
        return [
            source
            for source in sources
            if (whole or source.kind not in _STRUCTURES)
            and self._digest(source) not in (None, source.digest)
        ]

    def _shown_as_it_is(
        self, source: PhotoSource, atoms: Sequence[PhotoAtom], scene: PhotoScene
    ) -> bool:
        if source.kind == "undistorted":
            return self._structure(source) is not None
        if source.kind == "structure":
            structure = self._structure(source)
            if structure is None or len(structure.species) != len(atoms):
                return False
            if not all(map(_drawn_as, structure.species, [atom.symbol for atom in atoms])):
                return False
            if not np.allclose(structure.lattice_vectors, scene.cell, atol=_SAME):
                return False
            places = structure.fractional_positions
        else:
            place = self._place(source)
            if place is None:
                return False
            places = [place] * len(atoms)
        shown = cartesian_to_fractional([atom.position for atom in atoms], scene.cell)
        apart = nearest_image_deltas(shown, places, scene.cell) @ np.asarray(scene.cell)
        return bool(np.all(np.linalg.norm(apart, axis=1) <= _SAME))

    def _with_spins(self, source: PhotoSource, atoms: Mapping[str, PhotoAtom]) -> PhotoSource:
        """``source``, marked if the spins drawn are its own and not those of a page."""

        structure = self._structure(source) if source.kind == "structure" else None
        spins = [] if structure is None else structure_atomic_spins(structure)
        if not any(spins) or len(spins) != len(source.atoms):
            return source
        drawn = [atoms[name].spin or (0.0, 0.0, 0.0) for name in source.atoms]
        return replace(
            source, spins=bool(np.allclose(drawn, [(0.0, 0.0, spin) for spin in spins], atol=1e-6))
        )

    def _digest(self, source: PhotoSource) -> str | None:
        """What tells the record of ``source`` from a changed one, or ``None`` if it is gone."""

        key = (source.kind, source.id, source.spins)
        if key not in self._digests:
            geometry: object
            if source.kind in _STRUCTURES:
                structure = self._structure(source)
                geometry = structure and [
                    list(structure.species),
                    np.asarray(structure.lattice_vectors, dtype=float).tolist(),
                    np.asarray(structure.fractional_positions, dtype=float).tolist(),
                    *([structure_atomic_spins(structure)] if source.spins else []),
                ]
            else:
                geometry = self._place(source)
            self._digests[key] = (
                None
                if geometry is None
                else hashlib.sha256(json.dumps(geometry).encode()).hexdigest()
            )
        return self._digests[key]

    def _structure(self, source: PhotoSource) -> Structure | None:
        record_id = uuid_or_none(source.id)
        return None if record_id is None else self._document.structures.get(record_id)

    def _place(self, source: PhotoSource) -> Vector | None:
        """The fractional position of a muon, or ``None`` if the project no longer has it."""

        record_id = uuid_or_none(source.id)
        if record_id is None:
            # A position that a page made up a name for, and the project does not have.
            return None
        if source.kind == "muon_site":
            generated = self._document.sites.get(record_id)
            return None if generated is None else _vector(generated.initial_fractional_position)
        if source.kind == "stopping_site":
            site = self._document.stopping_sites.get(record_id)
            return None if site is None or site.stale_reason else _vector(site.fractional_position)
        if self._relaxed is None:
            self._relaxed = _relaxed_positions(self._document)
        return self._relaxed.get(record_id)


def _drawn_as(label: str, symbol: str) -> bool:
    """Whether an atom drawn as ``symbol`` can be one of species ``label``.

    The structure viewer draws a muon as ``X``. One read from CASTEP's output has lost its
    label, so a muon may be drawn as its element too.
    """

    if symbol == "X":
        return is_muon_label(label) or label.strip().casefold().endswith(":mu")
    return (species_element_symbol(label) or label.strip()) == symbol


def _vector(place: Sequence[float]) -> Vector:
    x, y, z = (float(value) for value in place)
    return (x, y, z)


def _new_atoms(structure: Structure, looks: Looks, *, spins: bool) -> NewAtoms:
    a, b, c = (_vector(row) for row in structure.lattice_vectors)
    positions = np.asarray(structure.fractional_positions, dtype=float) @ np.array([a, b, c])
    written = structure_atomic_spins(structure) if spins else [0.0] * len(positions)
    return NewAtoms(
        tuple(
            replace(look, position=_vector(position), spin=(0.0, 0.0, spin) if spin else None)
            for look, position, spin in zip(
                looks(structure.species), positions, written, strict=True
            )
        ),
        (a, b, c),
        spins,
    )


def _relaxed_positions(document: ProjectDocument) -> dict[UUID, Vector]:
    """Where the muon of each completed relaxation ended, by its job."""

    rows = [
        row
        for definition in definitions_for_stage(
            document,
            WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        )
        for row in muon_relaxation_row_jobs(document, definition)
    ]
    completed = completed_muon_relaxation_sources(
        document,
        rows,
        run_for_job=partial(latest_run_for_job, document),
        total_energy_for_job=lambda _job_id: None,
        include_transition_states=True,
    )
    return {source.job_id: source.folded_fractional_position for source in completed}
