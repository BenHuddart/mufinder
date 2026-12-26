"""The symmetry operations a muon hop may use in a collinear magnet.

The Energy Barriers science relates muon positions, hops, transition-state
candidates and Hessian modes by symmetry operations of the pristine host. In a
host with a collinear spin pattern and no spin-orbit coupling, the operations
that relate states of equal energy depend on the muon's charge state:

- a positive muon has no electron spin of its own, so an operation that keeps the
  host's spin pattern, or reverses every spin of it, gives a state of the same
  energy;
- muonium carries an unpaired electron whose spin is set relative to the host's,
  so only the operations that keep the host's spin pattern are used;
- without usable collinear spins every crystal operation is used; the label says
  why when the host has spins that cannot be used.

:func:`spin_symmetry` is the one place that applies this policy. Its callers pass
the charge state and use the operations and the label it returns; none of them
filters operations by spin itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, canonical_charge_state
from mufinder.domain.magnetic_properties import has_nonzero_spins
from mufinder.science.lattice import wrap_fractional_array as _wrap_unit
from mufinder.science.spglib_compat import SpglibCell, SymmetryOperations, symmetry_operations

#: Two spins match when they differ by at most this fraction of the largest spin
#: magnitude: loose enough for spins read from calculated populations (2.97 against
#: -2.96), tight enough to tell sublattices of a ferrimagnet apart.
SPIN_MATCH_RELATIVE_TOLERANCE = 0.05


class SpinSymmetryPolicy(StrEnum):
    """Which operations of the pristine host relate muon states of equal energy."""

    #: Positive muon in a collinear magnet: operations that keep the spin pattern or
    #: reverse all of it.
    KEEP_OR_REVERSE_SPINS = "keep_or_reverse_spins"
    #: Muonium in a collinear magnet: operations that keep the spin pattern.
    KEEP_SPINS = "keep_spins"
    #: No usable collinear spins: every crystal operation.
    CRYSTAL = "crystal"


#: The label of each policy, to be read inside a sentence. A host with spins that
#: cannot be used adds why to the crystal label (:attr:`SpinSymmetry.label`).
SPIN_SYMMETRY_LABELS = {
    SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS: "spin-preserving and spin-reversing symmetry",
    SpinSymmetryPolicy.KEEP_SPINS: "spin-preserving symmetry",
    SpinSymmetryPolicy.CRYSTAL: "crystal symmetry",
}
#: Why a host's spins cannot be used, for :attr:`SpinSymmetry.unusable_spins`.
NON_COLLINEAR_SPINS = "host spins are not collinear"
MISMATCHED_SPINS = "host spins do not match its atoms"


@dataclass(frozen=True, slots=True, eq=False)
class SpinSymmetry:
    """The operations :func:`spin_symmetry` chose, the policy it applied and how many the crystal has."""

    rotations: np.ndarray
    translations: np.ndarray
    policy: SpinSymmetryPolicy
    crystal_operation_count: int
    #: Why the host's spins could not be used, when it has spins; empty otherwise.
    unusable_spins: str = ""

    @property
    def operations(self) -> SymmetryOperations:
        """The operations as ``(rotations, translations)``."""

        return self.rotations, self.translations

    @property
    def label(self) -> str:
        """Which policy applied, for a sentence such as "Hops use …".

        Crystal symmetry chosen because the host's spins cannot be used says why:
        "crystal symmetry (host spins are not collinear)".
        """

        label = SPIN_SYMMETRY_LABELS[self.policy]
        return f"{label} ({self.unusable_spins})" if self.unusable_spins else label

    @property
    def lowers_crystal_symmetry(self) -> bool:
        """Whether the spins leave fewer operations than the crystal has."""

        return len(self.rotations) < self.crystal_operation_count


def spin_policy_for_charge_state(charge_state: str | None) -> SpinSymmetryPolicy:
    """The policy for a host with usable collinear spins and a muon in ``charge_state``.

    Muonium keeps the host's spins; every other charge state, including an unknown
    one, is treated as a positive muon.
    """

    if canonical_charge_state(charge_state) == MUONIUM_CHARGE_STATE:
        return SpinSymmetryPolicy.KEEP_SPINS
    return SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS


def usable_collinear_spins(spins: Sequence[float] | None, atom_count: int) -> bool:
    """Whether ``spins`` give one collinear spin per atom with at least one nonzero."""

    return spins is not None and len(spins) == int(atom_count) and has_nonzero_spins(spins)


def spin_symmetry(
    cell: SpglibCell,
    spins: Sequence[float] | None,
    *,
    charge_state: str | None,
    symprec: float,
    unusable_spins: str = "",
) -> SpinSymmetry | None:
    """Return the operations of ``cell`` that a muon in ``charge_state`` may use.

    ``spins`` are the cell's collinear per-atom spins (zero for an atom without a
    moment), or ``None`` when the host has none or non-collinear moments. With
    usable spins (:func:`usable_collinear_spins`) an operation is kept when it maps
    every atom onto one with the same spin, or, for a positive muon, every atom onto
    one with the opposite spin. Otherwise every crystal operation is kept, and the
    result's :attr:`SpinSymmetry.unusable_spins` is ``unusable_spins`` (the caller's
    reason, such as :data:`NON_COLLINEAR_SPINS`), or :data:`MISMATCHED_SPINS` for
    nonzero spins of the wrong length. Returns ``None`` when the crystal symmetry
    cannot be detected.
    """

    from scipy.spatial import cKDTree

    operations = symmetry_operations(cell, symprec=float(symprec))
    if operations is None:
        return None
    rotations, translations = (np.asarray(array) for array in operations)
    count = len(rotations)
    positions = np.asarray(cell[1], dtype=float)
    if not usable_collinear_spins(spins, len(positions)):
        if not unusable_spins and spins is not None and has_nonzero_spins(spins):
            unusable_spins = MISMATCHED_SPINS
        return SpinSymmetry(
            rotations, translations, SpinSymmetryPolicy.CRYSTAL, count, unusable_spins
        )
    policy = spin_policy_for_charge_state(charge_state)
    values = np.asarray(spins, dtype=float)
    atol = SPIN_MATCH_RELATIVE_TOLERANCE * float(np.max(np.abs(values)))
    wrapped = _wrap_unit(positions)
    tree = cKDTree(wrapped, boxsize=1.0)
    keep = []
    for rotation, translation in zip(rotations, translations, strict=True):
        # Crystal operations map atoms onto atoms of the same element, so the
        # nearest atom to each image is its image.
        _distances, images = tree.query(_wrap_unit(wrapped @ rotation.T + translation))
        mapped = values[images]
        same = bool(np.allclose(mapped, values, rtol=0.0, atol=atol))
        reversed_ = policy is SpinSymmetryPolicy.KEEP_OR_REVERSE_SPINS and bool(
            np.allclose(mapped, -values, rtol=0.0, atol=atol)
        )
        keep.append(same or reversed_)
    mask = np.asarray(keep, dtype=bool)
    return SpinSymmetry(rotations[mask], translations[mask], policy, count)


__all__ = [
    "MISMATCHED_SPINS",
    "NON_COLLINEAR_SPINS",
    "SPIN_MATCH_RELATIVE_TOLERANCE",
    "SPIN_SYMMETRY_LABELS",
    "SpinSymmetry",
    "SpinSymmetryPolicy",
    "spin_policy_for_charge_state",
    "spin_symmetry",
    "usable_collinear_spins",
]
