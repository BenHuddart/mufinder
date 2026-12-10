"""Small shared helpers private to the workflow package.

These consolidate a handful of byte-identical fragments that had been copied
across the ``expand_*`` workflow modules (and one app-layer adapter). Keeping
them here avoids drift while leaving the domain-specific logic in each workflow
module untouched.

This module must not import from any other workflow submodule; the helpers are
deliberately self-contained so importing ``_common`` never risks a cycle.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import math
from numbers import Real
from typing import TYPE_CHECKING

from mufinder.castep_io.schema import canonical_keyword_name
from mufinder.castep_io.types import BlockSection
from mufinder.castep_io.validators import normalize_position_species

if TYPE_CHECKING:
    from .types import CellTemplate, ParamTemplate, StructureSpec

_CONSTRAINT_VECTOR_ZERO_TOL = 1e-12
_CONSTRAINT_RANK_RTOL = 1e-6
_CONSTRAINT_ORTHO_TOL = 1e-12


def format_value_token(value: float) -> str:
    """Format a numeric value as a filesystem/label-safe token.

    Renders ``value`` with ``f"{value:.12g}"`` and then replaces ``"."`` with
    ``"p"`` and ``"-"`` with ``"m"`` so the token is safe to embed in job
    labels and file names (e.g. ``-1.5`` -> ``m1p5``).
    """

    token = f"{value:.12g}"
    token = token.replace(".", "p")
    token = token.replace("-", "m")
    return token


def require_jobs(items: Sequence[object], what: str) -> None:
    """Raise ``ValueError`` if ``items`` is empty.

    Standardizes the "at least one X must be configured" guard shared by the
    workflow ``expand_*`` functions. ``what`` names the missing item, e.g.
    ``"NEB job"`` or ``"muon position"``.
    """

    if not items:
        raise ValueError(f"At least one {what} must be configured.")


def frozen_host_phonon_constraints_block(
    structure: StructureSpec,
    muon_species: str = "H:mu",
) -> BlockSection:
    """Build an ``IONIC_CONSTRAINTS`` block freezing every non-muon atom for ``TASK : PHONON``.

    Unlike ``TASK : GEOMETRYOPTIMIZATION`` (which interprets each constraint ID as one
    linear displacement equation), CASTEP's constrained finite-displacement phonon mode
    freezes all three Cartesian coordinates of an atom using one uniquely numbered
    ``(cid, species, species_1based_index, 1, 1, 1)`` row per frozen atom in emitted
    ``POSITIONS_FRAC`` order, using CASTEP's 1-based per-species index.
    """

    if not isinstance(muon_species, str) or not muon_species.strip():
        raise ValueError("muon_species must be a non-empty species label.")
    normalized_muon = normalize_position_species(muon_species)

    species_counts: dict[str, int] = {}
    muon_count = 0
    rows: list[tuple[int, str, int, int, int, int]] = []

    for position in structure.positions_frac.positions:
        species = normalize_position_species(position.species)
        species_counts[species] = species_counts.get(species, 0) + 1
        ion_index = species_counts[species]
        if species == normalized_muon:
            muon_count += 1
            continue
        rows.append((len(rows) + 1, species, ion_index, 1, 1, 1))

    if muon_count == 0:
        raise ValueError(
            f"Structure has no atom matching muon species {muon_species!r}; "
            f"cannot build frozen-host IONIC_CONSTRAINTS. Present species: "
            f"{sorted(species_counts)}."
        )
    if muon_count != 1:
        raise ValueError(
            f"Expected exactly one {muon_species!r} atom for frozen-host phonon constraints, "
            f"found {muon_count}."
        )
    if not rows:
        raise ValueError(
            "Cannot build frozen-host IONIC_CONSTRAINTS: structure contains no host atoms."
        )
    return BlockSection("ionic_constraints", tuple(rows))


def constrained_muon_relaxation_constraints_block(
    structure: StructureSpec,
    muon_species: str,
    constraint_normals_cartesian: Sequence[Sequence[float]],
    *,
    anchor_host_centroid: bool = True,
) -> BlockSection:
    """Build an ``IONIC_CONSTRAINTS`` block for a constrained muon relaxation.

    Emits uniquely numbered linear constraints on ``muon_species`` along the
    1 to 3 orthonormal Cartesian constraint normals. When
    ``anchor_host_centroid`` is true, appends three shared-ID unweighted
    host-centroid constraints (``sum_{I in host} dx_I = 0``, ``dy_I = 0``,
    ``dz_I = 0``) so the host lattice cannot translate rigidly when CASTEP
    disables ``FIX_COM``.
    """

    if not isinstance(muon_species, str) or not muon_species.strip():
        raise ValueError("muon_species must be a non-empty species label.")
    normalized_muon = normalize_position_species(muon_species)

    species_counts: dict[str, int] = {}
    muon_atoms: list[tuple[str, int]] = []
    host_atoms: list[tuple[str, int]] = []

    for position in structure.positions_frac.positions:
        species = normalize_position_species(position.species)
        species_counts[species] = species_counts.get(species, 0) + 1
        ion_index = species_counts[species]
        if species == normalized_muon:
            muon_atoms.append((species, ion_index))
        else:
            host_atoms.append((species, ion_index))

    if not muon_atoms:
        raise ValueError(
            f"Structure has no atom matching muon species {muon_species!r}; "
            f"cannot build constrained-relaxation IONIC_CONSTRAINTS. Present species: "
            f"{sorted(species_counts)}."
        )
    if len(muon_atoms) != 1:
        raise ValueError(
            f"Expected exactly one {muon_species!r} atom for constrained muon relaxation, "
            f"found {len(muon_atoms)}."
        )
    if anchor_host_centroid and not host_atoms:
        raise ValueError("Cannot anchor host centroid: structure contains no host atoms.")

    orthonormal_normals = _orthonormalize_constraint_normals(constraint_normals_cartesian)

    muon_label, muon_ion_index = muon_atoms[0]
    rows: list[tuple[int, str, int, int | float, int | float, int | float]] = []
    cid = 1
    for nx, ny, nz in orthonormal_normals:
        rows.append((cid, muon_label, muon_ion_index, nx, ny, nz))
        cid += 1

    if anchor_host_centroid:
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            for host_species, host_ion_index in host_atoms:
                rows.append((cid, host_species, host_ion_index, axis[0], axis[1], axis[2]))
            cid += 1

    return BlockSection("ionic_constraints", tuple(rows))


def _orthonormalize_constraint_normals(
    normals: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    if isinstance(normals, (str, bytes)):
        raise ValueError("Constraint normal vectors must be a sequence of 3-component vectors.")
    try:
        normal_items = tuple(normals)
    except TypeError as exc:
        raise ValueError(
            "Constraint normal vectors must be a sequence of 3-component vectors."
        ) from exc
    if not 1 <= len(normal_items) <= 3:
        raise ValueError(
            f"Expected between 1 and 3 constraint normal vectors, received {len(normal_items)}."
        )

    import numpy as np

    normalized_rows: list[tuple[float, float, float]] = []
    for index, raw_vector in enumerate(normal_items, start=1):
        if isinstance(raw_vector, (str, bytes)):
            raise ValueError(
                f"Constraint normal vector {index} must contain 3 Cartesian components."
            )
        try:
            raw_components = tuple(raw_vector)
        except TypeError as exc:
            raise ValueError(
                f"Constraint normal vector {index} must contain 3 Cartesian components."
            ) from exc
        if len(raw_components) != 3:
            raise ValueError(
                f"Constraint normal vector {index} must contain 3 Cartesian components, "
                f"received {len(raw_components)}."
            )
        components: list[float] = []
        for component in raw_components:
            if isinstance(component, bool) or not isinstance(component, Real):
                raise ValueError(
                    f"Constraint normal vector {index} must contain finite numeric components."
                )
            value = float(component)
            if not math.isfinite(value):
                raise ValueError(
                    f"Constraint normal vector {index} must contain finite numeric components."
                )
            components.append(value)

        vx, vy, vz = components
        norm = math.hypot(vx, vy, vz)
        if norm <= _CONSTRAINT_VECTOR_ZERO_TOL:
            raise ValueError(f"Constraint normal vector {index} must be non-zero.")
        normalized_rows.append((vx / norm, vy / norm, vz / norm))

    matrix = np.asarray(normalized_rows, dtype=float)
    u_mat, singular_values, vt_mat = np.linalg.svd(matrix, full_matrices=False)
    if (
        singular_values[0] <= _CONSTRAINT_VECTOR_ZERO_TOL
        or singular_values[-1] <= _CONSTRAINT_RANK_RTOL * singular_values[0]
    ):
        raise ValueError(
            "Constraint normal vectors must be linearly independent and well-conditioned."
        )

    # Polar factor Q = U @ Vt is the nearest orthonormal basis to the normalized
    # inputs: it spans the exact same subspace while preserving already-orthonormal
    # input directions and signs.
    basis = u_mat @ vt_mat
    orthogonality_error = float(np.max(np.abs((basis @ basis.T) - np.eye(len(normalized_rows)))))
    subspace_residual = float(np.max(np.abs(matrix - ((matrix @ basis.T) @ basis))))
    if orthogonality_error > _CONSTRAINT_ORTHO_TOL or subspace_residual > _CONSTRAINT_ORTHO_TOL:
        raise ValueError("Constraint normal vectors could not be orthonormalized within tolerance.")

    return tuple(tuple(0.0 if float(item) == 0.0 else float(item) for item in row) for row in basis)


def _is_truthy_castep_bool(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"", "true", "t", ".true.", "yes", "1"}:
            return True
        if token in {"false", "f", ".false.", "no", "0"}:
            return False
        return True
    if isinstance(value, (int, float)):
        return bool(value)
    return True


def refuse_effective_fix_all_ions(
    templates: Sequence[CellTemplate | None],
    *,
    owner: str,
) -> None:
    """Raise ``ValueError`` when the effective ``FIX_ALL_IONS`` value across ``templates`` is true."""

    effective: object | None = None
    has_value = False
    for template in templates:
        if template is None:
            continue
        for cleared in getattr(template, "cleared_keywords", ()):
            if canonical_keyword_name("cell", str(cleared)) == "fix_all_ions":
                effective = None
                has_value = False
        for assignment in template.extra_scalars:
            if canonical_keyword_name("cell", assignment.name) == "fix_all_ions":
                effective = assignment.value
                has_value = True
    if has_value and _is_truthy_castep_bool(effective):
        raise ValueError(
            f"FIX_ALL_IONS : TRUE cannot be used when {owner} controls IONIC_CONSTRAINTS."
        )


def refuse_position_block_overrides(
    templates: Sequence[CellTemplate | None],
    *,
    owner: str,
) -> None:
    """Raise ``ValueError`` when any cell template replaces ``POSITIONS_FRAC`` or ``POSITIONS_ABS``."""

    for template in templates:
        if template is None:
            continue
        if template.positions_frac is not None:
            raise ValueError(
                f"POSITIONS_FRAC cannot be overridden when {owner} controls IONIC_CONSTRAINTS."
            )
        if template.positions_abs is not None:
            raise ValueError(
                f"POSITIONS_ABS cannot be overridden when {owner} controls IONIC_CONSTRAINTS."
            )
        for block in template.extra_blocks:
            canonical = canonical_keyword_name("cell", block.name)
            if canonical in {"positions_frac", "positions_abs"}:
                raise ValueError(
                    f"{canonical.upper()} cannot be overridden when {owner} controls "
                    "IONIC_CONSTRAINTS."
                )


def refuse_controlled_cell_overrides(
    template: CellTemplate | None,
    controlled_keywords: Collection[str],
    *,
    owner: str,
) -> None:
    """Raise ``ValueError`` when ``template`` overrides or clears a controlled cell keyword."""

    if template is None or not controlled_keywords:
        return
    controlled = {canonical_keyword_name("cell", name) for name in controlled_keywords}
    for assignment in template.extra_scalars:
        canonical = canonical_keyword_name("cell", assignment.name)
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )
    for block in template.extra_blocks:
        canonical = canonical_keyword_name("cell", block.name)
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )
    for cleared in getattr(template, "cleared_keywords", ()):
        canonical = canonical_keyword_name("cell", str(cleared))
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )


def refuse_controlled_param_overrides(
    template: ParamTemplate | None,
    controlled_keywords: Collection[str],
    *,
    owner: str,
) -> None:
    """Raise ``ValueError`` when ``template`` overrides or clears a controlled param keyword."""

    if template is None or not controlled_keywords:
        return
    controlled = {canonical_keyword_name("param", name) for name in controlled_keywords}
    for assignment in template.keywords:
        canonical = canonical_keyword_name("param", assignment.name)
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )
    for block in template.extra_blocks:
        canonical = canonical_keyword_name("param", block.name)
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )
    for cleared in template.cleared_keywords:
        canonical = canonical_keyword_name("param", cleared)
        if canonical in controlled:
            raise ValueError(
                f"{canonical.upper()} is controlled by {owner} and cannot be overridden or cleared."
            )
