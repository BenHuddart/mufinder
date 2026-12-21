"""Hyperfine Coupling results: the stored payload and its hand-off to Magnetic Fields.

A completed magres job stores the muon's coupling in the physical sign
convention (see :mod:`mufinder.science.hyperfine`) and the inputs of the
Magnetic Fields contact shell: the relaxed cell, the muon and host positions
and the host Mulliken spin moments of the source muon relaxation.

The hand-off fills the contact coupling of every active-host
:class:`~mufinder.domain.models.MagneticFieldRow` whose stopping site is the
result's site, in Å^-3 per μB, computed with that row's own contact shell.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from mufinder.castep_io.magres import HyperfineTensor
from mufinder.castep_io.output_parser import parse_castep_mulliken_atomic_spins
from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.models import (
    CalculationRun,
    MagneticFieldRow,
    Result,
    StoppingSite,
    Structure,
    canonical_contact_coupling_unit,
)
from mufinder.science.hyperfine import (
    HyperfineError,
    per_angstrom3_to_per_bohr3,
    per_bohr3_to_per_angstrom3,
    contact_coupling_from_moments,
    contact_shell_tie_from_moments,
    muon_hyperfine_from_castep,
)
from mufinder.science.lattice import lattice_frac_to_cart
from mufinder.science.magnetic_fields import (
    CONTACT_COUPLING_UNIT_OPTIONS,
    MagneticFieldError,
    MagneticFieldOptions,
)
from mufinder.services.job_results import parse_numeric
from mufinder.services.project_document import ProjectDocument
from mufinder.services.source_candidates import (
    RESULT_ROW_PREFIX,
    newest_results_for_calc_type,
    result_row_key,
    run_for_result,
)
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE, HYPERFINE_MUON_SPECIES

#: The Magnetic Fields contact-shell defaults a row without stored values uses.
DEFAULT_CONTACT_NNN = MagneticFieldOptions().nnn
DEFAULT_CONTACT_RCONT = MagneticFieldOptions().rcont

#: The Magnetic Fields unit key the hand-off writes the coupling in.
HANDOFF_COUPLING_UNIT = "angstrom^-3"

NO_MULLIKEN_SPINS_WARNING = (
    "The source relaxation has no Mulliken spins; the coupling cannot be handed to Magnetic Fields."
)

#: Prefix of a Hyperfine Coupling table key for a read-only historical or orphaned result row.
HYPERFINE_RESULT_ROW_PREFIX = RESULT_ROW_PREFIX


def hyperfine_diagnostics(messages: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separate tensor warnings from notes without changing the stored CASTEP messages."""

    warnings = []
    notes = []
    for message in messages:
        text = " ".join(line.strip().strip("!") for line in message.splitlines())
        if " ".join(text.split()).casefold() == (
            "warning! fractional occupancy of states detected "
            "magnetic shielding is not implemented for metallic systems"
        ):
            notes.append(
                f"Magnetic shielding only (does not affect the hyperfine tensor)\n{message}"
            )
        else:
            warnings.append(message)
    return tuple(warnings), tuple(dict.fromkeys(notes))


def hyperfine_result_row_key(result_id: UUID | str) -> str:
    """Return the Hyperfine Coupling table key for a read-only result row."""

    return result_row_key(result_id)


def run_for_hyperfine_result(
    document: ProjectDocument | None, result: Result | None
) -> CalculationRun | None:
    """Return the calculation run owning ``result`` via ``calculation_run_id`` or ``run.result_id``."""

    return run_for_result(document, result)


def newest_hyperfine_results(
    document: ProjectDocument | None,
) -> tuple[dict[UUID, Result], list[Result]]:
    """Return ``(newest result per job_id, standalone results with no job)``.

    Matches result ownership bidirectionally via both ``result.calculation_run_id``
    and ``run.result_id == result.id``.
    """

    return newest_results_for_calc_type(document, HYPERFINE_CALC_TYPE)


def mulliken_spins_in_structure_order(
    structure: Structure, castep_path: Path | None
) -> tuple[float, ...] | None:
    """Return the Mulliken spin moment of each atom of ``structure``, in its order.

    CASTEP lists Mulliken populations species by species, in the order the
    species first appear, and by ion within a species; this undoes that
    grouping. ``None`` when the output is missing, has no spin populations, or
    lists a different number of atoms.
    """

    if castep_path is None or not castep_path.exists():
        return None
    try:
        spins = parse_castep_mulliken_atomic_spins(castep_path)
    except OSError:
        return None
    if spins is None or len(spins) != len(structure.species):
        return None
    species_order = list(dict.fromkeys(structure.species))
    castep_order = [
        index
        for species in species_order
        for index, atom_species in enumerate(structure.species)
        if atom_species == species
    ]
    ordered = [0.0] * len(spins)
    for spin, index in zip(spins, castep_order, strict=True):
        ordered[index] = float(spin)
    return tuple(ordered)


def contact_shell_inputs(
    structure: Structure, spins: Sequence[float] | None
) -> dict[str, Any] | None:
    """Return the stored contact-shell inputs of a relaxed muon structure.

    The cell, the muon's and the host ions' Cartesian positions (Å), and the
    host spin moments (μB). ``None`` without spins or without exactly one muon.
    """

    if spins is None:
        return None
    muon_indices = [
        index
        for index, species in enumerate(structure.species)
        if species == HYPERFINE_MUON_SPECIES
    ]
    if len(muon_indices) != 1:
        return None
    lattice = [[float(value) for value in row] for row in structure.lattice_vectors]
    cartesian = [
        [float(value) for value in lattice_frac_to_cart(position, lattice)]
        for position in structure.fractional_positions
    ]
    hosts = [index for index in range(len(structure.species)) if index != muon_indices[0]]
    return {
        "lattice_vectors_ang": lattice,
        "muon_cartesian_ang": cartesian[muon_indices[0]],
        "host_cartesian_ang": [cartesian[index] for index in hosts],
        "host_moments_muB": [float(spins[index]) for index in hosts],
    }


def hyperfine_result_payload(
    tensor: HyperfineTensor,
    *,
    shell: Mapping[str, Any] | None,
    source: Mapping[str, str | None],
) -> dict[str, Any]:
    """Return the stored payload of a completed hyperfine job.

    ``source`` names the relaxed site the job ran on (``source_site_id``,
    ``source_relaxation_job_id``, ``relaxed_structure_id``, ``charge_state``).
    """

    muon = muon_hyperfine_from_castep(tensor)
    return {
        "tensor_mhz": [list(row) for row in muon.tensor_mhz],
        "isotropic_mhz": muon.isotropic_mhz,
        "dipolar_principal_mhz": list(muon.dipolar_principal_mhz),
        "contact_field_T": muon.contact_field_t,
        "spin_density_bohr3": per_angstrom3_to_per_bohr3(muon.spin_density_angstrom3),
        "contact_shell": dict(shell) if shell is not None else None,
        **{key: value for key, value in source.items()},
    }


@dataclass(frozen=True, slots=True)
class HyperfineValueTexts:
    """A hyperfine result's numbers as the ``Hyperfine Jobs`` table shows them.

    ``A_iso`` and the dipolar principal values in MHz to two decimals, the
    contact field in tesla to four; a value the result does not hold is ``""``.
    The Journal's ``Hyperfine coupling calculated`` entry reads the same texts.
    """

    isotropic_mhz: str
    contact_field_T: str
    dipolar_mhz: str


def hyperfine_value_texts(data: Mapping[str, Any]) -> HyperfineValueTexts:
    """Return the shown texts of ``data``'s ``isotropic_mhz``, ``contact_field_T`` and
    ``dipolar_principal_mhz``, the keys of a stored hyperfine payload."""

    dipolar = data.get("dipolar_principal_mhz")
    parts = [_value_text(value, "{:.2f}") for value in dipolar] if isinstance(dipolar, list) else []
    return HyperfineValueTexts(
        isotropic_mhz=_value_text(data.get("isotropic_mhz"), "{:.2f}"),
        contact_field_T=_value_text(data.get("contact_field_T"), "{:.4f}"),
        dipolar_mhz=", ".join(part for part in parts if part),
    )


def _value_text(value: object, template: str) -> str:
    number = parse_numeric(value)
    return "" if number is None else template.format(number)


def hyperfine_results(document: ProjectDocument | None) -> list[Result]:
    """Return the project's hyperfine results in storage order."""

    if document is None:
        return []
    return [
        result for result in document.results.values() if result.result_type == HYPERFINE_CALC_TYPE
    ]


def handoff_unavailable_reason(result: Result | None) -> str:
    """Return why ``result`` cannot be handed to Magnetic Fields, or ``""`` when it can."""

    if result is None or result.result_type != HYPERFINE_CALC_TYPE:
        return "Select one hyperfine result."
    data = result.data if isinstance(result.data, Mapping) else {}
    if not isinstance(data.get("contact_shell"), Mapping):
        return NO_MULLIKEN_SPINS_WARNING
    return ""


@dataclass(frozen=True, slots=True)
class HandoffTarget:
    """One :class:`MagneticFieldRow` the hyperfine hand-off would fill.

    ``row_id`` identifies the target row on the active host. ``coupling`` is
    the new value in Å^-3 per μB, or ``None`` with ``error`` set when the
    row's contact shell cannot give one. ``warning`` says why the coupling is
    ambiguous when the row's Contact neighbours split ions with different DFT
    moments that tie for the shell's last place.
    """

    title: str
    row_id: UUID
    existing_text: str
    existing_unit: str
    coupling: float | None
    existing_value: float | None = None
    error: str = ""
    warning: str = ""

    @property
    def new_text(self) -> str:
        return "" if self.coupling is None else format_coupling(self.coupling)

    @property
    def existing_display(self) -> str:
        """The row's current coupling with its unit label."""

        label = dict(CONTACT_COUPLING_UNIT_OPTIONS).get(self.existing_unit, self.existing_unit)
        return f"{self.existing_text.strip()} {label}".strip()

    @property
    def overwrites(self) -> bool:
        """Whether the row holds a different nonzero coupling the hand-off would replace.

        An empty or zero coupling, the row's default for no contact term, is
        filled without asking. Stored numeric values are compared at full
        precision rather than by their formatted display strings.
        """

        if self.coupling is None:
            return False
        if self.existing_value is not None:
            if abs(float(self.existing_value)) <= 1e-15:
                return False
            if self.existing_unit != HANDOFF_COUPLING_UNIT:
                return True
            return float(self.existing_value) != float(self.coupling)
        if not self.existing_text.strip():
            return False
        try:
            existing_num = float(self.existing_text)
        except ValueError:
            return (
                self.existing_text.strip() != self.new_text
                or self.existing_unit != HANDOFF_COUPLING_UNIT
            )
        if abs(existing_num) <= 1e-15:
            return False
        if self.existing_unit != HANDOFF_COUPLING_UNIT:
            return True
        return existing_num != float(self.coupling)


@dataclass(frozen=True, slots=True)
class HyperfinePrefillCandidate:
    """One completed Hyperfine Coupling result usable to fill a row's contact coupling."""

    result_id: UUID
    label: str
    coupling_angstrom3: float
    warning: str = ""

    @property
    def coupling_text(self) -> str:
        return format_coupling(self.coupling_angstrom3)


def _hyperfine_result_matches_row(
    document: ProjectDocument,
    row: MagneticFieldRow,
    data: Mapping[str, Any],
) -> bool:
    if row.stopping_site_id is None:
        return False
    site = document.stopping_sites.get(row.stopping_site_id)
    if site is None:
        return False
    from mufinder.services.magnetic_field_rows import row_relaxed_structure_id

    relaxed_id = row_relaxed_structure_id(document, row)
    result_relaxed_id = data.get("relaxed_structure_id")
    has_result_relaxed_id = result_relaxed_id is not None and str(result_relaxed_id).strip() != ""
    if relaxed_id is not None and has_result_relaxed_id:
        return _same_id(result_relaxed_id, relaxed_id)
    if site.representative_job_id is not None and _same_id(
        data.get("source_relaxation_job_id"), site.representative_job_id
    ):
        return True
    if site.representative_site_id is not None and _same_id(
        data.get("source_site_id"), site.representative_site_id
    ):
        return True
    return False


def _hyperfine_candidate_base_label(document: ProjectDocument, result: Result) -> str:
    run = run_for_hyperfine_result(document, result)
    if run is not None:
        job = document.jobs.get(run.job_id)
        if job is not None and job.label.strip():
            return job.label.strip()
    data = result.data if isinstance(result.data, Mapping) else {}
    raw_charge = str(data.get("charge_state", "") or "").strip()
    if raw_charge:
        return f"Hyperfine result ({muon_charge_state_label(raw_charge)})"
    return "Hyperfine result"


def hyperfine_prefill_candidates_for_row(
    document: ProjectDocument | None,
    row: MagneticFieldRow | None,
    *,
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
) -> tuple[list[HyperfinePrefillCandidate], str]:
    """Return completed Hyperfine Coupling couplings matching ``row`` and any unavailable reason.

    Evaluates each matching result's spin density against ``(contact_nnn, contact_rcont)``
    (falling back to the row's contact-shell settings, then defaults). Returns
    ``(candidates, unavailable_reason)`` where ``unavailable_reason`` is empty whenever
    at least one candidate is usable.
    """

    if document is None or row is None:
        return [], "No calculation row selected."
    if row.stopping_site_id is None:
        return (
            [],
            "Fill from Hyperfine Coupling is only available for sites from a structural relaxation.",
        )
    site = document.stopping_sites.get(row.stopping_site_id)
    if site is None:
        return [], "The selected stopping site is no longer in the project."

    nnn = _int_or(
        row.contact_nnn if contact_nnn is None else contact_nnn,
        DEFAULT_CONTACT_NNN,
    )
    rcont = _float_or(
        row.contact_rcont if contact_rcont is None else contact_rcont,
        DEFAULT_CONTACT_RCONT,
    )
    newest_by_job, standalone = newest_hyperfine_results(document)
    all_results: list[Result] = [*newest_by_job.values(), *standalone]

    candidates: list[HyperfinePrefillCandidate] = []
    failure_reasons: list[str] = []
    matched_any = False
    for result in all_results:
        data = result.data if isinstance(result.data, Mapping) else {}
        if not _hyperfine_result_matches_row(document, row, data):
            continue
        matched_any = True
        reason = handoff_unavailable_reason(result)
        if reason:
            failure_reasons.append(reason)
            continue
        shell = data["contact_shell"]
        try:
            spin_density_angstrom3 = per_bohr3_to_per_angstrom3(data["spin_density_bohr3"])
            shell_inputs = {
                "muon_cartesian": shell["muon_cartesian_ang"],
                "ion_cartesian": shell["host_cartesian_ang"],
                "ion_moments_mub": shell["host_moments_muB"],
                "lattice_vectors": shell["lattice_vectors_ang"],
                "nnn": nnn,
                "rcont": rcont,
            }
            coupling = contact_coupling_from_moments(spin_density_angstrom3, **shell_inputs)
            warning = contact_shell_tie_from_moments(**shell_inputs)
        except (HyperfineError, MagneticFieldError, KeyError, TypeError, ValueError) as exc:
            failure_reasons.append(str(exc))
            continue
        base_label = _hyperfine_candidate_base_label(document, result)
        candidates.append(
            HyperfinePrefillCandidate(
                result_id=result.id,
                label=f"{base_label} ({format_coupling(coupling)} Å⁻³)",
                coupling_angstrom3=float(coupling),
                warning=warning,
            )
        )

    if candidates:
        candidates.sort(key=lambda item: item.label.casefold())
        return candidates, ""
    if matched_any and failure_reasons:
        return [], failure_reasons[0]
    return [], "No completed Hyperfine Coupling results match this site."


def format_coupling(value: float) -> str:
    """Format a coupling in Å^-3 per μB the way the hand-off writes it."""

    return f"{float(value):.6g}"


def compute_hyperfine_coupling_for_shell(
    result: Result,
    *,
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
) -> tuple[float, str]:
    """Compute ``(coupling_angstrom3, tie_warning)`` for ``result`` with ``(nnn, rcont)``.

    Raises :class:`HyperfineError` when ``result`` cannot be handed over or the
    shell cannot yield a coupling.
    """

    reason = handoff_unavailable_reason(result)
    if reason:
        raise HyperfineError(reason)
    data = result.data
    shell = data["contact_shell"]
    spin_density_angstrom3 = per_bohr3_to_per_angstrom3(data["spin_density_bohr3"])
    nnn = _int_or(contact_nnn, DEFAULT_CONTACT_NNN)
    rcont = _float_or(contact_rcont, DEFAULT_CONTACT_RCONT)
    shell_inputs = {
        "muon_cartesian": shell["muon_cartesian_ang"],
        "ion_cartesian": shell["host_cartesian_ang"],
        "ion_moments_mub": shell["host_moments_muB"],
        "lattice_vectors": shell["lattice_vectors_ang"],
        "nnn": nnn,
        "rcont": rcont,
    }
    try:
        coupling = contact_coupling_from_moments(spin_density_angstrom3, **shell_inputs)
        warning = contact_shell_tie_from_moments(**shell_inputs)
    except (MagneticFieldError, KeyError, TypeError, ValueError) as exc:
        raise HyperfineError(str(exc)) from exc
    return float(coupling), warning


def find_stopping_site_for_hyperfine_result(
    document: ProjectDocument, result: Result
) -> StoppingSite | None:
    """Return the active-host :class:`StoppingSite` matching ``result``, or ``None``."""

    data = result.data if isinstance(result.data, Mapping) else {}
    host_id = document.project.host_structure_id
    from mufinder.services.magnetic_field_rows import row_relaxed_structure_id

    matches: list[StoppingSite] = []
    for site in document.stopping_sites.values():
        if host_id is not None and site.host_structure_id not in (None, host_id):
            continue
        if site.stale_reason:
            continue
        probe = MagneticFieldRow(host_structure_id=host_id, stopping_site_id=site.id)
        relaxed_id = row_relaxed_structure_id(document, probe)
        result_relaxed_id = data.get("relaxed_structure_id")
        has_result_relaxed_id = (
            result_relaxed_id is not None and str(result_relaxed_id).strip() != ""
        )
        matched = False
        if relaxed_id is not None and has_result_relaxed_id:
            matched = _same_id(result_relaxed_id, relaxed_id)
        elif site.representative_job_id is not None and _same_id(
            data.get("source_relaxation_job_id"), site.representative_job_id
        ):
            matched = True
        elif site.representative_site_id is not None and _same_id(
            data.get("source_site_id"), site.representative_site_id
        ):
            matched = True
        if matched:
            matches.append(site)
    if not matches:
        return None
    matches.sort(key=lambda item: (not item.pinned, item.rank, str(item.id)))
    return matches[0]


def plan_magnetic_field_handoff(document: ProjectDocument, result: Result) -> list[HandoffTarget]:
    """Return every active-host :class:`MagneticFieldRow` whose stopping site is ``result``'s site.

    Raises :class:`HyperfineError` when ``result`` cannot be handed over (see
    :func:`handoff_unavailable_reason`).
    """

    reason = handoff_unavailable_reason(result)
    if reason:
        raise HyperfineError(reason)
    from mufinder.services.magnetic_field_rows import list_magnetic_field_rows

    data = result.data
    targets: list[HandoffTarget] = []
    for row in list_magnetic_field_rows(document):
        if not _hyperfine_result_matches_row(document, row, data):
            continue
        coupling: float | None = None
        error = ""
        warning = ""
        try:
            coupling, warning = compute_hyperfine_coupling_for_shell(
                result,
                contact_nnn=row.contact_nnn,
                contact_rcont=row.contact_rcont,
            )
        except HyperfineError as exc:
            error = str(exc)
        existing_text = (
            ""
            if abs(float(row.contact_coupling)) <= 1e-15
            else format_coupling(row.contact_coupling)
        )
        existing_unit = canonical_contact_coupling_unit(row.contact_coupling_unit, strict=False)
        targets.append(
            HandoffTarget(
                title=row.label or "Untitled row",
                row_id=row.id,
                existing_text=existing_text,
                existing_unit=existing_unit,
                coupling=coupling,
                existing_value=float(row.contact_coupling),
                error=error,
                warning=warning,
            )
        )
    return targets


def apply_magnetic_field_handoff(
    document: ProjectDocument, targets: Sequence[HandoffTarget]
) -> int:
    """Write each target's coupling into its :class:`MagneticFieldRow`; return how many were filled.

    Targets with an error are skipped. Updating a completed row's coupling
    changes its input fingerprint so it projects ``edited`` until recalculated;
    existing field, dipolar-tensor, and nuclear-width results are preserved.
    """

    from mufinder.services.magnetic_field_rows import update_row

    changed = 0
    for target in targets:
        if target.coupling is None or target.row_id not in document.magnetic_field_rows:
            continue
        row = document.magnetic_field_rows[target.row_id]
        new_coupling = float(target.coupling)
        current_unit = canonical_contact_coupling_unit(row.contact_coupling_unit, strict=False)
        if float(row.contact_coupling) == new_coupling and current_unit == HANDOFF_COUPLING_UNIT:
            continue
        update_row(
            document,
            target.row_id,
            contact_coupling=new_coupling,
            contact_coupling_unit=HANDOFF_COUPLING_UNIT,
        )
        changed += 1
    return changed


def _same_id(left: object, right: object) -> bool:
    try:
        return left is not None and right is not None and UUID(str(left)) == UUID(str(right))
    except ValueError:
        return False


def _int_or(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return default


def _float_or(value: object, default: float) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


__all__ = [
    "HANDOFF_COUPLING_UNIT",
    "HandoffTarget",
    "HyperfinePrefillCandidate",
    "HyperfineValueTexts",
    "NO_MULLIKEN_SPINS_WARNING",
    "apply_magnetic_field_handoff",
    "compute_hyperfine_coupling_for_shell",
    "contact_shell_inputs",
    "find_stopping_site_for_hyperfine_result",
    "format_coupling",
    "handoff_unavailable_reason",
    "hyperfine_prefill_candidates_for_row",
    "hyperfine_result_payload",
    "hyperfine_results",
    "hyperfine_value_texts",
    "hyperfine_diagnostics",
    "mulliken_spins_in_structure_order",
    "plan_magnetic_field_handoff",
]
