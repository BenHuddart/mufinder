"""Readings from stored quantum-phonon result payloads.

A completed quantum-phonon job stores its derived analysis as ``Result.data``:
the muon ZPE, the three selected muon modes under ``muon_zpe_modes`` (each
``mode_index``, ``frequency_cm``, ``participation``, ``zpe_eV`` and
``width_A``), and the ``w1_entanglement_witness`` with the definition it was
computed with under ``w1_definition``.

The readers here take that payload and return the values the views display.
:func:`w1_from_result_data` returns the witness in the definition of
:func:`mufinder.science.quantum_phonons.w1_entanglement_witness`, ``P - 3``: a
payload stored without ``w1_definition`` holds a witness computed with an
earlier formula, so its value is recomputed from the stored mode
participations. :func:`mode_widths_from_result_data` returns the zero-point
width of each selected mode, computing it from ``frequency_cm`` for a payload
stored without ``width_A``.

Layering: this lives in ``mufinder.services`` and imports ``science`` and its
sibling ``job_results`` only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import math
import re
from typing import Literal

from mufinder.domain.text import plural
from mufinder.science.quantum_phonons import (
    NON_POSITIVE_MUON_MODES_WARNING,
    mode_width_angstrom,
)
from mufinder.services.job_results import parse_numeric

#: Follows a number whose phonon result carries a warning.
WARNING_MARK = "⚠"

#: The ``w1_definition`` value written with a witness computed as ``P - 3``.
W1_DEFINITION = "participation_minus_3"

#: Phonon-scope identifiers written onto quantum-phonon ``Result.data``.
PHONON_SCOPE_FULL_CELL = "full_cell"
PHONON_SCOPE_MUON_ONLY = "muon_only"
PhononScopeName = Literal["full_cell", "muon_only"]

#: Modes with ``|nu| <= NEAR_ZERO_FREQUENCY_CM`` (in cm⁻¹) are too close to zero
#: to assign a reliable positive or imaginary sign for Morse-index verdicts.
NEAR_ZERO_FREQUENCY_CM = 5.0

#: Default unconstrained muon force threshold (eV/Å) above which a relaxed point
#: is flagged as non-stationary when evaluating Hessian saddle verdicts.
DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A = 0.05


#: ``Result.data`` key marking a Hessian run at the climbing image of a converged NEB band. Such
#: a result also carries ``source_unrelaxed_transition_state``: no relaxation produced its geometry.
SOURCE_CONVERGED_NEB_PEAK_KEY = "source_converged_neb_peak"


class HessianVerdictKind(StrEnum):
    """Honest saddle-point classification of a Gamma-point Hessian result."""

    UNRELAXED_ESTIMATE = "unrelaxed_estimate"
    CONVERGED_NEB_PEAK = "converged_neb_peak"
    NON_STATIONARY_FORCE = "non_stationary_force"
    NEAR_ZERO_MODE = "near_zero_mode"
    HOST_INSTABILITY = "host_instability"
    FIRST_ORDER_SADDLE = "first_order_saddle"
    LOCAL_MINIMUM = "local_minimum"
    HIGHER_ORDER_SADDLE = "higher_order_saddle"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class HessianSaddleVerdict:
    """Structured Hessian saddle-point verdict separating scope, stationarity, and host modes."""

    kind: HessianVerdictKind
    label: str
    detail: str
    phonon_scope: PhononScopeName
    is_unrelaxed_estimate: bool
    is_warning: bool
    muon_morse_index: int
    host_imaginary_count: int
    total_morse_index: int
    muon_near_zero_count: int
    host_near_zero_count: int
    muon_frequencies_cm: tuple[float, ...]
    host_imaginary_frequencies_cm: tuple[float, ...] = ()
    unconstrained_muon_force_eV_per_A: float | None = None
    force_tolerance_eV_per_A: float = DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
    flags: frozenset[str] = frozenset()

    @property
    def is_confirmed_first_order_saddle(self) -> bool:
        """Return whether the Hessian confirms a relaxed, stationary first-order saddle."""

        return self.kind is HessianVerdictKind.FIRST_ORDER_SADDLE


def phonon_scope_from_result_data(data: Mapping[str, object]) -> PhononScopeName:
    """Return the phonon calculation scope recorded in ``data`` (default ``"full_cell"``)."""

    raw = data.get("phonon_scope")
    if isinstance(raw, str) and raw.strip().lower() == PHONON_SCOPE_MUON_ONLY:
        return PHONON_SCOPE_MUON_ONLY
    return PHONON_SCOPE_FULL_CELL


def _stored_modes(data: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    modes = data.get("muon_zpe_modes")
    if not isinstance(modes, list):
        return None
    return [mode for mode in modes if isinstance(mode, Mapping)]


def w1_from_result_data(data: Mapping[str, object]) -> float | None:
    """Return the ``w1`` witness of a quantum-phonon payload as ``P - 3``.

    Returns ``None`` for frozen-host ``muon_only`` phonons because host
    displacements are constrained to zero and ``P - 3`` does not measure
    muon-host entanglement. A full-cell payload carrying ``w1_definition``
    returns its stored ``w1_entanglement_witness``. One stored without it is
    recomputed as the sum of the ``participation`` of its ``muon_zpe_modes``
    minus 3; when it has no usable ``muon_zpe_modes`` the stored value is
    returned as it is. Returns ``None`` when there is no value to show.
    """

    if phonon_scope_from_result_data(data) == PHONON_SCOPE_MUON_ONLY:
        return None
    stored = parse_numeric(data.get("w1_entanglement_witness"))
    if "w1_definition" in data:
        return stored
    modes = _stored_modes(data)
    if not modes:
        return stored
    participations = [parse_numeric(mode.get("participation")) for mode in modes]
    if any(value is None for value in participations):
        return stored
    return float(sum(value for value in participations if value is not None) - 3.0)


def mode_widths_from_result_data(data: Mapping[str, object]) -> tuple[float, ...]:
    """Return the zero-point width in Å of each stored ``muon_zpe_modes`` entry.

    The stored ``width_A`` is used when present; otherwise the width is
    computed from the entry's ``frequency_cm`` with the muon mass
    (:func:`~mufinder.science.quantum_phonons.mode_width_angstrom`). An entry
    with neither gives ``0.0``. A payload with no ``muon_zpe_modes`` gives an
    empty tuple.
    """

    widths: list[float] = []
    for mode in _stored_modes(data) or []:
        width = parse_numeric(mode.get("width_A"))
        if width is None:
            frequency = parse_numeric(mode.get("frequency_cm"))
            width = 0.0 if frequency is None else mode_width_angstrom(frequency)
        widths.append(float(width))
    return tuple(widths)


def phonon_warnings_from_result_data(data: Mapping[str, object]) -> tuple[str, ...]:
    """Return the warnings stored with a phonon payload under ``phonon_warnings``.

    They are what :func:`~mufinder.science.quantum_phonons.muon_zpe` raised: a wrong
    muon mass, or a selected muon mode with a non-positive frequency, which the ZPE
    total leaves out. Anything but non-empty text is ignored.
    """

    stored = data.get("phonon_warnings")
    if not isinstance(stored, list):
        return ()
    return tuple(text for text in stored if isinstance(text, str) and text.strip())


def has_non_positive_muon_mode(data: Mapping[str, object]) -> bool:
    """Return whether a selected muon mode of a phonon payload has a non-positive frequency.

    Such a mode marks a saddle rather than a minimum, and the ZPE total leaves it out.
    A stored frequency decides, or the warning stored with the payload.
    """

    for mode in _stored_modes(data) or []:
        frequency = parse_numeric(mode.get("frequency_cm"))
        if frequency is not None and frequency <= 0.0:
            return True
    return NON_POSITIVE_MUON_MODES_WARNING in phonon_warnings_from_result_data(data)


def _non_acoustic_host_frequencies(
    data: Mapping[str, object],
    modes: list[Mapping[str, object]],
    muon_freqs: tuple[float, ...],
    *,
    acoustic_tolerance_cm: float,
) -> tuple[tuple[float, ...] | None, bool]:
    """Return ``(host_optical, acoustic_verified)`` for a full-cell Gamma spectrum.

    Returns ``(None, False)`` when ``phonon_mode_eigenvalues_cm`` is missing,
    malformed, too short to hold three acoustic branches plus the selected muon
    modes, or cannot match all selected muon modes.

    Verifies that three non-muon modes lie within ``|nu| <= acoustic_tolerance_cm``
    before excluding them as translational acoustic branches; any non-muon mode
    outside that tolerance is never silently discarded as acoustic, and
    ``acoustic_verified`` is ``False`` when fewer than three modes satisfy the
    tolerance.
    """

    raw_all = data.get("phonon_mode_eigenvalues_cm")
    if not isinstance(raw_all, list) or not raw_all:
        return None, False
    all_freqs: list[float] = []
    for item in raw_all:
        parsed = parse_numeric(item)
        if parsed is None or not math.isfinite(parsed):
            return None, False
        all_freqs.append(float(parsed))

    n_total = len(all_freqs)
    if n_total < len(muon_freqs) + 3:
        return None, False

    selected_indices: list[int] = []
    for mode in modes:
        raw_index = mode.get("mode_index")
        mode_freq = parse_numeric(mode.get("frequency_cm"))
        if (
            isinstance(raw_index, int)
            and not isinstance(raw_index, bool)
            and 1 <= raw_index <= n_total
            and mode_freq is not None
            and math.isfinite(mode_freq)
            and abs(all_freqs[raw_index - 1] - float(mode_freq)) <= 1e-3
        ):
            selected_indices.append(raw_index - 1)

    if len(selected_indices) == len(muon_freqs) and len(set(selected_indices)) == len(muon_freqs):
        excluded = set(selected_indices)
        non_muon = [freq for idx, freq in enumerate(all_freqs) if idx not in excluded]
    else:
        remaining = list(all_freqs)
        matched_count = 0
        for target in muon_freqs:
            if not remaining:
                break
            best_idx = min(range(len(remaining)), key=lambda idx: abs(remaining[idx] - target))
            if abs(remaining[best_idx] - target) <= 1e-6:
                remaining.pop(best_idx)
                matched_count += 1
        if matched_count != len(muon_freqs):
            return None, False
        non_muon = remaining

    if len(non_muon) < 3:
        return None, False
    tol = max(0.0, float(acoustic_tolerance_cm))
    ordered_by_abs = sorted(range(len(non_muon)), key=lambda idx: abs(non_muon[idx]))
    verified_acoustic = [idx for idx in ordered_by_abs[:3] if abs(non_muon[idx]) <= tol]
    acoustic_verified = len(verified_acoustic) == 3
    acoustic_indices = set(verified_acoustic)
    host_optical = [freq for idx, freq in enumerate(non_muon) if idx not in acoustic_indices]
    return tuple(sorted(host_optical)), acoustic_verified


def _exceeds_neb_force_tolerance(
    data: Mapping[str, object], force: float | None, tolerance: float
) -> bool:
    """Whether a NEB peak's muon force is over the band's tolerance, by CASTEP's NEB criterion.

    CASTEP converges a band on its largest Cartesian force component, not on an
    atom's force magnitude. ``force``, the magnitude, stands in when ``data``
    holds no force vector; no component exceeds it.
    """

    vector = data.get("unconstrained_muon_force_vector_eV_per_A")
    if isinstance(vector, (list, tuple)) and len(vector) == 3:
        components = [
            abs(value)
            for component in vector
            if (value := parse_numeric(component)) is not None and math.isfinite(value)
        ]
        if len(components) == 3:
            return max(components) > tolerance
    return force is not None and force > tolerance


def evaluate_hessian_saddle_verdict(
    data: Mapping[str, object],
    *,
    is_unrelaxed: bool | None = None,
    unconstrained_muon_force_eV_per_A: float | None = None,
    force_tolerance_eV_per_A: float | None = None,
    near_zero_threshold_cm: float = NEAR_ZERO_FREQUENCY_CM,
    acoustic_tolerance_cm: float | None = None,
    phonon_scope: PhononScopeName | None = None,
) -> HessianSaddleVerdict:
    """Classify a Gamma-point quantum-phonon result honestly for transition-state validation.

    Distinguishes:

    - ``unrelaxed_estimate``: Hessian evaluated on an unrelaxed geometry (flagged
      as a pre-screen estimate rather than a confirmed stationary saddle);
    - ``converged_neb_peak``: the same, evaluated at the climbing image of a
      converged NEB band (:data:`SOURCE_CONVERGED_NEB_PEAK_KEY`). A muon force
      component over the tolerance the band converged to
      (:data:`DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A` when none is stored) keeps it
      ``unrelaxed_estimate``;
    - ``non_stationary_force``: unconstrained muon force ``|F_mu|`` exceeds
      ``force_tolerance_eV_per_A``;
    - ``near_zero_mode``: any probed mode has ``|nu| <= near_zero_threshold_cm``
      (default :data:`NEAR_ZERO_FREQUENCY_CM`, 5.0 cm⁻¹);
    - ``host_instability``: in ``full_cell`` mode, one or more non-muon optical
      branches (beyond the three Gamma acoustic branches) are imaginary, so a
      host-lattice instability is never reported as a muon saddle;
    - ``first_order_saddle``: ``1 imag (muon Hessian)`` in the 3-DOF ``muon_only``
      subspace or ``1 imag (full Hessian)`` in ``full_cell``;
    - ``local_minimum`` (``0 imag``) and ``higher_order_saddle`` (``>= 2 imag``).
    """

    scope = phonon_scope if phonon_scope is not None else phonon_scope_from_result_data(data)
    near_zero_tol = max(0.0, float(near_zero_threshold_cm))
    unrelaxed = (
        bool(is_unrelaxed)
        if is_unrelaxed is not None
        else bool(data.get("source_unrelaxed_transition_state") or data.get("unrelaxed_estimate"))
    )
    force = (
        float(unconstrained_muon_force_eV_per_A)
        if unconstrained_muon_force_eV_per_A is not None
        else parse_numeric(data.get("unconstrained_muon_force_eV_per_A"))
    )
    if force is not None and not math.isfinite(force):
        force = None
    stored_tol = parse_numeric(data.get("geom_force_tol_eV_per_A"))
    force_tol = (
        float(force_tolerance_eV_per_A)
        if force_tolerance_eV_per_A is not None
        else (
            stored_tol
            if stored_tol is not None and stored_tol > 0.0
            else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
        )
    )

    modes = _stored_modes(data) or []
    muon_freqs = tuple(
        sorted(
            float(parsed)
            for mode in modes
            if (parsed := parse_numeric(mode.get("frequency_cm"))) is not None
            and math.isfinite(parsed)
        )
    )
    if len(muon_freqs) < 3:
        partial_imag = sum(1 for freq in muon_freqs if freq < -near_zero_tol)
        partial_near_zero = sum(1 for freq in muon_freqs if abs(freq) <= near_zero_tol)
        if not muon_freqs:
            label = f"no muon modes {WARNING_MARK}"
            detail = "No selected muon phonon modes were recorded in this result."
        else:
            label = f"incomplete muon modes ({len(muon_freqs)}/3) {WARNING_MARK}"
            detail = (
                f"Only {plural(len(muon_freqs), 'finite muon mode was', 'finite muon modes were')} "
                "recorded; all 3 muon modes are required to classify the Hessian."
            )
        base_flags = {"incomplete_muon_modes"}
        if scope == PHONON_SCOPE_MUON_ONLY:
            base_flags.add("muon_only_subspace")
        if unrelaxed:
            base_flags.add("unrelaxed_estimate")
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.INCOMPLETE,
            label=label,
            detail=detail,
            phonon_scope=scope,
            is_unrelaxed_estimate=unrelaxed,
            is_warning=True,
            muon_morse_index=partial_imag,
            host_imaginary_count=0,
            total_morse_index=partial_imag,
            muon_near_zero_count=partial_near_zero,
            host_near_zero_count=0,
            muon_frequencies_cm=muon_freqs,
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozenset(base_flags),
        )

    muon_imag = sum(1 for freq in muon_freqs if freq < -near_zero_tol)
    muon_near_zero = sum(1 for freq in muon_freqs if abs(freq) <= near_zero_tol)

    full_spectrum_missing = False
    acoustic_unverified = False
    acoustic_tol = (
        max(0.0, float(acoustic_tolerance_cm))
        if acoustic_tolerance_cm is not None
        else near_zero_tol
    )
    if scope == PHONON_SCOPE_FULL_CELL:
        host_optical, acoustic_verified = _non_acoustic_host_frequencies(
            data,
            modes,
            muon_freqs,
            acoustic_tolerance_cm=acoustic_tol,
        )
        if host_optical is None:
            full_spectrum_missing = True
            host_imag_freqs: tuple[float, ...] = ()
            host_near_zero = 0
        else:
            acoustic_unverified = not acoustic_verified
            host_imag_freqs = tuple(freq for freq in host_optical if freq < -near_zero_tol)
            host_near_zero = sum(1 for freq in host_optical if abs(freq) <= near_zero_tol)
    else:
        host_imag_freqs = ()
        host_near_zero = 0

    host_imag = len(host_imag_freqs)
    total_morse = muon_imag + host_imag

    flags: set[str] = set()
    if scope == PHONON_SCOPE_MUON_ONLY:
        flags.add("muon_only_subspace")
    if full_spectrum_missing:
        flags.add("incomplete_full_spectrum")
    if acoustic_unverified:
        flags.add("acoustic_modes_unverified")
    if unrelaxed:
        flags.add("unrelaxed_estimate")
    if force is not None and force > force_tol:
        flags.add("non_stationary_force")
    if muon_near_zero > 0 or host_near_zero > 0:
        flags.add("near_zero_mode")
    if host_imag > 0:
        flags.add("host_instability")
    frozen_flags = frozenset(flags)

    if unrelaxed:
        neb_peak = bool(
            data.get(SOURCE_CONVERGED_NEB_PEAK_KEY)
        ) and not _exceeds_neb_force_tolerance(data, force, force_tol)
        source = "NEB peak" if neb_peak else "unrelaxed estimate"
        one_unstable = False
        if muon_near_zero > 0 or host_near_zero > 0:
            label = f"near-zero mode ({source}) {WARNING_MARK}"
        elif muon_imag == 1 and host_imag == 0:
            label = f"1 imag ({source})"
            one_unstable = True
        else:
            label = f"{muon_imag} imag ({source}) {WARNING_MARK}"
        if neb_peak:
            detail = (
                "Hessian was evaluated at the climbing image of a converged NEB calculation "
                f"and has {plural(muon_imag, 'imaginary muon mode')}; a first-order saddle has "
                "exactly one."
            )
        else:
            detail = (
                "Hessian was evaluated on an unrelaxed transition-state geometry; treat "
                f"its {plural(muon_imag, 'imaginary muon mode')} as a pre-screen estimate until "
                "the transition state is relaxed."
            )
        return HessianSaddleVerdict(
            kind=(
                HessianVerdictKind.CONVERGED_NEB_PEAK
                if neb_peak
                else HessianVerdictKind.UNRELAXED_ESTIMATE
            ),
            label=label,
            detail=detail,
            phonon_scope=scope,
            is_unrelaxed_estimate=not neb_peak,
            is_warning=not (neb_peak and one_unstable),
            muon_morse_index=muon_imag,
            host_imaginary_count=host_imag,
            total_morse_index=total_morse,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=host_near_zero,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=host_imag_freqs,
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if scope == PHONON_SCOPE_FULL_CELL and full_spectrum_missing:
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.INCOMPLETE,
            label=f"incomplete full Hessian {WARNING_MARK}",
            detail=(
                "Full-cell Gamma-point phonon spectrum is missing or unreadable; "
                "non-muon host stability cannot be verified to confirm a full-cell saddle."
            ),
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=muon_imag,
            host_imaginary_count=0,
            total_morse_index=muon_imag,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=0,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=(),
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if force is not None and force > force_tol:
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.NON_STATIONARY_FORCE,
            label=f"non-stationary (|F_μ| > tol) {WARNING_MARK}",
            detail=(
                f"Unconstrained muon force |F_μ| = {force:.4f} eV/Å exceeds the "
                f"stationarity tolerance {force_tol:g} eV/Å; Hessian curvature does not "
                "classify a stationary point."
            ),
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=muon_imag,
            host_imaginary_count=host_imag,
            total_morse_index=total_morse,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=host_near_zero,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=host_imag_freqs,
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if muon_near_zero > 0 or host_near_zero > 0:
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.NEAR_ZERO_MODE,
            label=f"near-zero mode {WARNING_MARK}",
            detail=(
                f"At least one probed mode lies within |ν| ≤ {near_zero_tol:g} cm⁻¹, "
                "so the curvature sign and Morse index are numerically ambiguous."
            ),
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=muon_imag,
            host_imaginary_count=host_imag,
            total_morse_index=total_morse,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=host_near_zero,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=host_imag_freqs,
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if scope == PHONON_SCOPE_FULL_CELL and host_imag > 0:
        host_list = ", ".join(f"{freq:.1f}" for freq in host_imag_freqs)
        if acoustic_unverified:
            detail = (
                "Full-cell Gamma-point phonons contain "
                f"{plural(host_imag, 'imaginary non-muon mode')} ({host_list} cm⁻¹) and fewer "
                f"than three near-zero acoustic modes (|ν| ≤ {acoustic_tol:g} cm⁻¹); "
                "this cannot confirm a pure first-order muon saddle."
            )
        else:
            detail = (
                "Full-cell Gamma-point phonons contain "
                f"{plural(host_imag, 'imaginary non-muon branch', 'imaginary non-muon branches')} "
                f"({host_list} cm⁻¹) beyond the three acoustic modes; this is a "
                "host-lattice instability rather than a pure first-order muon saddle."
            )
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.HOST_INSTABILITY,
            label=(
                f"host instability ({muon_imag} muon imag, {host_imag} host imag) {WARNING_MARK}"
            ),
            detail=detail,
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=muon_imag,
            host_imaginary_count=host_imag,
            total_morse_index=total_morse,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=host_near_zero,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=host_imag_freqs,
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if scope == PHONON_SCOPE_FULL_CELL and acoustic_unverified:
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.INCOMPLETE,
            label=f"unverified acoustic modes {WARNING_MARK}",
            detail=(
                "Full-cell Gamma-point spectrum does not contain three near-zero translational "
                f"acoustic modes within |ν| ≤ {acoustic_tol:g} cm⁻¹; non-muon host stability "
                "cannot be verified to confirm a full-cell saddle."
            ),
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=muon_imag,
            host_imaginary_count=0,
            total_morse_index=muon_imag,
            muon_near_zero_count=muon_near_zero,
            host_near_zero_count=host_near_zero,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=(),
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if muon_imag == 1:
        if scope == PHONON_SCOPE_MUON_ONLY:
            label = "1 imag (muon Hessian)"
            detail = (
                "One imaginary mode in the 3-DOF muon-only Hessian subspace "
                "(host atoms frozen; full-cell host stability was not probed)."
            )
        else:
            label = "1 imag (full Hessian)"
            detail = (
                "Confirmed first-order Gamma-point saddle: one imaginary muon mode "
                "and all non-acoustic host branches are positive."
            )
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.FIRST_ORDER_SADDLE,
            label=label,
            detail=detail,
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=False,
            muon_morse_index=1,
            host_imaginary_count=0,
            total_morse_index=1,
            muon_near_zero_count=0,
            host_near_zero_count=0,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=(),
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    if muon_imag == 0:
        return HessianSaddleVerdict(
            kind=HessianVerdictKind.LOCAL_MINIMUM,
            label=f"0 imag {WARNING_MARK}",
            detail=(
                "All probed muon modes have positive frequencies; this geometry behaves "
                "as a local minimum rather than a transition state."
            ),
            phonon_scope=scope,
            is_unrelaxed_estimate=False,
            is_warning=True,
            muon_morse_index=0,
            host_imaginary_count=0,
            total_morse_index=0,
            muon_near_zero_count=0,
            host_near_zero_count=0,
            muon_frequencies_cm=muon_freqs,
            host_imaginary_frequencies_cm=(),
            unconstrained_muon_force_eV_per_A=force,
            force_tolerance_eV_per_A=force_tol,
            flags=frozen_flags,
        )

    return HessianSaddleVerdict(
        kind=HessianVerdictKind.HIGHER_ORDER_SADDLE,
        label=f"{muon_imag} imag {WARNING_MARK}",
        detail=(
            f"Probed muon Hessian has {muon_imag} imaginary modes (a ridge or higher-order "
            "saddle rather than a first-order transition state); nudge along a transverse "
            "imaginary mode and re-relax."
        ),
        phonon_scope=scope,
        is_unrelaxed_estimate=False,
        is_warning=True,
        muon_morse_index=muon_imag,
        host_imaginary_count=0,
        total_morse_index=muon_imag,
        muon_near_zero_count=0,
        host_near_zero_count=0,
        muon_frequencies_cm=muon_freqs,
        host_imaginary_frequencies_cm=(),
        unconstrained_muon_force_eV_per_A=force,
        force_tolerance_eV_per_A=force_tol,
        flags=frozen_flags,
    )


#: Patterns indicating CASTEP refused or aborted a phonon run because of large
#: residual forces on an unrelaxed or non-stationary structure. Each pattern
#: requires an explicit excessive-force or non-stationary refusal diagnostic so
#: unrelated errors mentioning file paths (e.g. ``/work/unrelaxed/site.cell``)
#: or generic syntax/parse messages are never rewritten.
_RESIDUAL_FORCE_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:residual\s+|ionic\s+|atomic\s+|net\s+)?forces?\s+(?:on\s+\w+\s+)?"
        r"(?:are\s+)?(?:too\s+large|exceed(?:s|ed|ing)?|above|not\s+(?:zero|converged|small)"
        r"|prevent(?:s|ed|ing)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:large|excessive|significant|non[-\s]?zero)\s+"
        r"(?:residual\s+)?(?:ionic\s+|atomic\s+|net\s+)?forces?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:exceed(?:s|ed|ing)?|above)\b[^.\n]{0,80}\b(?:residual\s+)?forces?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:refus(?:e|ed|ing)|abort(?:ed|ing)?|cannot\s+(?:perform|run|compute)|stop(?:ped|ping)?)"
        r"\b[^.\n]{0,80}\b(?:residual\s+|non[-\s]?zero\s+|large\s+)?forces?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:structure|geometry|cell|system|atoms|ions)\s+(?:is|are)\s+not\s+"
        r"(?:relaxed|converged|stationary|at\s+(?:a\s+)?(?:minimum|equilibrium|stationary(?:\s+point)?))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:structure|geometry|cell|system)\s+(?:is|appears)\s+unrelaxed\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brelax\s+(?:the\s+)?(?:structure|geometry|cell|system)\s+(?:first|before)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+at\s+(?:a\s+)?(?:stationary\s+point|minimum|equilibrium)\b",
        re.IGNORECASE,
    ),
)

_RESIDUAL_FORCE_DIAGNOSIS_PREFIX = (
    "CASTEP refused or aborted the phonon run because of residual forces"
)


def is_phonon_residual_force_refusal(error_text: str | None) -> bool:
    """Return whether ``error_text`` specifically indicates a residual-force phonon refusal."""

    if not error_text:
        return False
    stripped = error_text.strip()
    if not stripped:
        return False
    return any(pattern.search(stripped) is not None for pattern in _RESIDUAL_FORCE_REFUSAL_PATTERNS)


def format_phonon_residual_force_failure(
    error_text: str | None, *, seed_name: str | None = None
) -> str | None:
    """Return an actionable residual-force failure explanation when ``error_text`` matches.

    Returns ``None`` when ``error_text`` does not indicate a residual-force
    refusal so unrelated failures (for example syntax or geometry-block parse
    errors) keep their original message unchanged.
    """

    if not error_text:
        return None
    stripped = error_text.strip()
    if not stripped:
        return None
    if stripped.startswith(_RESIDUAL_FORCE_DIAGNOSIS_PREFIX):
        return stripped
    if not is_phonon_residual_force_refusal(stripped):
        return None
    if seed_name:
        return (
            f"{_RESIDUAL_FORCE_DIAGNOSIS_PREFIX} before writing {seed_name}.phonon: {stripped}. "
            "Relax the structure before re-running the phonon calculation."
        )
    return (
        f"{_RESIDUAL_FORCE_DIAGNOSIS_PREFIX}: {stripped}. "
        "Relax the structure before re-running the phonon calculation."
    )


__all__ = [
    "DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A",
    "HessianSaddleVerdict",
    "HessianVerdictKind",
    "NEAR_ZERO_FREQUENCY_CM",
    "PHONON_SCOPE_FULL_CELL",
    "PHONON_SCOPE_MUON_ONLY",
    "PhononScopeName",
    "W1_DEFINITION",
    "WARNING_MARK",
    "SOURCE_CONVERGED_NEB_PEAK_KEY",
    "evaluate_hessian_saddle_verdict",
    "format_phonon_residual_force_failure",
    "has_non_positive_muon_mode",
    "is_phonon_residual_force_refusal",
    "mode_widths_from_result_data",
    "phonon_scope_from_result_data",
    "phonon_warnings_from_result_data",
    "w1_from_result_data",
]
