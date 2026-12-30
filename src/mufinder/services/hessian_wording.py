"""The Energy Barriers page's words for a muon Hessian verdict.

:func:`hessian_verdict_wording` words a
:class:`~mufinder.services.quantum_results.HessianSaddleVerdict` so it claims
no more than the Hessian shows: a count of unstable modes in the Hessian's
scope, never which sites a geometry joins. :func:`hessian_is_pre_screen`
decides when that count is only a pre-screen. Both reword
:func:`~mufinder.services.quantum_results.evaluate_hessian_saddle_verdict`'s
verdicts without changing a check. The page's card lines, tables and tooltips
and its barrier notes all take their words from here.
"""

from __future__ import annotations

from mufinder.domain.text import plural
from mufinder.services.quantum_results import (
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    WARNING_MARK,
    HessianSaddleVerdict,
    HessianVerdictKind,
)

#: The word that opens a pre-screen's status.
PRE_SCREEN_TEXT = "Pre-screen"

#: What the page says of a Hessian run at the climbing image of a converged band.
CONVERGED_NEB_PEAK_DETAIL = "At the converged NEB peak."

#: Where a Hessian counts its unstable modes, by scope.
SCOPE_WHERE = {
    PHONON_SCOPE_MUON_ONLY: "with the host fixed",
    PHONON_SCOPE_FULL_CELL: "in the full cell",
}


#: The verdicts that read a relaxed geometry's curvature, which holds only once the force
#: check has passed.
_COUNTED_VERDICTS = frozenset(
    {
        HessianVerdictKind.FIRST_ORDER_SADDLE,
        HessianVerdictKind.LOCAL_MINIMUM,
        HessianVerdictKind.HIGHER_ORDER_SADDLE,
        HessianVerdictKind.NEAR_ZERO_MODE,
        HessianVerdictKind.HOST_INSTABILITY,
    }
)


def hessian_is_pre_screen(verdict: HessianSaddleVerdict, *, held_by_symmetry: bool = False) -> bool:
    """Whether a Hessian verdict counts modes at a geometry not shown to be stationary.

    So it is when the geometry is neither a relaxation result nor a converged NEB
    peak, when the unconstrained muon force exceeds its tolerance, or when a
    relaxation recorded no such force. ``held_by_symmetry`` (the converged
    relaxation the Hessian read held the muon on a symmetry element,
    :func:`~mufinder.services.source_candidates.relaxation_held_muon_by_symmetry`)
    stands in for a missing force: across the element the force is zero by
    symmetry if the host kept that symmetry (assumed, not checked). A recorded
    force over tolerance stays a pre-screen whatever the constraint.
    """

    if verdict.kind in (
        HessianVerdictKind.UNRELAXED_ESTIMATE,
        HessianVerdictKind.NON_STATIONARY_FORCE,
    ):
        return True
    return (
        verdict.kind in _COUNTED_VERDICTS
        and verdict.unconstrained_muon_force_eV_per_A is None
        and not held_by_symmetry
    )


def unstable_modes_text(count: int, scope: str | None) -> str:
    """A count of unstable modes in the Hessian's scope: ``One unstable mode with the host fixed``."""

    where = SCOPE_WHERE.get(scope or "", SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    if count == 0:
        return f"No unstable mode {where}"
    if count == 1:
        return f"One unstable mode {where}"
    return f"{count} unstable modes {where}"


def hessian_verdict_wording(
    verdict: HessianSaddleVerdict,
    *,
    held_by_symmetry: bool = False,
    earlier_geometry: bool = False,
) -> tuple[str, str]:
    """The Energy Barriers page's words for a Hessian verdict: ``(status, detail)``.

    The status is a count of unstable modes in the Hessian's scope, or a
    ``Pre-screen`` with its count in digits when the geometry's force check
    failed or could not be made; it claims nothing about which sites the
    geometry joins. ``detail`` is one short sentence, or ``""`` where the status
    says it all. ``held_by_symmetry`` is :func:`hessian_is_pre_screen`'s;
    ``earlier_geometry``: the Hessian read an earlier geometry than the current
    relaxation's. What each verdict shows is explained in the user guide.
    """

    scope = verdict.phonon_scope
    where = SCOPE_WHERE.get(scope, SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    count = verdict.total_morse_index
    kind = verdict.kind
    flags = verdict.flags
    near_zero = verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_muon_modes" in flags:
        return _sentence_case(verdict.label), verdict.detail
    if hessian_is_pre_screen(verdict, held_by_symmetry=held_by_symmetry):
        # Without the full-cell spectrum only the muon modes were counted.
        spectrum_missing = "incomplete_full_spectrum" in flags
        if spectrum_missing:
            count, counted_where = verdict.muon_morse_index, ""
            noun = "unstable muon mode"
        else:
            counted_where, noun = f" {where}", "unstable mode"
        if near_zero:
            status = f"{PRE_SCREEN_TEXT}: near-zero mode {WARNING_MARK}"
        else:
            host = 0 if spectrum_missing else verdict.host_imaginary_count
            mark = f" {WARNING_MARK}" if pre_screen_warns(verdict) else ""
            of_host = f", {host} of the host" if host else ""
            status = f"{PRE_SCREEN_TEXT}: {plural(count, noun)}{counted_where}{of_host}{mark}"
        if kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
            detail = "Not a relaxation result."
        elif kind is HessianVerdictKind.NON_STATIONARY_FORCE:
            detail = _force_over_tolerance(verdict)
        elif earlier_geometry:
            detail = "The earlier geometry's Hessian run recorded no muon force."
        else:
            detail = "No muon force is recorded."
        return status, detail
    if kind is HessianVerdictKind.CONVERGED_NEB_PEAK:
        if near_zero:
            return f"Near-zero mode {WARNING_MARK}", CONVERGED_NEB_PEAK_DETAIL
        mark = f" {WARNING_MARK}" if verdict.is_warning else ""
        return f"{unstable_modes_text(count, scope)}{mark}", CONVERGED_NEB_PEAK_DETAIL
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_full_spectrum" in flags:
        return (
            f"Incomplete full Hessian {WARNING_MARK}",
            "The full-cell spectrum is missing or unreadable.",
        )
    if kind is HessianVerdictKind.INCOMPLETE:
        return (
            f"Unverified acoustic modes {WARNING_MARK}",
            "The full-cell spectrum lacks three near-zero acoustic modes.",
        )
    if kind is HessianVerdictKind.NEAR_ZERO_MODE:
        return f"Near-zero mode {WARNING_MARK}", verdict.detail
    if kind is HessianVerdictKind.HOST_INSTABILITY:
        host = verdict.host_imaginary_count
        frequencies = ", ".join(f"{freq:.1f}" for freq in verdict.host_imaginary_frequencies_cm)
        return (
            f"{plural(count, 'unstable mode')} {where}, {host} of the host {WARNING_MARK}",
            (f"Unstable host modes: {frequencies} cm⁻¹." if frequencies else "")
            + (" Acoustic modes unverified." if "acoustic_modes_unverified" in flags else ""),
        )
    if kind is HessianVerdictKind.FIRST_ORDER_SADDLE:
        return unstable_modes_text(1, scope), ""
    if kind is HessianVerdictKind.LOCAL_MINIMUM:
        detail = (
            "Not a saddle in the muon's three coordinates."
            if scope == PHONON_SCOPE_MUON_ONLY
            else "Not a saddle in this cell."
        )
        return f"{unstable_modes_text(0, scope)} {WARNING_MARK}", detail
    if kind is HessianVerdictKind.HIGHER_ORDER_SADDLE:
        return (
            f"{unstable_modes_text(count, scope)} {WARNING_MARK}",
            "Nudge off the ridge and relax again.",
        )
    return _sentence_case(verdict.label), verdict.detail


def _force_over_tolerance(verdict: HessianSaddleVerdict) -> str:
    force = verdict.unconstrained_muon_force_eV_per_A or 0.0
    return (
        f"|F_μ| = {force:.4f} eV/Å exceeds the tolerance {verdict.force_tolerance_eV_per_A:g} eV/Å."
    )


def pre_screen_warns(verdict: HessianSaddleVerdict) -> bool:
    """Whether a pre-screen's count warns: anything but one unstable muon mode, checked host.

    One unstable mode with no host mode is what a saddle's pre-screen looks
    for; a near-zero mode, a host mode, an unchecked host, a failed force check
    or any other count warns.
    """

    flags = verdict.flags
    if verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0:
        return True
    host_unchecked = "incomplete_full_spectrum" in flags or "acoustic_modes_unverified" in flags
    return not (
        verdict.total_morse_index == 1
        and verdict.host_imaginary_count == 0
        and verdict.kind is not HessianVerdictKind.NON_STATIONARY_FORCE
        and not host_unchecked
    )


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]
