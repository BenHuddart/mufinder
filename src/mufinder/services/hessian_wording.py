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

from enum import StrEnum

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

#: Where a Hessian counts its unstable modes, by scope.
SCOPE_WHERE = {
    PHONON_SCOPE_MUON_ONLY: "with the host fixed",
    PHONON_SCOPE_FULL_CELL: "in the full cell",
}


class SymmetryCredit(StrEnum):
    """Whether a relaxation's symmetry constraint stands in for a force it did not record.

    ``HELD``: the run held the muon on a symmetry element and converged, so the
    geometry counts as force-checked. ``NOT_CONVERGED``: it held the muon by
    symmetry but did not converge. ``UNRECORDED``: a symmetry constraint is
    asked for (by the run's result or its row) but the run does not record that
    the workflow applied it (an imported or older run). ``NONE``: no symmetry constraint is in question.
    """

    NONE = "none"
    HELD = "held"
    NOT_CONVERGED = "not_converged"
    UNRECORDED = "unrecorded"


#: Why a symmetry-held relaxation counts as force-checked without a recorded force.
HELD_BY_SYMMETRY_TEXT = (
    "The muon is held on a symmetry element: the force across it is zero by symmetry if "
    "the host kept that symmetry, which is not checked, and the relaxation converged the rest."
)
#: Why a symmetry constraint is not credited, by cause.
SYMMETRY_NOT_CREDITED_TEXT = {
    SymmetryCredit.NOT_CONVERGED: (
        "The relaxation held the muon on a symmetry element but did not converge, so the "
        "symmetry does not stand in for the force."
    ),
    SymmetryCredit.UNRECORDED: (
        "The relaxation run does not record that the workflow applied a symmetry "
        "constraint, so none is credited."
    ),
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


def hessian_is_pre_screen(
    verdict: HessianSaddleVerdict, *, symmetry: SymmetryCredit = SymmetryCredit.NONE
) -> bool:
    """Whether a Hessian verdict counts modes at a geometry not shown to be stationary.

    So it is when the geometry is not a relaxation result, when the relaxation's
    unconstrained muon force exceeds its tolerance, or when no such force is
    recorded. ``symmetry`` :attr:`SymmetryCredit.HELD` (the converged relaxation
    the Hessian read held the muon on a symmetry element) stands in for a
    missing force: across the element the force is zero by symmetry if the host
    kept that symmetry (an assumption, not checked) and the relaxation
    converged the rest. A recorded force over tolerance stays a pre-screen
    whatever the constraint.
    """

    if verdict.kind in (
        HessianVerdictKind.UNRELAXED_ESTIMATE,
        HessianVerdictKind.NON_STATIONARY_FORCE,
    ):
        return True
    return (
        verdict.kind in _COUNTED_VERDICTS
        and verdict.unconstrained_muon_force_eV_per_A is None
        and symmetry is not SymmetryCredit.HELD
    )


def unstable_modes_text(count: int, scope: str | None) -> str:
    """A count of unstable modes in the Hessian's scope: ``One unstable mode with the host fixed``.

    Only a Hessian result at a geometry whose force check passed is worded so;
    a pre-screen counts in digits (:func:`hessian_verdict_wording`).
    """

    where = SCOPE_WHERE.get(scope or "", SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    if count == 0:
        return f"No unstable mode {where}"
    if count == 1:
        return f"One unstable mode {where}"
    return f"{count} unstable modes {where}"


def hessian_verdict_wording(
    verdict: HessianSaddleVerdict,
    *,
    symmetry: SymmetryCredit = SymmetryCredit.NONE,
    earlier_geometry: bool = False,
) -> tuple[str, str]:
    """The Energy Barriers page's words for a Hessian verdict: ``(status, detail)``.

    The words claim no more than the Hessian shows. A count of unstable modes
    is a curvature count in the Hessian's scope (the muon's three coordinates
    with the host fixed, or the chosen cell); it does not say which sites the
    geometry joins. A Hessian at a geometry that is not a relaxation result, or
    whose force check failed or could not be made, is a ``Pre-screen`` with its
    count in digits. ``symmetry`` is :func:`hessian_is_pre_screen`'s; the detail
    says why a symmetry constraint stands in for a missing force, or why it
    does not. ``earlier_geometry``: the Hessian read an earlier geometry than
    the current relaxation's, so a missing force is that Hessian run's.
    """

    status, detail = _verdict_wording(verdict, symmetry=symmetry, earlier_geometry=earlier_geometry)
    if verdict.unconstrained_muon_force_eV_per_A is None and verdict.kind in _COUNTED_VERDICTS:
        clause = (
            HELD_BY_SYMMETRY_TEXT
            if symmetry is SymmetryCredit.HELD
            else SYMMETRY_NOT_CREDITED_TEXT.get(symmetry, "")
        )
        if clause:
            detail = f"{detail} {clause}" if detail else clause
    return status, detail


def _verdict_wording(
    verdict: HessianSaddleVerdict, *, symmetry: SymmetryCredit, earlier_geometry: bool
) -> tuple[str, str]:
    scope = verdict.phonon_scope
    where = SCOPE_WHERE.get(scope, SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    count = verdict.total_morse_index
    kind = verdict.kind
    flags = verdict.flags
    near_zero = verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_muon_modes" in flags:
        return _sentence_case(verdict.label), verdict.detail
    if hessian_is_pre_screen(verdict, symmetry=symmetry):
        # Without the full-cell spectrum only the muon modes were counted.
        spectrum_missing = "incomplete_full_spectrum" in flags
        if spectrum_missing:
            count, counted_where = verdict.muon_morse_index, ""
            noun = "unstable muon mode"
        else:
            counted_where, noun = f" {where}", "unstable mode"
        host_unchecked = spectrum_missing or "acoustic_modes_unverified" in flags
        if near_zero:
            status = f"{PRE_SCREEN_TEXT}: near-zero mode {WARNING_MARK}"
        else:
            host = 0 if spectrum_missing else verdict.host_imaginary_count
            mark = f" {WARNING_MARK}" if pre_screen_warns(verdict) else ""
            of_host = f", {host} of the host" if host else ""
            status = f"{PRE_SCREEN_TEXT}: {plural(count, noun)}{counted_where}{of_host}{mark}"
        if kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
            detail = (
                "The Hessian was computed on a geometry that is not a relaxation result, so "
                "its modes are a pre-screen."
            )
        elif kind is HessianVerdictKind.NON_STATIONARY_FORCE:
            force = verdict.unconstrained_muon_force_eV_per_A or 0.0
            detail = (
                f"The unconstrained muon force |F_μ| = {force:.4f} eV/Å exceeds the force "
                f"tolerance {verdict.force_tolerance_eV_per_A:g} eV/Å, so the modes are a "
                "pre-screen."
            )
        elif earlier_geometry:
            detail = (
                "The Hessian run on the earlier geometry recorded no unconstrained muon force, "
                "so that geometry is not checked against the force tolerance and its modes are "
                "a pre-screen."
            )
        else:
            detail = (
                "No unconstrained muon force is recorded for this geometry, so it is not "
                "checked against the force tolerance and its modes are a pre-screen."
            )
        if near_zero:
            detail += " At least one mode is near zero, so its curvature sign is uncertain."
        if spectrum_missing:
            detail += (
                " The full-cell spectrum is missing or unreadable, so only the muon modes "
                "are counted."
            )
        elif host_unchecked:
            detail += (
                " The full-cell spectrum lacks three near-zero acoustic modes, so the host's "
                "own modes cannot be checked."
            )
        return status, detail
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_full_spectrum" in flags:
        return (
            f"Incomplete full-cell spectrum {WARNING_MARK}",
            "The full-cell spectrum is missing or unreadable, so the host's own modes "
            "cannot be checked.",
        )
    if kind is HessianVerdictKind.INCOMPLETE:
        return (
            f"Unverified acoustic modes {WARNING_MARK}",
            "The full-cell spectrum lacks three near-zero acoustic modes, so the host's own "
            "modes cannot be checked.",
        )
    if kind is HessianVerdictKind.NEAR_ZERO_MODE:
        return f"Near-zero mode {WARNING_MARK}", verdict.detail
    if kind is HessianVerdictKind.HOST_INSTABILITY:
        host = verdict.host_imaginary_count
        frequencies = ", ".join(f"{freq:.1f}" for freq in verdict.host_imaginary_frequencies_cm)
        listed_host = f" ({frequencies} cm⁻¹)" if frequencies else ""
        detail = (
            f"The host has {plural(host, 'imaginary mode')}{listed_host} beyond the three "
            "acoustic modes: the host lattice is unstable in this cell."
            if "acoustic_modes_unverified" not in flags
            else f"The host has {plural(host, 'imaginary mode')}{listed_host}, and the spectrum "
            "lacks three near-zero acoustic modes, so the host's own modes cannot be checked."
        )
        return (
            f"{plural(count, 'unstable mode')} {where}, {host} of the host {WARNING_MARK}",
            detail,
        )
    if kind is HessianVerdictKind.FIRST_ORDER_SADDLE:
        detail = (
            "A curvature count in the muon's three coordinates with the host held fixed; it "
            "does not show which sites this geometry joins."
            if scope == PHONON_SCOPE_MUON_ONLY
            else "Every host mode beyond the three acoustic modes is real in this cell; the count "
            "does not show which sites this geometry joins."
        )
        return unstable_modes_text(1, scope), detail
    if kind is HessianVerdictKind.LOCAL_MINIMUM:
        detail = (
            "Every muon mode is real with the host held fixed, so this geometry is not a "
            "saddle in the muon's three coordinates."
            if scope == PHONON_SCOPE_MUON_ONLY
            else "Every mode beyond the three acoustic modes is real in this cell, so this "
            "geometry is not a saddle in this cell."
        )
        return f"{unstable_modes_text(0, scope)} {WARNING_MARK}", detail
    if kind is HessianVerdictKind.HIGHER_ORDER_SADDLE:
        return (
            f"{unstable_modes_text(count, scope)} {WARNING_MARK}",
            "Nudge off the ridge along a transverse imaginary mode and relax again.",
        )
    return _sentence_case(verdict.label), verdict.detail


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
