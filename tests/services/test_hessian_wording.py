"""Tests for :mod:`mufinder.services.hessian_wording`: the page's words for a Hessian verdict."""

from __future__ import annotations

import pytest

from mufinder.services.hessian_wording import (
    SymmetryCredit,
    hessian_is_pre_screen,
    hessian_verdict_wording,
    pre_screen_warns,
)
from mufinder.services.quantum_results import evaluate_hessian_saddle_verdict


def _verdict(frequencies, *, scope="muon_only", unrelaxed=False, force=None, **data):
    return evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": scope,
            "muon_zpe_modes": [{"frequency_cm": freq} for freq in frequencies],
            **data,
        },
        is_unrelaxed=unrelaxed,
        unconstrained_muon_force_eV_per_A=force,
    )


def test_an_unrelaxed_full_cell_pre_screen_without_its_spectrum_warns() -> None:
    verdict = _verdict((-350.0, 1100.0, 1300.0), scope="full_cell", unrelaxed=True)

    status, _detail = hessian_verdict_wording(verdict)

    assert status == "Pre-screen: 1 unstable muon mode ⚠"
    assert pre_screen_warns(verdict) is True


def test_one_unstable_muon_mode_is_the_only_quiet_pre_screen() -> None:
    assert pre_screen_warns(_verdict((-350.0, 1100.0, 1300.0))) is False
    assert pre_screen_warns(_verdict((-350.0, -300.0, 1300.0))) is True
    assert pre_screen_warns(_verdict((-350.0, 1100.0, 1300.0), force=0.5)) is True


@pytest.mark.parametrize(
    ("symmetry", "pre_screen"),
    [
        (SymmetryCredit.HELD, False),
        (SymmetryCredit.NOT_CONVERGED, True),
        (SymmetryCredit.UNRECORDED, True),
        (SymmetryCredit.NONE, True),
    ],
)
def test_only_a_credited_symmetry_stands_in_for_a_missing_force(
    symmetry: SymmetryCredit, pre_screen: bool
) -> None:
    verdict = _verdict((-350.0, 1100.0, 1300.0))

    assert hessian_is_pre_screen(verdict, symmetry=symmetry) is pre_screen
    # A recorded force over tolerance stays a pre-screen whatever the constraint.
    assert hessian_is_pre_screen(_verdict((-350.0, 1100.0, 1300.0), force=0.5), symmetry=symmetry)
