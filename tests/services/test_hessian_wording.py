"""Tests for :mod:`mufinder.services.hessian_wording`: the page's words for a Hessian verdict."""

from __future__ import annotations

import pytest

from mufinder.services.hessian_wording import (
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


@pytest.mark.parametrize("held", [True, False])
def test_only_a_symmetry_held_relaxation_stands_in_for_a_missing_force(held: bool) -> None:
    verdict = _verdict((-350.0, 1100.0, 1300.0))

    assert hessian_is_pre_screen(verdict, held_by_symmetry=held) is not held
    # A recorded force over tolerance stays a pre-screen whatever the constraint.
    assert hessian_is_pre_screen(
        _verdict((-350.0, 1100.0, 1300.0), force=0.5), held_by_symmetry=held
    )


def test_a_host_instability_with_unverified_acoustic_modes_says_so() -> None:
    verdict = _verdict(
        (-350.0, 1100.0, 1300.0),
        scope="full_cell",
        force=0.01,
        phonon_mode_eigenvalues_cm=[-350.0, -80.0, -30.0, 0.0, 0.1, 1100.0, 1300.0],
    )

    status, detail = hessian_verdict_wording(verdict)

    assert status.endswith("of the host ⚠")
    assert detail.endswith("Acoustic modes unverified.")
