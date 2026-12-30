"""Tests for the quantum-phonon result readers in ``mufinder.services.quantum_results``."""

from __future__ import annotations

import math

import pytest

from mufinder.science.quantum_phonons import mode_width_angstrom
from mufinder.services.quantum_results import (
    W1_DEFINITION,
    mode_widths_from_result_data,
    w1_from_result_data,
)

_MODES = [
    {"mode_index": 4, "frequency_cm": 1600.0, "participation": 0.9, "zpe_eV": 0.099},
    {"mode_index": 5, "frequency_cm": 2500.0, "participation": 0.8, "zpe_eV": 0.155},
    {"mode_index": 6, "frequency_cm": 3600.0, "participation": 0.7, "zpe_eV": 0.223},
]


def test_w1_definition_names_participation_minus_three() -> None:
    assert W1_DEFINITION == "participation_minus_3"


def test_w1_from_result_data_returns_a_current_witness_as_stored() -> None:
    data = {
        "muon_zpe_modes": _MODES,
        "w1_entanglement_witness": -0.25,
        "w1_definition": W1_DEFINITION,
    }

    assert w1_from_result_data(data) == -0.25


def test_w1_from_result_data_recomputes_a_witness_stored_before_its_definition() -> None:
    data = {"muon_zpe_modes": _MODES, "w1_entanglement_witness": -math.sqrt(3.0 - 2.4)}

    assert w1_from_result_data(data) == pytest.approx(2.4 - 3.0)


def test_w1_from_result_data_recomputes_even_without_a_stored_witness() -> None:
    assert w1_from_result_data({"muon_zpe_modes": _MODES}) == pytest.approx(-0.6)


@pytest.mark.parametrize(
    "data",
    [
        {"w1_entanglement_witness": -0.5},
        {"w1_entanglement_witness": -0.5, "muon_zpe_modes": []},
        {"w1_entanglement_witness": -0.5, "muon_zpe_modes": "not a list"},
        {"w1_entanglement_witness": -0.5, "muon_zpe_modes": [{"mode_index": 4}]},
    ],
    ids=["no-modes", "empty-modes", "malformed-modes", "modes-without-participation"],
)
def test_w1_from_result_data_keeps_an_old_witness_it_cannot_recompute(data: dict) -> None:
    assert w1_from_result_data(data) == -0.5


def test_w1_from_result_data_is_none_without_a_witness() -> None:
    assert w1_from_result_data({}) is None
    assert (
        w1_from_result_data({"w1_entanglement_witness": "n/a", "w1_definition": W1_DEFINITION})
        is None
    )


def test_mode_widths_from_result_data_prefers_the_stored_width() -> None:
    modes = [dict(mode, width_A=0.1 * index) for index, mode in enumerate(_MODES, start=1)]

    assert mode_widths_from_result_data({"muon_zpe_modes": modes}) == pytest.approx((0.1, 0.2, 0.3))


def test_mode_widths_from_result_data_computes_a_missing_width_from_the_frequency() -> None:
    modes = [*_MODES, {"mode_index": 1, "frequency_cm": -50.0}, {"mode_index": 2}]

    widths = mode_widths_from_result_data({"muon_zpe_modes": modes})

    assert widths == pytest.approx(
        tuple(mode_width_angstrom(mode["frequency_cm"]) for mode in _MODES) + (0.0, 0.0)
    )


def test_mode_widths_from_result_data_is_empty_without_modes() -> None:
    assert mode_widths_from_result_data({}) == ()
    assert mode_widths_from_result_data({"muon_zpe_modes": None}) == ()


def test_a_payload_is_flagged_by_a_non_positive_muon_mode_or_its_stored_warning() -> None:
    from mufinder.science.quantum_phonons import NON_POSITIVE_MUON_MODES_WARNING
    from mufinder.services.quantum_results import has_non_positive_muon_mode

    assert has_non_positive_muon_mode({"muon_zpe_modes": [{"frequency_cm": -300.0}]})
    assert has_non_positive_muon_mode({"muon_zpe_modes": [{"frequency_cm": 0.0}]})
    assert has_non_positive_muon_mode({"phonon_warnings": [NON_POSITIVE_MUON_MODES_WARNING]})

    assert not has_non_positive_muon_mode({"muon_zpe_modes": [{"frequency_cm": 300.0}]})
    # The wrong muon mass is flagged on the row, but it does not make the geometry a saddle.
    assert not has_non_positive_muon_mode({"phonon_warnings": ["Check the muon mass."]})
    assert not has_non_positive_muon_mode({})


def test_w1_from_result_data_returns_none_for_muon_only_scope() -> None:
    from mufinder.services.quantum_results import PHONON_SCOPE_MUON_ONLY

    # Even with explicit witness and w1_definition, muon-only frozen-host phonons have no w1.
    assert (
        w1_from_result_data(
            {
                "phonon_scope": PHONON_SCOPE_MUON_ONLY,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": 1600.0, "participation": 1.0},
                    {"mode_index": 2, "frequency_cm": 1800.0, "participation": 1.0},
                    {"mode_index": 3, "frequency_cm": 2000.0, "participation": 1.0},
                ],
                "w1_entanglement_witness": 0.0,
                "w1_definition": W1_DEFINITION,
            }
        )
        is None
    )
    # Without w1_definition, recomputation is also suppressed for muon_only.
    assert (
        w1_from_result_data(
            {
                "phonon_scope": PHONON_SCOPE_MUON_ONLY,
                "muon_zpe_modes": [
                    {"mode_index": 1, "frequency_cm": 1600.0, "participation": 1.0},
                    {"mode_index": 2, "frequency_cm": 1800.0, "participation": 1.0},
                    {"mode_index": 3, "frequency_cm": 2000.0, "participation": 1.0},
                ],
            }
        )
        is None
    )


def test_evaluate_hessian_saddle_verdict_covers_scope_stationarity_host_and_near_zero() -> None:
    from mufinder.services.quantum_results import (
        NEAR_ZERO_FREQUENCY_CM,
        PHONON_SCOPE_FULL_CELL,
        PHONON_SCOPE_MUON_ONLY,
        HessianVerdictKind,
        evaluate_hessian_saddle_verdict,
    )

    assert NEAR_ZERO_FREQUENCY_CM == pytest.approx(5.0)

    saddle_modes = [
        {"mode_index": 1, "frequency_cm": -420.0, "participation": 0.98},
        {"mode_index": 7, "frequency_cm": 1520.0, "participation": 0.99},
        {"mode_index": 8, "frequency_cm": 1910.0, "participation": 0.99},
    ]

    # 1. Unrelaxed pre-screen is always flagged as an unrelaxed estimate, never confirmed.
    unrelaxed = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "source_unrelaxed_transition_state": True,
            "muon_zpe_modes": saddle_modes,
        }
    )
    assert unrelaxed.kind is HessianVerdictKind.UNRELAXED_ESTIMATE
    assert unrelaxed.is_unrelaxed_estimate is True
    assert unrelaxed.is_warning is True
    assert not unrelaxed.is_confirmed_first_order_saddle
    assert unrelaxed.muon_morse_index == 1
    assert "unrelaxed estimate" in unrelaxed.label

    # A converged NEB peak is told apart, but one unstable mode there is not a confirmed saddle.
    for frequencies, force, kind, label, warns in (
        ((-420.0, 1520.0, 1910.0), None, "converged_neb_peak", "1 imag (NEB peak)", False),
        ((-420.0, -90.0, 1910.0), 0.01, "converged_neb_peak", "2 imag (NEB peak) ⚠", True),
        ((420.0, 1520.0, 1910.0), None, "converged_neb_peak", "0 imag (NEB peak) ⚠", True),
        ((-420.0, 1.0, 1910.0), None, "converged_neb_peak", "near-zero mode (NEB peak) ⚠", True),
        # A muon force over the stationarity tolerance keeps the estimate.
        ((-420.0, 1520.0, 1910.0), 0.5, "unrelaxed_estimate", "1 imag (unrelaxed estimate)", True),
    ):
        peak = evaluate_hessian_saddle_verdict(
            {
                "phonon_scope": PHONON_SCOPE_MUON_ONLY,
                "source_unrelaxed_transition_state": True,
                "source_converged_neb_peak": True,
                "muon_zpe_modes": [{"frequency_cm": frequency} for frequency in frequencies],
                "unconstrained_muon_force_eV_per_A": force,
            }
        )
        assert (peak.kind, peak.label, peak.is_warning) == (kind, label, warns)
        assert peak.is_unrelaxed_estimate is (kind == "unrelaxed_estimate")
        assert not peak.is_confirmed_first_order_saddle

    # The force is judged against the tolerance the band converged to, either side of 0.05.
    # Its components are what CASTEP's NEB converges, so the magnitude decides only without them.
    for force, vector, tolerance, kind in (
        (0.07, None, 0.08, "converged_neb_peak"),
        (0.09, None, 0.08, "unrelaxed_estimate"),
        (0.03, None, 0.02, "unrelaxed_estimate"),
        (0.113, [0.08, 0.08, 0.0], 0.1, "converged_neb_peak"),
        (0.113, [0.0, -0.113, 0.0], 0.1, "unrelaxed_estimate"),
        (0.113, [0.08, None, 0.0], 0.1, "unrelaxed_estimate"),
    ):
        judged = evaluate_hessian_saddle_verdict(
            {
                "phonon_scope": PHONON_SCOPE_MUON_ONLY,
                "source_unrelaxed_transition_state": True,
                "source_converged_neb_peak": True,
                "muon_zpe_modes": saddle_modes,
                "unconstrained_muon_force_eV_per_A": force,
                "unconstrained_muon_force_vector_eV_per_A": vector,
                "geom_force_tol_eV_per_A": tolerance,
            }
        )
        assert judged.kind == kind
        assert judged.unconstrained_muon_force_eV_per_A == force

    # A relaxed transition state is still judged on the magnitude.
    relaxed = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": saddle_modes,
            "unconstrained_muon_force_eV_per_A": 0.113,
            "unconstrained_muon_force_vector_eV_per_A": [0.08, 0.08, 0.0],
            "geom_force_tol_eV_per_A": 0.1,
        }
    )
    assert relaxed.kind is HessianVerdictKind.NON_STATIONARY_FORCE

    # 2. Relaxed muon-only subspace ignores frozen host zeros and labels subspace scope honestly.
    muon_only = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [-420.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1520.0, 1910.0],
            "unconstrained_muon_force_eV_per_A": 0.01,
        }
    )
    assert muon_only.kind is HessianVerdictKind.FIRST_ORDER_SADDLE
    assert muon_only.is_confirmed_first_order_saddle is True
    assert muon_only.label == "1 imag (muon Hessian)"
    assert muon_only.host_imaginary_count == 0
    assert "muon_only_subspace" in muon_only.flags

    # 3. Full-cell Gamma-point saddle with 3 acoustic modes near zero and positive optical host modes.
    full_cell = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [
                -420.0,
                -0.8,
                -0.2,
                0.3,
                145.0,
                280.0,
                1520.0,
                1910.0,
            ],
        }
    )
    assert full_cell.kind is HessianVerdictKind.FIRST_ORDER_SADDLE
    assert full_cell.label == "1 imag (full Hessian)"
    assert full_cell.host_imaginary_count == 0
    assert full_cell.total_morse_index == 1

    # 4. Full-cell host instability beyond the 3 acoustic modes is NEVER misreported as a muon saddle.
    host_instab = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [
                -420.0,
                -65.0,  # non-muon optical host instability
                -0.5,
                0.1,
                0.4,
                210.0,
                1520.0,
                1910.0,
            ],
        }
    )
    assert host_instab.kind is HessianVerdictKind.HOST_INSTABILITY
    assert host_instab.is_warning is True
    assert not host_instab.is_confirmed_first_order_saddle
    assert host_instab.muon_morse_index == 1
    assert host_instab.host_imaginary_count == 1
    assert host_instab.total_morse_index == 2
    assert host_instab.host_imaginary_frequencies_cm == (-65.0,)
    assert "host_instability" in host_instab.flags

    # 5. Near-zero mode (|nu| <= 5.0 cm^-1) flags numerical ambiguity; 5.1 cm^-1 is resolved.
    near_zero = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -4.5},
                {"mode_index": 2, "frequency_cm": 1500.0},
                {"mode_index": 3, "frequency_cm": 1800.0},
            ],
        }
    )
    assert near_zero.kind is HessianVerdictKind.NEAR_ZERO_MODE
    assert near_zero.muon_near_zero_count == 1
    assert near_zero.is_warning is True

    just_outside = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -5.1},
                {"mode_index": 2, "frequency_cm": 1500.0},
                {"mode_index": 3, "frequency_cm": 1800.0},
            ],
        }
    )
    assert just_outside.kind is HessianVerdictKind.FIRST_ORDER_SADDLE

    # 6. Non-stationary unconstrained muon force |F_mu| > tol is flagged.
    non_stationary = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": saddle_modes,
            "unconstrained_muon_force_eV_per_A": 0.12,
        },
        force_tolerance_eV_per_A=0.05,
    )
    assert non_stationary.kind is HessianVerdictKind.NON_STATIONARY_FORCE
    assert non_stationary.is_warning is True
    assert "non_stationary_force" in non_stationary.flags

    # 7. Local minimum (0 imag), higher-order ridge (2 imag), and empty modes.
    minimum = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": 1200.0},
                {"mode_index": 2, "frequency_cm": 1400.0},
                {"mode_index": 3, "frequency_cm": 1600.0},
            ],
        }
    )
    assert minimum.kind is HessianVerdictKind.LOCAL_MINIMUM
    assert minimum.muon_morse_index == 0
    assert minimum.is_warning is True

    ridge = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -400.0},
                {"mode_index": 2, "frequency_cm": -120.0},
                {"mode_index": 3, "frequency_cm": 1800.0},
            ],
        }
    )
    assert ridge.kind is HessianVerdictKind.HIGHER_ORDER_SADDLE
    assert ridge.muon_morse_index == 2
    assert ridge.is_warning is True

    empty = evaluate_hessian_saddle_verdict({})
    assert empty.kind is HessianVerdictKind.INCOMPLETE
    assert empty.is_warning is True


def test_evaluate_hessian_saddle_verdict_requires_three_muon_modes_and_full_spectrum() -> None:
    from mufinder.services.quantum_results import (
        PHONON_SCOPE_FULL_CELL,
        PHONON_SCOPE_MUON_ONLY,
        HessianVerdictKind,
        evaluate_hessian_saddle_verdict,
    )

    # 1. Partial muon modes (1 or 2 finite modes) must never confirm a saddle.
    partial_two = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -420.0},
                {"mode_index": 2, "frequency_cm": 1520.0},
            ],
        }
    )
    assert partial_two.kind is HessianVerdictKind.INCOMPLETE
    assert partial_two.is_warning is True
    assert not partial_two.is_confirmed_first_order_saddle
    assert "2/3" in partial_two.label

    partial_one = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_MUON_ONLY,
            "muon_zpe_modes": [
                {"mode_index": 1, "frequency_cm": -420.0},
                {"mode_index": 2, "frequency_cm": float("nan")},
                {"mode_index": 3, "frequency_cm": float("inf")},
            ],
        }
    )
    assert partial_one.kind is HessianVerdictKind.INCOMPLETE
    assert partial_one.is_warning is True
    assert "1/3" in partial_one.label

    saddle_modes = [
        {"mode_index": 1, "frequency_cm": -420.0},
        {"mode_index": 2, "frequency_cm": 1520.0},
        {"mode_index": 3, "frequency_cm": 1910.0},
    ]

    # 2. Full-cell verdict without full Gamma spectrum must be INCOMPLETE, never confirmed.
    missing_spectrum = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
        }
    )
    assert missing_spectrum.kind is HessianVerdictKind.INCOMPLETE
    assert missing_spectrum.is_warning is True
    assert not missing_spectrum.is_confirmed_first_order_saddle
    assert "incomplete_full_spectrum" in missing_spectrum.flags

    too_short_spectrum = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [-420.0, 0.0, 1520.0, 1910.0],
        }
    )
    assert too_short_spectrum.kind is HessianVerdictKind.INCOMPLETE
    assert "incomplete_full_spectrum" in too_short_spectrum.flags

    malformed_spectrum = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": ["bad", 0.0, 0.0, 0.0, 1520.0, 1910.0],
        }
    )
    assert malformed_spectrum.kind is HessianVerdictKind.INCOMPLETE
    assert "incomplete_full_spectrum" in malformed_spectrum.flags

    # 3. Minimal 6-mode full-cell spectrum (3 acoustic + 3 muon, 0 optical host) still confirms.
    minimal_full = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [-420.0, -0.3, 0.0, 0.2, 1520.0, 1910.0],
        }
    )
    assert minimal_full.kind is HessianVerdictKind.FIRST_ORDER_SADDLE
    assert minimal_full.is_confirmed_first_order_saddle is True
    assert minimal_full.host_imaginary_count == 0
    assert minimal_full.total_morse_index == 1

    # 4. Acoustic mode verification: never silently discard a large imaginary mode like -30 cm^-1
    #    as one of the three translational acoustic modes!
    fake_acoustic_imag = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [
                -420.0,
                -30.0,
                0.0,
                1.0,
                100.0,
                200.0,
                300.0,
                1520.0,
                1910.0,
            ],
        }
    )
    assert fake_acoustic_imag.kind is HessianVerdictKind.HOST_INSTABILITY
    assert fake_acoustic_imag.is_warning is True
    assert not fake_acoustic_imag.is_confirmed_first_order_saddle
    assert fake_acoustic_imag.host_imaginary_frequencies_cm == (-30.0,)
    assert "acoustic_modes_unverified" in fake_acoustic_imag.flags
    assert "host_instability" in fake_acoustic_imag.flags

    # 5. Missing near-zero translational acoustic modes (all positive non-muon modes) -> INCOMPLETE.
    no_acoustic_modes = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [
                -420.0,
                25.0,
                40.0,
                50.0,
                100.0,
                200.0,
                1520.0,
                1910.0,
            ],
        }
    )
    assert no_acoustic_modes.kind is HessianVerdictKind.INCOMPLETE
    assert no_acoustic_modes.is_warning is True
    assert not no_acoustic_modes.is_confirmed_first_order_saddle
    assert "acoustic_modes_unverified" in no_acoustic_modes.flags

    # 6. Explicit acoustic_tolerance_cm allows moderate acoustic drift when requested, while still
    #    catching modes beyond that tolerance.
    custom_tol_ok = evaluate_hessian_saddle_verdict(
        {
            "phonon_scope": PHONON_SCOPE_FULL_CELL,
            "muon_zpe_modes": saddle_modes,
            "phonon_mode_eigenvalues_cm": [-420.0, -7.0, 0.0, 6.0, 120.0, 240.0, 1520.0, 1910.0],
        },
        acoustic_tolerance_cm=10.0,
    )
    assert custom_tol_ok.kind is HessianVerdictKind.FIRST_ORDER_SADDLE
    assert custom_tol_ok.is_confirmed_first_order_saddle is True
