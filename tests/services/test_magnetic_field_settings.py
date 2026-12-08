"""The Magnetic Fields contact-shell settings value: saved state, ranges, and legacy keys."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mufinder.science.magnetic_fields import MagneticFieldOptions
from mufinder.services.magnetic_field_settings import (
    RETIRED_CALCULATION_SETTING_KEYS,
    MagneticFieldCalculationSettings,
    phase_sampling_label,
)

_CHANGED = MagneticFieldCalculationSettings(contact_nnn=4, contact_rcont=3.5)


def test_defaults_match_the_calculation_options() -> None:
    options = MagneticFieldOptions(**MagneticFieldCalculationSettings().option_values())

    assert options == MagneticFieldOptions()


def test_saved_state_round_trips() -> None:
    state = _CHANGED.state_items()

    assert state == {"contact_nnn": 4, "contact_rcont": 3.5}
    assert MagneticFieldCalculationSettings().with_state(state) == _CHANGED


def test_option_values_fill_the_calculation_options() -> None:
    options = MagneticFieldOptions(**_CHANGED.option_values())

    assert options.nnn == 4
    assert options.rcont == 3.5


def test_unreadable_contact_values_take_the_defaults() -> None:
    defaults = MagneticFieldCalculationSettings()

    settings = _CHANGED.with_state(
        {
            "contact_nnn": float("inf"),
            "contact_rcont": float("nan"),
        }
    )

    assert settings.contact_nnn == defaults.contact_nnn
    assert settings.contact_rcont == defaults.contact_rcont


def test_retired_numerical_and_approximant_keys_are_read_and_ignored() -> None:
    legacy_payload = {
        "supercell": [24, 36, 48],
        "phase_lookup_angles": 8192,
        "incommensurate_samples": 250_000,
        "phase_sampling": "monte_carlo",
        "histogram_bins": 1024,
        "use_commensurate_approximants": True,
        "approximant_tolerance": 0.002,
        "approximant_max_period": 8,
        "nangles": 2048,
        "phase_sample_count": 65536,
        "monte_carlo": True,
        "random": 42,
        "applied_field_T": [0.0, 0.0, 0.1],
        "applied_field": [0.0, 0.0, 0.1],
        "contact_nnn": 3,
        "contact_rcont": 3.456,
    }

    assert set(RETIRED_CALCULATION_SETTING_KEYS).issubset(legacy_payload)
    settings = MagneticFieldCalculationSettings().with_state(legacy_payload)

    assert settings.contact_nnn == 3
    assert settings.contact_rcont == 3.46
    assert settings.state_items() == {"contact_nnn": 3, "contact_rcont": 3.46}


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("grid", "Grid"),
        ("sobol", "Sobol"),
        ("random", "Monte Carlo"),
        ("Monte_Carlo", "Monte Carlo"),
        ("?", "Auto"),
    ],
)
def test_phase_sampling_spellings(value: str, label: str) -> None:
    assert phase_sampling_label(value) == label


@pytest.mark.parametrize("change", [{"contact_nnn": 0}, {"contact_rcont": 100.5}])
def test_settings_out_of_range_are_refused(change) -> None:
    with pytest.raises(ValueError, match="out of range"):
        replace(MagneticFieldCalculationSettings(), **change)
