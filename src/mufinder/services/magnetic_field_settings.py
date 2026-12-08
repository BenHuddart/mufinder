"""Contact-shell settings and sampling-label formatting for Magnetic Fields calculations.

Numerical lattice-sum and phase-sampling settings are chosen automatically by
:mod:`mufinder.science.magnetic_fields` and recorded with each result.
:class:`MagneticFieldCalculationSettings` keeps only the physical contact-shell
parameters (``contact_nnn``, ``contact_rcont``), reads and ignores retired
numerical and approximant keys saved by older projects, and fills the matching
fields of :class:`~mufinder.science.magnetic_fields.MagneticFieldOptions`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from mufinder.science.magnetic_fields import MagneticFieldOptions

_DEFAULTS = MagneticFieldOptions()

#: The most nearest magnetic ions the contact shell may average.
MAX_CONTACT_NEIGHBOURS = 64
#: The range of the contact radius, in Angstrom, and the places it is kept to.
MIN_CONTACT_RADIUS_ANG = 0.1
MAX_CONTACT_RADIUS_ANG = 100.0
CONTACT_RADIUS_DECIMALS = 2

#: Saved keys from retired Calculation settings (read and ignored on load).
RETIRED_CALCULATION_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "supercell",
        "phase_lookup_angles",
        "incommensurate_samples",
        "phase_sampling",
        "histogram_bins",
        "use_commensurate_approximants",
        "approximant_tolerance",
        "approximant_max_period",
        "nangles",
        "phase_sample_count",
        "monte_carlo",
        "random",
        "applied_field_T",
        "applied_field",
    }
)

_PHASE_SAMPLING_LABELS: dict[str, str] = {
    "auto": "Auto",
    "grid": "Grid",
    "sobol": "Sobol",
    "montecarlo": "Monte Carlo",
    "monte_carlo": "Monte Carlo",
    "random": "Monte Carlo",
}


def phase_sampling_label(value: object) -> str:
    """Human-readable label for a recorded phase-sampling method (including legacy keys)."""

    text = str(value).strip().lower()
    return _PHASE_SAMPLING_LABELS.get(text, "Auto")


@dataclass(frozen=True, slots=True)
class MagneticFieldCalculationSettings:
    """Contact-shell settings of the Magnetic Fields page.

    Every value must lie inside the valid contact-shell ranges, or construction
    raises ``ValueError``; :meth:`with_state` reads saved values, brings them
    into range and ignores retired numerical or approximant keys.
    """

    contact_nnn: int = _DEFAULTS.nnn
    contact_rcont: float = _DEFAULTS.rcont

    def __post_init__(self) -> None:
        checks = (
            ("contact neighbours", 1 <= self.contact_nnn <= MAX_CONTACT_NEIGHBOURS),
            (
                "contact radius",
                MIN_CONTACT_RADIUS_ANG <= self.contact_rcont <= MAX_CONTACT_RADIUS_ANG,
            ),
        )
        for name, valid in checks:
            if not valid:
                raise ValueError(f"{name} out of range in {self!r}")

    def with_state(self, state: Mapping[str, object]) -> MagneticFieldCalculationSettings:
        """These settings updated from saved Magnetic Fields form ``state``.

        Retired numerical, approximant and applied-field keys (``supercell``,
        ``phase_lookup_angles``, ``incommensurate_samples``, ``phase_sampling``,
        ``histogram_bins``, ``use_commensurate_approximants``,
        ``approximant_tolerance``, ``approximant_max_period``, ``nangles``,
        ``phase_sample_count``, ``monte_carlo``, ``random``,
        ``applied_field_T``, ``applied_field``) are ignored.
        Unreadable contact values fall back to their defaults.
        """

        return replace(
            self,
            contact_nnn=contact_nnn_or_default(state.get("contact_nnn")),
            contact_rcont=contact_rcont_or_default(state.get("contact_rcont")),
        )

    def state_items(self) -> dict[str, Any]:
        """The saved form keys for these settings."""

        return {
            "contact_nnn": int(self.contact_nnn),
            "contact_rcont": float(self.contact_rcont),
        }

    def option_values(self) -> dict[str, Any]:
        """The :class:`MagneticFieldOptions` fields these settings set, by field name."""

        return {
            "nnn": int(self.contact_nnn),
            "rcont": float(self.contact_rcont),
        }


def contact_nnn_or_default(value: object) -> int:
    """``value`` as a contact-neighbour count from 1 to the most, else the default."""

    default = _DEFAULTS.nnn
    try:
        nnn = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return nnn if 1 <= nnn <= MAX_CONTACT_NEIGHBOURS else default


def contact_rcont_or_default(value: object) -> float:
    """``value`` as a contact radius in range, to the places the dialog shows, else the default."""

    default = _DEFAULTS.rcont
    try:
        rcont = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    in_range = MIN_CONTACT_RADIUS_ANG <= rcont <= MAX_CONTACT_RADIUS_ANG
    return round(rcont, CONTACT_RADIUS_DECIMALS) if np.isfinite(rcont) and in_range else default
