"""One polarisation simulation: settings, the traces they give and their spectrum.

:class:`PolarisationSettings` collects every input of a simulation that is not
a field result: the laboratory-frame experiment geometry, scalar applied field
along the beam (laboratory ``+z``), sample type and single-crystal orientation,
static nuclear dipolar field inclusion, one mutually exclusive dynamics model,
the time grid and the spectrum processing. :func:`simulate_polarisation` runs
the precession kernel of :mod:`mufinder.science.polarisation` on the internal
fields, the strong-collision dynamics of :mod:`mufinder.science.dynamics` on
the weighted average when selected, and
:func:`~mufinder.science.polarisation.calculate_spectrum` on the trace that is
shown, the dynamic one when there is one.

In the laboratory frame the applied field always lies along the beam (``+z``),
the initial muon spin and detector lie along ``+z`` in zero-field (ZF) and
longitudinal-field (LF) geometries and along ``+x`` in transverse-field (TF)
geometry. For a single crystal, ``crystal_along_beam_uvw`` puts that lattice
direction along laboratory ``+z`` and (in TF) ``crystal_along_spin_uvw`` fixes
the lattice direction projected onto laboratory ``+x``.

Strong collisions redraw the whole local field from the powder-averaged static
distribution, assuming each collision picks a random new field direction. The
scalar strong-collision equation holds only where symmetry leaves the measured
component the only one that survives a redraw: a polycrystal in zero field or
in a longitudinal field. When the sites' crystal-frame internal fields within a
grain do not average isotropically, :func:`grain_field_isotropy_warning` emits
a warning stating that strong collisions also randomise the field direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal

import numpy as np

from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T, MUON_GAMMA_RAD_US_T
from mufinder.science.dynamics import (
    DynamicPolarisationResult,
    DynamicsMethod,
    calculate_dynamic_polarisation,
)
from mufinder.science.nuclear_relaxation import NuclearWidthTensors
from mufinder.science.polarisation import (
    FieldResult,
    PolarisationError,
    PolarisationResult,
    SpectrumResult,
    _field_samples,
    _polarisation,
    _tuple3,
    calculate_spectrum,
    expand_grouped_field_results,
    stored_applied_field_T,
    stored_applied_magnitudes_T,
    strip_applied_field,
)

PolarisationGeometry = Literal["zero_field", "longitudinal", "transverse"]
DynamicsModel = Literal["none", "phenomenological", "strong_collision"]

POLARISATION_GEOMETRIES: tuple[PolarisationGeometry, ...] = (
    "zero_field",
    "longitudinal",
    "transverse",
)
DYNAMICS_MODELS: tuple[DynamicsModel, ...] = (
    "none",
    "phenomenological",
    "strong_collision",
)
DYNAMICS_METHODS: tuple[DynamicsMethod, ...] = ("exact", "fft")

# Largest number of time points a simulation accepts; the exact dynamics cost O(N²).
MAX_TIME_POINTS = 65_536
# Largest number of Fibonacci-sphere orientations of a powder average in a field.
MAX_SPHERE_POINTS = 20_000
# Largest zero-padding factor of the spectrum.
MAX_PADDING_FACTOR = 16
# Directions closer than this (sine of the angle) count as parallel.
_PARALLEL_TOLERANCE = 1e-6
# Tolerance (T) for comparing legacy stored applied-field magnitudes.
_APPLIED_MAGNITUDE_TOLERANCE_T = 1e-12
# RMS field floor (T) below which crystal-frame internal fields count as zero.
_ZERO_FIELD_TOLERANCE_T = 1e-12
# Maximum relative eigenvalue spread (λ_max − λ_min) / mean(λ) counted as isotropic.
_ISOTROPY_TOLERANCE = 1e-2

#: Warning emitted when strong-collision dynamics run on anisotropic grain internal fields.
GRAIN_ISOTROPY_WARNING = (
    "The sites' fields are not isotropic in a grain; strong collisions here also "
    "randomise the field direction."
)


@dataclass(frozen=True, slots=True)
class PolarisationSettings:
    """Every input of a polarisation simulation except the field results.

    The experiment is described in the laboratory frame: the applied field
    magnitude ``applied_field_mT`` (mT) lies along the beam (laboratory ``+z``),
    the initial muon spin and detector lie along ``+z`` for ``"zero_field"``
    and ``"longitudinal"`` and along ``+x`` for ``"transverse"``.

    ``polycrystalline`` defaults to ``True``. For a single crystal,
    ``crystal_along_beam_uvw`` puts that lattice direction along laboratory
    ``+z``, and ``crystal_along_spin_uvw`` fixes the lattice direction projected
    onto laboratory ``+x`` in ``"transverse"`` geometry.

    ``include_nuclear_fields`` defaults to ``True`` and includes host nuclear
    dipolar fields (3D Gaussian nuclear-field convolution in zero and
    longitudinal fields, and secular Van Vleck transverse-field broadening in
    transverse fields).
    ``dynamics_model`` chooses one mutually exclusive relaxation/dynamics model:
    ``"none"`` (static), ``"phenomenological"`` (``lambda_z_per_us`` and
    ``sigma_per_us``), or ``"strong_collision"`` (``collision_rate_per_us``,
    allowed only for a polycrystal in zero or longitudinal field).
    """

    geometry: PolarisationGeometry = "zero_field"
    applied_field_mT: float = 0.0
    polycrystalline: bool = True
    crystal_along_beam_uvw: tuple[float, float, float] = (0.0, 0.0, 1.0)
    crystal_along_spin_uvw: tuple[float, float, float] = (1.0, 0.0, 0.0)
    include_nuclear_fields: bool = True
    dynamics_model: DynamicsModel = "none"
    lambda_z_per_us: float = 0.0
    sigma_per_us: float = 0.0
    collision_rate_per_us: float = 0.0
    sphere_points: int = 600
    end_time_us: float = 10.0
    time_points: int = 2001
    dynamics_method: DynamicsMethod = "exact"
    subtract_baseline: bool = True
    apodisation_sigma_us: float | None = None
    apodisation_lambda_us: float | None = None
    padding_factor: int = 1

    def __post_init__(self) -> None:
        if self.geometry not in POLARISATION_GEOMETRIES:
            raise PolarisationError(f"unknown geometry {self.geometry!r}")
        if self.dynamics_model not in DYNAMICS_MODELS:
            raise PolarisationError(f"unknown dynamics model {self.dynamics_model!r}")
        if self.dynamics_method not in DYNAMICS_METHODS:
            raise PolarisationError(f"unknown dynamics method {self.dynamics_method!r}")
        applied = _nonnegative_finite(self.applied_field_mT, "applied_field_mT")
        if self.geometry == "zero_field" and applied > 0.0:
            raise PolarisationError(
                "the zero-field geometry cannot have an applied field; "
                "set applied_field_mT to 0 or choose the longitudinal or transverse geometry"
            )
        for name in ("crystal_along_beam_uvw", "crystal_along_spin_uvw"):
            _nonzero_vector(getattr(self, name), name)
        _integer_in_range(self.sphere_points, "sphere_points", 1, MAX_SPHERE_POINTS)
        _integer_in_range(self.time_points, "time_points", 2, MAX_TIME_POINTS)
        _integer_in_range(self.padding_factor, "padding_factor", 1, MAX_PADDING_FACTOR)
        lam = _nonnegative_finite(self.lambda_z_per_us, "lambda_z_per_us")
        sigma = _nonnegative_finite(self.sigma_per_us, "sigma_per_us")
        nu = _nonnegative_finite(self.collision_rate_per_us, "collision_rate_per_us")
        if self.dynamics_model == "none":
            if lam > 0.0 or sigma > 0.0 or nu > 0.0:
                raise PolarisationError(
                    "dynamics_model='none' cannot be combined with non-zero "
                    "lambda_z_per_us, sigma_per_us or collision_rate_per_us"
                )
        elif self.dynamics_model == "phenomenological":
            if nu > 0.0:
                raise PolarisationError(
                    "dynamics_model='phenomenological' cannot be combined with "
                    "non-zero collision_rate_per_us"
                )
        elif self.dynamics_model == "strong_collision":
            if lam > 0.0 or sigma > 0.0:
                raise PolarisationError(
                    "dynamics_model='strong_collision' cannot be combined with "
                    "non-zero lambda_z_per_us or sigma_per_us"
                )
            if not dynamics_supported(self.geometry, self.polycrystalline):
                raise PolarisationError(
                    "strong-collision dynamics need a polycrystal in zero field "
                    "or in a longitudinal field"
                )
        end = _positive_finite(self.end_time_us, "end_time_us")
        if end <= 0.0:
            raise PolarisationError("end_time_us must be finite and > 0")
        for name in ("apodisation_sigma_us", "apodisation_lambda_us"):
            value = getattr(self, name)
            if value is not None:
                _positive_finite(value, name)

    @property
    def times_us(self) -> np.ndarray:
        return np.linspace(0.0, float(self.end_time_us), int(self.time_points))

    @property
    def nyquist_MHz(self) -> float:
        """The highest frequency the time grid resolves."""

        step = float(self.end_time_us) / (int(self.time_points) - 1)
        return 0.5 / step

    def to_json(self) -> dict[str, object]:
        payload = asdict(self)
        for name, value in payload.items():
            if isinstance(value, tuple):
                payload[name] = list(value)
        return payload

    @classmethod
    def from_json(
        cls,
        payload: Mapping[str, Any],
        *,
        lattice_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
        fallback_applied_field_T: Sequence[float] | None = None,
    ) -> PolarisationSettings:
        """Rebuild settings from :meth:`to_json` or a legacy payload; missing keys take defaults.

        Pass ``lattice_vectors`` (host ``a``, ``b``, ``c`` rows in Å) when
        available so legacy laboratory-frame spin vectors and crystal-frame
        applied fields convert accurately on non-cubic hosts. Pass
        ``fallback_applied_field_T`` (crystal-frame vector in T from a legacy
        saved trace) so legacy LF/TF records without ``applied_field_mT`` or a
        non-zero ``added_applied_field_T`` recover the applied field magnitude
        and run the same single-crystal alignment check.
        """

        settings, _warnings = cls.from_json_with_warnings(
            payload,
            lattice_vectors=lattice_vectors,
            fallback_applied_field_T=fallback_applied_field_T,
        )
        return settings

    @classmethod
    def from_json_with_warnings(
        cls,
        payload: Mapping[str, Any],
        *,
        lattice_vectors: Sequence[Sequence[float]] | np.ndarray | None = None,
        fallback_applied_field_T: Sequence[float] | None = None,
    ) -> tuple[PolarisationSettings, tuple[str, ...]]:
        """Rebuild settings from ``payload``, returning any warnings from mapping legacy keys."""

        if not isinstance(payload, Mapping):
            raise PolarisationError("malformed polarisation settings: expected a mapping")
        lattice = None if lattice_vectors is None else _validate_lattice(lattice_vectors)
        defaults = cls()
        values: dict[str, Any] = {}
        warnings: list[str] = []
        try:
            for name in cls.__dataclass_fields__:
                if name not in payload:
                    continue
                raw = payload[name]
                default = getattr(defaults, name)
                if name in _OPTIONAL_FLOATS:
                    values[name] = None if raw is None else _strict_float(raw, name)
                elif isinstance(default, tuple):
                    values[name] = _tuple3(raw)
                elif isinstance(default, bool):
                    values[name] = _strict_bool(raw, name)
                elif isinstance(default, int):
                    values[name] = _strict_int(raw, name)
                elif isinstance(default, float):
                    values[name] = _strict_float(raw, name)
                else:
                    values[name] = str(raw)

            has_legacy_keys = any(key in payload for key in _LEGACY_SETTINGS_KEYS)

            # Partial legacy payloads saved before polycrystalline defaulted to True keep
            # the historical single-crystal default when polycrystalline is absent.
            if "polycrystalline" not in payload and has_legacy_keys:
                values["polycrystalline"] = False

            # Partial legacy payloads saved before include_nuclear_fields defaulted to True
            # keep nuclear fields off unless sigma_from_nuclear_widths explicitly enabled them.
            if (
                "include_nuclear_fields" not in payload
                and "sigma_from_nuclear_widths" not in payload
                and has_legacy_keys
            ):
                values["include_nuclear_fields"] = False

            geometry = str(values.get("geometry", defaults.geometry))
            polycrystalline = bool(values.get("polycrystalline", defaults.polycrystalline))

            # Map legacy crystal orientation keys.
            if "crystal_along_beam_uvw" not in payload and "crystal_along_z_uvw" in payload:
                values["crystal_along_beam_uvw"] = _tuple3(payload["crystal_along_z_uvw"])
            if "crystal_along_spin_uvw" not in payload and "crystal_along_x_uvw" in payload:
                values["crystal_along_spin_uvw"] = _tuple3(payload["crystal_along_x_uvw"])

            # Parse legacy spin and detector vectors.
            legacy_spin: np.ndarray | None = None
            legacy_detector: np.ndarray | None = None
            if "polarisation_direction" in payload:
                legacy_spin = _nonzero_vector(
                    _tuple3(payload["polarisation_direction"]), "polarisation_direction"
                )
            if "detector_direction" in payload and payload["detector_direction"] is not None:
                legacy_detector = _nonzero_vector(
                    _tuple3(payload["detector_direction"]), "detector_direction"
                )
                spin_ref = np.array([0.0, 0.0, 1.0]) if legacy_spin is None else legacy_spin
                cosine = float(np.dot(spin_ref, legacy_detector)) / float(
                    np.linalg.norm(spin_ref) * np.linalg.norm(legacy_detector)
                )
                if geometry == "zero_field" and cosine <= 1.0 - _PARALLEL_TOLERANCE:
                    warnings.append(
                        "Loaded legacy settings: separate detector directions are no longer "
                        "configurable; the detector now follows the initial spin."
                    )

            # Map a non-default legacy ZF spin vector onto crystal_along_beam_uvw.
            if (
                legacy_spin is not None
                and "crystal_along_beam_uvw" not in payload
                and geometry == "zero_field"
            ):
                spin_unit = legacy_spin / float(np.linalg.norm(legacy_spin))
                if not np.allclose(spin_unit, (0.0, 0.0, 1.0), atol=_PARALLEL_TOLERANCE):
                    z_dir = values.get("crystal_along_beam_uvw", defaults.crystal_along_beam_uvw)
                    x_dir = values.get("crystal_along_spin_uvw", defaults.crystal_along_spin_uvw)
                    if lattice is not None:
                        try:
                            rot = crystal_rotation_from_directions(lattice, z_dir, x_dir)
                        except PolarisationError:
                            rot = np.eye(3)
                        beam_cart = rot.T @ spin_unit
                        beam_uvw = np.linalg.solve(lattice.T, beam_cart)
                        scale = float(np.max(np.abs(beam_uvw)))
                        if scale > 0.0:
                            beam_uvw = beam_uvw / scale
                        values["crystal_along_beam_uvw"] = _tuple3(beam_uvw)
                    else:
                        if z_dir == (0.0, 0.0, 1.0) and x_dir == (1.0, 0.0, 0.0):
                            values["crystal_along_beam_uvw"] = _tuple3(legacy_spin)
                        else:
                            try:
                                rot = crystal_rotation_from_directions(np.eye(3), z_dir, x_dir)
                                values["crystal_along_beam_uvw"] = _tuple3(rot.T @ legacy_spin)
                            except PolarisationError:
                                values["crystal_along_beam_uvw"] = _tuple3(legacy_spin)
                        if not polycrystalline:
                            warnings.append(
                                "Loaded legacy settings: mapped the legacy spin direction to "
                                "[uvw] along beam assuming a cubic cell (host lattice unavailable); "
                                "check [uvw] along beam for non-cubic hosts."
                            )

            # Map legacy crystal-frame applied field vector (from settings or a legacy trace)
            # to scalar applied_field_mT along the beam.
            if "applied_field_mT" not in payload:
                legacy_applied_vec: np.ndarray | None = None
                legacy_applied_mag = 0.0
                if (
                    "added_applied_field_T" in payload
                    and payload["added_applied_field_T"] is not None
                ):
                    added_vec = _finite_vector(
                        _tuple3(payload["added_applied_field_T"]), "added_applied_field_T"
                    )
                    added_mag = float(np.linalg.norm(added_vec))
                    if added_mag > 0.0:
                        if geometry == "zero_field":
                            values["applied_field_mT"] = 0.0
                            warnings.append(
                                "Loaded legacy settings: cleared the unused added applied field "
                                "for zero-field geometry."
                            )
                        else:
                            legacy_applied_vec = added_vec
                            legacy_applied_mag = added_mag
                if (
                    legacy_applied_vec is None
                    and geometry != "zero_field"
                    and fallback_applied_field_T is not None
                ):
                    fallback_vec = _finite_vector(
                        _tuple3(fallback_applied_field_T), "fallback_applied_field_T"
                    )
                    fallback_mag = float(np.linalg.norm(fallback_vec))
                    if fallback_mag > 0.0:
                        legacy_applied_vec = fallback_vec
                        legacy_applied_mag = fallback_mag
                if legacy_applied_vec is not None and legacy_applied_mag > 0.0:
                    values["applied_field_mT"] = legacy_applied_mag * 1e3
                    if not polycrystalline:
                        aligned = False
                        if lattice is not None:
                            unit_applied = legacy_applied_vec / legacy_applied_mag
                            beam_uvw = values.get(
                                "crystal_along_beam_uvw", defaults.crystal_along_beam_uvw
                            )
                            beam_cart = np.asarray(beam_uvw, dtype=float) @ lattice
                            beam_norm = float(np.linalg.norm(beam_cart))
                            if beam_norm > 0.0:
                                beam_unit = beam_cart / beam_norm
                                aligned = bool(
                                    np.allclose(unit_applied, beam_unit, atol=_PARALLEL_TOLERANCE)
                                )
                        if not aligned:
                            warnings.append(
                                "Loaded legacy settings: applied fields now lie along the "
                                "beam (lab z); check [uvw] along beam for the crystal "
                                "orientation."
                            )

            # Map legacy nuclear width toggle.
            if "include_nuclear_fields" not in payload and "sigma_from_nuclear_widths" in payload:
                legacy_nuclear = _strict_bool(
                    payload["sigma_from_nuclear_widths"], "sigma_from_nuclear_widths"
                )
                values["include_nuclear_fields"] = legacy_nuclear
                if legacy_nuclear and "dynamics_model" not in payload:
                    # Previously sigma_from_nuclear_widths replaced sigma_per_us.
                    values["sigma_per_us"] = 0.0

            # Infer dynamics_model for legacy payloads saved before it existed,
            # respecting legacy ZF detector parallelism so inactive rates stay off.
            if "dynamics_model" not in payload:
                nu = float(values.get("collision_rate_per_us", 0.0))
                sigma = float(values.get("sigma_per_us", 0.0))
                lam = float(values.get("lambda_z_per_us", 0.0))
                legacy_active = dynamics_supported(
                    geometry, polycrystalline, legacy_spin, legacy_detector
                )
                if nu > 0.0:
                    if legacy_active:
                        values["dynamics_model"] = "strong_collision"
                        if sigma > 0.0 or lam > 0.0:
                            values["sigma_per_us"] = 0.0
                            values["lambda_z_per_us"] = 0.0
                            warnings.append(
                                "Loaded legacy settings: strong-collision dynamics and "
                                "phenomenological rates are now alternatives; kept strong-collision "
                                "dynamics and cleared σ and λz."
                            )
                    else:
                        values["collision_rate_per_us"] = 0.0
                        warnings.append(
                            "Loaded legacy settings: cleared inactive strong-collision rate "
                            "for this geometry and sample."
                        )
                        values["dynamics_model"] = (
                            "phenomenological" if (sigma > 0.0 or lam > 0.0) else "none"
                        )
                elif sigma > 0.0 or lam > 0.0:
                    values["dynamics_model"] = "phenomenological"
                else:
                    values["dynamics_model"] = "none"
        except (TypeError, ValueError) as exc:
            raise PolarisationError(f"malformed polarisation settings: {exc}") from exc
        return cls(**values), tuple(warnings)


_OPTIONAL_FLOATS = frozenset({"apodisation_sigma_us", "apodisation_lambda_us"})
_LEGACY_SETTINGS_KEYS = frozenset(
    {
        "polarisation_direction",
        "detector_direction",
        "crystal_along_z_uvw",
        "crystal_along_x_uvw",
        "added_applied_field_T",
        "sigma_from_nuclear_widths",
    }
)


@dataclass(frozen=True, slots=True)
class PolarisationSimulation:
    """The traces of one simulation and the spectrum of the trace shown.

    ``dynamic`` is ``None`` for a static simulation. ``spectrum`` is computed
    from ``dynamic.polarisation`` when there is one, from the static weighted
    average otherwise. ``warnings`` lists conditions worth showing, such as a
    time grid too coarse for the largest field or anisotropic grain fields
    under strong-collision dynamics.
    """

    static: PolarisationResult
    dynamic: DynamicPolarisationResult | None
    spectrum: SpectrumResult
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def shown_polarisation(self) -> np.ndarray:
        return self.static.polarisation if self.dynamic is None else self.dynamic.polarisation

    def to_json(self) -> dict[str, object]:
        """The traces; the spectrum is recomputed from them and the settings."""

        return {
            "static": self.static.to_json(),
            "dynamic": None if self.dynamic is None else self.dynamic.to_json(),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], settings: PolarisationSettings
    ) -> PolarisationSimulation:
        try:
            static = PolarisationResult.from_json(payload["static"])
            raw_dynamic = payload.get("dynamic")
            dynamic = (
                None if raw_dynamic is None else DynamicPolarisationResult.from_json(raw_dynamic)
            )
            raw_warnings = payload.get("warnings") or []
            if not isinstance(raw_warnings, list):
                raise TypeError("warnings must be a list")
            warnings = tuple(str(item) for item in raw_warnings)
        except (KeyError, TypeError) as exc:
            raise PolarisationError(f"malformed polarisation simulation: {exc}") from exc
        shown = static.polarisation if dynamic is None else dynamic.polarisation
        return cls(
            static=static,
            dynamic=dynamic,
            spectrum=_spectrum(static.times_us, shown, settings),
            warnings=warnings,
        )


def crystal_rotation_from_beam(
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    along_beam_uvw: Sequence[float],
    along_spin_uvw: Sequence[float] | None = None,
) -> np.ndarray:
    """Return the rotation taking crystal Cartesian vectors to the laboratory frame.

    ``lattice_vectors`` are the rows ``a``, ``b``, ``c`` in Å. The lattice
    direction ``along_beam_uvw`` is put along laboratory ``+z`` (the beam and
    applied-field axis). When ``along_spin_uvw`` is given, the component of it
    perpendicular to ``along_beam_uvw`` is put along laboratory ``+x`` (the
    transverse-field spin axis); when it is ``None`` (zero-field and
    longitudinal-field geometries), a deterministic perpendicular unit vector
    is chosen automatically so any beam direction works without clashing with a
    fixed reference axis.
    """

    lattice = _validate_lattice(lattice_vectors)
    z_vec = _nonzero_vector(along_beam_uvw, "along_beam_uvw") @ lattice
    z_axis = z_vec / float(np.linalg.norm(z_vec))
    if along_spin_uvw is None:
        seed = (
            np.array([1.0, 0.0, 0.0]) if abs(float(z_axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        x_perp = seed - float(seed @ z_axis) * z_axis
        x_axis = x_perp / float(np.linalg.norm(x_perp))
    else:
        x_vec = _nonzero_vector(along_spin_uvw, "along_spin_uvw") @ lattice
        x_perp = x_vec - float(x_vec @ z_axis) * z_axis
        size = float(np.linalg.norm(x_perp))
        if size < _PARALLEL_TOLERANCE * float(np.linalg.norm(x_vec)):
            raise PolarisationError(
                "the directions along the beam and the spin must not be parallel"
            )
        x_axis = x_perp / size
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack((x_axis, y_axis, z_axis))


def crystal_rotation_from_directions(
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    along_z_uvw: Sequence[float],
    along_x_uvw: Sequence[float],
) -> np.ndarray:
    """Return the rotation taking crystal Cartesian vectors to the laboratory frame.

    ``lattice_vectors`` are the rows ``a``, ``b``, ``c`` in Å. The lattice
    direction ``along_z_uvw`` is put along laboratory ``z`` and the part of
    ``along_x_uvw`` perpendicular to it along laboratory ``x``.
    """

    return crystal_rotation_from_beam(lattice_vectors, along_z_uvw, along_x_uvw)


@dataclass(frozen=True, slots=True)
class StoredAppliedFieldSummary:
    """Summary of legacy stored applied-field magnitudes across one or more field results."""

    status: Literal["none", "uniform", "mixed"]
    magnitude_T: float = 0.0


def summarize_stored_applied_magnitudes_T(
    magnitudes_T: Sequence[float],
) -> StoredAppliedFieldSummary:
    """Classify stored applied-field magnitudes (T) as ``none``, ``uniform`` or ``mixed``."""

    if not magnitudes_T or all(mag <= _APPLIED_MAGNITUDE_TOLERANCE_T for mag in magnitudes_T):
        return StoredAppliedFieldSummary("none", 0.0)
    if max(magnitudes_T) - min(magnitudes_T) <= _APPLIED_MAGNITUDE_TOLERANCE_T:
        return StoredAppliedFieldSummary("uniform", float(magnitudes_T[0]))
    return StoredAppliedFieldSummary("mixed", 0.0)


def resolve_applied_field_T(
    settings: PolarisationSettings,
    field_results: Sequence[FieldResult],
) -> float:
    """Return the scalar applied field magnitude (T) along lab ``+z`` for ``settings`` and ``field_results``.

    For ``"zero_field"`` returns ``0.0``. For ``"longitudinal"`` and
    ``"transverse"`` uses ``settings.applied_field_mT * 1e-3`` when positive;
    otherwise inspects every stored applied-field magnitude across
    ``field_results`` and any grouped ``members`` and adopts a uniform non-zero
    legacy magnitude, raising :class:`PolarisationError` if none is available
    or if results/members carry differing applied-field magnitudes.
    """

    if settings.geometry == "zero_field":
        if settings.applied_field_mT > 0.0:
            raise PolarisationError(
                "the zero-field geometry cannot have an applied field; "
                "choose the longitudinal or transverse geometry"
            )
        return 0.0
    if settings.applied_field_mT > 0.0:
        return float(settings.applied_field_mT) * 1e-3
    magnitudes = [
        magnitude for result in field_results for magnitude in stored_applied_magnitudes_T(result)
    ]
    summary = summarize_stored_applied_magnitudes_T(magnitudes)
    if summary.status == "none":
        raise PolarisationError("a longitudinal or transverse geometry needs an applied field")
    if summary.status == "mixed":
        raise PolarisationError(
            "the field results carry different applied fields; set applied_field_mT explicitly"
        )
    return summary.magnitude_T


def grain_field_isotropy_warning(
    field_results: Sequence[FieldResult],
    site_weights: Sequence[float] | None = None,
    nuclear_width_tensors: Sequence[NuclearWidthTensors] | None = None,
) -> str | None:
    """Return a warning when crystal-frame internal fields fail first- or second-moment isotropy.

    Computes the site-weighted crystal-frame mean field
    ``<B> = sum_s w_s <B_int>_s`` and second-moment tensor
    ``T_ij = sum_s w_s (<B_int,i B_int,j>_s + (Σ_ZF,s)_ij / γ_μ²)`` after
    stripping any legacy stored applied field and expanding grouped symmetry
    orbits so every distinct member vector (and, when ``nuclear_width_tensors``
    are supplied, its zero-mean Gaussian nuclear dipolar covariance) contributes
    with its multiplicity weight. Returns :data:`GRAIN_ISOTROPY_WARNING` when
    ``sqrt(Tr(T)) > 1e-12 T`` (fields at or below the ``1e-12 T`` RMS zero-field
    floor return ``None``) and either the normalised mean field
    ``|<B>| / sqrt(Tr(T))`` or the relative eigenvalue spread
    ``(λ_max − λ_min) / (Tr(T) / 3)`` exceeds ``1e-2``.

    This is a first- and second-moment diagnostic rather than a proof of full
    directional isotropy.
    """

    raw = list(field_results)
    if not raw:
        return None
    internal = [strip_applied_field(result) for result in raw]
    expanded, weights, expanded_tensors = expand_grouped_field_results(
        internal,
        site_weights=site_weights,
        polycrystalline=False,
        expand_for_nuclear_widths=nuclear_width_tensors is not None,
        nuclear_width_tensors=nuclear_width_tensors,
    )
    mean_field = np.zeros(3, dtype=float)
    tensor = np.zeros((3, 3), dtype=float)
    inv_gamma_sq = 1.0 / (MUON_GAMMA_RAD_US_T * MUON_GAMMA_RAD_US_T)
    for index, (result, weight) in enumerate(zip(expanded, weights, strict=True)):
        samples = _field_samples(result)
        w = float(weight)
        mean_field += w * np.mean(samples, axis=0)
        tensor += w * (samples.T @ samples) / float(samples.shape[0])
        if expanded_tensors is not None:
            tensor += w * (expanded_tensors[index].zf_covariance_us2() * inv_gamma_sq)
    tensor = 0.5 * (tensor + tensor.T)
    trace = float(np.trace(tensor))
    if trace <= _ZERO_FIELD_TOLERANCE_T * _ZERO_FIELD_TOLERANCE_T:
        return None
    mean_ratio = float(np.linalg.norm(mean_field)) / math.sqrt(trace)
    eigenvalues = np.linalg.eigvalsh(tensor)
    mean_eigenvalue = trace / 3.0
    spread = (float(eigenvalues[2]) - float(eigenvalues[0])) / mean_eigenvalue
    if spread > _ISOTROPY_TOLERANCE or mean_ratio > _ISOTROPY_TOLERANCE:
        return GRAIN_ISOTROPY_WARNING
    return None


def simulate_polarisation(
    settings: PolarisationSettings,
    field_results: Sequence[FieldResult],
    *,
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    site_weights: Sequence[float] | None = None,
    nuclear_width_tensors: Sequence[NuclearWidthTensors] | None = None,
) -> PolarisationSimulation:
    """Run one simulation of ``field_results`` with ``settings``.

    ``site_weights`` weight the field results, equal by default.
    ``nuclear_width_tensors``, one per field result, are needed when
    ``settings.include_nuclear_fields`` is set.
    """

    results = list(field_results)
    if not results:
        raise PolarisationError("select at least one field result")
    if settings.include_nuclear_fields and (
        nuclear_width_tensors is None or len(nuclear_width_tensors) != len(results)
    ):
        raise PolarisationError("the nuclear widths need one width tensor per field result")
    _validate_lattice(lattice_vectors)
    applied_T = resolve_applied_field_T(settings, results)
    if (
        settings.dynamics_model == "strong_collision"
        and settings.collision_rate_per_us > 0.0
        and not dynamics_supported(settings.geometry, settings.polycrystalline)
    ):
        raise PolarisationError(
            "strong-collision dynamics need a polycrystal in zero field or in a longitudinal field"
        )

    internal_results = [strip_applied_field(result) for result in results]
    if settings.polycrystalline:
        rotation = np.eye(3)
    elif settings.geometry == "transverse":
        rotation = crystal_rotation_from_beam(
            lattice_vectors,
            settings.crystal_along_beam_uvw,
            settings.crystal_along_spin_uvw,
        )
    else:
        rotation = crystal_rotation_from_beam(
            lattice_vectors,
            settings.crystal_along_beam_uvw,
            None,
        )

    applied_crystal: tuple[float, float, float] | None = None
    if applied_T > 0.0:
        applied_crystal = _tuple3(applied_T * (rotation.T @ np.array([0.0, 0.0, 1.0])))

    expanded_results, resolved_weights, resolved_tensors = expand_grouped_field_results(
        internal_results,
        site_weights=site_weights,
        applied_field=applied_crystal,
        polycrystalline=bool(settings.polycrystalline),
        expand_for_nuclear_widths=bool(settings.include_nuclear_fields),
        nuclear_width_tensors=nuclear_width_tensors if settings.include_nuclear_fields else None,
    )

    times = settings.times_us
    if settings.geometry == "transverse":
        spin = (1.0, 0.0, 0.0)
        label = "P_x"
    elif settings.geometry == "longitudinal":
        spin = (0.0, 0.0, 1.0)
        label = "P_z"
    else:
        spin = (0.0, 0.0, 1.0)
        label = "P"

    lambda_z = (
        float(settings.lambda_z_per_us) if settings.dynamics_model == "phenomenological" else 0.0
    )
    phenom_sigma = (
        float(settings.sigma_per_us) if settings.dynamics_model == "phenomenological" else 0.0
    )
    sigma_nuclear: float | Literal["auto"] = (
        "auto" if settings.include_nuclear_fields else phenom_sigma
    )
    extra_sigma = phenom_sigma if settings.include_nuclear_fields else 0.0

    static = _polarisation(
        expanded_results,
        times,
        polarisation_direction=spin,
        detector_direction=spin,
        crystal_rotation=rotation,
        applied_field=applied_crystal,
        lambda_z=lambda_z,
        sigma_nuclear=sigma_nuclear,
        extra_sigma=extra_sigma,
        nuclear_width_tensors=resolved_tensors if settings.include_nuclear_fields else None,
        nuclear_model="secular_tf" if settings.geometry == "transverse" else "convolve",
        polycrystalline=bool(settings.polycrystalline),
        sphere_points=int(settings.sphere_points),
        site_weights=resolved_weights,
        label=label,
    )

    sampled_max_field_T = static.parameters.get("max_field_T")
    warnings = list(
        _aliasing_warnings(
            expanded_results,
            applied_crystal,
            settings,
            max_field_T=float(sampled_max_field_T) if sampled_max_field_T is not None else None,
        )
    )
    dynamic = None
    if settings.dynamics_model == "strong_collision" and settings.collision_rate_per_us > 0.0:
        dynamic = calculate_dynamic_polarisation(
            static.polarisation,
            times,
            float(settings.collision_rate_per_us),
            method=settings.dynamics_method,
        )
        isotropy = grain_field_isotropy_warning(
            expanded_results,
            site_weights=resolved_weights,
            nuclear_width_tensors=resolved_tensors if settings.include_nuclear_fields else None,
        )
        if isotropy is not None:
            warnings.append(isotropy)

    shown = static.polarisation if dynamic is None else dynamic.polarisation
    return PolarisationSimulation(
        static=static,
        dynamic=dynamic,
        spectrum=_spectrum(times, shown, settings),
        warnings=tuple(warnings),
    )


def _spectrum(
    times: np.ndarray, polarisation: np.ndarray, settings: PolarisationSettings
) -> SpectrumResult:
    return calculate_spectrum(
        times,
        polarisation,
        subtract_baseline=bool(settings.subtract_baseline),
        apodisation_sigma_us=settings.apodisation_sigma_us,
        apodisation_lambda_us=settings.apodisation_lambda_us,
        padding_factor=int(settings.padding_factor),
    )


def dynamics_supported(
    geometry: str,
    polycrystalline: bool,
    polarisation_direction: Sequence[float] | None = None,
    detector_direction: Sequence[float] | None = None,
) -> bool:
    """Whether symmetry reduces the strong-collision dynamics to the measured trace alone.

    True for a polycrystal in zero field or in a longitudinal field, where the
    powder average is isotropic or axial about the beam (spin and detector axis).

    The optional ``polarisation_direction`` and ``detector_direction`` arguments
    are kept for compatibility with earlier callers; when ``detector_direction``
    is supplied in zero field, returns ``True`` only if it is parallel to
    ``polarisation_direction`` (defaulting to ``(0, 0, 1)``).
    """

    if not polycrystalline:
        return False
    if geometry == "longitudinal":
        return True
    if geometry != "zero_field":
        return False
    if detector_direction is None:
        return True
    spin = np.asarray(
        (0.0, 0.0, 1.0) if polarisation_direction is None else polarisation_direction,
        dtype=float,
    )
    detector = np.asarray(detector_direction, dtype=float)
    spin_norm = float(np.linalg.norm(spin))
    det_norm = float(np.linalg.norm(detector))
    if spin_norm == 0.0 or det_norm == 0.0:
        return False
    cosine = float(spin @ detector) / (spin_norm * det_norm)
    return cosine > 1.0 - _PARALLEL_TOLERANCE


def _aliasing_warnings(
    results: Sequence[FieldResult],
    applied_crystal: Sequence[float] | None,
    settings: PolarisationSettings,
    *,
    max_field_T: float | None = None,
) -> tuple[str, ...]:
    """Warn when the largest field precesses faster than the time grid resolves.

    A powder in an applied field turns the applied field through every
    direction in the crystal, so a grain sees up to ``|B_int| + |B_app|``.
    When ``max_field_T`` is supplied from the static kernel, it already covers
    any convolved 3D nuclear dipolar fields alongside electronic and applied
    fields.
    """

    if max_field_T is not None:
        largest = float(max_field_T)
    else:
        applied = (
            np.zeros(3, dtype=float)
            if applied_crystal is None
            else np.asarray(applied_crystal, dtype=float)
        )
        applied_size = float(np.linalg.norm(applied))
        largest = 0.0
        for result in results:
            internal = _field_samples(result) - np.asarray(
                stored_applied_field_T(result), dtype=float
            )
            if settings.polycrystalline and applied_size > 0.0:
                size = float(np.max(np.linalg.norm(internal, axis=1))) + applied_size
            else:
                size = float(np.max(np.linalg.norm(internal + applied, axis=1)))
            largest = max(largest, size)
    frequency = largest * MUON_GAMMA_OVER_2PI_MHZ_T
    nyquist = settings.nyquist_MHz
    if frequency <= nyquist:
        return ()
    return (
        f"The largest field, {largest * 1e3:.4g} mT, precesses at {frequency:.4g} MHz, above the "
        f"{nyquist:.4g} MHz the time grid resolves; use more points or a shorter end time.",
    )


def _validate_lattice(lattice_vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    lattice = np.asarray(lattice_vectors, dtype=float)
    if (
        lattice.shape != (3, 3)
        or not np.all(np.isfinite(lattice))
        or abs(float(np.linalg.det(lattice))) < 1e-12
    ):
        raise PolarisationError("lattice_vectors must be three independent vectors")
    return lattice


def _strict_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    return float(value)  # type: ignore[arg-type]


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    number = float(value)  # type: ignore[arg-type]
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)


def _integer_in_range(value: object, name: str, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise PolarisationError(f"{name} must be an integer")
    if not minimum <= int(value) <= maximum:
        raise PolarisationError(f"{name} must be between {minimum} and {maximum}")


def _nonnegative_finite(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise PolarisationError(f"{name} must be finite and >= 0")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise PolarisationError(f"{name} must be finite and >= 0") from exc
    if not math.isfinite(number) or number < 0.0:
        raise PolarisationError(f"{name} must be finite and >= 0")
    return number


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise PolarisationError(f"{name} must be finite and > 0")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise PolarisationError(f"{name} must be finite and > 0") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise PolarisationError(f"{name} must be finite and > 0")
    return number


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise PolarisationError(f"{name} must have three finite components")
    return vector


def _nonzero_vector(values: Sequence[float], name: str) -> np.ndarray:
    vector = _finite_vector(values, name)
    if not np.any(vector != 0.0):
        raise PolarisationError(f"{name} must be non-zero")
    return vector
