"""Tests for polarisation simulations: settings, crystal orientation, traces and spectra."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mufinder.domain.models import Structure
from mufinder.science.dynamics import calculate_dynamic_polarisation
from mufinder.science.magnetic_fields import (
    MagneticFieldGroupMember,
    MagneticFieldOptions,
    MagneticFieldResult,
    calculate_commensurate_fields,
    calculate_incommensurate_field_distributions,
    group_commensurate_field_results,
)
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.science.nuclear_relaxation import calculate_nuclear_width_tensors
from mufinder.science.polarisation import (
    PolarisationCancelledError,
    PolarisationError,
    calculate_polarisation,
    calculate_spectrum,
)
from mufinder.science.polarisation_simulation import (
    ADAPTIVE_SPHERE_POINTS_STEPS,
    ADAPTIVE_SPHERE_POINTS_TOLERANCE,
    DEFAULT_DYNAMICS_METHOD,
    DEFAULT_PADDING_FACTOR,
    DEFAULT_SUBTRACT_BASELINE,
    DEFAULT_TIME_POINTS,
    GRAIN_ISOTROPY_WARNING,
    MAX_PADDING_FACTOR,
    MAX_TIME_POINTS,
    PolarisationSettings,
    PolarisationSimulation,
    automatic_time_points,
    crystal_rotation_from_beam,
    crystal_rotation_from_directions,
    dynamics_supported,
    grain_field_isotropy_warning,
    simulate_polarisation,
)
from tests.support.codata import MUON_GAMMA_RAD_S_T
from tests.support.field_results import field_result
from tests.support.magnetic_field_sites import cof2_antiferromagnet, cof2_host
from tests.support.mnsi import MNSI_MUON, mnsi_helix, mnsi_options, mnsi_structure
from tests.support.structures import fcc_cu_host

GAMMA = MUON_GAMMA_RAD_S_T * 1e-6  # rad μs⁻¹ T⁻¹
ZERO = (0.0, 0.0, 0.0)
CUBIC = np.eye(3) * 4.0


_field = field_result


# --- settings ---------------------------------------------------------------------------


def test_settings_round_trip_through_json() -> None:
    phenom = PolarisationSettings(
        geometry="transverse",
        applied_field_mT=20.0,
        polycrystalline=False,
        crystal_along_beam_uvw=(1.0, 1.0, 1.0),
        crystal_along_spin_uvw=(1.0, -1.0, 0.0),
        include_nuclear_fields=True,
        dynamics_model="phenomenological",
        lambda_z_per_us=0.1,
        sigma_per_us=0.3,
        end_time_us=8.0,
    )
    strong = PolarisationSettings(
        geometry="longitudinal",
        applied_field_mT=50.0,
        polycrystalline=True,
        dynamics_model="strong_collision",
        collision_rate_per_us=2.0,
        end_time_us=6.0,
    )

    for settings in (phenom, strong):
        restored, warnings = PolarisationSettings.from_json_with_warnings(
            json.loads(json.dumps(settings.to_json()))
        )
        assert restored == settings
        assert warnings == ()


def test_settings_missing_from_a_payload_take_their_defaults_and_ignore_retired_keys() -> None:
    defaults = PolarisationSettings()
    assert defaults.polycrystalline is True
    assert defaults.dynamics_model == "none"
    assert defaults.include_nuclear_fields is True
    assert defaults.applied_field_mT == 0.0
    assert defaults.end_time_us == 10.0
    assert PolarisationSettings.from_json({"end_time_us": 4.0}) == PolarisationSettings(
        end_time_us=4.0
    )
    # All 7 retired numerical/spectrum keys are ignored cleanly without errors or warnings.
    restored, warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "end_time_us": 12.0,
            "time_points": 4001,
            "sphere_points": 300,
            "dynamics_method": "fft",
            "subtract_baseline": False,
            "apodisation_sigma_us": 6.0,
            "apodisation_lambda_us": 10.0,
            "padding_factor": 8,
        }
    )
    assert restored == PolarisationSettings(end_time_us=12.0)
    assert warnings == ()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"geometry": "sideways"}, "geometry"),
        ({"dynamics_model": "hopping"}, "dynamics model"),
        ({"applied_field_mT": -1.0}, "applied_field_mT"),
        ({"applied_field_mT": float("nan")}, "applied_field_mT"),
        ({"geometry": "zero_field", "applied_field_mT": 10.0}, "zero-field geometry"),
        ({"crystal_along_beam_uvw": (0.0, float("nan"), 1.0)}, "crystal_along_beam_uvw"),
        ({"crystal_along_spin_uvw": (0.0, 0.0, 0.0)}, "crystal_along_spin_uvw"),
        ({"end_time_us": 0.0}, "end_time_us"),
        ({"sigma_per_us": -1.0}, "sigma_per_us"),
        ({"collision_rate_per_us": float("inf")}, "collision_rate_per_us"),
        ({"dynamics_model": "none", "sigma_per_us": 0.2}, "dynamics_model='none'"),
        ({"dynamics_model": "none", "lambda_z_per_us": 0.2}, "dynamics_model='none'"),
        ({"dynamics_model": "none", "collision_rate_per_us": 1.0}, "dynamics_model='none'"),
        (
            {"dynamics_model": "phenomenological", "collision_rate_per_us": 1.0},
            "dynamics_model='phenomenological'",
        ),
        (
            {"dynamics_model": "strong_collision", "sigma_per_us": 0.2},
            "dynamics_model='strong_collision'",
        ),
        (
            {"dynamics_model": "strong_collision", "lambda_z_per_us": 0.2},
            "dynamics_model='strong_collision'",
        ),
        (
            {"polycrystalline": False, "dynamics_model": "strong_collision"},
            "strong-collision dynamics",
        ),
        (
            {
                "geometry": "transverse",
                "applied_field_mT": 50.0,
                "polycrystalline": True,
                "dynamics_model": "strong_collision",
            },
            "strong-collision dynamics",
        ),
    ],
)
def test_invalid_settings_are_refused(changes: dict, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        PolarisationSettings(**changes)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"end_time_us": "long"}, "malformed"),
        ({"polycrystalline": "false"}, "polycrystalline"),
        ({"include_nuclear_fields": 1}, "include_nuclear_fields"),
        ({"applied_field_mT": True}, "applied_field_mT"),
        ({"geometry": "zero_field", "applied_field_mT": 25.0}, "zero-field"),
        ({"dynamics_model": "none", "sigma_per_us": 0.3}, "dynamics_model='none'"),
    ],
)
def test_malformed_or_conflicting_settings_payload_is_refused(payload: dict, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        PolarisationSettings.from_json(payload)


def test_legacy_json_maps_orientation_spin_detector_applied_field_nuclear_and_dynamics() -> None:
    # 1. Legacy ZF spin along (1, 1, 1) with cubic lattice maps cleanly without warning.
    zf_spin, warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": False,
            "polarisation_direction": [1.0, 1.0, 1.0],
            "detector_direction": None,
            "crystal_along_z_uvw": [0.0, 0.0, 1.0],
            "crystal_along_x_uvw": [1.0, 0.0, 0.0],
        },
        lattice_vectors=CUBIC,
    )
    assert zf_spin.polycrystalline is False
    assert zf_spin.include_nuclear_fields is False
    np.testing.assert_allclose(zf_spin.crystal_along_beam_uvw, (1.0, 1.0, 1.0), atol=1e-12)
    assert zf_spin.crystal_along_spin_uvw == (1.0, 0.0, 0.0)
    assert warnings == ()

    # 1a. Without lattice_vectors, cubic fallback maps (1, 1, 1) and warns only for single crystal
    #     (polycrystal ignores [uvw] along beam so emits no warning).
    zf_no_lat, no_lat_warnings = PolarisationSettings.from_json_with_warnings(
        {"geometry": "zero_field", "polarisation_direction": [1.0, 1.0, 1.0]}
    )
    # Legacy payload omitting polycrystalline and nuclear toggles preserves historical False defaults.
    assert zf_no_lat.polycrystalline is False
    assert zf_no_lat.include_nuclear_fields is False
    assert zf_no_lat.crystal_along_beam_uvw == (1.0, 1.0, 1.0)
    assert any("cubic cell" in warning.lower() for warning in no_lat_warnings)

    zf_powder_no_lat, powder_no_lat_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": True,
            "polarisation_direction": [1.0, 1.0, 1.0],
        }
    )
    assert zf_powder_no_lat.polycrystalline is True
    assert powder_no_lat_warnings == ()

    # 1b. Non-cubic orthorhombic cell (2, 4, 6) with legacy lab spin (1, 1, 0):
    #     beam_uvw @ lattice must be parallel to rot.T @ spin, preserving ZF P(t) exactly!
    ortho = np.diag([2.0, 4.0, 6.0])
    zf_ortho, ortho_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": False,
            "polarisation_direction": [1.0, 1.0, 0.0],
            "crystal_along_z_uvw": [0.0, 0.0, 1.0],
            "crystal_along_x_uvw": [1.0, 0.0, 0.0],
            "time_points": 201,
            "end_time_us": 2.0,
        },
        lattice_vectors=ortho,
    )
    assert ortho_warnings == ()
    beam_cart = np.asarray(zf_ortho.crystal_along_beam_uvw) @ ortho
    np.testing.assert_allclose(
        beam_cart / np.linalg.norm(beam_cart),
        np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        atol=1e-12,
    )
    site_ortho = _field((0.1, 0.0, 0.0))
    migrated_sim = simulate_polarisation(zf_ortho, [site_ortho], lattice_vectors=ortho)
    legacy_ref = calculate_polarisation(
        [site_ortho], migrated_sim.static.times_us, polarisation_direction=(1.0, 1.0, 0.0)
    )
    np.testing.assert_allclose(
        migrated_sim.static.polarisation, legacy_ref.polarisation, atol=1e-12
    )

    # 1c. Non-default crystal axes combined with non-default spin rotate into crystal frame.
    zf_rot, rot_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": False,
            "polarisation_direction": [1.0, 0.0, 0.0],
            "crystal_along_z_uvw": [1.0, 0.0, 0.0],
            "crystal_along_x_uvw": [0.0, 1.0, 0.0],
        },
        lattice_vectors=CUBIC,
    )
    assert rot_warnings == ()
    np.testing.assert_allclose(zf_rot.crystal_along_beam_uvw, (0.0, 1.0, 0.0), atol=1e-12)

    # 2. Legacy non-default detector records a load warning.
    _, det_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": False,
            "polarisation_direction": [0.0, 0.0, 1.0],
            "detector_direction": [1.0, 0.0, 0.0],
        }
    )
    assert len(det_warnings) == 1
    assert "detector" in det_warnings[0].lower()

    # 3. Legacy added_applied_field_T maps |v|*1e3 to applied_field_mT.
    lf_legacy, lf_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": True,
            "added_applied_field_T": [0.0, 0.0, 0.05],
        }
    )
    assert lf_legacy.applied_field_mT == pytest.approx(50.0)
    assert lf_warnings == ()

    # 3b. Legacy single-crystal added_applied_field_T misaligned with actual beam axis warns
    #     for cubic [100] + (0, 0, 0.1), non-cubic hosts, and whenever lattice_vectors is None
    #     (even for [001] + (0, 0, B), since [001] need not lie along Cartesian z in a monoclinic cell).
    for lattice_arg in (CUBIC, None):
        lf_mismatch, mismatch_warnings = PolarisationSettings.from_json_with_warnings(
            {
                "geometry": "longitudinal",
                "polycrystalline": False,
                "crystal_along_z_uvw": [1.0, 0.0, 0.0],
                "crystal_along_x_uvw": [0.0, 1.0, 0.0],
                "added_applied_field_T": [0.0, 0.0, 0.1],
            },
            lattice_vectors=lattice_arg,
        )
        assert lf_mismatch.applied_field_mT == pytest.approx(100.0)
        assert any("beam" in warning.lower() for warning in mismatch_warnings)

    _, no_lattice_z_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [0.0, 0.0, 1.0],
            "crystal_along_x_uvw": [1.0, 0.0, 0.0],
            "added_applied_field_T": [0.0, 0.0, 0.05],
        },
        lattice_vectors=None,
    )
    assert any("beam" in warning.lower() for warning in no_lattice_z_warnings)

    _, cubic_z_aligned_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [0.0, 0.0, 1.0],
            "crystal_along_x_uvw": [1.0, 0.0, 0.0],
            "added_applied_field_T": [0.0, 0.0, 0.05],
        },
        lattice_vectors=CUBIC,
    )
    assert cubic_z_aligned_warnings == ()

    monoclinic = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 0.0, 4.0]]
    _, mono_z_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [0.0, 0.0, 1.0],
            "crystal_along_x_uvw": [1.0, 0.0, 0.0],
            "added_applied_field_T": [0.0, 0.0, 0.05],
        },
        lattice_vectors=monoclinic,
    )
    assert any("beam" in warning.lower() for warning in mono_z_warnings)

    _, ortho_aligned_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [1.0, 1.0, 0.0],
            "crystal_along_x_uvw": [0.0, 0.0, 1.0],
            "added_applied_field_T": [0.02, 0.04, 0.0],  # parallel to [1,1,0] @ diag(2,4,6)
        },
        lattice_vectors=ortho,
    )
    assert ortho_aligned_warnings == ()

    _, ortho_misaligned_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [1.0, 1.0, 0.0],
            "crystal_along_x_uvw": [0.0, 0.0, 1.0],
            "added_applied_field_T": [0.05, 0.05, 0.0],  # NOT parallel to (2, 4, 0)
        },
        lattice_vectors=ortho,
    )
    assert any("beam" in warning.lower() for warning in ortho_misaligned_warnings)

    # 3b-ii. Legacy LF/TF payload without added_applied_field_T recovers trace applied_field_T.
    lf_fallback, lf_fb_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "longitudinal",
            "polycrystalline": False,
            "crystal_along_z_uvw": [1.0, 0.0, 0.0],
            "crystal_along_x_uvw": [0.0, 1.0, 0.0],
            "added_applied_field_T": [0.0, 0.0, 0.0],
        },
        lattice_vectors=CUBIC,
        fallback_applied_field_T=(0.0, 0.0, 0.05),
    )
    assert lf_fallback.applied_field_mT == pytest.approx(50.0)
    assert any("beam" in warning.lower() for warning in lf_fb_warnings)

    tf_fallback_powder, tf_fb_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "transverse",
            "polycrystalline": True,
        },
        fallback_applied_field_T=(0.0, 0.05, 0.0),
    )
    assert tf_fallback_powder.applied_field_mT == pytest.approx(50.0)
    assert tf_fb_warnings == ()

    # 3c. Legacy unused added_applied_field_T in ZF is cleared with a note.
    zf_cleared, zf_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "added_applied_field_T": [0.0, 0.0, 0.02],
        }
    )
    assert zf_cleared.applied_field_mT == 0.0
    assert len(zf_warnings) == 1

    # 4. Legacy sigma_from_nuclear_widths maps to include_nuclear_fields and clears stale sigma.
    nuc_legacy, nuc_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": True,
            "sigma_from_nuclear_widths": True,
            "sigma_per_us": 0.5,
        }
    )
    assert nuc_legacy.include_nuclear_fields is True
    assert nuc_legacy.dynamics_model == "none"
    assert nuc_legacy.sigma_per_us == 0.0
    assert nuc_warnings == ()

    nuc_legacy_off, nuc_off_warnings = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": True,
            "added_applied_field_T": [0.0, 0.0, 0.0],
        }
    )
    assert nuc_legacy_off.include_nuclear_fields is False
    assert nuc_off_warnings == ()

    # 5. Legacy dynamics inference: phenomenological, strong_collision, mixed, and inactive.
    phenom, p_warn = PolarisationSettings.from_json_with_warnings(
        {"geometry": "zero_field", "sigma_per_us": 0.4, "lambda_z_per_us": 0.1}
    )
    assert phenom.dynamics_model == "phenomenological"
    assert phenom.sigma_per_us == pytest.approx(0.4)
    assert phenom.lambda_z_per_us == pytest.approx(0.1)
    assert p_warn == ()

    mixed, m_warn = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": True,
            "collision_rate_per_us": 2.0,
            "sigma_per_us": 0.3,
            "lambda_z_per_us": 0.1,
        }
    )
    assert mixed.dynamics_model == "strong_collision"
    assert mixed.collision_rate_per_us == pytest.approx(2.0)
    assert mixed.sigma_per_us == 0.0
    assert mixed.lambda_z_per_us == 0.0
    assert len(m_warn) == 1

    inactive, i_warn = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": False,
            "collision_rate_per_us": 2.0,
        }
    )
    assert inactive.dynamics_model == "none"
    assert inactive.collision_rate_per_us == 0.0
    assert len(i_warn) == 1

    # 5b. Legacy ZF powder with perpendicular detector had inactive collision rate: keep it off!
    inactive_det, idet_warn = PolarisationSettings.from_json_with_warnings(
        {
            "geometry": "zero_field",
            "polycrystalline": True,
            "polarisation_direction": [0.0, 0.0, 1.0],
            "detector_direction": [1.0, 0.0, 0.0],
            "collision_rate_per_us": 2.0,
            "sigma_per_us": 0.3,
        }
    )
    assert inactive_det.dynamics_model == "phenomenological"
    assert inactive_det.collision_rate_per_us == 0.0
    assert inactive_det.sigma_per_us == pytest.approx(0.3)
    assert any("detector" in w.lower() for w in idet_warn)
    assert any("inactive strong-collision" in w.lower() for w in idet_warn)


# --- crystal orientation ----------------------------------------------------------------


def test_default_orientation_of_a_cubic_cell_is_the_identity() -> None:
    np.testing.assert_allclose(
        crystal_rotation_from_directions(CUBIC, (0, 0, 1), (1, 0, 0)), np.eye(3), atol=1e-12
    )
    np.testing.assert_allclose(
        crystal_rotation_from_beam(CUBIC, (0, 0, 1), None), np.eye(3), atol=1e-12
    )


def test_crystal_rotation_from_beam_auto_selects_perpendicular_axis_for_100() -> None:
    rotation = crystal_rotation_from_beam(CUBIC, (1, 0, 0), None)

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(rotation @ np.array([1.0, 0.0, 0.0]), (0.0, 0.0, 1.0), atol=1e-12)


def test_orientation_puts_the_lattice_directions_on_the_laboratory_axes() -> None:
    hexagonal = np.array([[3.0, 0.0, 0.0], [-1.5, 3.0 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 5.0]])
    rotation = crystal_rotation_from_directions(hexagonal, (1, 0, 0), (1, 2, 0))

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    a_axis = hexagonal[0] / np.linalg.norm(hexagonal[0])
    np.testing.assert_allclose(rotation @ a_axis, (0.0, 0.0, 1.0), atol=1e-12)
    # [120] is perpendicular to a in the hexagonal cell, so it lies exactly along lab x.
    b_star = np.array([1, 2, 0]) @ hexagonal
    np.testing.assert_allclose(rotation @ (b_star / np.linalg.norm(b_star)), (1, 0, 0), atol=1e-12)


def test_parallel_orientation_directions_are_refused() -> None:
    with pytest.raises(PolarisationError, match="parallel"):
        crystal_rotation_from_directions(CUBIC, (1, 1, 0), (2, 2, 0))
    with pytest.raises(PolarisationError, match="parallel"):
        crystal_rotation_from_beam(CUBIC, (1, 0, 0), (1, 0, 0))


# --- simulations ------------------------------------------------------------------------


def test_zero_field_simulation_matches_the_polarisation_function() -> None:
    sites = [_field((0.0, 0.0, 0.01), label="a"), _field((0.02, 0.0, 0.0), label="b")]
    settings = PolarisationSettings(
        polycrystalline=False,
        include_nuclear_fields=False,
        dynamics_model="phenomenological",
        lambda_z_per_us=0.2,
        end_time_us=5.0,
    )

    simulation = simulate_polarisation(
        settings, sites, lattice_vectors=CUBIC, site_weights=(1.0, 3.0)
    )

    expected = calculate_polarisation(
        sites, simulation.static.times_us, lambda_z=0.2, site_weights=(1.0, 3.0)
    )
    np.testing.assert_allclose(simulation.static.polarisation, expected.polarisation)
    assert simulation.dynamic is None
    np.testing.assert_allclose(simulation.shown_polarisation, expected.polarisation)
    assert simulation.warnings == ()


def test_crystal_orientation_rotates_the_fields_into_the_laboratory_without_spin_clash() -> None:
    # A field along crystal [100] with [100] along the beam does not depolarise;
    # default crystal_along_spin_uvw=(1, 0, 0) must not clash in ZF or LF.
    settings = PolarisationSettings(
        polycrystalline=False,
        include_nuclear_fields=False,
        crystal_along_beam_uvw=(1, 0, 0),
        crystal_along_spin_uvw=(1, 0, 0),
    )

    simulation = simulate_polarisation(settings, [_field((0.05, 0, 0))], lattice_vectors=CUBIC)

    np.testing.assert_allclose(simulation.static.polarisation, 1.0, atol=1e-9)


def test_lf_single_crystal_orientation_genuinely_rotates_crystal_relative_to_beam() -> None:
    site = _field((0.0, 0.0, 0.25))
    along_c = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(0.0, 0.0, 1.0),
            end_time_us=5.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )
    along_111 = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(1.0, 1.0, 1.0),
            end_time_us=5.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )
    along_a = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(1.0, 0.0, 0.0),
            end_time_us=5.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )

    np.testing.assert_allclose(along_c.static.polarisation, 1.0, atol=1e-9)
    assert np.max(np.abs(along_111.static.polarisation - along_c.static.polarisation)) > 0.5
    # With [100] along beam, B_tot = (0.1, 0, 0.25), spin along [100]: cos^2(theta) = 0.01 / 0.0725.
    times = along_a.static.times_us
    b_tot = np.hypot(0.1, 0.25)
    cos2 = 0.1**2 / b_tot**2
    expected_a = cos2 + (1.0 - cos2) * np.cos(GAMMA * b_tot * times)
    np.testing.assert_allclose(along_a.static.polarisation, expected_a, atol=1e-5)
    assert along_a.static.polarisation_direction == (0.0, 0.0, 1.0)
    assert along_a.static.detector_direction == (0.0, 0.0, 1.0)


def test_tf_single_crystal_uses_lab_x_spin_and_responds_to_along_spin_uvw() -> None:
    site = _field((0.2, 0.0, 0.0))
    spin_100 = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(0.0, 0.0, 1.0),
            crystal_along_spin_uvw=(1.0, 0.0, 0.0),
            end_time_us=4.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )
    spin_010 = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(0.0, 0.0, 1.0),
            crystal_along_spin_uvw=(0.0, 1.0, 0.0),
            end_time_us=4.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )
    # Even with crystal [100] along beam, the lab spin stays strictly lab x = (1, 0, 0).
    beam_100 = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=100.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(1.0, 0.0, 0.0),
            crystal_along_spin_uvw=(0.0, 1.0, 0.0),
            end_time_us=4.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )

    times = spin_100.static.times_us
    b_tot = np.hypot(0.2, 0.1)
    np.testing.assert_allclose(
        spin_100.static.polarisation, 0.8 + 0.2 * np.cos(GAMMA * b_tot * times), atol=1e-5
    )
    np.testing.assert_allclose(
        spin_010.static.polarisation, np.cos(GAMMA * b_tot * times), atol=1e-5
    )
    np.testing.assert_allclose(beam_100.static.polarisation, np.cos(GAMMA * 0.3 * times), atol=1e-5)
    for sim in (spin_100, spin_010, beam_100):
        assert sim.static.polarisation_direction == (1.0, 0.0, 0.0)
        assert sim.static.detector_direction == (1.0, 0.0, 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["zero_field", "longitudinal", "transverse"])
def test_polycrystal_ignores_crystal_orientation_axes(geometry: str) -> None:
    site = _field((0.05, 0.02, 0.12))
    field_mT = 0.0 if geometry == "zero_field" else 50.0
    default_orient = simulate_polarisation(
        PolarisationSettings(
            geometry=geometry,
            applied_field_mT=field_mT,
            polycrystalline=True,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(0.0, 0.0, 1.0),
            crystal_along_spin_uvw=(1.0, 0.0, 0.0),
            end_time_us=2.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )
    # Even parallel crystal_along_beam_uvw and crystal_along_spin_uvw are ignored for a powder.
    parallel_orient = simulate_polarisation(
        PolarisationSettings(
            geometry=geometry,
            applied_field_mT=field_mT,
            polycrystalline=True,
            include_nuclear_fields=False,
            crystal_along_beam_uvw=(1.0, 1.0, 1.0),
            crystal_along_spin_uvw=(1.0, 1.0, 1.0),
            end_time_us=2.0,
        ),
        [site],
        lattice_vectors=CUBIC,
    )

    np.testing.assert_allclose(
        default_orient.static.polarisation, parallel_orient.static.polarisation, atol=1e-14
    )


@pytest.mark.slow
def test_scalar_applied_field_matches_legacy_stored_applied_field() -> None:
    internal = _field((0.03, 0.01, 0.08))
    legacy = _field((0.03, 0.01, 0.13), applied=(0.0, 0.0, 0.05))
    for poly in (False, True):
        from_scalar = simulate_polarisation(
            PolarisationSettings(
                geometry="longitudinal",
                applied_field_mT=50.0,
                polycrystalline=poly,
                include_nuclear_fields=False,
                end_time_us=4.0,
            ),
            [internal],
            lattice_vectors=CUBIC,
        )
        from_legacy = simulate_polarisation(
            PolarisationSettings(
                geometry="longitudinal",
                applied_field_mT=0.0,
                polycrystalline=poly,
                include_nuclear_fields=False,
                end_time_us=4.0,
            ),
            [legacy],
            lattice_vectors=CUBIC,
        )
        np.testing.assert_allclose(
            from_scalar.static.polarisation, from_legacy.static.polarisation, atol=1e-14
        )


def test_one_internal_result_serves_a_field_scan_and_overrides_legacy_without_double_applying() -> (
    None
):
    internal = _field((0.0, 0.0, 0.0))
    legacy = _field((0.0, 0.0, 0.05), applied=(0.0, 0.0, 0.05))
    for field_mT in (10.0, 50.0, 100.0):
        sim = simulate_polarisation(
            PolarisationSettings(
                geometry="transverse",
                applied_field_mT=field_mT,
                polycrystalline=False,
                include_nuclear_fields=False,
                end_time_us=2.0,
            ),
            [internal],
            lattice_vectors=CUBIC,
        )
        override = simulate_polarisation(
            PolarisationSettings(
                geometry="transverse",
                applied_field_mT=field_mT,
                polycrystalline=False,
                include_nuclear_fields=False,
                end_time_us=2.0,
            ),
            [legacy],
            lattice_vectors=CUBIC,
        )
        expected = np.cos(GAMMA * (field_mT * 1e-3) * sim.static.times_us)
        np.testing.assert_allclose(sim.static.polarisation, expected, atol=1e-5)
        np.testing.assert_allclose(override.static.polarisation, expected, atol=1e-5)
        assert override.static.applied_field_T == pytest.approx((0.0, 0.0, field_mT * 1e-3))

    # Zero-field simulation strips legacy stored applied field and simulates the internal field only.
    zf_from_legacy = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=False,
            include_nuclear_fields=False,
        ),
        [_field((0.02, 0.0, 0.05), applied=(0.0, 0.0, 0.05))],
        lattice_vectors=CUBIC,
    )
    zf_expected = np.cos(GAMMA * 0.02 * zf_from_legacy.static.times_us)
    np.testing.assert_allclose(zf_from_legacy.static.polarisation, zf_expected, atol=1e-6)


@pytest.mark.parametrize(
    ("settings", "sites", "message"),
    [
        (PolarisationSettings(), [], "at least one"),
        (
            PolarisationSettings(geometry="longitudinal", include_nuclear_fields=False),
            [_field((0, 0, 0.02))],
            "applied field",
        ),
        (
            PolarisationSettings(geometry="longitudinal", include_nuclear_fields=False),
            [
                _field((0, 0, 0.02), applied=(0, 0, 0.01)),
                _field((0, 0, 0.02), applied=(0, 0, 0.02)),
            ],
            "different applied fields",
        ),
        (
            PolarisationSettings(geometry="longitudinal", include_nuclear_fields=False),
            [
                MagneticFieldResult(
                    "grouped",
                    (0.1, 0.0, 0.0),
                    (0.0, 0.0, 0.02),
                    ZERO,
                    ZERO,
                    ZERO,
                    applied=(0.0, 0.0, 0.05),
                    multiplicity=2,
                    members=(
                        MagneticFieldGroupMember(
                            "m1",
                            (0.1, 0.0, 0.0),
                            (0.0, 0.0, 0.02),
                            ZERO,
                            ZERO,
                            ZERO,
                            applied=(0.0, 0.0, 0.05),
                        ),
                        MagneticFieldGroupMember(
                            "m2",
                            (0.2, 0.0, 0.0),
                            (0.0, 0.0, 0.02),
                            ZERO,
                            ZERO,
                            ZERO,
                            applied=(0.0, 0.0, 0.02),
                        ),
                    ),
                )
            ],
            "different applied fields",
        ),
        (PolarisationSettings(include_nuclear_fields=True), [_field((0, 0, 0.02))], "width"),
    ],
)
def test_simulations_refuse_inconsistent_inputs(settings, sites, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        simulate_polarisation(settings, sites, lattice_vectors=CUBIC)


def test_nuclear_fields_compose_with_phenomenological_and_strong_collision_models() -> None:
    from mufinder.domain.constants import MUON_GAMMA_RAD_US_T
    from mufinder.science.relaxation_functions import (
        static_gaussian_kubo_toyabe,
        static_gaussian_kubo_toyabe_lf,
    )

    host = Structure(
        label="H",
        lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        species=["H"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    tensors = calculate_nuclear_width_tensors(host, (0.3, 0.4, 0.2))
    sigma_tf_sq = tensors.tf_sigma_squared((0.0, 0.0, 1.0))

    # 1. TF: exact secular Van Vleck broadening (< 1e-10) + quadrature with phenomenological σ.
    tf_nuc = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=20.0,
            polycrystalline=False,
            include_nuclear_fields=True,
            dynamics_model="none",
            end_time_us=5.0,
        ),
        [_field(ZERO)],
        lattice_vectors=host.lattice_vectors,
        nuclear_width_tensors=[tensors],
    )
    times = tf_nuc.static.times_us
    expected_tf = np.cos(MUON_GAMMA_RAD_US_T * 0.02 * times) * np.exp(-0.5 * sigma_tf_sq * times**2)
    np.testing.assert_allclose(tf_nuc.static.polarisation, expected_tf, rtol=0.0, atol=1e-10)

    tf_comb = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=20.0,
            polycrystalline=False,
            include_nuclear_fields=True,
            dynamics_model="phenomenological",
            sigma_per_us=0.4,
            end_time_us=5.0,
        ),
        [_field(ZERO)],
        lattice_vectors=host.lattice_vectors,
        nuclear_width_tensors=[tensors],
    )
    expected_tf_comb = np.cos(MUON_GAMMA_RAD_US_T * 0.02 * times) * np.exp(
        -0.5 * (sigma_tf_sq + 0.4**2) * times**2
    )
    np.testing.assert_allclose(tf_comb.static.polarisation, expected_tf_comb, rtol=0.0, atol=1e-10)

    # 2. ZF/LF + phenomenological damping (λ_z and σ) composes cleanly with nuclear convolution.
    cu = fcc_cu_host()
    t_cu = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    delta_cu = float(np.sqrt(t_cu.zf_polycrystal_sigma_squared))
    zf_phenom = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=True,
            dynamics_model="phenomenological",
            lambda_z_per_us=0.15,
            sigma_per_us=0.25,
            end_time_us=10.0,
        ),
        [_field(ZERO, position=(0.5, 0.5, 0.5))],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    t10 = zf_phenom.static.times_us
    # For isotropic ZF KT, non-oscillating 1/3 damps by exp(-lambda_z t) and oscillating 2/3 by exp(-sigma^2 t^2 / 2).
    x2 = (delta_cu * t10) ** 2
    expected_zf_phenom = (1.0 / 3.0) * np.exp(-0.15 * t10) + (2.0 / 3.0) * (1.0 - x2) * np.exp(
        -0.5 * (delta_cu**2 + 0.25**2) * t10**2
    )
    np.testing.assert_allclose(zf_phenom.static.polarisation, expected_zf_phenom, atol=2e-3)

    # 3. ZF and LF + strong_collision at B_int = 0 reproduces dynamic Gaussian Kubo-Toyabe.
    dyn_zf = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=10.0,
        ),
        [_field(ZERO, position=(0.5, 0.5, 0.5))],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    ref_dyn_zf = calculate_dynamic_polarisation(
        static_gaussian_kubo_toyabe(t10, delta_cu), t10, 0.5
    ).polarisation
    assert dyn_zf.dynamic is not None
    assert np.max(np.abs(dyn_zf.dynamic.polarisation - ref_dyn_zf)) < 2e-3

    dyn_lf = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=3.0,
            polycrystalline=True,
            include_nuclear_fields=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=10.0,
        ),
        [_field(ZERO, position=(0.5, 0.5, 0.5))],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    ref_dyn_lf = calculate_dynamic_polarisation(
        static_gaussian_kubo_toyabe_lf(t10, delta_cu, 3e-3), t10, 0.5
    ).polarisation
    assert dyn_lf.dynamic is not None
    assert np.max(np.abs(dyn_lf.dynamic.polarisation - ref_dyn_lf)) < 2e-3


def test_dynamics_act_on_the_weighted_average() -> None:
    sites = [_field((0.0, 0.0, 0.01), label="a"), _field((0.01, 0.0, 0.0), label="b")]
    settings = PolarisationSettings(
        end_time_us=4.0,
        include_nuclear_fields=False,
        dynamics_model="strong_collision",
        collision_rate_per_us=1.5,
        polycrystalline=True,
    )

    simulation = simulate_polarisation(settings, sites, lattice_vectors=CUBIC)

    expected = calculate_dynamic_polarisation(
        simulation.static.polarisation, simulation.static.times_us, 1.5
    )
    assert simulation.dynamic is not None
    assert simulation.dynamic.method == DEFAULT_DYNAMICS_METHOD
    np.testing.assert_allclose(simulation.dynamic.polarisation, expected.polarisation)
    np.testing.assert_allclose(simulation.shown_polarisation, expected.polarisation)


def test_automatic_time_points_scales_with_field_and_warns_only_above_max_time_points() -> None:
    from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T, MUON_GAMMA_RAD_US_T
    from mufinder.science.nuclear_relaxation import NuclearWidthTensors

    # 1. Zero field returns DEFAULT_TIME_POINTS.
    assert automatic_time_points([_field(ZERO)], 10.0) == DEFAULT_TIME_POINTS

    # 2. bcc Fe-scale field (2.5766 T) over 10 μs picks > 2× Nyquist with zero aliasing warnings.
    fe_site = _field((0.0, 0.0, 2.5766))
    expected_n = int(np.ceil(2.5 * 2.5766 * MUON_GAMMA_OVER_2PI_MHZ_T * 10.0)) + 1
    assert automatic_time_points([fe_site], 10.0) == expected_n
    assert expected_n > 2 * 2.5766 * MUON_GAMMA_OVER_2PI_MHZ_T * 10.0

    fe_sim = simulate_polarisation(
        PolarisationSettings(end_time_us=10.0, include_nuclear_fields=False),
        [fe_site],
        lattice_vectors=CUBIC,
    )
    assert fe_sim.time_points == expected_n
    assert fe_sim.static.parameters["time_points"] == expected_n
    assert fe_sim.warnings == ()

    # 3. Zero-electronic-field spinful host uses 4.5 * sqrt(lambda_max(Σ_ZF)) / γ_μ in ZF/LF,
    #    never aliasing, while TF uses secular damping so stays at DEFAULT_TIME_POINTS.
    huge_sigma = 600.0  # μs⁻¹ -> B_nuc bound ≈ 3.17 T -> f_max ≈ 430 MHz
    huge_tensor = NuclearWidthTensors(
        site_label="huge",
        muon_position=(0.0, 0.0, 0.0),
        isotropic=0.0,
        quadratic=np.zeros((3, 3)),
        quartic=np.zeros((3, 3, 3, 3)),
        zf_isotropic=huge_sigma**2,
        zf_quadratic=np.zeros((3, 3)),
        include_quadrupolar=False,
        convergence_radius_a=20.0,
        n_nuclei_summed=1,
    )
    zf_nuc_pts = automatic_time_points(
        [_field(ZERO)],
        10.0,
        geometry="zero_field",
        include_nuclear_fields=True,
        nuclear_width_tensors=[huge_tensor],
    )
    expected_nuc_b = 4.5 * huge_sigma / MUON_GAMMA_RAD_US_T
    expected_nuc_pts = int(np.ceil(2.5 * expected_nuc_b * MUON_GAMMA_OVER_2PI_MHZ_T * 10.0)) + 1
    assert zf_nuc_pts == expected_nuc_pts
    assert zf_nuc_pts > DEFAULT_TIME_POINTS

    tf_nuc_pts = automatic_time_points(
        [_field(ZERO)],
        10.0,
        applied_field_T=0.01,
        geometry="transverse",
        include_nuclear_fields=True,
        nuclear_width_tensors=[huge_tensor],
    )
    assert tf_nuc_pts == DEFAULT_TIME_POINTS

    # 4. Very high field caps at MAX_TIME_POINTS and emits an aliasing warning ONLY there.
    huge_field_site = _field((0.0, 0.0, 30.0))  # ~4066 MHz > 3277 MHz Nyquist at 65536 pts / 10 μs
    assert automatic_time_points([huge_field_site], 10.0) == MAX_TIME_POINTS
    aliased = simulate_polarisation(
        PolarisationSettings(end_time_us=10.0, include_nuclear_fields=False),
        [huge_field_site],
        lattice_vectors=CUBIC,
    )
    assert aliased.time_points == MAX_TIME_POINTS
    assert len(aliased.warnings) == 1
    assert "MHz" in aliased.warnings[0]
    assert str(MAX_TIME_POINTS) in aliased.warnings[0]

    # 5. Missing or mismatched nuclear_width_tensors when include_nuclear_fields=True (ZF/LF/TF)
    #    raises PolarisationError rather than silently dropping the nuclear bound or damping rate.
    for geom in ("zero_field", "longitudinal", "transverse"):
        with pytest.raises(PolarisationError, match="nuclear_width_tensors"):
            automatic_time_points(
                [_field(ZERO)],
                10.0,
                applied_field_T=0.01 if geom != "zero_field" else 0.0,
                geometry=geom,
                include_nuclear_fields=True,
                nuclear_width_tensors=None,
            )
    with pytest.raises(PolarisationError, match="nuclear_width_tensors"):
        automatic_time_points(
            [_field(ZERO), _field(ZERO)],
            10.0,
            geometry="longitudinal",
            include_nuclear_fields=True,
            nuclear_width_tensors=[huge_tensor],
        )

    # 6. Legacy field result carrying stored applied field accepts applied_field_T overrides cleanly.
    legacy_applied = _field(
        (0.0, 0.0, 0.1), applied=(0.0, 0.0, 0.1)
    )  # internal = 0, stored = 0.1 T
    assert automatic_time_points([legacy_applied], 10.0, applied_field_T=0.0) == DEFAULT_TIME_POINTS
    expected_override_pts = int(np.ceil(2.5 * 2.0 * MUON_GAMMA_OVER_2PI_MHZ_T * 10.0)) + 1
    assert (
        automatic_time_points([legacy_applied], 10.0, applied_field_T=2.0) == expected_override_pts
    )
    assert (
        automatic_time_points(
            [legacy_applied],
            10.0,
            applied_field_T=(0.0, 0.0, 2.0),
            polycrystalline=False,
        )
        == expected_override_pts
    )

    # 7. TF nuclear secular damping resolves σ_TF as a decay rate (not a precession field)
    #    and warns when MAX_TIME_POINTS caps it.
    tf_sigma_2 = NuclearWidthTensors(
        site_label="tf2",
        muon_position=(0.0, 0.0, 0.0),
        isotropic=4.0,  # σ_TF = 2.0 μs⁻¹
        quadratic=np.zeros((3, 3)),
        quartic=np.zeros((3, 3, 3, 3)),
        zf_isotropic=0.0,
        zf_quadratic=np.zeros((3, 3)),
        include_quadrupolar=False,
        convergence_radius_a=20.0,
        n_nuclei_summed=1,
    )
    tf_sigma_10 = NuclearWidthTensors(
        site_label="tf10",
        muon_position=(0.0, 0.0, 0.0),
        isotropic=100.0,  # σ_TF = 10.0 μs⁻¹
        quadratic=np.zeros((3, 3)),
        quartic=np.zeros((3, 3, 3, 3)),
        zf_isotropic=0.0,
        zf_quadratic=np.zeros((3, 3)),
        include_quadrupolar=False,
        convergence_radius_a=20.0,
        n_nuclei_summed=1,
    )
    # 1 mT TF over 1000 μs: precession needs only 340 pts, but σ_TF = 2 μs⁻¹ needs 20,001 pts.
    assert (
        automatic_time_points(
            [_field(ZERO)],
            1000.0,
            applied_field_T=0.001,
            polycrystalline=True,
            geometry="transverse",
            include_nuclear_fields=True,
            nuclear_width_tensors=[tf_sigma_2],
        )
        == 20_001
    )
    # σ_TF = 10 μs⁻¹ over 1000 μs needs 100,001 pts -> caps at MAX_TIME_POINTS and warns.
    assert (
        automatic_time_points(
            [_field(ZERO)],
            1000.0,
            applied_field_T=0.001,
            polycrystalline=False,
            geometry="transverse",
            include_nuclear_fields=True,
            nuclear_width_tensors=[tf_sigma_10],
        )
        == MAX_TIME_POINTS
    )
    tf_capped_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=1.0,
            polycrystalline=False,
            include_nuclear_fields=True,
            end_time_us=1000.0,
        ),
        [_field(ZERO)],
        lattice_vectors=CUBIC,
        nuclear_width_tensors=[tf_sigma_10],
    )
    assert tf_capped_sim.time_points == MAX_TIME_POINTS
    assert any("transverse-field nuclear damping rate" in w.lower() for w in tf_capped_sim.warnings)
    assert not any("MHz" in w for w in tf_capped_sim.warnings)


def test_automatic_time_points_resolves_fast_relaxation_and_warns_at_cap() -> None:
    low_field = _field((0.0, 0.0, 0.01))  # 10 mT -> 1.355 MHz, well under DEFAULT_TIME_POINTS

    # 1. Fast strong-collision rate (nu = 50 us^-1 over 10 us) -> 10 steps/collision = 5001 points.
    assert (
        automatic_time_points(
            [low_field],
            10.0,
            dynamics_model="strong_collision",
            collision_rate_per_us=50.0,
        )
        == 5001
    )
    sim_fast_sc = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=50.0,
            end_time_us=10.0,
        ),
        [low_field],
        lattice_vectors=CUBIC,
    )
    assert sim_fast_sc.time_points == 5001
    assert not any("collision rate" in w for w in sim_fast_sc.warnings)

    # 2. Very fast strong-collision rate (nu = 1000 us^-1 over 10 us) caps at MAX_TIME_POINTS
    #    and emits a rate-resolution warning (use short end_time_us=10 for direct helper, and
    #    simulate with nu=1000 over 10 us verifying the warning and grid cap).
    assert (
        automatic_time_points(
            [low_field],
            10.0,
            dynamics_model="strong_collision",
            collision_rate_per_us=1000.0,
        )
        == MAX_TIME_POINTS
    )
    # Fast phenomenological lambda_z and sigma scale the grid and warn when capped.
    assert (
        automatic_time_points(
            [low_field],
            10.0,
            dynamics_model="phenomenological",
            lambda_z_per_us=500.0,
        )
        == 50_001
    )
    assert (
        automatic_time_points(
            [low_field],
            10.0,
            dynamics_model="phenomenological",
            sigma_per_us=500.0,
        )
        == 50_001
    )
    sim_capped_phenom = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="phenomenological",
            lambda_z_per_us=1000.0,
            end_time_us=10.0,
        ),
        [low_field],
        lattice_vectors=CUBIC,
    )
    assert sim_capped_phenom.time_points == MAX_TIME_POINTS
    assert any("relaxation rate" in w.lower() for w in sim_capped_phenom.warnings)

    # Verify strong-collision rate warning at the cap (short end_time=100 with nu=100 -> 100001 > 65536
    # or fast exact recursion via small monkeypatched MAX_TIME_POINTS check + unpatched nu=1000).
    sim_fast_sc_short = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=1000.0,
            end_time_us=0.5,
        ),
        [low_field],
        lattice_vectors=CUBIC,
    )
    # 10 * 1000 * 0.5 + 1 = 5001 points -> well resolved (nu * dt = 0.1), no rate warning.
    assert sim_fast_sc_short.time_points == 5001
    assert not any("collision rate" in w.lower() for w in sim_fast_sc_short.warnings)


def test_automatic_time_points_strong_collision_warns_when_capped(monkeypatch) -> None:
    from mufinder.science import polarisation_simulation as ps_mod

    low_field = _field((0.0, 0.0, 0.01))
    # Cap at 4096 in test so the exact recursion stays fast while exercising the real cap path.
    monkeypatch.setattr(ps_mod, "MAX_TIME_POINTS", 4096)
    sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=1000.0,
            end_time_us=1.0,
        ),
        [low_field],
        lattice_vectors=CUBIC,
    )
    assert sim.time_points == 4096
    assert any("strong-collision rate" in w.lower() for w in sim.warnings)


def test_automatic_time_points_expands_grouped_distribution_members() -> None:
    from mufinder.science.magnetic_fields import (
        MagneticFieldDistributionResult,
        group_incommensurate_field_distributions,
    )

    # Representative cancels +1.5 T applied field (internal = -1.5 T -> |B_tot| = 0),
    # while symmetry-equivalent member adds to it (internal = +1.5 T -> |B_tot| = 3.0 T).
    d_cancel = MagneticFieldDistributionResult(
        "d_cancel",
        (0.1, 0.0, 0.0),
        np.tile(np.asarray([[0.0, 0.0, -1.5]]), (8, 1)),
        np.asarray([1.5]),
        np.asarray([8.0]),
    )
    d_add = MagneticFieldDistributionResult(
        "d_add",
        (0.2, 0.0, 0.0),
        np.tile(np.asarray([[0.0, 0.0, 1.5]]), (8, 1)),
        np.asarray([1.5]),
        np.asarray([8.0]),
    )
    (grouped,) = group_incommensurate_field_distributions([d_cancel, d_add])
    assert len(grouped.members) == 2

    pts_grouped = automatic_time_points(
        [grouped],
        10.0,
        applied_field_T=(0.0, 0.0, 1.5),
        polycrystalline=False,
        geometry="longitudinal",
    )
    pts_expanded = automatic_time_points(
        [d_cancel, d_add],
        10.0,
        applied_field_T=(0.0, 0.0, 1.5),
        polycrystalline=False,
        geometry="longitudinal",
    )
    assert pts_grouped == pts_expanded
    assert pts_grouped > DEFAULT_TIME_POINTS
    sim = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=1500.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        [grouped],
        lattice_vectors=CUBIC,
    )
    assert sim.time_points == pts_grouped
    assert sim.warnings == ()


def test_default_10us_bcc_fe_has_zero_aliasing_warnings(real_muesr) -> None:
    from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T

    fe = Structure(
        label="Fe",
        lattice_vectors=[[2.868, 0.0, 0.0], [0.0, 2.868, 0.0], [0.0, 0.0, 2.868]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    fe_model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="FM", selector=AtomSelector.all(), q_coeff=(0, 0, 0), moment=(0, 0, 2.2)
            ),
        )
    )
    sites = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)]
    fields = calculate_commensurate_fields(
        fe, fe_model, sites, options=MagneticFieldOptions(find_equivalent_sites=False)
    )
    widths = [calculate_nuclear_width_tensors(fe, site) for site in sites]

    sim = simulate_polarisation(
        PolarisationSettings(),
        fields,
        lattice_vectors=fe.lattice_vectors,
        nuclear_width_tensors=widths,
    )

    f_max = max(f.magnitude for f in fields) * MUON_GAMMA_OVER_2PI_MHZ_T
    nyquist = 0.5 * (sim.time_points - 1) / 10.0
    assert sim.warnings == ()
    assert nyquist > f_max
    assert sim.time_points > int(2 * f_max * 10.0)
    assert sim.sphere_points is None
    assert sim.padding_factor == DEFAULT_PADDING_FACTOR
    assert sim.subtract_baseline is DEFAULT_SUBTRACT_BASELINE
    assert sim.dynamics_method == DEFAULT_DYNAMICS_METHOD


@pytest.mark.slow
def test_adaptive_sphere_points_converges_caps_and_skips_zf_and_single_crystal(
    monkeypatch,
) -> None:
    from mufinder.science import polarisation_simulation as ps_mod

    # 1. Isotropic Cu in 5 mT LF powder converges at the first comparison step (300 -> 600).
    cu = fcc_cu_host()
    t_cu = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    cu_lf = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=5.0,
            polycrystalline=True,
            include_nuclear_fields=True,
            end_time_us=4.0,
        ),
        [_field(ZERO, position=(0.5, 0.5, 0.5))],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    assert cu_lf.sphere_points == 600
    assert cu_lf.static.parameters["sphere_points"] == 600
    assert cu_lf.static.parameters["sphere_points_converged"] is True
    assert (
        float(cu_lf.static.parameters["sphere_points_max_diff"]) < ADAPTIVE_SPHERE_POINTS_TOLERANCE
    )
    assert cu_lf.warnings == ()

    # 2. Anisotropic commensurate site in LF powder needs > 600 orientations and converges at 1200.
    aniso_site = _field((0.0, 0.0, 0.2))
    aniso_lf = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        [aniso_site],
        lattice_vectors=CUBIC,
    )
    assert aniso_lf.sphere_points in ADAPTIVE_SPHERE_POINTS_STEPS[1:]
    assert aniso_lf.sphere_points >= 1200
    assert aniso_lf.static.parameters["sphere_points"] == aniso_lf.sphere_points
    assert aniso_lf.static.parameters["sphere_points_converged"] is True
    assert aniso_lf.warnings == ()
    # Verify convergence against the highest step (4800).
    ref_4800 = calculate_polarisation(
        [aniso_site],
        aniso_lf.static.times_us,
        polarisation_direction=(0.0, 0.0, 1.0),
        detector_direction=(0.0, 0.0, 1.0),
        applied_field=(0.0, 0.0, 0.1),
        polycrystalline=True,
        sphere_points=4800,
    )
    assert float(np.max(np.abs(aniso_lf.static.polarisation - ref_4800.polarisation))) < 2e-3

    # 2b. Low-weight orientation-sensitive site (weight 0.001 alongside isotropic weight 0.999)
    #     must also converge per-site rather than stopping prematurely at 600.
    iso_site = _field(ZERO)
    mixed_lf = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        [iso_site, aniso_site],
        lattice_vectors=CUBIC,
        site_weights=[0.999, 0.001],
    )
    assert mixed_lf.sphere_points >= 1200
    assert mixed_lf.static.parameters["sphere_points_converged"] is True
    assert (
        float(np.max(np.abs(mixed_lf.static.site_polarisations[1] - ref_4800.polarisation))) < 2e-3
    )

    # 3. Unconverged tolerance exhausts the final step, records status, and warns.
    assert ADAPTIVE_SPHERE_POINTS_STEPS[-1] == 4800
    monkeypatch.setattr(ps_mod, "ADAPTIVE_SPHERE_POINTS_STEPS", (60, 120))
    monkeypatch.setattr(ps_mod, "ADAPTIVE_SPHERE_POINTS_TOLERANCE", 1e-12)
    capped = simulate_polarisation(
        PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=100.0,
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=2.0,
        ),
        [aniso_site],
        lattice_vectors=CUBIC,
    )
    assert capped.sphere_points == 120
    assert capped.static.parameters["sphere_points_converged"] is False
    assert float(capped.static.parameters["sphere_points_max_diff"]) >= 1e-12
    assert any("120-orientation limit" in w for w in capped.warnings)

    # 4. ZF powder and single-crystal LF/TF skip the sphere sweep and record sphere_points=None.
    zf_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field", polycrystalline=True, include_nuclear_fields=False
        ),
        [aniso_site],
        lattice_vectors=CUBIC,
    )
    sc_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=50.0,
            polycrystalline=False,
            include_nuclear_fields=False,
        ),
        [aniso_site],
        lattice_vectors=CUBIC,
    )
    assert zf_sim.sphere_points is None
    assert zf_sim.static.parameters["sphere_points"] is None
    assert sc_sim.sphere_points is None
    assert sc_sim.static.parameters["sphere_points"] is None


def test_simulate_polarisation_cancels_cleanly_via_should_stop() -> None:
    site = _field((0.0, 0.0, 0.2))
    lf_settings = PolarisationSettings(
        geometry="longitudinal",
        applied_field_mT=100.0,
        polycrystalline=True,
        include_nuclear_fields=False,
        end_time_us=4.0,
    )
    # Immediate cancellation.
    with pytest.raises(PolarisationCancelledError):
        simulate_polarisation(lf_settings, [site], lattice_vectors=CUBIC, should_stop=lambda: True)

    # Mid-sweep cancellation during adaptive sphere points.
    calls = 0

    def stop_later() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 8

    with pytest.raises(PolarisationCancelledError):
        simulate_polarisation(lf_settings, [site], lattice_vectors=CUBIC, should_stop=stop_later)
    assert calls >= 8


def test_grain_field_isotropy_warning_includes_nuclear_covariance() -> None:
    # Isotropic cubic fcc Cu at B_int = 0 has Σ_ZF ∝ I_3 -> no grain isotropy warning.
    cu = fcc_cu_host()
    t_cu = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    zero_cu = _field(ZERO, position=(0.5, 0.5, 0.5))
    assert grain_field_isotropy_warning([zero_cu], nuclear_width_tensors=[t_cu]) is None

    cu_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=4.0,
        ),
        [zero_cu],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    assert GRAIN_ISOTROPY_WARNING not in cu_sim.warnings

    # Anisotropic non-cubic CoF2 4c site at B_int = 0 has distinct Σ_ZF eigenvalues -> warns.
    cof2 = cof2_host()
    t_cof2 = calculate_nuclear_width_tensors(cof2, (0.5, 0.0, 0.0))
    zero_cof2 = _field(ZERO, position=(0.5, 0.0, 0.0))
    assert (
        grain_field_isotropy_warning([zero_cof2], nuclear_width_tensors=[t_cof2])
        == GRAIN_ISOTROPY_WARNING
    )
    assert grain_field_isotropy_warning([zero_cof2]) is None

    cof2_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=True,
            include_nuclear_fields=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.5,
            end_time_us=4.0,
        ),
        [zero_cof2],
        lattice_vectors=cof2.lattice_vectors,
        nuclear_width_tensors=[t_cof2],
    )
    assert GRAIN_ISOTROPY_WARNING in cof2_sim.warnings


def test_simulation_round_trips_and_records_resolved_numerical_parameters() -> None:
    settings = PolarisationSettings(
        end_time_us=4.0,
        include_nuclear_fields=False,
        dynamics_model="strong_collision",
        collision_rate_per_us=0.5,
        polycrystalline=True,
    )
    simulation = simulate_polarisation(settings, [_field((0.01, 0.0, 0.01))], lattice_vectors=CUBIC)

    assert simulation.numerical_parameters == {
        "time_points": DEFAULT_TIME_POINTS,
        "sphere_points": None,
        "dynamics_method": "exact",
        "subtract_baseline": True,
        "apodisation_sigma_us": None,
        "apodisation_lambda_us": None,
        "padding_factor": 4,
    }
    for key, value in simulation.numerical_parameters.items():
        assert simulation.static.parameters[key] == value

    restored = PolarisationSimulation.from_json(
        json.loads(json.dumps(simulation.to_json())), settings
    )

    np.testing.assert_allclose(restored.shown_polarisation, simulation.shown_polarisation)
    np.testing.assert_allclose(restored.spectrum.amplitudes, simulation.spectrum.amplitudes)
    assert restored.numerical_parameters == simulation.numerical_parameters
    assert GRAIN_ISOTROPY_WARNING in restored.warnings


def test_legacy_stored_simulation_replays_custom_spectrum_parameters_identically() -> None:
    # Build a legacy static trace (without the new resolved numerical keys in static.parameters).
    times = np.linspace(0.0, 8.0, 801)
    static = calculate_polarisation([_field((0.05, 0.0, 0.0))], times, polycrystalline=True)
    assert "padding_factor" not in static.parameters
    assert "subtract_baseline" not in static.parameters
    assert "apodisation_sigma_us" not in static.parameters

    legacy_settings = {
        "geometry": "zero_field",
        "polycrystalline": True,
        "include_nuclear_fields": False,
        "end_time_us": 8.0,
        "time_points": 801,
        "sphere_points": 300,
        "dynamics_method": "fft",
        "subtract_baseline": False,
        "apodisation_sigma_us": 3.5,
        "apodisation_lambda_us": 9.0,
        "padding_factor": 2,
    }
    expected_spectrum = calculate_spectrum(
        times,
        static.polarisation,
        subtract_baseline=False,
        apodisation_sigma_us=3.5,
        apodisation_lambda_us=9.0,
        padding_factor=2,
    )
    legacy_payload = {
        "static": static.to_json(),
        "dynamic": None,
        "warnings": [],
        "settings": legacy_settings,
    }
    parsed_settings, load_warnings = PolarisationSettings.from_json_with_warnings(legacy_settings)
    assert load_warnings == ()

    replayed = PolarisationSimulation.from_json(legacy_payload, parsed_settings)

    assert replayed.subtract_baseline is False
    assert replayed.apodisation_sigma_us == pytest.approx(3.5)
    assert replayed.apodisation_lambda_us == pytest.approx(9.0)
    assert replayed.padding_factor == 2
    assert replayed.time_points == 801
    assert replayed.dynamics_method == "fft"
    np.testing.assert_allclose(replayed.spectrum.frequencies_MHz, expected_spectrum.frequencies_MHz)
    np.testing.assert_allclose(replayed.spectrum.amplitudes, expected_spectrum.amplitudes)

    # Re-serializing the loaded legacy simulation preserves its historical spectrum identically.
    round_tripped = PolarisationSimulation.from_json(
        json.loads(json.dumps(replayed.to_json())), parsed_settings
    )
    np.testing.assert_allclose(round_tripped.spectrum.amplitudes, expected_spectrum.amplitudes)
    assert round_tripped.numerical_parameters == replayed.numerical_parameters

    # Partial legacy payload omitting padding_factor and all retired keys falls back to historical 1.
    partial_legacy_payload = {
        "static": static.to_json(),
        "dynamic": None,
        "warnings": [],
        "settings": {"geometry": "zero_field"},
    }
    partial_replayed = PolarisationSimulation.from_json(partial_legacy_payload, parsed_settings)
    assert partial_replayed.padding_factor == 1
    expected_pad1 = calculate_spectrum(times, static.polarisation, padding_factor=1)
    np.testing.assert_allclose(partial_replayed.spectrum.amplitudes, expected_pad1.amplitudes)


def test_simulation_from_json_rejects_excessive_padding_and_bad_apodisation(monkeypatch) -> None:
    from mufinder.science import polarisation_simulation as ps_mod

    times = np.linspace(0.0, 4.0, 401)
    static = calculate_polarisation([_field((0.05, 0.0, 0.0))], times, polycrystalline=True)
    spectrum_calls = 0
    real_calc = ps_mod.calculate_spectrum

    def _spy(*args, **kwargs):
        nonlocal spectrum_calls
        spectrum_calls += 1
        return real_calc(*args, **kwargs)

    monkeypatch.setattr(ps_mod, "calculate_spectrum", _spy)

    # Rejects padding_factor > MAX_PADDING_FACTOR (including oversized 10**400 integers)
    # in both static.parameters and legacy settings without OverflowError.
    for bad_pad in (0, MAX_PADDING_FACTOR + 1, 10_000, 10**400, "1" + "0" * 400, 2.5, True):
        bad_params = {
            **static.to_json(),
            "parameters": {**static.parameters, "padding_factor": bad_pad},
        }
        with pytest.raises(PolarisationError, match="padding_factor"):
            PolarisationSimulation.from_json(
                {"static": bad_params, "dynamic": None, "warnings": []}, PolarisationSettings()
            )
        with pytest.raises(PolarisationError, match="padding_factor"):
            PolarisationSimulation.from_json(
                {
                    "static": static.to_json(),
                    "dynamic": None,
                    "warnings": [],
                    "settings": {"padding_factor": bad_pad},
                },
                PolarisationSettings(),
            )

    # Rejects non-positive, non-finite, or overflowing apodisation times before calculate_spectrum.
    for key in ("apodisation_sigma_us", "apodisation_lambda_us"):
        for bad_val in (0.0, -2.0, float("inf"), float("nan"), 10**400):
            with pytest.raises(PolarisationError, match=key):
                PolarisationSimulation.from_json(
                    {
                        "static": static.to_json(),
                        "dynamic": None,
                        "warnings": [],
                        "settings": {key: bad_val},
                    },
                    PolarisationSettings(),
                )
    assert spectrum_calls == 0


def test_malformed_simulation_payload_is_refused() -> None:
    with pytest.raises(PolarisationError, match="malformed"):
        PolarisationSimulation.from_json({"dynamic": None}, PolarisationSettings())


# --- grain-field isotropy warning -------------------------------------------------------


def test_grain_isotropy_warning_distinguishes_anisotropic_and_cubic_isotropic_orbits() -> None:
    # 1. Collinear +/-B || c grouped into one entry warns.
    up = MagneticFieldResult("up", (0.5, 0.0, 0.0), (0.0, 0.0, 0.25), ZERO, ZERO, ZERO)
    down = MagneticFieldResult("down", (0.0, 0.5, 0.0), (0.0, 0.0, -0.25), ZERO, ZERO, ZERO)
    (collinear_grp,) = group_commensurate_field_results([up, down])
    assert grain_field_isotropy_warning([collinear_grp]) == GRAIN_ISOTROPY_WARNING

    # 2. Equal-weight [+x, +y, +z] has isotropic second-moment tensor but non-zero mean field
    #    |<B>|/B_rms = 1/sqrt(3) -> MUST warn.
    px = MagneticFieldResult("+x", (0.5, 0.0, 0.0), (0.2, 0.0, 0.0), ZERO, ZERO, ZERO)
    py = MagneticFieldResult("+y", (0.0, 0.5, 0.0), (0.0, 0.2, 0.0), ZERO, ZERO, ZERO)
    pz = MagneticFieldResult("+z", (0.0, 0.0, 0.5), (0.0, 0.0, 0.2), ZERO, ZERO, ZERO)
    (positive_octant,) = group_commensurate_field_results([px, py, pz])
    assert grain_field_isotropy_warning([positive_octant]) == GRAIN_ISOTROPY_WARNING

    # 3. Full symmetric cubic orbit [+/-x, +/-y, +/-z] grouped into ONE entry expands members,
    #    has zero mean AND isotropic second-moment tensor, and does NOT warn.
    mx = MagneticFieldResult("-x", (0.5, 0.5, 0.0), (-0.2, 0.0, 0.0), ZERO, ZERO, ZERO)
    my = MagneticFieldResult("-y", (0.0, 0.5, 0.5), (0.0, -0.2, 0.0), ZERO, ZERO, ZERO)
    mz = MagneticFieldResult("-z", (0.5, 0.0, 0.5), (0.0, 0.0, -0.2), ZERO, ZERO, ZERO)
    (grouped_cubic,) = group_commensurate_field_results([px, mx, py, my, pz, mz])
    assert grouped_cubic.multiplicity == 6
    assert len(grouped_cubic.members) == 6
    assert grain_field_isotropy_warning([grouped_cubic]) is None
    assert grain_field_isotropy_warning([_field(ZERO)]) is None
    # Float64 lattice-sum cancellation residuals below the 1e-12 T RMS floor do not trigger a false
    # warning, while a real collinear field above 1e-12 T still warns.
    assert grain_field_isotropy_warning([_field((1.0e-14, -2.0e-14, 3.0e-14))]) is None
    assert grain_field_isotropy_warning([_field((0.0, 0.0, 1.0e-9))]) == GRAIN_ISOTROPY_WARNING

    # 4. Warning is emitted in simulate_polarisation only when strong collisions run with nu > 0.
    dyn_aniso = simulate_polarisation(
        PolarisationSettings(
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=2.0,
            end_time_us=1.0,
        ),
        [collinear_grp],
        lattice_vectors=CUBIC,
    )
    assert GRAIN_ISOTROPY_WARNING in dyn_aniso.warnings

    dyn_iso = simulate_polarisation(
        PolarisationSettings(
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=2.0,
            end_time_us=1.0,
        ),
        [grouped_cubic],
        lattice_vectors=CUBIC,
    )
    assert GRAIN_ISOTROPY_WARNING not in dyn_iso.warnings

    static_aniso = simulate_polarisation(
        PolarisationSettings(
            polycrystalline=True,
            include_nuclear_fields=False,
            dynamics_model="strong_collision",
            collision_rate_per_us=0.0,
            end_time_us=1.0,
        ),
        [collinear_grp],
        lattice_vectors=CUBIC,
    )
    assert GRAIN_ISOTROPY_WARNING not in static_aniso.warnings


def test_grain_isotropy_warning_on_cof2_and_bcc_fe_backends(real_muesr) -> None:
    # Collinear +/-B || c (grouped CoF2 4c) warns.
    cof2 = cof2_host()
    cof2_fields = calculate_commensurate_fields(
        cof2, cof2_antiferromagnet(), [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=25.0)
    )
    assert grain_field_isotropy_warning(cof2_fields) == GRAIN_ISOTROPY_WARNING

    # Single-domain ferromagnetic bcc Fe (all octahedral fields along M || [001]) warns.
    fe = Structure(
        label="Fe",
        lattice_vectors=[[2.868, 0.0, 0.0], [0.0, 2.868, 0.0], [0.0, 0.0, 2.868]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    fe_model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="FM", selector=AtomSelector.all(), q_coeff=(0, 0, 0), moment=(0, 0, 2.2)
            ),
        )
    )
    fe_fields = calculate_commensurate_fields(
        fe, fe_model, [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=25.0)
    )
    assert grain_field_isotropy_warning(fe_fields) == GRAIN_ISOTROPY_WARNING

    # High-symmetry AFM cancellation site (2-sublattice bcc Fe AFM at (0.25, 0.25, 0.25)):
    # float64 sphere-sum residuals stay below the 1e-12 T RMS floor and must not warn.
    fe_afm = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="AFM+",
                selector=AtomSelector.indices([0]),
                q_coeff=(0, 0, 0),
                moment=(0, 0, 2.2),
            ),
            build_collinear_component(
                label="AFM-",
                selector=AtomSelector.indices([1]),
                q_coeff=(0, 0, 0),
                moment=(0, 0, -2.2),
            ),
        )
    )
    fe_afm_cancelled = calculate_commensurate_fields(
        fe, fe_afm, [(0.25, 0.25, 0.25)], options=MagneticFieldOptions(radius=25.0)
    )
    assert all(entry.magnitude < 1e-12 for entry in fe_afm_cancelled)
    assert grain_field_isotropy_warning(fe_afm_cancelled) is None

    # Three positive-only cubic domains (+x, +y, +z) still carry a net mean field along [111] -> warn;
    # all six symmetric cubic ferromagnetic domains (+/-x, +/-y, +/-z) pass both moment checks.
    fe_three_domains = []
    fe_six_domains = []
    for moment in (
        (2.2, 0.0, 0.0),
        (0.0, 2.2, 0.0),
        (0.0, 0.0, 2.2),
        (-2.2, 0.0, 0.0),
        (0.0, -2.2, 0.0),
        (0.0, 0.0, -2.2),
    ):
        model = MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="FM", selector=AtomSelector.all(), q_coeff=(0, 0, 0), moment=moment
                ),
            )
        )
        domain_fields = calculate_commensurate_fields(
            fe, model, [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=25.0)
        )
        fe_six_domains.extend(domain_fields)
        if sum(moment) > 0.0:
            fe_three_domains.extend(domain_fields)
    assert grain_field_isotropy_warning(fe_three_domains) == GRAIN_ISOTROPY_WARNING
    assert grain_field_isotropy_warning(fe_six_domains) is None


# --- MnSi, the incommensurate-helix worked example (tests/support/mnsi.py) ------------


@pytest.fixture(scope="module")
def mnsi_sites():
    from mufinder.science.magnetic_fields import MagneticFieldDependencyError, _load_muesr_engines

    try:
        _load_muesr_engines()
    except MagneticFieldDependencyError as exc:
        pytest.skip(str(exc))
    return calculate_incommensurate_field_distributions(
        mnsi_structure(),
        mnsi_helix(),
        [MNSI_MUON],
        options=mnsi_options(group_equivalent_sites=False),
    )


MNSI_SPECTRUM = {
    "end_time_us": 16.0,
}


def _edges_mT(simulation: PolarisationSimulation) -> tuple[float, float]:
    fields_mT = simulation.spectrum.fields_T * 1e3
    amplitudes = simulation.spectrum.amplitudes
    upper = (fields_mT > 150.0) & (fields_mT < 250.0)
    return (
        float(fields_mT[np.argmax(amplitudes)]),
        float(fields_mT[upper][np.argmax(amplitudes[upper])]),
    )


def test_mnsi_four_sites_give_the_two_edged_spectrum(mnsi_sites) -> None:
    from mufinder.science.nuclear_relaxation import cached_nuclear_width_tensors

    assert len(mnsi_sites) == 4
    host = mnsi_structure()
    simulation = simulate_polarisation(
        PolarisationSettings(polycrystalline=True, include_nuclear_fields=False, **MNSI_SPECTRUM),
        mnsi_sites,
        lattice_vectors=host.lattice_vectors,
    )

    lower, upper = _edges_mT(simulation)
    assert lower == pytest.approx(89.0, abs=2.0)
    assert upper == pytest.approx(206.6, abs=2.0)
    assert simulation.warnings == ()

    # With exact nuclear dipolar convolution enabled, both strong-field spectrum edges stay unchanged.
    tensors = cached_nuclear_width_tensors(
        host,
        [site.muon_position for site in mnsi_sites],
        site_labels=[site.site_label for site in mnsi_sites],
    )
    with_nuclear = simulate_polarisation(
        PolarisationSettings(polycrystalline=True, include_nuclear_fields=True, **MNSI_SPECTRUM),
        mnsi_sites,
        lattice_vectors=host.lattice_vectors,
        nuclear_width_tensors=tensors,
    )
    nuc_lower, nuc_upper = _edges_mT(with_nuclear)
    assert nuc_lower == pytest.approx(89.0, abs=2.0)
    assert nuc_upper == pytest.approx(206.6, abs=2.0)
    assert with_nuclear.warnings == ()


def test_mnsi_single_k_domain_emits_grain_isotropy_warning_under_strong_collision(
    mnsi_sites,
) -> None:
    assert grain_field_isotropy_warning(mnsi_sites) == GRAIN_ISOTROPY_WARNING


def test_mnsi_powder_average_is_flat_in_field_direction(mnsi_sites) -> None:
    """The zero-field powder trace is the mean of the single-crystal traces along x, y and z.

    In zero field the powder average depends on the fields only through ``|B|``:
    no direction of the local field is preferred, so it equals the average of
    the three orthogonal single-crystal geometries, sample by sample.
    """

    lattice = mnsi_structure().lattice_vectors
    powder = simulate_polarisation(
        PolarisationSettings(polycrystalline=True, include_nuclear_fields=False, **MNSI_SPECTRUM),
        mnsi_sites,
        lattice_vectors=lattice,
    )
    single = [
        simulate_polarisation(
            PolarisationSettings(
                polycrystalline=False,
                include_nuclear_fields=False,
                crystal_along_beam_uvw=tuple(axis),
                **MNSI_SPECTRUM,
            ),
            mnsi_sites,
            lattice_vectors=lattice,
        ).static.polarisation
        for axis in np.eye(3)
    ]

    np.testing.assert_allclose(powder.static.polarisation, np.mean(single, axis=0), atol=1e-6)
    lower, upper = _edges_mT(powder)
    assert (lower, upper) == pytest.approx((89.0, 206.6), abs=2.0)


def test_powder_in_a_field_warns_for_the_largest_grain_field(monkeypatch) -> None:
    from mufinder.science import polarisation_simulation as ps_mod

    # 0.3 T internal across a 0.3 T applied field: a grain with its internal field along the
    # applied one sees 0.6 T (~81.3 MHz). Both caps are lowered together so the grid's Nyquist
    # limit stays at 65.5 MHz and the cap-exhaustion path stays quick in CI.
    monkeypatch.setattr(ps_mod, "MAX_TIME_POINTS", 4096)
    monkeypatch.setattr(ps_mod, "ADAPTIVE_SPHERE_POINTS_STEPS", (60, 120))
    site = _field((0.3, 0.0, 0.3), applied=(0.0, 0.0, 0.3))
    settings = PolarisationSettings(
        geometry="longitudinal",
        polycrystalline=True,
        include_nuclear_fields=False,
        end_time_us=31.25,
    )

    simulation = simulate_polarisation(settings, [site], lattice_vectors=CUBIC)

    assert simulation.time_points == 4096
    assert any("600 mT" in warning for warning in simulation.warnings)
    assert simulation.static.parameters["sphere_points_converged"] is False
    assert any("120-orientation limit" in warning for warning in simulation.warnings)


def test_simulation_payload_with_string_warnings_is_refused() -> None:
    settings = PolarisationSettings(end_time_us=1.0, include_nuclear_fields=False)
    simulation = simulate_polarisation(settings, [_field((0.0, 0.0, 0.01))], lattice_vectors=CUBIC)
    payload = {**simulation.to_json(), "warnings": "aliased"}

    with pytest.raises(PolarisationError, match="warnings"):
        PolarisationSimulation.from_json(payload, settings)


@pytest.mark.parametrize("geometry", ["zero_field", "longitudinal"])
def test_dynamics_run_for_a_powder_in_zero_or_longitudinal_field(geometry: str) -> None:
    site = _field((0.02, 0.0, 0.0))
    settings = PolarisationSettings(
        geometry=geometry,
        applied_field_mT=10.0 if geometry == "longitudinal" else 0.0,
        polycrystalline=True,
        include_nuclear_fields=False,
        end_time_us=2.0,
        dynamics_model="strong_collision",
        collision_rate_per_us=1.0,
    )

    simulation = simulate_polarisation(settings, [site], lattice_vectors=CUBIC)

    assert simulation.dynamic is not None


@pytest.mark.parametrize(
    ("geometry", "polycrystalline", "supported"),
    [
        ("zero_field", True, True),
        ("longitudinal", True, True),
        ("transverse", True, False),
        ("zero_field", False, False),
        ("longitudinal", False, False),
        ("transverse", False, False),
    ],
)
def test_dynamics_supported_names_the_symmetric_powder_geometries(
    geometry: str, polycrystalline: bool, supported: bool
) -> None:
    assert dynamics_supported(geometry, polycrystalline) is supported
    # Optional trailing spin/detector arguments remain compatible for earlier callers.
    assert dynamics_supported("zero_field", True, (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)) is True
    assert dynamics_supported("zero_field", True, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)) is False
