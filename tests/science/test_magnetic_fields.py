"""Tests for magnetic field helper calculations.

The periodic calculations run through muesr. Most tests swap in a fake muesr
(``_install_fake_muesr``) so the public entry points run end to end on fields
the test controls. The engine-loading tests and the closing real-muesr section
run the installed engines; that section checks them against closed-form results
and direct lattice sums, and skips when muesr or muLFC cannot be imported.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
import importlib
import json
import sys
from types import ModuleType

import numpy as np
import pytest

from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T
from mufinder.domain.models import MuonSite, Structure
from mufinder.science import magnetic_fields as module
from mufinder.science import demagnetization as demagnetization_module
from mufinder.science._muesr_compat import muesr_imports, patch_numpy_aliases_for_muesr
from mufinder.science.demagnetization import (
    DemagnetizationError,
    DemagnetizingSample,
    principal_demagnetizing_tensor,
)
from mufinder.science.magnetic_fields import (
    CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB,
    DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3,
    MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3,
    MIN_MUON_ATOM_DISTANCE_ANG,
    DipolarTensorResult,
    MagneticFieldCancelled,
    MagneticFieldDependencyError,
    MagneticFieldDistributionResult,
    MagneticFieldError,
    MagneticFieldOptions,
    MagneticFieldResult,
    assigned_magnetic_atom_indices,
    calculate_commensurate_fields,
    calculate_distortion_field_correction,
    calculate_dipolar_tensors_for_atoms,
    calculate_finite_dipolar_field,
    calculate_incommensurate_field_distributions,
    classify_magnetic_model,
    contact_coupling_to_angstrom_minus3,
    find_equivalent_muon_sites,
    is_commensurate_propagation_vector,
    muon_site_clearance_error,
    nearest_host_atom,
    distribution_fields_from_json,
    regenerate_phase_samples,
)
from mufinder.science.magnetic_structure import (
    AtomSelector,
    ComplexVector,
    FourierTerm,
    MagneticComponent,
    MagneticStructureModel,
    moments_at_atoms,
    moments_in_supercell,
)
from mufinder.science.muon_distortion import map_muon_distortion
from tests.support.cancellation import CancelAfter
from tests.support.codata import BOHR_MAGNETON_J_PER_T, MU0_OVER_4PI_T_M_PER_A, MU0_T_M_PER_A
from tests.support.mnsi import (
    MNSI_MOMENT,
    MNSI_MUON,
    MNSI_SITE_II,
    mnsi_helix,
    mnsi_options,
    mnsi_structure,
)
from tests.support.structures import BODY_CENTRE, host_structure, relaxed_muon_supercell

_structure = partial(
    host_structure, label="Fe", lattice=3.0, species=("Fe",), positions=((0.0, 0.0, 0.0),)
)
_two_atom_structure = partial(host_structure, label="FeO", lattice=3.0, species=("Fe", "O"))
_SITE_A = MuonSite(label="A", initial_fractional_position=[0.25, 0.25, 0.25])


def _single_site_options(**overrides: object) -> MagneticFieldOptions:
    defaults: dict[str, object] = {
        "find_equivalent_sites": False,
        "group_equivalent_sites": False,
    }
    defaults.update(overrides)
    return MagneticFieldOptions(**defaults)


def _model(q=(0.0, 0.0, 0.0)) -> MagneticStructureModel:
    q_coeff = (1.0, 0.0, 0.0) if any(abs(float(value)) > 1e-12 for value in q) else (0.0, 0.0, 0.0)
    return MagneticStructureModel(
        q_basis_rlu=(tuple(float(v) for v in q), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(
            MagneticComponent(
                component_id="moment",
                label="Moment",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(FourierTerm(q_coeff, ComplexVector.from_vector([0.0, 0.0, 1.0])),),
            ),
        ),
    )


def _empty_model() -> MagneticStructureModel:
    """A model whose only component carries a zero moment (no Fourier data)."""

    return MagneticStructureModel(
        components=(
            MagneticComponent(
                component_id="zero",
                label="Zero",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 0.0])),),
            ),
        ),
    )


def _helix(component_id: str, q_coeff: tuple[float, float, float]) -> MagneticComponent:
    return MagneticComponent(
        component_id=component_id,
        label=component_id,
        kind="helix",
        selector=AtomSelector.all(),
        terms=(
            FourierTerm(q_coeff, ComplexVector(real=(1.0, 0.0, 0.0), imaginary=(0.0, 1.0, 0.0))),
        ),
    )


def _circular_helix_model(q=(0.12345, 0.0, 0.0)) -> MagneticStructureModel:
    return MagneticStructureModel(
        q_basis_rlu=(tuple(float(v) for v in q), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(_helix("helix", (1.0, 0.0, 0.0)),),
    )


def _two_q_helix_model() -> MagneticStructureModel:
    return MagneticStructureModel(
        q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.0)),
        components=(_helix("q1", (1.0, 0.0, 0.0)), _helix("q2", (0.0, 1.0, 0.0))),
    )


def _component(
    selector: AtomSelector, *, enabled: bool = True, moment: float = 1.0
) -> MagneticComponent:
    return MagneticComponent(
        component_id="moment",
        label="Moment",
        kind="custom",
        selector=selector,
        terms=(FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, moment])),),
        enabled=enabled,
    )


# Fake muesr backend


class _FakeSample:
    def __init__(self) -> None:
        self.muons: list[tuple[float, ...]] = []

    def add_muon(self, position) -> None:
        self.muons.append(tuple(float(value) for value in position))

    def new_mm(self) -> None:
        self.mm = type("_MM", (), {})()


class _Field:
    """A muesr local-field record carrying only the attributes a test sets."""

    def __init__(self, **values) -> None:
        for name, value in values.items():
            setattr(self, name, np.asarray(value, dtype=float))


def _fields_per_muon(**values) -> Callable[..., list[_Field]]:
    """A fake ``locfield`` returning the same field record for every muon."""

    def _locfield(sample, *_args, **_kwargs):
        return [_Field(**values) for _ in sample.muons]

    return _locfield


def _install_fake_muesr(
    monkeypatch: pytest.MonkeyPatch,
    *,
    locfield: Callable[..., object] | None = None,
    largest_sphere: Callable[..., float] = lambda *_args: 1.0,
    dipten: Callable[..., object] | None = None,
) -> None:
    def _sample(_structure, muons):
        sample = _FakeSample()
        for muon in muons:
            sample.add_muon(muon)
        return sample

    monkeypatch.setattr(module, "_build_muesr_sample", _sample)
    monkeypatch.setattr(module, "_load_muesr_engines", lambda: (locfield, largest_sphere, dipten))


def _forbid_muesr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module, "_load_muesr_engines", lambda: pytest.fail("muesr should not be loaded")
    )


def _unshifted_fc(sample, supercell) -> np.ndarray:
    """Undo MuFinder's ``exp(+2π i k · floor(N/2))`` origin shift, matching muesr's cell origin."""

    origin = np.asarray(supercell, dtype=int) // 2
    phase = np.exp(-2j * np.pi * float(np.asarray(sample.mm.k, dtype=float) @ origin))
    return np.asarray(sample.mm.fc, dtype=complex) * phase


# Muon-induced distortion correction: finite-cell field of displaced minus pristine ions

_MU_X = (0.5, 0.0, 0.0)


def _axial_dipole_change(moment: float, before: float, after: float) -> float:
    """B_z change at a muon on the x axis when a z moment moves from ``before`` to ``after`` Å away."""

    prefactor = -MU0_OVER_4PI_T_M_PER_A * BOHR_MAGNETON_J_PER_T / ((1e-10) ** 3)
    return prefactor * moment * (1.0 / abs(after) ** 3 - 1.0 / abs(before) ** 3)


def _ferromagnet() -> MagneticStructureModel:
    return _model()


def _antiferromagnet() -> MagneticStructureModel:
    return _model([0.5, 0.5, 0.5])


def _contact_change(coupling: float, before, after) -> float:
    """Contact field change in T for muLFC's 1/r^3-weighted mean of the shell moments.

    ``before`` and ``after`` list each shell ion as ``(distance in Å, z moment)``.
    """

    def _mean(shell) -> float:
        weights = [distance**-3 for distance, _moment in shell]
        return sum(w * m for w, (_d, m) in zip(weights, shell)) / sum(weights)

    per_mub = 2.0 * MU0_T_M_PER_A / 3.0 * BOHR_MAGNETON_J_PER_T / (1e-10) ** 3
    return coupling * per_mub * (_mean(after) - _mean(before))


def _zero_field_locfield(sample, mode, *_args, **_kwargs):
    assert mode == "s"
    return [_Field(Dipolar=np.zeros(3)) for _ in sample.muons]


def _helix_distribution(monkeypatch, relaxed, **overrides) -> MagneticFieldDistributionResult:
    _install_fake_muesr(monkeypatch, locfield=_zero_field_locfield)
    return calculate_incommensurate_field_distributions(
        _structure(),
        _circular_helix_model(),
        [_MU_X],
        options=_single_site_options(**overrides),
        distorted_structures=[relaxed],
    )[0]


# Demagnetising correction: B_demag = -mu0 N M_meas, with M_meas the bulk
# magnetisation of the model's uniform (q = 0) order in its (3 Å)^3 cell.

_UNIFORM_MOMENT = (1.0, 2.0, 3.0)


def _bulk_field(moment=_UNIFORM_MOMENT) -> np.ndarray:
    """mu0 M in T for ``moment`` mu_B per (3 Å)^3 cell."""

    return (
        module.MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3
        * np.asarray(moment, dtype=float)
        / 27.0
    )


def _commensurate_demag(monkeypatch, model=None, **options) -> tuple[float, float, float]:
    # The fake Lorentz field is deliberately unrelated to the model's magnetisation.
    _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Lorentz=(5, 6, 7)))
    result, *_ = calculate_commensurate_fields(
        _structure(),
        model or _single_q_model((0.0, 0.0, 0.0), _UNIFORM_MOMENT),
        [_SITE_A],
        options=_single_site_options(**options),
    )
    return result.demag


# A measured magnetisation, in mu_B per formula unit, replaces the model's uniform moment.

_MEASURED_MOMENT = (0.1, -0.2, 0.05)


class TestMagneticFieldsModelsCommensurateAndDemag:
    # muesr engine loading

    def test_patch_numpy_aliases_for_muesr_restores_removed_aliases(self, monkeypatch) -> None:
        monkeypatch.delattr(np, "complex", raising=False)
        monkeypatch.delattr(np, "float", raising=False)

        patch_numpy_aliases_for_muesr()

        assert np.complex is complex
        assert np.float is float

    def test_load_muesr_engines_patches_numpy_aliases(self, monkeypatch) -> None:
        monkeypatch.delattr(np, "complex", raising=False)
        monkeypatch.delattr(np, "float", raising=False)

        locfield, find_largest_sphere, dipten = module._load_muesr_engines()

        assert callable(locfield)
        assert callable(find_largest_sphere)
        assert callable(dipten)
        assert np.complex is complex
        assert np.float is float

    def test_muesr_imports_supplies_cgi_while_importing_muesr_when_cgi_is_missing(
        self, monkeypatch
    ) -> None:
        # Import muesr.core first so the test does not depend on an earlier test having imported it.
        with muesr_imports():
            core = importlib.import_module("muesr.core")
        # Python 3.13 removed cgi; a None entry makes ``import cgi`` fail on any version.
        monkeypatch.setitem(sys.modules, "cgi", None)
        monkeypatch.setattr(core, "prettytable", core.prettytable)
        monkeypatch.delitem(sys.modules, "muesr.core.prettytable")

        with muesr_imports():
            prettytable = importlib.import_module("muesr.core.prettytable")

        assert isinstance(prettytable.cgi, ModuleType)
        assert callable(prettytable.PrettyTable)
        assert sys.modules["cgi"] is None

    def test_muesr_imports_keeps_an_importable_cgi(self, monkeypatch) -> None:
        cgi = ModuleType("cgi")
        monkeypatch.setitem(sys.modules, "cgi", cgi)

        with muesr_imports():
            assert sys.modules["cgi"] is cgi

        assert sys.modules["cgi"] is cgi

    # Result records

    def test_magnetic_field_result_total_magnitude_and_json(self) -> None:
        result = MagneticFieldResult(
            site_label="A",
            muon_position=(0.1, 0.2, 0.3),
            dipolar=(1.0, 0.0, 0.0),
            lorentz=(0.0, 2.0, 0.0),
            contact=(0.0, 0.0, 3.0),
            demag=(0.0, 0.0, -1.0),
            applied=(0.0, 0.0, 1.0),
        )

        assert result.total == pytest.approx((1.0, 2.0, 3.0))
        assert result.magnitude == pytest.approx(np.sqrt(14.0))

        payload = result.to_json()
        assert payload["site_label"] == "A"
        assert payload["dipolar_T"] == [1.0, 0.0, 0.0]
        assert payload["total_T"] == pytest.approx([1.0, 2.0, 3.0])
        assert payload["magnitude_T"] == pytest.approx(np.sqrt(14.0))
        assert "distortion_T" not in payload
        assert "calculation_parameters" not in payload

    def test_magnetic_field_result_adds_the_distortion_correction_to_the_total(self) -> None:
        result = MagneticFieldResult(
            site_label="A",
            muon_position=(0.1, 0.2, 0.3),
            dipolar=(1.0, 0.0, 0.0),
            lorentz=(0.0, 0.0, 0.0),
            contact=(0.0, 0.0, 0.0),
            demag=(0.0, 0.0, 0.0),
            applied=(0.0, 0.0, 0.0),
            distortion=(0.5, 0.0, 0.25),
        )

        assert result.total == pytest.approx((1.5, 0.0, 0.25))
        assert result.to_json()["distortion_T"] == [0.5, 0.0, 0.25]

    @pytest.mark.parametrize(
        ("distortion", "parameters"),
        [(None, {}), ((0.5, 0.0, 0.25), {"contact_coupling": 0.1, "nnn": 4, "rcont": 3.5})],
    )
    def test_magnetic_field_result_json_round_trips(self, distortion, parameters) -> None:
        result = MagneticFieldResult(
            site_label="A",
            muon_position=(0.1, 0.2, 0.3),
            dipolar=(1.0, -2.0, 0.0),
            lorentz=(0.1, 0.0, 0.0),
            contact=(0.0, 0.2, 0.0),
            demag=(0.0, 0.0, -0.3),
            applied=(0.0, 0.0, 0.05),
            distortion=distortion,
            calculation_parameters=parameters,
        )

        restored = MagneticFieldResult.from_json(json.loads(json.dumps(result.to_json())))

        assert restored == result

    def test_magnetic_field_result_from_json_refuses_a_payload_without_its_terms(self) -> None:
        payload = MagneticFieldResult(
            site_label="A",
            muon_position=(0.0, 0.0, 0.0),
            dipolar=(1.0, 0.0, 0.0),
            lorentz=(0.0, 0.0, 0.0),
            contact=(0.0, 0.0, 0.0),
            demag=(0.0, 0.0, 0.0),
            applied=(0.0, 0.0, 0.0),
        ).to_json()
        del payload["dipolar_T"]

        with pytest.raises(KeyError):
            MagneticFieldResult.from_json(payload)

    def test_distribution_result_magnitudes_and_json(self) -> None:
        fields = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=float)
        result = MagneticFieldDistributionResult(
            site_label="B",
            muon_position=(0.0, 0.0, 0.0),
            fields_T=fields,
            histogram_centres_T=np.array([0.0, 1.0], dtype=float),
            histogram_counts=np.array([1, 1], dtype=float),
            calculation_parameters={"k": "v"},
        )

        np.testing.assert_allclose(result.magnitudes_T, [5.0, 5.0])
        payload = result.to_json()
        assert payload["fields_T"] == fields.tolist()
        assert payload["mean_T"] == pytest.approx([1.5, 2.0, 2.5])
        assert payload["calculation_parameters"] == {"k": "v"}

    def test_dipolar_tensor_result_to_json_round_trips(self) -> None:
        result = DipolarTensorResult(
            site_label="C",
            muon_position=(0.5, 0.5, 0.5),
            tensor_T_per_muB=((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0)),
        )
        payload = result.to_json()
        assert payload["dipolar_tensor_T_per_muB"] == [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ]

    # Commensurability and model classification

    def test_commensurability_detection(self) -> None:
        assert is_commensurate_propagation_vector([0.0, 0.0, 0.5])
        assert is_commensurate_propagation_vector([1.0 / 3.0, 0.0, 0.0])
        assert is_commensurate_propagation_vector([0.0, 0.0, 0.0])
        assert not is_commensurate_propagation_vector([0.12345, 0.0, 0.0], max_period=8)

    def test_commensurability_rejects_a_non_three_vector(self) -> None:
        with pytest.raises(MagneticFieldError, match="k_rlu must be a three-vector"):
            is_commensurate_propagation_vector([1.0, 2.0])

    def test_classify_magnetic_model_uses_all_q_vectors(self) -> None:
        assert classify_magnetic_model(_structure(), _model([0.0, 0.0, 0.5])) == "commensurate"
        assert (
            classify_magnetic_model(_structure(), _model([0.12345, 0.0, 0.0]), max_period=8)
            == "incommensurate"
        )

    def test_classify_magnetic_model_raises_for_zero_moment_model(self) -> None:
        with pytest.raises(MagneticFieldError, match="no non-zero Fourier components"):
            classify_magnetic_model(_structure(), _empty_model())

    def test_assigned_magnetic_atom_indices_uses_enabled_nonzero_components(self) -> None:
        structure = _two_atom_structure()
        model = MagneticStructureModel(
            components=(
                _component(AtomSelector.indices([0])),
                _component(AtomSelector.indices([1]), enabled=False),
                _component(AtomSelector.species("O"), moment=0.0),
            )
        )

        assert assigned_magnetic_atom_indices(structure, model) == (0,)

    # Equivalent muon sites

    def test_find_equivalent_muon_sites_deduplicates_positions(self) -> None:
        equivalents = find_equivalent_muon_sites(_structure(label="P1"), [0.25, 0.25, 0.25])

        assert len(equivalents) == 8
        assert np.asarray(equivalents[0]) == pytest.approx(np.asarray((0.25, 0.25, 0.25)))
        assert len({tuple(position) for position in equivalents}) == len(equivalents)

    def test_find_equivalent_muon_sites_deduplicates_across_the_cell_boundary(self) -> None:
        # The images of a site just off the origin wrap to ~0.9999; the periodic
        # distance keeps them within merge_tolerance_ang of the original without snapping.
        equivalents = find_equivalent_muon_sites(
            _structure(), [1e-4, 0.0, 0.0], merge_tolerance_ang=0.05
        )

        assert len(equivalents) == 1
        # Canonical unsnapped symmetry image (1e-4 off the origin, not snapped to (0, 0, 0)).
        assert equivalents[0] == pytest.approx((0.0, 0.0, 1e-4), abs=1e-12)

    def test_find_equivalent_muon_sites_seeds_a_site_just_below_a_face_at_zero(self) -> None:
        # Orbit generation wraps modulo 1 without snapping coordinates near cell faces, so
        # centring-related positions such as (-5e-7, 0.2, 0.3) and (0.4999995, 0.7, 0.8) in a
        # 3 Å bcc cell produce the exact same canonical unsnapped orbit.
        bcc = Structure(
            label="bcc",
            lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            species=["Fe", "Fe"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )
        near_face = find_equivalent_muon_sites(bcc, [-0.0000005, 0.2, 0.3])
        centred = find_equivalent_muon_sites(bcc, [0.4999995, 0.7, 0.8])
        assert len(near_face) == len(centred)
        for left, right in zip(near_face, centred, strict=True):
            assert left == pytest.approx(right, abs=1e-12)
        # Neither is snapped onto 0.0 or 0.5.
        assert any(abs(pos[0] - 0.4999995) < 1e-12 for pos in near_face)

    # Finite dipolar field

    def test_finite_dipolar_field_matches_axial_formula(self) -> None:
        field = calculate_finite_dipolar_field(
            positions_cart_ang=[[0.0, 0.0, 0.0]],
            moments_mu_b=[[0.0, 0.0, 1.0]],
            muon_cart_ang=[0.0, 0.0, 1.0],
        )

        expected = MU0_OVER_4PI_T_M_PER_A * 2.0 * BOHR_MAGNETON_J_PER_T / ((1e-10) ** 3)
        assert field[0] == pytest.approx(0.0)
        assert field[1] == pytest.approx(0.0)
        assert field[2] == pytest.approx(expected)

    def test_finite_dipolar_field_zero_when_muon_coincides_with_only_moment(self) -> None:
        field = calculate_finite_dipolar_field(
            positions_cart_ang=[[0.0, 0.0, 0.0]],
            moments_mu_b=[[0.0, 0.0, 1.0]],
            muon_cart_ang=[0.0, 0.0, 0.0],
        )
        assert field == (0.0, 0.0, 0.0)

    def test_finite_dipolar_field_rejects_bad_position_shape(self) -> None:
        with pytest.raises(MagneticFieldError, match="positions_cart_ang must have shape"):
            calculate_finite_dipolar_field(
                positions_cart_ang=[[0.0, 0.0]],
                moments_mu_b=[[0.0, 0.0]],
                muon_cart_ang=[0.0, 0.0, 1.0],
            )

    def test_finite_dipolar_field_rejects_mismatched_moments(self) -> None:
        with pytest.raises(MagneticFieldError, match="moments_mu_b must match"):
            calculate_finite_dipolar_field(
                positions_cart_ang=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                moments_mu_b=[[0.0, 0.0, 1.0]],
                muon_cart_ang=[0.0, 0.0, 1.0],
            )

    # Contact coupling units

    def test_contact_coupling_unit_conversion_to_muesr_acont(self) -> None:
        assert contact_coupling_to_angstrom_minus3(2.0, "angstrom^-3") == pytest.approx(2.0)
        assert contact_coupling_to_angstrom_minus3(1.0, "T_per_muB") == pytest.approx(
            1.0 / CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB
        )
        assert contact_coupling_to_angstrom_minus3(
            MUON_GAMMA_OVER_2PI_MHZ_T, "MHz_per_muB"
        ) == pytest.approx(contact_coupling_to_angstrom_minus3(1.0, "T_per_muB"))

    def test_contact_coupling_rejects_unknown_units(self) -> None:
        with pytest.raises(ValueError, match="unknown contact coupling unit"):
            contact_coupling_to_angstrom_minus3(1.0, "bananas")

    # calculate_commensurate_fields

    def test_calculate_commensurate_fields_reports_missing_muesr_cleanly(self, monkeypatch) -> None:
        def _raise():
            raise MagneticFieldDependencyError("missing muesr")

        monkeypatch.setattr(module, "_load_muesr_engines", _raise)

        with pytest.raises(MagneticFieldDependencyError, match="missing muesr"):
            calculate_commensurate_fields(
                _structure(),
                _model(),
                [_SITE_A],
                options=MagneticFieldOptions(),
            )

    def test_commensurate_fields_rejects_empty_model(self) -> None:
        with pytest.raises(MagneticFieldError, match="no non-zero Fourier components"):
            calculate_commensurate_fields(_structure(), _empty_model(), [_SITE_A])

    def test_commensurate_fields_rejects_incommensurate_model(self, monkeypatch) -> None:
        _forbid_muesr(monkeypatch)

        with pytest.raises(MagneticFieldError, match="received an incommensurate model"):
            calculate_commensurate_fields(
                _structure(),
                _model([0.12345, 0.0, 0.0]),
                [_SITE_A],
                options=MagneticFieldOptions(commensurate_max_period=8),
            )

    def test_commensurate_fields_require_a_muon_position(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon())

        with pytest.raises(MagneticFieldError, match="no muon positions provided"):
            calculate_commensurate_fields(_structure(), _model([0.0, 0.0, 0.5]), [])

    def test_nearest_host_atom_finds_the_closest_periodic_image(self) -> None:
        # Fe sits at the origin of a 3 Å cube, so (0.95, 0, 0) is 0.15 Å from its image at (1, 0, 0).
        nearest = nearest_host_atom(_two_atom_structure(), [0.95, 0.0, 0.0])

        assert nearest is not None
        assert nearest.index == 0
        assert nearest.species == "Fe"
        assert nearest.distance_ang == pytest.approx(0.15)
        assert nearest_host_atom(_structure(species=(), positions=()), [0.1, 0.1, 0.1]) is None

    def test_muon_site_clearance_names_the_nearest_atom_and_its_distance(self) -> None:
        message = muon_site_clearance_error(_two_atom_structure(), [0.5, 0.5, 0.55], label="Mu1")

        assert message == (
            "Mu1 is 0.15 Å from O (atom 2); a muon site must be at least 0.5 Å from every atom."
        )
        assert muon_site_clearance_error(_two_atom_structure(), [0.25, 0.25, 0.25]) is None
        assert MIN_MUON_ATOM_DISTANCE_ANG == 0.5

    @pytest.mark.parametrize(
        "calculate",
        [
            calculate_commensurate_fields,
            calculate_incommensurate_field_distributions,
        ],
    )
    def test_field_calculations_refuse_a_muon_site_on_an_atom(self, monkeypatch, calculate) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon())

        with pytest.raises(MagneticFieldError, match=r"site 1 is 0\.00 Å from Fe \(atom 1\)"):
            calculate(
                _two_atom_structure(),
                _model([0.0, 0.0, 0.5]),
                [[0.0, 0.0, 0.0]],
            )

    def test_dipolar_tensors_refuse_a_muon_site_within_the_minimum_distance(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, dipten=lambda *_args: [np.eye(3)])

        with pytest.raises(MagneticFieldError, match=r"Mu is 0\.30 Å from O \(atom 2\)"):
            calculate_dipolar_tensors_for_atoms(
                _two_atom_structure(),
                [MuonSite(label="Mu", initial_fractional_position=[0.6, 0.5, 0.5])],
                magnetic_ion_indices=[0],
            )

    def test_commensurate_field_calculation_merges_equivalent_k_calls(self, monkeypatch) -> None:
        model = MagneticStructureModel(
            q_basis_rlu=((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(
                MagneticComponent(
                    component_id="a",
                    label="A",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),
                    ),
                ),
                MagneticComponent(
                    component_id="b",
                    label="B",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([1.0, 0.0, 0.0])),
                    ),
                ),
            ),
        )
        calls: list[np.ndarray] = []

        def _locfield(sample, _mode, supercell, *_args, **_kwargs):
            calls.append(_unshifted_fc(sample, supercell))
            return [_Field(Dipolar=np.zeros(3), Lorentz=np.zeros(3), Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        calculate_commensurate_fields(
            _structure(),
            model,
            [_SITE_A],
            options=MagneticFieldOptions(),
        )

        # One component; the phases of q = 1/2 never read the sum at a quarter turn.
        assert len(calls) == 1
        np.testing.assert_allclose(calls[0][0].real, [1.0, 0.0, 1.0])

    def test_commensurate_fields_label_and_wrap_muon_positions(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(1, 2, 3)))

        results = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.0]),
            [
                MuonSite(label="", initial_fractional_position=[1.5, -0.25, -1e-12]),
                [0.5, 0.5, 0.5],
                MuonSite(label="Mu1", initial_fractional_position=[0.1, 0.2, 0.3]),
            ],
            options=_single_site_options(),
        )

        assert [result.site_label for result in results] == ["site 1", "site 2", "Mu1"]
        # Positions are wrapped into [0, 1), with values a rounding error below 1 snapped to 0.
        assert results[0].muon_position == pytest.approx((0.5, 0.75, 0.0))
        assert results[1].muon_position == pytest.approx((0.5, 0.5, 0.5))
        assert all(
            isinstance(value, float) for value in results[0].muon_position + results[0].dipolar
        )

    def test_commensurate_fields_expand_symmetry_equivalent_sites(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 1)))

        ungrouped = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.0]),
            [MuonSite(label="Mu", initial_fractional_position=[0.25, 0.25, 0.25])],
            options=MagneticFieldOptions(find_equivalent_sites=True, group_equivalent_sites=False),
        )

        assert len(ungrouped) == 8
        assert ungrouped[0].site_label == "Mu equiv 1"
        assert len({result.site_label for result in ungrouped}) == 8

        grouped = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.0]),
            [MuonSite(label="Mu", initial_fractional_position=[0.25, 0.25, 0.25])],
            options=MagneticFieldOptions(find_equivalent_sites=True),
        )
        assert len(grouped) == 1
        assert grouped[0].site_label == "Mu"
        assert grouped[0].multiplicity == 8
        assert len(grouped[0].members) == 8

    @pytest.mark.parametrize(
        ("values", "expected_dipolar"),
        [
            ({"Dipolar": (1, 2, 3)}, (1.0, 2.0, 3.0)),
            ({"D": (4, 5, 6)}, (4.0, 5.0, 6.0)),
            ({"Dipolar": [[7, 8, 9]]}, (7.0, 8.0, 9.0)),
            ({}, (0.0, 0.0, 0.0)),
        ],
        ids=["primary-attribute", "fallback-attribute", "single-row", "missing"],
    )
    def test_commensurate_fields_read_each_muesr_field_layout(
        self, monkeypatch, values, expected_dipolar
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(**values))

        result, *_ = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [_SITE_A],
            options=MagneticFieldOptions(),
        )

        assert result.dipolar == pytest.approx(expected_dipolar)
        assert result.contact == (0.0, 0.0, 0.0)

    def test_commensurate_fields_applies_contact_coupling_and_radius(self, monkeypatch) -> None:
        captured: dict[str, object] = {}
        field = _Field(Dipolar=(1, 0, 0), Lorentz=(0, 1, 0), Contact=(0, 0, 1))

        def _locfield(_sample, _mode, supercell, radius, **_kwargs):
            captured["supercell"] = tuple(supercell)
            captured["radius"] = radius
            field.ACont = None
            return [field]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        results = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [_SITE_A],
            options=_single_site_options(
                radius=7.5,
                include_lorentz=False,
                contact_coupling=0.42,
                demag_shape="sphere",
                applied_field=(0.0, 0.0, 0.1),
            ),
        )

        assert captured["radius"] == pytest.approx(7.5)
        # 3 Å cubic lattice with R = 7.5 Å -> ceil(7.5/3) = 3 -> 2*(3+1)+1 = 9 cells per axis.
        assert captured["supercell"] == (9, 9, 9)
        assert field.ACont == pytest.approx(0.42)
        result = results[0]
        # Lorentz excluded -> zero, contact carried through, applied field present.
        np.testing.assert_allclose(result.lorentz, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(result.contact, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(result.applied, [0.0, 0.0, 0.1])
        # The q = (0, 0, 1/2) order has no bulk magnetisation, so no demagnetizing field.
        np.testing.assert_allclose(result.demag, [0.0, 0.0, 0.0])
        assert result.calculation_parameters["radius_ang"] == pytest.approx(7.5)
        assert result.calculation_parameters["cells"] == [9, 9, 9]

    def test_commensurate_fields_derives_cells_without_calling_largest_sphere(
        self, monkeypatch
    ) -> None:
        seen: dict[str, object] = {}

        def _locfield(_sample, _mode, supercell, radius, **_kwargs):
            seen["supercell"] = tuple(supercell)
            seen["radius"] = radius
            return [_Field(Dipolar=np.zeros(3))]

        def _largest(*_a):
            raise AssertionError("find_largest_sphere should not be called")

        _install_fake_muesr(monkeypatch, locfield=_locfield, largest_sphere=_largest)

        calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [_SITE_A],
            options=MagneticFieldOptions(radius=4.0),
        )
        assert seen["radius"] == pytest.approx(4.0)
        assert seen["supercell"] == (7, 7, 7)

    # The continuum outside the Lorentz sphere, -mu0 (3 q̂q̂ - 1) . M j1(qR) / (qR) for a mode
    # at q: muesr's Lorentz term is the isotropic part, MuFinder adds -3 q̂ (q̂ . B_Lorentz).

    @pytest.mark.parametrize(
        ("q", "lorentz", "modulated"),
        [
            ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), False),
            ((0.0, 0.0, 0.25), (1.0, 1.0, -2.0), True),
            ((0.0, 0.0, 0.9), (1.0, 1.0, -2.0), True),
            ((1.0, 0.0, 0.25), (1.0, 1.0, -2.0), True),
            ((0.25, 0.0, 0.0), (-2.0, 1.0, 1.0), True),
            ((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), False),
        ],
        ids=["uniform", "along-c", "near-a-zone-centre", "shifted-by-a", "along-a", "at-G"],
    )
    def test_commensurate_lorentz_term_includes_the_continuum_along_q(
        self, monkeypatch, q, lorentz, modulated
    ) -> None:
        # The mode's shortest wavevector sets q̂: q = (0, 0, 0.9) acts as (0, 0, -0.1),
        # (1, 0, 0.25) as (0, 0, 0.25), and q = (0, 0, 1) is uniform on the lattice.
        _install_fake_muesr(
            monkeypatch,
            locfield=_fields_per_muon(
                Dipolar=(0.5, 0.0, 0.0), Lorentz=(1.0, 1.0, 1.0), Contact=(0.0, 0.0, 0.0)
            ),
        )

        result, *_ = calculate_commensurate_fields(
            _structure(), _model(q), [_SITE_A], options=_single_site_options()
        )

        assert result.dipolar == pytest.approx((0.5, 0.0, 0.0))
        assert result.lorentz == pytest.approx(lorentz)
        assert result.calculation_parameters["modulated"] is modulated
        assert MagneticFieldResult.from_json(result.to_json()).calculation_parameters == (
            result.calculation_parameters
        )

    @pytest.mark.parametrize(
        ("lattice", "q", "lorentz"),
        [
            # A sheared basis of the 3 Å simple cubic lattice: q = 0.4 a* is 0.4 x̂ / 3 Å
            # plus 2 b*, so the shortest equivalent wavevector lies along x.
            (
                [[3.0, 0.0, 0.0], [15.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
                (0.4, 0.0, 0.0),
                (-2.0, 1.0, 1.0),
            ),
            # At the zone-boundary point (1/2, 1/2, 0) four wavevectors tie; their
            # average q̂q̂ is diag(1/2, 1/2, 0).
            (3.0, (0.5, 0.5, 0.0), (-0.5, -0.5, 1.0)),
        ],
        ids=["sheared-cell", "zone-boundary-tie"],
    )
    def test_commensurate_continuum_term_uses_the_shortest_equivalent_wavevector(
        self, monkeypatch, lattice, q, lorentz
    ) -> None:
        _install_fake_muesr(
            monkeypatch,
            locfield=_fields_per_muon(
                Dipolar=(0.0, 0.0, 0.0), Lorentz=(1.0, 1.0, 1.0), Contact=(0.0, 0.0, 0.0)
            ),
        )

        result, *_ = calculate_commensurate_fields(
            _structure(lattice=lattice),
            _model(q),
            [_SITE_A],
            options=_single_site_options(),
        )

        assert result.lorentz == pytest.approx(lorentz)

    def test_commensurate_continuum_term_is_left_out_with_the_lorentz_field(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(
            monkeypatch,
            locfield=_fields_per_muon(
                Dipolar=(0.5, 0.0, 0.0), Lorentz=(1.0, 1.0, 1.0), Contact=(0.0, 0.0, 0.0)
            ),
        )

        result, *_ = calculate_commensurate_fields(
            _structure(),
            _model((0.0, 0.0, 0.25)),
            [_SITE_A],
            options=MagneticFieldOptions(include_lorentz=False),
        )

        assert result.lorentz == (0.0, 0.0, 0.0)
        assert result.total == pytest.approx((0.5, 0.0, 0.0))

    def test_distribution_lorentz_term_includes_the_continuum_along_q(self, monkeypatch) -> None:
        def _locfield(sample, mode, supercell, *_args, **_kwargs):
            assert mode == "s"
            fc = _unshifted_fc(sample, supercell)
            # First call (fc.real nonzero) returns (1, 1, 1); quadrature call (-1j*fc) returns 0.
            lorentz = (1.0, 1.0, 1.0) if np.any(np.abs(fc.real) > 1e-9) else (0.0, 0.0, 0.0)
            return [_Field(Dipolar=np.zeros(3), Lorentz=lorentz, Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _model((0.12345, 0.0, 0.0)),
            [_SITE_A],
            options=_single_site_options(),
        )

        # Continuum projection along q = (0.12345, 0, 0) turns (1, 1, 1) into (-2, 1, 1);
        # the SDW oscillates as cos(2*pi*theta) * (-2, 1, 1).
        theta = np.arange(module.PHASE_GRID_1D_SAMPLES, dtype=float) / module.PHASE_GRID_1D_SAMPLES
        expected = np.cos(2.0 * np.pi * theta)[:, None] * np.array([-2.0, 1.0, 1.0])
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)
        assert result.terms["lorentz"].mean_T == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
        assert result.terms["lorentz"].rms_T == pytest.approx(np.sqrt(6.0 / 2.0), rel=1e-12)
        assert result.calculation_parameters["modulated"] is True

    @pytest.mark.parametrize(
        ("model", "moment"),
        [(_ferromagnet, 1.0), (_antiferromagnet, -1.0)],
        ids=["ferromagnet", "antiferromagnet"],
    )
    def test_distortion_correction_matches_one_displaced_dipole(self, model, moment) -> None:
        # The Fe one cell along +x sits 1.5 Å from the muon and moves 0.1 Å away;
        # in the antiferromagnet its moment is reversed.
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )
        distortion = map_muon_distortion(_structure(), relaxed, _MU_X)

        correction = calculate_distortion_field_correction(_structure(), model(), distortion)

        assert correction[0] == pytest.approx(0.0, abs=1e-12)
        assert correction[1] == pytest.approx(0.0, abs=1e-12)
        assert correction[2] == pytest.approx(_axial_dipole_change(moment, 1.5, 1.6))

    def test_distortion_correction_is_zero_without_displacements(self) -> None:
        distortion = map_muon_distortion(
            _structure(), relaxed_muon_supercell(_structure(), (2, 2, 2), _MU_X), _MU_X
        )

        assert calculate_distortion_field_correction(
            _structure(), _antiferromagnet(), distortion
        ) == pytest.approx((0.0, 0.0, 0.0), abs=1e-15)

    def test_distortion_correction_indexes_moments_past_a_muon_marker_in_the_host(self) -> None:
        # A muon marker listed before the Fe must not shift which atom each ion takes its moment from.
        marked = host_structure(
            label="Fe+mu",
            lattice=3.0,
            species=("H:mu", "Fe"),
            positions=((0.25, 0.25, 0.25), (0.0, 0.0, 0.0)),
        )
        model = MagneticStructureModel(
            q_basis_rlu=((0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(
                MagneticComponent(
                    component_id="fe",
                    label="Fe",
                    kind="custom",
                    selector=AtomSelector.species("Fe"),
                    terms=(
                        FourierTerm((1.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),
                    ),
                ),
            ),
        )
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )
        distortion = map_muon_distortion(marked, relaxed, _MU_X)

        assert set(distortion.atom_indices.tolist()) == {1}
        correction = calculate_distortion_field_correction(marked, model, distortion)
        assert correction[2] == pytest.approx(_axial_dipole_change(-1.0, 1.5, 1.6))

    def test_commensurate_fields_add_the_distortion_correction(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 1)))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )

        corrected, _, plain, _ = calculate_commensurate_fields(
            _structure(),
            _antiferromagnet(),
            [_MU_X, _MU_X],
            options=_single_site_options(),
            distorted_structures=[relaxed, None],
        )

        change = _axial_dipole_change(-1.0, 1.5, 1.6)
        assert corrected.dipolar == pytest.approx((0.0, 0.0, 1.0))
        assert corrected.distortion == pytest.approx((0.0, 0.0, change), abs=1e-12)
        assert corrected.total == pytest.approx((0.0, 0.0, 1.0 + change))
        assert plain.distortion is None
        assert plain.total == pytest.approx((0.0, 0.0, 1.0))

    def test_distortion_correction_follows_each_symmetry_equivalent_site(self, monkeypatch) -> None:
        # The cubic host maps the x-axis site and its displaced neighbour onto the
        # y and z axes. The z moments make the z-axis image differ, so the result
        # shows the pattern was rotated rather than copied.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )

        results = calculate_commensurate_fields(
            _structure(),
            _antiferromagnet(),
            [MuonSite(label="Mu", initial_fractional_position=list(_MU_X))],
            options=MagneticFieldOptions(find_equivalent_sites=True, group_equivalent_sites=False),
            distorted_structures=[relaxed],
        )

        by_position = {
            tuple(np.round(result.muon_position, 6)): result.distortion
            for result in results
            if result.site_label.endswith("+ (0, 0, 0)")
        }
        assert set(by_position) == {(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)}
        for position in ((0.0, 0.5, 0.0), (0.0, 0.0, 0.5)):
            displaced = tuple(2.0 * value for value in position)
            direct = map_muon_distortion(
                _structure(),
                relaxed_muon_supercell(
                    _structure(), (3, 3, 3), position, {displaced: tuple(0.2 * v for v in position)}
                ),
                position,
            )
            expected = calculate_distortion_field_correction(
                _structure(), _antiferromagnet(), direct
            )
            assert by_position[position] == pytest.approx(expected, abs=1e-12)
        assert by_position[(0.0, 0.0, 0.5)][2] == pytest.approx(
            -2.0 * by_position[(0.5, 0.0, 0.0)][2]
        )

    def test_commensurate_fields_report_an_invalid_distorted_structure(self, monkeypatch) -> None:
        _forbid_muesr(monkeypatch)
        relaxed = relaxed_muon_supercell(_structure(), (2, 2, 2), _MU_X)

        with pytest.raises(MagneticFieldError, match="from the muon in the distorted structure"):
            calculate_commensurate_fields(
                _structure(),
                _model(),
                [(0.25, 0.25, 0.25)],
                distorted_structures=[relaxed],
            )

    def test_commensurate_fields_need_one_distorted_entry_per_site(self, monkeypatch) -> None:
        _forbid_muesr(monkeypatch)

        with pytest.raises(MagneticFieldError, match="one entry per muon site"):
            calculate_commensurate_fields(
                _structure(), _model(), [_MU_X, _MU_X], distorted_structures=[None]
            )

    @pytest.mark.parametrize(
        ("shift", "after"),
        [(0.6, [(1.5, 1.0)]), (0.3, [(1.5, 1.0), (1.8, -1.0)])],
        ids=["leaves-the-shell", "moves-within-the-shell"],
    )
    def test_commensurate_distortion_corrects_the_contact_term(
        self, monkeypatch, shift, after
    ) -> None:
        # The muon sits between two Fe 1.5 Å away with opposite moments. Moving the
        # +x one out of the 2 Å contact radius leaves only the other in the shell;
        # moving it less reweights the pair by 1/r^3.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (shift, 0.0, 0.0)}
        )
        options = MagneticFieldOptions(contact_coupling=0.1, nnn=2, rcont=2.0)

        result, *_ = calculate_commensurate_fields(
            _structure(),
            _antiferromagnet(),
            [_MU_X],
            options=options,
            distorted_structures=[relaxed],
        )

        dipolar_change = _axial_dipole_change(-1.0, 1.5, 1.5 + shift)
        contact_change = _contact_change(0.1, [(1.5, 1.0), (1.5, -1.0)], after)
        assert result.distortion == pytest.approx(
            (0.0, 0.0, dipolar_change + contact_change), abs=1e-12
        )

    def test_distortion_without_a_contact_coupling_leaves_the_contact_term(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.6, 0.0, 0.0)}
        )

        result, *_ = calculate_commensurate_fields(
            _structure(),
            _antiferromagnet(),
            [_MU_X],
            options=MagneticFieldOptions(nnn=2, rcont=2.0),
            distorted_structures=[relaxed],
        )

        assert result.distortion == pytest.approx(
            (0.0, 0.0, _axial_dipole_change(-1.0, 1.5, 2.1)), abs=1e-12
        )

    def test_contact_distortion_needs_the_shell_inside_the_relaxed_supercell(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(_structure(), (2, 2, 2), _MU_X)

        # Fewer than 50 ions lie within 10 Å of the muon, so the shell reaches the radius.
        with pytest.raises(
            MagneticFieldError,
            match=r"contact shell reaches 10\.00 Å.*a smaller Contact radius \(only \d+ magnetic ions",
        ):
            calculate_commensurate_fields(
                _structure(),
                _antiferromagnet(),
                [_MU_X],
                options=MagneticFieldOptions(contact_coupling=0.1, nnn=50),
                distorted_structures=[relaxed],
            )

    def test_a_full_contact_shell_past_the_relaxed_supercell_asks_for_fewer_neighbours(
        self,
        monkeypatch,
    ) -> None:
        # The four Fe after the two 1.5 Å from the muon lie 3.35 Å away, past the 2x2x2 supercell.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(_structure(), (2, 2, 2), _MU_X)

        with pytest.raises(
            MagneticFieldError, match=r"contact shell reaches 3\.35 Å.*fewer Contact neighbours"
        ):
            calculate_commensurate_fields(
                _structure(),
                _antiferromagnet(),
                [_MU_X],
                options=MagneticFieldOptions(contact_coupling=0.1, nnn=6),
                distorted_structures=[relaxed],
            )

    def test_contact_distortion_tie_is_resolved_by_including_the_whole_tied_set(
        self, monkeypatch
    ) -> None:
        # The two Fe that tie 1.5 Å from the muon for one place both fit in a two-place shell.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(_structure(), (3, 3, 3), _MU_X)
        options = MagneticFieldOptions(contact_coupling=0.1, nnn=2, rcont=2.0)

        result, *_ = calculate_commensurate_fields(
            _structure(),
            _antiferromagnet(),
            [_MU_X],
            options=options,
            distorted_structures=[relaxed],
        )

        assert result.distortion == pytest.approx((0.0, 0.0, 0.0), abs=1e-15)

    def test_distribution_checks_the_contact_shell_before_any_lattice_sum(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(
            monkeypatch, locfield=lambda *_a, **_k: pytest.fail("no lattice sum should run")
        )

        with pytest.raises(MagneticFieldError, match="contact shell reaches"):
            calculate_incommensurate_field_distributions(
                _structure(),
                _circular_helix_model(),
                [_MU_X],
                options=MagneticFieldOptions(contact_coupling=0.1, nnn=50),
                distorted_structures=[relaxed_muon_supercell(_structure(), (2, 2, 2), _MU_X)],
            )

    @pytest.mark.parametrize("coupling", [None, 0.1], ids=["dipolar", "with-contact"])
    def test_distribution_of_a_uniform_order_gets_the_commensurate_correction(
        self, monkeypatch, coupling
    ) -> None:
        # A q = 0 order runs through the distribution path as a single phase.
        _install_fake_muesr(monkeypatch, locfield=_zero_field_locfield)
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.3, 0.1, 0.0)}
        )
        options = _single_site_options(contact_coupling=coupling, rcont=2.0)

        (distribution,) = calculate_incommensurate_field_distributions(
            _structure(), _ferromagnet(), [_MU_X], options=options, distorted_structures=[relaxed]
        )
        (commensurate,) = calculate_commensurate_fields(
            _structure(), _ferromagnet(), [_MU_X], options=options, distorted_structures=[relaxed]
        )

        assert np.linalg.norm(commensurate.distortion) > 1e-3
        np.testing.assert_allclose(
            distribution.fields_T, [commensurate.distortion], rtol=1e-12, atol=1e-15
        )

    def test_distribution_without_displacements_is_unchanged(self, monkeypatch) -> None:
        result = _helix_distribution(
            monkeypatch,
            relaxed_muon_supercell(_structure(), (3, 3, 3), _MU_X),
            contact_coupling=0.1,
        )

        np.testing.assert_allclose(result.fields_T, 0.0, atol=1e-15)
        assert result.calculation_parameters["distortion_corrected"] is True
        assert MagneticFieldDistributionResult.from_json(result.to_json()).calculation_parameters[
            "distortion_corrected"
        ]

    def test_distribution_correction_walks_the_helix_phase(self, monkeypatch) -> None:
        # One Fe moves along the muon-Fe axis; its helical moment turns in the ab
        # plane with the phase, so the correction is that one dipole change, rotated.
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )

        result = _helix_distribution(monkeypatch, relaxed)

        magnitudes = np.linalg.norm(result.fields_T, axis=1)
        radial = 2.0 * abs(_axial_dipole_change(1.0, 1.5, 1.6))
        transverse = abs(_axial_dipole_change(1.0, 1.5, 1.6))
        assert np.all(magnitudes <= radial * (1.0 + 1e-9))
        assert np.all(magnitudes >= transverse * (1.0 - 1e-9))
        assert magnitudes.max() > 0.99 * radial
        assert magnitudes.min() < 1.01 * transverse
        assert result.terms["dipolar"].rms_T > 0.0
        assert {check.setting for check in result.convergence} == {
            "phase_sample_count",
            "histogram_bins",
        }

    def test_demag_field_is_zero_without_a_sample_shape(self, monkeypatch) -> None:
        assert _commensurate_demag(monkeypatch) == (0.0, 0.0, 0.0)

    def test_demag_field_for_a_sphere_is_a_third_of_the_bulk_magnetisation(
        self, monkeypatch
    ) -> None:
        assert _commensurate_demag(monkeypatch, demag_shape="sphere") == pytest.approx(
            tuple(-_bulk_field() / 3.0)
        )

    @pytest.mark.parametrize(
        ("axis", "index"),
        [
            ("a", 0),
            ("x", 0),
            ("A", 0),
            ("b", 1),
            ("y", 1),
            ("c", 2),
            ("z", 2),
            ("unknown", 2),
            (" a", 2),
        ],
    )
    def test_demag_field_for_infinite_plate_acts_along_the_normal(
        self, monkeypatch, axis: str, index: int
    ) -> None:
        expected = [0.0, 0.0, 0.0]
        expected[index] = -_bulk_field()[index]

        demag = _commensurate_demag(
            monkeypatch, demag_shape="infinite_plate", plate_normal_axis=axis
        )

        assert demag == pytest.approx(tuple(expected))

    @pytest.mark.parametrize(
        ("demag_shape", "plate_normal_axis", "sample"),
        [
            ("sphere", "c", DemagnetizingSample(shape="sphere")),
            ("Sphere ", "c", DemagnetizingSample(shape="sphere")),
            *(
                (shape, axis, DemagnetizingSample(shape="infinite_plate", plate_normal_axis=axis))
                for shape in ("infinite_plate", "plate", "infinite plate")
                for axis in ("a", "b", "c", "x", "y", "z")
            ),
            (
                "plate",
                "unknown",
                DemagnetizingSample(shape="infinite_plate", plate_normal_axis="c"),
            ),
        ],
    )
    def test_demag_shape_gives_the_same_field_as_the_equivalent_sample(
        self, monkeypatch, demag_shape: str, plate_normal_axis: str, sample: DemagnetizingSample
    ) -> None:
        by_shape = _commensurate_demag(
            monkeypatch, demag_shape=demag_shape, plate_normal_axis=plate_normal_axis
        )

        assert by_shape == _commensurate_demag(monkeypatch, demag_sample=sample)

    def test_demag_sample_takes_precedence_over_demag_shape(self, monkeypatch) -> None:
        demag = _commensurate_demag(
            monkeypatch,
            demag_shape="plate",
            plate_normal_axis="a",
            demag_sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 1.0, 1.0)),
        )

        assert demag == pytest.approx(tuple(-_bulk_field() / 3.0))

    def test_demag_field_of_an_oriented_sample_uses_the_rotated_tensor(self, monkeypatch) -> None:
        # A plate normal to (110) of the cubic cell takes only the [110] part of mu0 M.
        plate = DemagnetizingSample.oriented(
            np.eye(3) * 3.0, (1.0, 1.0, 0.0), (0.0, 0.0, 1.0), shape="infinite_plate"
        )
        normal = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)

        demag = _commensurate_demag(monkeypatch, demag_sample=plate)

        assert demag == pytest.approx(tuple(-normal * (normal @ _bulk_field())))

    def test_demag_field_of_a_photographed_plate_uses_its_fourier_tensor(self, monkeypatch) -> None:
        x = (np.arange(48) + 0.5) / 48 * 2.0 - 1.0
        outline = x[:, None] ** 2 + (x[None, :] / 0.8) ** 2 <= 1.0
        plate = DemagnetizingSample.image_plate(outline, (5.0, 4.0), 0.1)

        demag = _commensurate_demag(monkeypatch, demag_sample=plate)

        tensor = principal_demagnetizing_tensor(plate)
        assert tensor[2, 2] > 0.9
        assert demag == pytest.approx(tuple(-tensor @ _bulk_field()))

    def test_demag_field_is_refused_when_the_plate_tensor_has_a_bad_trace(
        self, monkeypatch
    ) -> None:
        transform = demagnetization_module.scipy_fft.rfft2
        monkeypatch.setattr(
            demagnetization_module.scipy_fft, "rfft2", lambda *a, **kw: 0.9 * transform(*a, **kw)
        )
        # A shape no other test uses, so the cached tensor of a good run is not reused.
        plate = DemagnetizingSample.image_plate(np.ones((8, 8), dtype=bool), (3.0, 2.7), 0.123)

        with pytest.raises(DemagnetizationError, match="rather than 1"):
            _commensurate_demag(monkeypatch, demag_sample=plate)

    def test_demag_field_is_zero_for_order_without_a_uniform_moment(self, monkeypatch) -> None:
        # An antiferromagnet has no bulk magnetisation, whatever Lorentz field muesr reports.
        demag = _commensurate_demag(
            monkeypatch, _single_q_model((0.0, 0.0, 0.5), _UNIFORM_MOMENT), demag_shape="sphere"
        )

        assert demag == (0.0, 0.0, 0.0)

    def test_demag_field_counts_order_at_a_reciprocal_lattice_vector_as_uniform(
        self, monkeypatch
    ) -> None:
        # q = (1, 0, 0) gives every cell the same moment, so it magnetises the sample.
        demag = _commensurate_demag(
            monkeypatch, _single_q_model((1.0, 0.0, 0.0), _UNIFORM_MOMENT), demag_shape="sphere"
        )

        assert demag == pytest.approx(tuple(-_bulk_field() / 3.0))

    def test_demag_field_rejects_unknown_shape(self, monkeypatch) -> None:
        with pytest.raises(MagneticFieldError, match="unknown demagnetising shape"):
            _commensurate_demag(monkeypatch, demag_shape="cube")

    def test_measured_magnetisation_replaces_the_model_uniform_moment(self, monkeypatch) -> None:
        demag = _commensurate_demag(
            monkeypatch, demag_shape="sphere", measured_magnetization=_MEASURED_MOMENT
        )

        assert demag == pytest.approx(tuple(-_bulk_field(_MEASURED_MOMENT) / 3.0))

    def test_measured_magnetisation_gives_a_demag_field_for_order_without_a_uniform_moment(
        self,
        monkeypatch,
    ) -> None:
        demag = _commensurate_demag(
            monkeypatch,
            _single_q_model((0.0, 0.0, 0.5), _UNIFORM_MOMENT),
            demag_shape="infinite_plate",
            plate_normal_axis="c",
            measured_magnetization=_MEASURED_MOMENT,
        )

        assert demag == pytest.approx((0.0, 0.0, -_bulk_field(_MEASURED_MOMENT)[2]))

    def test_measured_magnetisation_has_no_effect_without_a_sample_shape(self, monkeypatch) -> None:
        assert _commensurate_demag(monkeypatch, measured_magnetization=_MEASURED_MOMENT) == (
            0.0,
            0.0,
            0.0,
        )

    def test_measured_magnetisation_counts_formula_units_per_cell(self, monkeypatch) -> None:
        # Two Fe atoms in the (3 Å)^3 cell are two formula units of Fe.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Lorentz=(5, 6, 7)))
        (result,) = calculate_commensurate_fields(
            host_structure(label="Fe2", lattice=3.0, species=("Fe", "Fe"), positions=BODY_CENTRE),
            _single_q_model((0.0, 0.0, 0.0), _UNIFORM_MOMENT),
            [_SITE_A],
            options=MagneticFieldOptions(
                demag_shape="sphere",
                measured_magnetization=_MEASURED_MOMENT,
            ),
        )

        assert result.demag == pytest.approx(tuple(-2.0 * _bulk_field(_MEASURED_MOMENT) / 3.0))

    @pytest.mark.parametrize(
        ("measured", "message"),
        [
            (1.0, "three-vector"),
            ((1.0, 2.0), "three-vector"),
            ((1.0, float("nan"), 0.0), "finite"),
            ((1.0, float("inf"), 0.0), "finite"),
            (("x", 0.0, 0.0), "three numbers"),
        ],
    )
    def test_measured_magnetisation_is_validated(self, monkeypatch, measured, message) -> None:
        with pytest.raises(MagneticFieldError, match=message):
            _commensurate_demag(monkeypatch, demag_shape="sphere", measured_magnetization=measured)

    def test_measured_magnetisation_applies_to_every_commensurate_translation(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)

        results = calculate_commensurate_fields(
            _structure(),
            _circular_helix_model((1.0 / 3.0, 0.0, 0.0)),
            [_SITE_A],
            options=MagneticFieldOptions(
                demag_shape="sphere", measured_magnetization=_MEASURED_MOMENT
            ),
        )

        assert len(results) == 3
        for result in results:
            assert result.demag == pytest.approx(tuple(-_bulk_field(_MEASURED_MOMENT) / 3.0))

    # Dipolar tensors

    def test_calculate_dipolar_tensors_for_atoms_uses_explicit_selector(self, monkeypatch) -> None:
        calls: dict[str, object] = {}

        def _dipten(sample, supercell, radius):
            calls["supercell"] = tuple(supercell)
            calls["muons"] = list(sample.muons)
            calls["fc"] = np.asarray(sample.mm.fc).copy()
            calls["radius"] = radius
            return [np.eye(3)]

        _install_fake_muesr(monkeypatch, dipten=_dipten)

        results = calculate_dipolar_tensors_for_atoms(
            _two_atom_structure(),
            [_SITE_A],
            magnetic_ion_selector=AtomSelector.species("Fe"),
            options=_single_site_options(radius=12.0),
        )

        assert calls["supercell"] == (11, 11, 11)
        assert calls["radius"] == pytest.approx(12.0)
        assert calls["muons"] == [(0.25, 0.25, 0.25)]
        assert calls["fc"].shape == (2, 3)
        assert calls["fc"][0, 2] == pytest.approx(1.0)
        assert calls["fc"][1, 2] == pytest.approx(0.0)
        assert results[0].site_label == "A"
        assert results[0].muon_position == pytest.approx((0.25, 0.25, 0.25))
        # muesr's tensor is in Å^-3; the result carries it in T/mu_B.
        expected = DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 * np.eye(3)
        assert DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 == pytest.approx(0.9274, abs=1e-4)
        assert np.asarray(results[0].tensor_T_per_muB) == pytest.approx(expected)
        assert np.asarray(results[0].to_json()["dipolar_tensor_T_per_muB"]) == pytest.approx(
            expected
        )

    def test_calculate_dipolar_tensors_for_atoms_dedupes_and_sorts_indices(
        self, monkeypatch
    ) -> None:
        captured: dict[str, np.ndarray] = {}

        def _dipten(sample, *_args):
            captured["fc"] = np.asarray(sample.mm.fc).copy()
            return [np.eye(3)]

        _install_fake_muesr(monkeypatch, dipten=_dipten)

        calculate_dipolar_tensors_for_atoms(
            _two_atom_structure(),
            [_SITE_A],
            magnetic_ion_indices=[1, 0, 1],
            options=_single_site_options(),
        )

        np.testing.assert_allclose(captured["fc"][:, 2].real, [1.0, 1.0])

    @pytest.mark.parametrize(
        ("selection", "message"),
        [
            ({"magnetic_ion_indices": []}, "choose at least one magnetic ion"),
            ({}, "choose at least one magnetic ion"),
            (
                {"magnetic_ion_indices": [0], "magnetic_ion_selector": AtomSelector.species("Fe")},
                "not both",
            ),
            ({"magnetic_ion_indices": ["not-an-int"]}, "must be integers"),
            ({"magnetic_ion_indices": [5]}, "out-of-range atom index"),
        ],
        ids=["empty-indices", "no-selection", "both", "non-integer", "out-of-range"],
    )
    def test_calculate_dipolar_tensors_for_atoms_validates_magnetic_ion_selection(
        self, monkeypatch, selection, message
    ) -> None:
        _forbid_muesr(monkeypatch)

        with pytest.raises(MagneticFieldError, match=message):
            calculate_dipolar_tensors_for_atoms(
                _two_atom_structure(), [[0.25, 0.25, 0.25]], **selection
            )

    @pytest.mark.parametrize(
        ("tensors", "message"),
        [
            ([np.zeros((2, 2))], "unexpected dipolar tensor shape"),
            ([np.eye(3), np.eye(3)], "unexpected number of dipolar tensors"),
        ],
        ids=["bad-shape", "wrong-count"],
    )
    def test_calculate_dipolar_tensors_for_atoms_rejects_malformed_muesr_output(
        self, monkeypatch, tensors, message
    ) -> None:
        _install_fake_muesr(monkeypatch, dipten=lambda *_args: tensors)

        with pytest.raises(MagneticFieldError, match=message):
            calculate_dipolar_tensors_for_atoms(
                _two_atom_structure(),
                [_SITE_A],
                magnetic_ion_indices=[0],
                options=_single_site_options(),
            )


# calculate_incommensurate_field_distributions: term breakdown and phase sampling


def _helix_term_locfield(sample, mode, *_args, **_kwargs):
    """A fake ``locfield`` whose dipolar term rotates in the ab plane (0.2 T) and whose
    Lorentz and contact terms are constant along c via a separate uniform component or test offset."""

    assert mode == "s"
    if not np.any(np.abs(np.asarray(sample.mm.k, dtype=float)) > 1e-12):
        return [
            _Field(Dipolar=(0.0, 0.0, 0.0), Lorentz=(0.0, 0.0, 0.01), Contact=(0.0, 0.0, -0.03))
        ]
    dipolar = 0.2 * np.asarray(sample.mm.fc, dtype=complex)[0].real
    return [_Field(Dipolar=dipolar, Lorentz=(0.0, 0.0, 0.0), Contact=(0.0, 0.0, 0.0))]


def _helix_with_uniform_model() -> MagneticStructureModel:
    return MagneticStructureModel(
        q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(
            _helix("helix", (1.0, 0.0, 0.0)),
            MagneticComponent(
                component_id="uniform",
                label="Uniform",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),),
            ),
        ),
    )


def _helix_term_distribution(monkeypatch, **overrides) -> MagneticFieldDistributionResult:
    _install_fake_muesr(monkeypatch, locfield=_helix_term_locfield)
    options = {
        "demag_shape": "infinite_plate",
        "plate_normal_axis": "a",
        "measured_magnetization": _MEASURED_MOMENT,
        "applied_field": (0.0, 0.0, 0.05),
    }
    options.update(overrides)
    return calculate_incommensurate_field_distributions(
        _structure(),
        _helix_with_uniform_model(),
        [_SITE_A],
        options=_single_site_options(**options),
    )[0]


def _capture_phase_samples(monkeypatch) -> list[np.ndarray]:
    captured: list[np.ndarray] = []
    build = module._sample_phases

    def _build(*args, **kwargs):
        samples = build(*args, **kwargs)
        captured.append(samples.continuous_turns)
        return samples

    monkeypatch.setattr(module, "_sample_phases", _build)
    return captured


def _helix_beside_a_listed_wave() -> MagneticStructureModel:
    return MagneticStructureModel(
        q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.0, 0.25), (0.0, 0.0, 0.0)),
        components=(
            _helix("incommensurate", (1.0, 0.0, 0.0)),
            MagneticComponent(
                component_id="listed",
                label="listed",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(FourierTerm((0.0, 1.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),),
            ),
        ),
    )


def _zero_lookup_locfield(sample, mode, *_args, **_kwargs):
    """A fake commensurate ``locfield`` whose fields are all zero."""

    assert mode == "s"
    return [
        _Field(Dipolar=np.zeros(3), Lorentz=np.zeros(3), Contact=np.zeros(3)) for _ in sample.muons
    ]


# Compact distribution storage and legacy compatibility


def _phase_recording_locfield(sample, mode, supercell, *_args, **_kwargs):
    """A fake commensurate ``locfield``: the real part of the first ion's Fourier component."""

    assert mode == "s"
    component = _unshifted_fc(sample, supercell)[0].real
    return [
        _Field(Dipolar=component, Lorentz=(0.0, 0.0, 1.0), Contact=(0.0, 0.0, 0.0))
        for _ in sample.muons
    ]


# Cancelling a field calculation: ``should_cancel`` is asked between its stages

# A Fourier-method plate no other test uses, so its tensor is calculated, not read from the cache.
_CANCELLABLE_PLATE = DemagnetizingSample.image_plate(np.ones((8, 8), dtype=bool), (1.3, 1.1), 0.37)


def _cancellable_field_calculation(
    kind: str, monkeypatch, sums: list[int], demag_sample: DemagnetizingSample = _CANCELLABLE_PLATE
):
    """One of the calculations the page runs, counting its lattice sums in ``sums``."""

    def _counted(*args, **kwargs):
        sums.append(1)
        return _phase_recording_locfield(*args, **kwargs)

    _install_fake_muesr(monkeypatch, locfield=_counted)
    options = MagneticFieldOptions(
        find_equivalent_sites=True,
        demag_sample=demag_sample,
    )
    calculate, model = {
        "commensurate": (calculate_commensurate_fields, _circular_helix_model((1 / 3, 0.0, 0.0))),
        "distribution": (
            calculate_incommensurate_field_distributions,
            _helix_beside_a_listed_wave(),
        ),
    }[kind]
    return partial(calculate, _structure(), model, [_SITE_A], options=options)


_FIELD_CALCULATIONS = ("commensurate", "distribution")


class TestMagneticFieldsDistributionsSamplingAndCancel:
    # calculate_incommensurate_field_distributions: options and validation

    def test_incommensurate_distribution_options_use_automatic_defaults(self) -> None:
        options = MagneticFieldOptions()

        assert options.radius == pytest.approx(100.0)
        assert module.PHASE_GRID_1D_SAMPLES == 2**15
        assert module.PHASE_GRID_2D_AXIS == 512
        assert module.PHASE_SOBOL_SAMPLES == 2**18
        assert module.automatic_histogram_bins(100) == 64
        assert module.automatic_histogram_bins(32_768) == 655
        assert module.automatic_histogram_bins(262_144) == 1024

    def test_incommensurate_distribution_rejects_non_positive_radius(self) -> None:
        with pytest.raises(MagneticFieldError, match="positive"):
            calculate_incommensurate_field_distributions(
                _structure(),
                _model([0.12345, 0.0, 0.0]),
                [_SITE_A],
                options=MagneticFieldOptions(radius=0.0),
            )

    def test_incommensurate_distribution_rejects_non_finite_fields(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(np.inf, 0.0, 0.0)))

        with pytest.raises(MagneticFieldError, match="non-finite magnitudes"):
            calculate_incommensurate_field_distributions(
                _structure(),
                _circular_helix_model(),
                [_SITE_A],
            )

    # calculate_incommensurate_field_distributions: exact harmonic coefficients

    def test_incommensurate_distribution_evaluates_elliptical_components_directly_in_s_mode(
        self,
        monkeypatch,
    ) -> None:
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(
                MagneticComponent(
                    component_id="elliptical",
                    label="Elliptical",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm(
                            (1.0, 0.0, 0.0),
                            ComplexVector(real=(1.0, 0.2, 0.0), imaginary=(0.3, 0.5, 0.1)),
                        ),
                    ),
                ),
            ),
        )
        captured_fcs: list[np.ndarray] = []

        def _locfield(sample, mode, supercell, *_args, **_kwargs):
            assert mode == "s"
            fc = _unshifted_fc(sample, supercell)
            captured_fcs.append(fc)
            return [_Field(Dipolar=fc[0].real, Lorentz=np.zeros(3), Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=_single_site_options(),
        )

        # Exact (C, S) needs only two commensurate sums (fc and -1j*fc), without helix splitting.
        assert len(captured_fcs) == 2
        np.testing.assert_allclose(captured_fcs[0][0], [1.0 + 0.3j, 0.2 + 0.5j, 0.1j], atol=1e-12)
        np.testing.assert_allclose(captured_fcs[1][0], -1j * captured_fcs[0][0], atol=1e-12)
        theta = 2.0 * np.pi * np.arange(module.PHASE_GRID_1D_SAMPLES) / module.PHASE_GRID_1D_SAMPLES
        expected = np.cos(theta)[:, None] * np.array([1.0, 0.2, 0.0]) + np.sin(theta)[
            :, None
        ] * np.array([0.3, 0.5, 0.1])
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)

    @pytest.mark.parametrize(
        ("values", "expected_cos"),
        [
            ({"Dipolar": (1.0, 2.0, 3.0)}, (1.0, 2.0, 3.0)),
            ({"D": (1.0, 2.0, 3.0)}, (1.0, 2.0, 3.0)),
            ({"Dipolar": [[1.0, 2.0, 3.0]]}, (1.0, 2.0, 3.0)),
            ({}, (0.0, 0.0, 0.0)),
        ],
        ids=["single-vector", "fallback-attribute", "single-row", "missing"],
    )
    def test_incommensurate_distribution_reads_each_muesr_field_layout(
        self, monkeypatch, values, expected_cos
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(**values))

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _circular_helix_model(),
            [_SITE_A],
        )

        theta = 2.0 * np.pi * np.arange(module.PHASE_GRID_1D_SAMPLES) / module.PHASE_GRID_1D_SAMPLES
        expected = (np.cos(theta) + np.sin(theta))[:, None] * np.asarray(expected_cos)
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)
        assert int(np.sum(result.histogram_counts)) == module.PHASE_GRID_1D_SAMPLES

    def test_incommensurate_distribution_rejects_unexpected_muesr_field_shape(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=np.zeros((2, 3))))

        with pytest.raises(MagneticFieldError, match="unexpected field shape"):
            calculate_incommensurate_field_distributions(
                _structure(),
                _circular_helix_model(),
                [_SITE_A],
            )

    # calculate_incommensurate_field_distributions: phase sampling

    def test_incommensurate_distribution_combines_independent_multi_q_phase_grid(
        self, monkeypatch
    ) -> None:
        def _locfield(sample, mode, supercell, *_args, **_kwargs):
            assert mode == "s"
            scale = 10.0 if abs(float(sample.mm.k[1])) > 0.0 else 1.0
            vec = scale * _unshifted_fc(sample, supercell)[0].real
            return [_Field(Dipolar=vec, Lorentz=np.zeros(3), Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        result = calculate_incommensurate_field_distributions(
            _structure(),
            _two_q_helix_model(),
            [_SITE_A],
            options=_single_site_options(),
        )[0]

        assert result.fields_T.shape == (module.PHASE_GRID_2D_AXIS**2, 3)
        assert result.calculation_parameters["phase_sampling"] == "grid"
        assert result.calculation_parameters["resolved_phase_sampling"] == "grid"
        assert result.calculation_parameters["independent_q_indices"] == [0, 1]
        assert result.calculation_parameters["phase_sample_count"] == module.PHASE_GRID_2D_AXIS**2
        assert result.calculation_parameters["histogram_bins"] == 1024
        # Spot-check a few (i, j) grid points against cos/sin formula.
        n = module.PHASE_GRID_2D_AXIS
        for i, j in ((0, 0), (17, 43), (n - 1, n // 2)):
            t1 = 2.0 * np.pi * i / n
            t2 = 2.0 * np.pi * j / n
            expected = np.array(
                [np.cos(t1) + 10.0 * np.cos(t2), np.sin(t1) + 10.0 * np.sin(t2), 0.0]
            )
            np.testing.assert_allclose(result.fields_T[i * n + j], expected, atol=1e-12)

    def test_incommensurate_distribution_uses_sobol_for_three_or_more_dimensions(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(module, "PHASE_SOBOL_SAMPLES", 64)
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.34567)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )

        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=MagneticFieldOptions(random_seed=42)
        )

        assert result.fields_T.shape == (64, 3)
        assert result.calculation_parameters["resolved_phase_sampling"] == "sobol"
        assert result.calculation_parameters["phase_sampling"] == "sobol"
        assert result.calculation_parameters["phase_sampling_seed"] == 42
        assert result.calculation_parameters["histogram_bins"] == 64
        payload = json.loads(json.dumps(result.to_json()))
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload
        restored = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(restored.fields_T, result.fields_T)

    def test_incommensurate_distribution_ignores_unused_q_basis_rows(self, monkeypatch) -> None:
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.0)),
            components=(_helix("q1", (1.0, 0.0, 0.0)),),
        )
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0.0, 0.0, 0.0)))

        result = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
        )[0]

        assert result.fields_T.shape == (module.PHASE_GRID_1D_SAMPLES, 3)
        assert result.calculation_parameters["independent_q_indices"] == [0]
        assert result.calculation_parameters["phase_sample_count"] == module.PHASE_GRID_1D_SAMPLES

    def test_incommensurate_distribution_collapses_dependent_physical_q_rows(
        self, monkeypatch
    ) -> None:
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.24690, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(_helix("q1", (1.0, 0.0, 0.0)), _helix("q2", (0.0, 1.0, 0.0))),
        )

        def _locfield(sample, mode, supercell, *_args, **_kwargs):
            assert mode == "s"
            scale = 10.0 if float(sample.mm.k[0]) > 0.2 else 1.0
            vec = scale * _unshifted_fc(sample, supercell)[0].real
            return [_Field(Dipolar=vec, Lorentz=np.zeros(3), Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        result = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=_single_site_options(),
        )[0]

        assert result.fields_T.shape == (module.PHASE_GRID_1D_SAMPLES, 3)
        theta = 2.0 * np.pi * np.arange(module.PHASE_GRID_1D_SAMPLES) / module.PHASE_GRID_1D_SAMPLES
        expected = np.column_stack(
            [
                np.cos(theta) + 10.0 * np.cos(2.0 * theta),
                np.sin(theta) + 10.0 * np.sin(2.0 * theta),
                np.zeros_like(theta),
            ]
        )
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)
        assert result.calculation_parameters["independent_q_indices"] == [0, 1]
        assert result.calculation_parameters["phase_sample_count"] == module.PHASE_GRID_1D_SAMPLES

    def test_incommensurate_distribution_samples_a_commensurate_component_at_each_translation(
        self,
        monkeypatch,
    ) -> None:
        # The q = 1/2 wave takes both its phases at every phase of the helix, not only T = 0.
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 0.0)),
            components=(
                _helix("incommensurate", (1.0, 0.0, 0.0)),
                MagneticComponent(
                    component_id="commensurate",
                    label="commensurate",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm((0.0, 1.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 1.0])),
                    ),
                ),
            ),
        )

        def _locfield(sample, mode, *_args, **_kwargs):
            assert mode == "s"
            if abs(float(sample.mm.k[2]) - 0.5) < 1e-6:
                return [_Field(Dipolar=(0.0, 0.0, 7.0))]
            return [_Field(Dipolar=np.asarray(sample.mm.fc, dtype=complex)[0].real)]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=_single_site_options(),
        )

        np.testing.assert_allclose(
            result.calculation_parameters["phase_basis_rlu"], [[0.12345, 0.0, 0.0]]
        )
        assert result.calculation_parameters["listed_phase_q_rlu"] == [[0.0, 0.0, 0.5]]
        assert result.fields_T.shape == (2 * module.PHASE_GRID_1D_SAMPLES, 3)
        np.testing.assert_allclose(result.fields_T[:6, 2], [7.0, -7.0, 7.0, -7.0, 7.0, -7.0])
        # Exact bit-for-bit reload from compact harmonic storage.
        payload = json.loads(json.dumps(result.to_json()))
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload
        restored = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(restored.fields_T, result.fields_T)

    def test_incommensurate_distribution_of_commensurate_model_takes_each_translation(
        self,
        monkeypatch,
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0.0, 0.0, 2.0)))

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [_SITE_A],
        )

        assert result.calculation_parameters["phase_basis_rlu"] == []
        assert result.calculation_parameters["phase_sample_count"] == 2
        np.testing.assert_allclose(result.fields_T, [[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])

    def test_incommensurate_distribution_sobol_sampling_is_seeded(self, monkeypatch) -> None:
        monkeypatch.setattr(module, "PHASE_SOBOL_SAMPLES", 64)
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.34567)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )
        options = MagneticFieldOptions(random_seed=123)

        first = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=options
        )
        second = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=options
        )

        assert first[0].fields_T.shape == (64, 3)
        np.testing.assert_array_equal(first[0].fields_T, second[0].fields_T)

    def test_incommensurate_distribution_keeps_the_mean_and_rms_of_each_term(
        self, monkeypatch
    ) -> None:
        result = _helix_term_distribution(monkeypatch)

        assert tuple(result.terms) == ("dipolar", "lorentz", "contact", "demag", "applied")
        # The rotating dipolar term averages to zero while every sample has 0.2 T of it.
        assert result.terms["dipolar"].mean_T == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
        assert result.terms["dipolar"].rms_T == pytest.approx(0.2)
        assert result.terms["lorentz"].mean_T == pytest.approx((0.0, 0.0, 0.01))
        assert result.terms["lorentz"].rms_T == pytest.approx(0.01)
        assert result.terms["contact"].mean_T == pytest.approx((0.0, 0.0, -0.03))
        demag = np.array([-_bulk_field(_MEASURED_MOMENT)[0], 0.0, 0.0])
        np.testing.assert_allclose(result.demag_T, demag, atol=1e-15)
        assert result.terms["demag"].rms_T == pytest.approx(float(np.linalg.norm(demag)))
        assert result.applied_T == pytest.approx((0.0, 0.0, 0.05))
        assert result.terms["applied"].rms_T == pytest.approx(0.05)
        summed = np.sum([term.mean_T for term in result.terms.values()], axis=0)
        np.testing.assert_allclose(summed, np.mean(result.fields_T, axis=0), atol=1e-15)
        assert result.total_rms_T == pytest.approx(
            float(np.sqrt(np.mean(np.sum(result.fields_T**2, axis=1))))
        )

    def test_incommensurate_distribution_sums_dipolar_and_lorentz_sample_by_sample(
        self,
        monkeypatch,
    ) -> None:
        result = _helix_term_distribution(monkeypatch)

        # The rotating 0.2 T dipolar field and the constant 0.01 T Lorentz field are
        # perpendicular in every sample, so their sum has an RMS of hypot(0.2, 0.01).
        assert result.calculation_parameters["modulated"] is True
        assert result.dipolar_lorentz is not None
        assert result.dipolar_lorentz.mean_T == pytest.approx((0.0, 0.0, 0.01), abs=1e-12)
        assert result.dipolar_lorentz.rms_T == pytest.approx(float(np.hypot(0.2, 0.01)))

    def test_incommensurate_distribution_without_lorentz_keeps_a_zero_lorentz_term(
        self,
        monkeypatch,
    ) -> None:
        result = _helix_term_distribution(monkeypatch, include_lorentz=False)

        assert result.terms["lorentz"].mean_T == (0.0, 0.0, 0.0)
        assert result.terms["lorentz"].rms_T == 0.0
        summed = np.sum([term.mean_T for term in result.terms.values()], axis=0)
        np.testing.assert_allclose(summed, np.mean(result.fields_T, axis=0), atol=1e-15)

    def test_distribution_term_breakdown_round_trips_through_json(self, monkeypatch) -> None:
        result = _helix_term_distribution(monkeypatch)

        payload = json.loads(json.dumps(result.to_json()))
        assert payload["terms"]["dipolar"]["rms_T"] == pytest.approx(0.2)
        assert payload["applied_T"] == pytest.approx([0.0, 0.0, 0.05])
        restored = MagneticFieldDistributionResult.from_json(payload)

        np.testing.assert_array_equal(restored.fields_T, result.fields_T)
        np.testing.assert_array_equal(restored.histogram_counts, result.histogram_counts)
        assert restored.terms == result.terms
        assert restored.dipolar_lorentz == result.dipolar_lorentz
        assert restored.total_rms_T == result.total_rms_T
        assert restored.applied_T == result.applied_T
        assert restored.demag_T == result.demag_T
        assert restored.convergence == result.convergence
        assert restored.calculation_parameters == payload["calculation_parameters"]
        assert restored.to_json() == payload

    def test_distribution_saved_without_a_breakdown_loads_with_none(self) -> None:
        payload = {
            "site_label": "A",
            "muon_position": [0.25, 0.25, 0.25],
            "fields_T": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            "histogram_centres_T": [1.0],
            "histogram_counts": [2.0],
            "mean_T": [0.0, 0.5, 0.5],
            "std_T": [0.0, 0.5, 0.5],
            "calculation_parameters": {"phase_sampling": "grid"},
            "convergence": [],
        }

        restored = MagneticFieldDistributionResult.from_json(payload)

        assert restored.terms == {}
        assert restored.total_rms_T is None
        assert restored.applied_T is None
        assert restored.demag_T is None
        assert restored.dipolar_lorentz is None
        saved = restored.to_json()
        assert "terms" not in saved
        assert "applied_T" not in saved
        assert "dipolar_lorentz" not in saved
        with pytest.raises(MagneticFieldError, match="recalculate"):
            regenerate_phase_samples(restored)

    def test_distribution_from_json_rejects_fields_that_are_not_vectors(self) -> None:
        with pytest.raises(ValueError, match="fields_T must have shape"):
            MagneticFieldDistributionResult.from_json(
                {"site_label": "A", "fields_T": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}
            )

    @pytest.mark.parametrize(
        "corrupt",
        [
            lambda terms: terms["dipolar"].pop("rms_T"),
            lambda terms: terms.pop("contact"),
            lambda terms: terms.update(extra={"mean_T": [0.0, 0.0, 0.0], "rms_T": 0.0}),
        ],
        ids=["entry-missing-rms", "term-missing", "unknown-term"],
    )
    def test_distribution_from_json_drops_a_malformed_breakdown_whole(
        self, monkeypatch, corrupt
    ) -> None:
        original = _helix_term_distribution(monkeypatch)
        payload = json.loads(json.dumps(original.to_json()))
        corrupt(payload["terms"])

        restored = MagneticFieldDistributionResult.from_json(payload)

        assert restored.terms == {}
        np.testing.assert_array_equal(restored.fields_T, original.fields_T)

    @pytest.mark.parametrize(
        "change",
        [
            {"phase_sampling_seed": None},
            {"phase_sample_count": None},
            {"component_phase_coefficients": [[1.0, 0.0]]},
        ],
    )
    def test_regenerate_phase_samples_reports_malformed_parameters(
        self, monkeypatch, change: dict[str, object]
    ) -> None:
        monkeypatch.setattr(module, "PHASE_SOBOL_SAMPLES", 64)
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.34567)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )
        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=MagneticFieldOptions(random_seed=7),
        )
        broken = replace(result, calculation_parameters={**result.calculation_parameters, **change})

        with pytest.raises(MagneticFieldError, match="phase sampling is malformed"):
            regenerate_phase_samples(broken)

    @pytest.mark.parametrize(
        ("dim", "seed", "expected_sampling", "expected_count"),
        [
            (1, None, "grid", module.PHASE_GRID_1D_SAMPLES),
            (2, None, "grid", module.PHASE_GRID_2D_AXIS**2),
            (3, 123, "sobol", 64),
            (3, None, "sobol", 64),
        ],
    )
    def test_regenerate_phase_samples_reproduces_the_sampling_bit_for_bit(
        self, monkeypatch, dim: int, seed: int | None, expected_sampling: str, expected_count: int
    ) -> None:
        if expected_sampling == "sobol":
            monkeypatch.setattr(module, "PHASE_SOBOL_SAMPLES", 64)
        captured = _capture_phase_samples(monkeypatch)
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        if dim == 1:
            model = _circular_helix_model()
        elif dim == 2:
            model = _two_q_helix_model()
        else:
            model = MagneticStructureModel(
                q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.34567)),
                components=(
                    _helix("q1", (1.0, 0.0, 0.0)),
                    _helix("q2", (0.0, 1.0, 0.0)),
                    _helix("q3", (0.0, 0.0, 1.0)),
                ),
            )
        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=MagneticFieldOptions(random_seed=seed),
        )
        payload = json.loads(json.dumps(result.to_json()))
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload
        saved = MagneticFieldDistributionResult.from_json(payload)

        regenerated = regenerate_phase_samples(saved)

        np.testing.assert_array_equal(saved.fields_T, result.fields_T)
        np.testing.assert_array_equal(regenerated.phases_turns, captured[0])
        assert regenerated.phases_turns.shape == (expected_count, dim)
        np.testing.assert_allclose(
            regenerated.component_phase_coefficients, np.eye(dim), atol=1e-12
        )
        assert result.calculation_parameters["resolved_phase_sampling"] == expected_sampling
        if expected_sampling == "grid":
            assert result.calculation_parameters["phase_sampling_seed"] is None
        elif seed is not None:
            assert result.calculation_parameters["phase_sampling_seed"] == seed
        else:
            assert isinstance(result.calculation_parameters["phase_sampling_seed"], int)

    def test_unseeded_sobol_records_the_seed_that_reproduces_it(self, monkeypatch) -> None:
        monkeypatch.setattr(module, "PHASE_SOBOL_SAMPLES", 64)
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.23456, 0.0), (0.0, 0.0, 0.34567)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )

        (first,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=MagneticFieldOptions()
        )
        seed = first.calculation_parameters["phase_sampling_seed"]
        (second,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=MagneticFieldOptions(random_seed=seed),
        )

        assert 0 <= seed < 2**63
        np.testing.assert_array_equal(first.fields_T, second.fields_T)

    def test_regenerate_phase_samples_of_a_single_phase_is_one_empty_row(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0.0, 0.0, 2.0)))
        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _model([0.0, 0.0, 0.0]),
            [_SITE_A],
        )

        regenerated = regenerate_phase_samples(result)

        assert regenerated.phases_turns.shape == (1, 0)
        assert regenerated.component_phase_coefficients.shape == (1, 0)
        assert regenerated.listed_phases_turns.shape == (1, 0)

    def test_regenerate_phase_samples_rebuilds_the_listed_phases(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _helix_beside_a_listed_wave(),
            [_SITE_A],
        )
        payload = json.loads(json.dumps(result.to_json()))
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload
        saved = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(saved.fields_T, result.fields_T)

        regenerated = regenerate_phase_samples(saved)

        listed = regenerated.listed_phases_turns
        assert listed.shape == (4 * module.PHASE_GRID_1D_SAMPLES, 1)
        assert set(np.round(listed[:, 0] * 4).astype(int)) == {0, 1, 2, 3}
        np.testing.assert_allclose(listed[:8, 0], [0.0, 0.25, 0.5, 0.75, 0.0, 0.25, 0.5, 0.75])
        regenerated_again = regenerate_phase_samples(saved)
        np.testing.assert_array_equal(regenerated_again.listed_phases_turns, listed)

    def test_sobol_with_listed_phases_reloads_bit_for_bit(self) -> None:
        # 3D Sobol continuous space combined with a listed period-3 component (exercises 3D+listed).
        harmonics = module.FieldHarmonicDecomposition(
            offset_T=np.asarray([0.1, -0.2, 0.3], dtype=float),
            continuous_cos_T=np.asarray(
                [
                    [0.5, 0.0, 0.0],
                    [0.0, 0.4, 0.0],
                    [0.0, 0.0, 0.3],
                ],
                dtype=float,
            ),
            continuous_sin_T=np.asarray(
                [
                    [0.0, 0.5, 0.0],
                    [0.0, 0.0, 0.4],
                    [0.3, 0.0, 0.0],
                ],
                dtype=float,
            ),
            listed_cos_T=np.asarray([[0.2, 0.1, -0.1]], dtype=float),
            listed_sin_T=np.asarray([[-0.1, 0.2, 0.05]], dtype=float),
        )
        params = {
            "phase_basis_rlu": [[0.12345, 0.0, 0.0], [0.0, 0.23456, 0.0], [0.0, 0.0, 0.34567]],
            "component_phase_coefficients": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "listed_phase_q_rlu": [[1.0 / 3.0, 0.0, 0.0]],
            "resolved_phase_sampling": "sobol",
            "phase_sample_count": 256,
            "phase_sampling_seed": 99,
        }
        phase_samples = module._regenerate_phase_samples_from_params(params)
        fields = module._evaluate_harmonic_fields(
            harmonics,
            phase_samples.phases_turns,
            phase_samples.component_phase_coefficients,
            phase_samples.listed_phases_turns,
        )
        centres, counts = module.field_magnitude_histogram(np.linalg.norm(fields, axis=1), bins=64)
        result = MagneticFieldDistributionResult(
            site_label="3D+listed",
            muon_position=(0.25, 0.25, 0.25),
            fields_T=fields,
            histogram_centres_T=centres,
            histogram_counts=counts,
            calculation_parameters=params,
            fields_T_harmonics=harmonics,
        )
        payload = json.loads(json.dumps(result.to_json()))
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload
        restored = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(restored.fields_T, fields)

    # calculate_incommensurate_field_distributions: demagnetising correction

    def test_incommensurate_distribution_has_no_demag_field_without_a_uniform_moment(
        self,
        monkeypatch,
    ) -> None:
        def _locfield(sample, mode, supercell, *_args, **_kwargs):
            assert mode == "s"
            vec = _unshifted_fc(sample, supercell)[0].real
            # Put the rotating field in the Lorentz channel, perpendicular to q = (0.12345, 0, 0).
            lorentz = (0.0, 2.0 * vec[0], 3.0 * vec[1])
            return [_Field(Dipolar=np.zeros(3), Lorentz=lorentz, Contact=np.zeros(3))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        result = calculate_incommensurate_field_distributions(
            _structure(),
            _circular_helix_model(),
            [_SITE_A],
            options=_single_site_options(demag_shape="sphere"),
        )[0]

        # A helix has no bulk magnetisation: demag is zero and the sampled fields match the Lorentz term.
        assert result.demag_T == pytest.approx((0.0, 0.0, 0.0))
        theta = 2.0 * np.pi * np.arange(module.PHASE_GRID_1D_SAMPLES) / module.PHASE_GRID_1D_SAMPLES
        expected = np.column_stack([np.zeros_like(theta), 2.0 * np.cos(theta), 3.0 * np.sin(theta)])
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)

    def test_incommensurate_distribution_applies_advanced_demag_sample_to_the_uniform_moment(
        self,
        monkeypatch,
    ) -> None:
        def _locfield(sample, mode, *_args, **_kwargs):
            assert mode == "s"
            return [
                _Field(Dipolar=np.zeros(3), Lorentz=np.zeros(3), Contact=np.zeros(3))
                for _ in sample.muons
            ]

        _install_fake_muesr(monkeypatch, locfield=_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.12345, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(
                _helix("helix", (1.0, 0.0, 0.0)),
                MagneticComponent(
                    component_id="uniform",
                    label="Uniform",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 2.0])),
                    ),
                ),
            ),
        )

        result = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_SITE_A],
            options=MagneticFieldOptions(
                demag_sample=DemagnetizingSample(shape="infinite_plate", plate_normal_axis="c"),
            ),
        )[0]

        # N = 1 along the plate normal: every sampled field is -mu0 M of the 2 mu_B uniform moment.
        expected = -_bulk_field((0.0, 0.0, 2.0))
        np.testing.assert_allclose(
            result.fields_T, np.full((len(result.fields_T), 3), expected), atol=1e-12
        )
        assert result.calculation_parameters["demag_sample"]["shape"] == "infinite_plate"

    def test_incommensurate_distribution_applies_a_measured_magnetisation(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_lookup_locfield)

        result = calculate_incommensurate_field_distributions(
            _structure(),
            _circular_helix_model(),
            [_SITE_A],
            options=MagneticFieldOptions(
                demag_shape="infinite_plate",
                plate_normal_axis="a",
                measured_magnetization=_MEASURED_MOMENT,
            ),
        )[0]

        # The helix has no uniform moment, so the whole demag field comes from the measured value.
        expected = np.array([-_bulk_field(_MEASURED_MOMENT)[0], 0.0, 0.0])
        np.testing.assert_allclose(
            result.fields_T, np.full((len(result.fields_T), 3), expected), atol=1e-12
        )
        saved = json.loads(json.dumps(result.to_json()))
        assert saved["calculation_parameters"]["measured_magnetization"] == list(_MEASURED_MOMENT)

    def test_distribution_parameters_record_a_model_derived_magnetisation_as_none(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_lookup_locfield)

        result = calculate_incommensurate_field_distributions(
            _structure(),
            _circular_helix_model(),
            [_SITE_A],
        )[0]

        assert result.calculation_parameters["measured_magnetization"] is None

    @pytest.mark.parametrize(
        ("measured", "message"),
        [
            (1.0, "three-vector"),
            ((1.0, 2.0), "three-vector"),
            ((0.0, float("nan"), 0.0), "finite"),
            (("x", 0.0, 0.0), "three numbers"),
        ],
    )
    def test_incommensurate_distribution_validates_a_measured_magnetisation(
        self, monkeypatch, measured, message
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_lookup_locfield)

        with pytest.raises(MagneticFieldError, match=message):
            calculate_incommensurate_field_distributions(
                _structure(),
                _circular_helix_model(),
                [_SITE_A],
                options=MagneticFieldOptions(measured_magnetization=measured),
            )

    # Internal guards the public entry points never reach

    def test_field_magnitude_histogram_handles_near_delta_distribution(self) -> None:
        magnitudes = np.asarray(
            [
                0.19073784712037425,
                0.19073784712037958,
                0.19073784712038494,
            ],
            dtype=float,
        )

        centres, counts = module.field_magnitude_histogram(magnitudes, bins=512)

        assert centres.shape == (512,)
        assert counts.shape == (512,)
        assert int(np.sum(counts)) == magnitudes.size
        assert np.ptp(centres) > 1e-7

    def test_field_magnitude_histogram_guards_bin_count_and_empty_input(self) -> None:
        with pytest.raises(MagneticFieldError, match="histogram_bins must be positive"):
            module.field_magnitude_histogram(np.array([1.0, 2.0]), bins=0)
        with pytest.raises(MagneticFieldError, match="no samples"):
            module.field_magnitude_histogram(np.array([], dtype=float), bins=4)

    def test_phase_sampling_guards_sample_count(self) -> None:
        with pytest.raises(MagneticFieldError, match="phase_sample_count must be positive"):
            module._sobol_phases(seed=0, sample_count=0, n_dim=1)
        with pytest.raises(MagneticFieldError, match="phase_sample_count must be positive"):
            module._monte_carlo_phases(seed=0, sample_count=0, n_dim=1)

    def test_phase_basis_skips_zero_q_vectors(self) -> None:
        assert (
            module._rank_increases([np.array([1.0, 0.0, 0.0])], np.zeros(3), tolerance=1e-9)
            is False
        )

    def test_active_q_indices_skip_malformed_q_coefficients(self) -> None:
        class _Model:
            def __init__(self, q_coeffs):
                self.q_coeffs = q_coeffs

        models = [
            _Model([(1.0, 0.0, 0.0)]),
            _Model([(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]),
            _Model([(0.0, 0.0)]),
            _Model(None),
        ]
        assert module._active_component_q_indices(models) == (0, 1, 2)

    def test_a_listed_distribution_stores_compact_harmonics_and_restores_every_sample(
        self,
        monkeypatch,
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _helix_beside_a_listed_wave(),
            [_SITE_A],
            options=MagneticFieldOptions(include_lorentz=False),
        )

        payload = json.loads(json.dumps(result.to_json()))

        assert "fields_T" not in payload
        assert "fields_T_factors" not in payload
        assert "fields_T_harmonics" in payload
        np.testing.assert_array_equal(distribution_fields_from_json(payload), result.fields_T)
        restored = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(restored.fields_T, result.fields_T)
        assert restored.to_json() == payload
        # The listed wave reverses at half its period, as its translations do.
        np.testing.assert_allclose(result.fields_T[0] - result.fields_T[2], [0.0, 0.0, 2.0])

    def test_legacy_fields_T_factors_payload_loads_cleanly(self) -> None:
        payload = {
            "site_label": "legacy",
            "muon_position": [0.25, 0.25, 0.25],
            "fields_T_factors": {
                "continuous_T": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                "listed_T": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            },
            "histogram_centres_T": [1.5],
            "histogram_counts": [4.0],
            "mean_T": [1.5, 0.0, 0.0],
            "std_T": [0.5, 0.0, 1.0],
            "calculation_parameters": {},
        }
        expected = np.asarray(
            [[1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [2.0, 0.0, 1.0], [2.0, 0.0, -1.0]]
        )
        np.testing.assert_array_equal(distribution_fields_from_json(payload), expected)
        restored = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(restored.fields_T, expected)

    @pytest.mark.parametrize(
        "factors",
        [
            {"continuous_T": [[0.0, 0.0]], "listed_T": [[0.0, 0.0, 1.0]]},
            {"continuous_T": [[0.0, 0.0, 1.0]]},
            "neither",
        ],
        ids=["shape", "missing", "type"],
    )
    def test_malformed_field_factors_are_refused(self, factors) -> None:
        with pytest.raises(ValueError, match="fields_T_factors"):
            distribution_fields_from_json({"fields_T_factors": factors})

    def test_an_exact_enumeration_says_so_instead_of_asking_for_samples(self, monkeypatch) -> None:
        # Two helices of period 9 along a and b and one along c: 729 sets, every one a sample.
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        q = 1.0 / 9.0
        model = MagneticStructureModel(
            q_basis_rlu=((q, 0.0, 0.0), (0.0, q, 0.0), (0.0, 0.0, q)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )

        (result,) = calculate_incommensurate_field_distributions(_structure(), model, [_SITE_A])

        (check,) = result.convergence
        assert result.fields_T.shape == (729, 3)
        assert check.setting == "histogram_bins"
        assert check.converged
        assert check.message == "Exact: every one of the 729 sets of phases is a sample."

    def test_commensurate_fields_list_each_translation_with_advanced_phases(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)

        results = calculate_commensurate_fields(
            _structure(),
            _circular_helix_model((1.0 / 3.0, 0.0, 0.0)),
            [_SITE_A],
            options=_single_site_options(),
        )

        assert [result.site_label for result in results] == [
            "A + (0, 0, 0)",
            "A + (1, 0, 0)",
            "A + (2, 0, 0)",
        ]
        np.testing.assert_allclose(
            [result.muon_position for result in results],
            [(0.25, 0.25, 0.25), (1.25, 0.25, 0.25), (2.25, 0.25, 0.25)],
        )
        # The phase advances by q . T for the rational q = 1/3.
        turns = 2.0 * np.pi * np.array([0.0, 1.0, 2.0]) / 3.0
        np.testing.assert_allclose(
            [result.dipolar[:2] for result in results],
            np.column_stack((np.cos(turns), np.sin(turns))),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [result.lorentz[2] for result in results], np.cos(turns) + np.sin(turns)
        )
        assert all(result.distortion is None for result in results)

    def test_commensurate_fields_keep_one_translation_per_distinct_phase(self, monkeypatch) -> None:
        # q = (1/2, 1/2, 0) has a 2 x 2 x 1 supercell but only two distinct phases, 0 and 1/2.
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)

        results = calculate_commensurate_fields(
            _structure(),
            _circular_helix_model((0.5, 0.5, 0.0)),
            [_SITE_A],
            options=_single_site_options(find_equivalent_sites=False),
        )

        assert [result.site_label for result in results] == ["A + (0, 0, 0)", "A + (1, 0, 0)"]
        np.testing.assert_allclose([result.dipolar[0] for result in results], [1.0, -1.0])

    def test_distinct_phase_translations_walk_the_phase_group_not_the_supercell(self) -> None:
        # q = (1/12, 1/12, 1/12) repeats over 12 x 12 x 12 cells but reaches only 12 phases.
        twelfths = (np.array([1, 1, 1]), np.array([12, 12, 12]))

        translations = module._distinct_phase_translations([twelfths], limit=512)

        assert translations is not None
        assert len(translations) == 12
        assert translations == tuple((n, 0, 0) for n in range(12))

    def test_distinct_phase_translations_stop_at_the_limit(self) -> None:
        # Three independent wavevectors with coprime periods reach 11 x 12 x 13 phase sets.
        rationals = [
            (np.array([1, 0, 0]), np.array([11, 1, 1])),
            (np.array([0, 1, 0]), np.array([1, 12, 1])),
            (np.array([0, 0, 1]), np.array([1, 1, 13])),
        ]

        assert module._distinct_phase_translations(rationals, limit=512) is None
        assert (
            len(module._distinct_phase_translations(rationals, limit=11 * 12 * 13)) == 11 * 12 * 13
        )

    def test_correction_follows_each_translated_site(self, monkeypatch) -> None:
        # At r + T each ion carries the moment of its pristine site one translation along.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        model = _circular_helix_model((0.25, 0.0, 0.0))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.05, 0.0)}
        )

        results = calculate_commensurate_fields(
            _structure(),
            model,
            [_MU_X],
            options=_single_site_options(),
            distorted_structures=[relaxed],
        )

        distortion = map_muon_distortion(_structure(), relaxed, _MU_X)
        assert len(results) == 4
        for result in results:
            translation = np.round(np.asarray(result.muon_position) - _MU_X)
            moments = moments_at_atoms(
                _structure(), model, distortion.atom_indices, distortion.cell_offsets + translation
            )
            expected = np.asarray(
                calculate_finite_dipolar_field(distortion.distorted_vectors, moments, np.zeros(3))
            ) - np.asarray(
                calculate_finite_dipolar_field(distortion.pristine_vectors, moments, np.zeros(3))
            )
            np.testing.assert_allclose(result.distortion, expected, rtol=1e-9, atol=1e-15)
        assert len({tuple(np.round(result.distortion, 9)) for result in results}) == 4

    # Distribution convergence checks

    def test_distribution_convergence_checks_pass_for_a_resolved_distribution(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _circular_helix_model(),
            [_SITE_A],
        )

        assert [check.setting for check in result.convergence] == [
            "phase_sample_count",
            "histogram_bins",
        ]
        assert all(check.converged for check in result.convergence)
        assert result.calculation_parameters["resolved_phase_sampling"] == "grid"
        payload = result.to_json()["convergence"]
        assert payload[0]["setting"] == "phase_sample_count"
        assert payload[0]["converged"] is True

    def test_distribution_convergence_of_a_single_phase_checks_only_the_histogram(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0.0, 0.0, 2.0)))

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [_SITE_A],
        )

        assert [check.setting for check in result.convergence] == ["histogram_bins"]
        assert result.convergence[0].converged is True

    def test_half_resolution_grid_keeps_every_other_point_per_axis(self) -> None:
        axis = np.arange(4, dtype=float) / 4.0
        grid = np.stack([mesh.ravel() for mesh in np.meshgrid(axis, axis, indexing="ij")], axis=1)

        def half(continuous, listed=None, sets=1, sampling="grid"):
            listed = np.zeros((len(continuous), 0)) if listed is None else listed
            selection = module._half_resolution_selection(
                module._PhaseSamples(continuous, listed, sampling, sets)
            )
            return None if selection is None else continuous[selection]

        np.testing.assert_allclose(half(grid), [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)])
        assert half(grid[:15]) is None
        assert half(np.zeros((1, 0))) is None
        # Sobol halving keeps the first half of the digital net.
        np.testing.assert_allclose(half(grid, sampling="sobol"), grid[:8])
        # Each kept point keeps every listed phase set beside it; the sets alone have no half.
        paired, listed = module._grid_with_listed_sets(grid, np.array([[0.0], [0.5]]))
        np.testing.assert_allclose(
            half(paired, listed, sets=2),
            np.repeat([(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)], 2, axis=0),
        )
        assert half(np.zeros((2, 0)), np.array([[0.0], [0.5]]), sets=2) is None

    def test_cdf_distance_measures_the_largest_cumulative_difference(self) -> None:
        assert module._cdf_distance(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
        assert module._cdf_distance(np.array([1.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(
            0.5
        )

    @pytest.mark.parametrize("kind", _FIELD_CALCULATIONS)
    def test_a_cancelled_field_calculation_stops_at_its_next_stage(self, kind, monkeypatch) -> None:
        sums: list[int] = []
        # A closed-form sample asks nothing, so every check counted here is one of the field
        # calculation's own; the checks inside a Fourier tensor are pinned in the next test and
        # in the demagnetization tests. Each cancel point reruns the calculation, so this keeps
        # the number of reruns to the few stages of the calculation; a coarser phase grid gives
        # the same stages and checks at a thirtieth of the cost of each rerun.
        monkeypatch.setattr(module, "PHASE_GRID_1D_SAMPLES", 2**10)
        calculate = _cancellable_field_calculation(
            kind,
            monkeypatch,
            sums,
            DemagnetizingSample(shape="ellipsoid", semi_axes=(1.0, 2.0, 3.0)),
        )
        whole = CancelAfter(None)
        calculate(should_cancel=whole)
        total = len(sums)
        sums_by_check = []
        for after in range(1, whole.calls + 1):
            sums.clear()
            stop = CancelAfter(after)

            with pytest.raises(MagneticFieldCancelled):
                calculate(should_cancel=stop)

            # It stopped at the check that said yes and ran no stage after it.
            assert stop.calls == after
            sums_by_check.append(len(sums))

        assert total >= 2
        assert whole.calls < 60
        assert sums_by_check[0] == 0
        # A check sits before every lattice sum, so a cancel can stop the calculation before any of them.
        assert sorted(set(sums_by_check)) == list(range(total + 1))
        assert sums_by_check == sorted(sums_by_check)

    @pytest.mark.parametrize("kind", _FIELD_CALCULATIONS)
    def test_a_field_calculation_cancelled_in_its_fourier_tensor_caches_nothing(
        self, kind, monkeypatch
    ) -> None:
        sums: list[int] = []
        calculate = _cancellable_field_calculation(kind, monkeypatch, sums)
        demagnetization_module.clear_fourier_cache()
        transformed = []
        transform = demagnetization_module.scipy_fft.rfft2
        monkeypatch.setattr(
            demagnetization_module.scipy_fft,
            "rfft2",
            lambda *a, **kw: transformed.append(1) or transform(*a, **kw),
        )
        finished = []
        monkeypatch.setattr(
            demagnetization_module,
            "_checked_result",
            lambda *args: finished.append(1) or pytest.fail("a cancelled tensor was finished"),
        )

        # Cancel at the first check after the plate's 2-D FFT, inside its Fourier sum.
        with pytest.raises(MagneticFieldCancelled):
            calculate(should_cancel=lambda: bool(transformed))

        assert transformed == [1]
        assert finished == []
        assert len(demagnetization_module._fourier_cache) == 0

    @pytest.mark.parametrize("kind", _FIELD_CALCULATIONS)
    def test_a_field_calculation_after_a_cancel_runs_in_full(self, kind, monkeypatch) -> None:
        sums: list[int] = []
        calculate = _cancellable_field_calculation(kind, monkeypatch, sums)
        demagnetization_module.clear_fourier_cache()
        reference = calculate()
        demagnetization_module.clear_fourier_cache()
        with pytest.raises(MagneticFieldCancelled):
            calculate(should_cancel=CancelAfter(3))

        again = calculate(should_cancel=CancelAfter(None))

        assert [result.to_json() for result in again] == [result.to_json() for result in reference]
        assert len(demagnetization_module._fourier_cache) == 1

    @pytest.mark.parametrize("kind", _FIELD_CALCULATIONS)
    def test_an_uncancelled_field_calculation_is_bit_identical_to_one_without_a_cancel_check(
        self, kind, monkeypatch
    ) -> None:
        sums: list[int] = []
        calculate = _cancellable_field_calculation(kind, monkeypatch, sums)
        demagnetization_module.clear_fourier_cache()
        reference = calculate()
        demagnetization_module.clear_fourier_cache()

        checked = calculate(should_cancel=lambda: False)

        assert len(checked) == len(reference) >= 1
        assert sum(item.multiplicity for item in checked) > 1
        for result, expected in zip(checked, reference, strict=True):
            assert result.to_json() == expected.to_json()
            for name in ("fields_T", "histogram_centres_T", "histogram_counts"):
                if hasattr(expected, name):
                    assert getattr(result, name).dtype == getattr(expected, name).dtype
                    assert getattr(result, name).tobytes() == getattr(expected, name).tobytes()


# Real muesr lattice sums against independent references
#
# These tests run the installed muesr/muLFC engines. The reference for each is
# either a closed-form result or a direct sum over every ion inside the
# Lorentz sphere, with the moments taken from ``moments_at_atoms``, so they pin
# both muesr's numbers and MuFinder's hand-off of the magnetic model to it.

_RADIUS = 12.0


_GENERAL_SITE = (0.1, 0.2, 0.3)


_bcc_structure = partial(
    host_structure, label="Fe2", lattice=3.0, species=("Fe", "Fe"), positions=BODY_CENTRE
)


def _single_q_model(q, real, imaginary=(0.0, 0.0, 0.0)) -> MagneticStructureModel:
    """One component on every atom with Fourier coefficient ``real + i imaginary`` at ``q``."""

    return MagneticStructureModel(
        q_basis_rlu=(tuple(float(value) for value in q), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(
            MagneticComponent(
                component_id="moment",
                label="Moment",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(
                    FourierTerm(
                        (1.0, 0.0, 0.0), ComplexVector(real=tuple(real), imaginary=tuple(imaginary))
                    ),
                ),
            ),
        ),
    )


def _direct_lattice_field(structure, model, muon_frac, radius, *, displacements=None) -> np.ndarray:
    """Dipolar field in T at ``muon_frac`` summed directly over every ion within ``radius`` Å.

    Moments follow MuFinder's convention, ``moments_at_atoms`` with cell offsets
    measured from the origin cell. ``displacements`` maps ``(atom index, cell
    offset)`` to a Cartesian shift in Å; an ion's pristine site decides whether
    it lies inside the sphere.
    """

    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    fractional = np.asarray(structure.fractional_positions, dtype=float)
    muon = np.asarray(muon_frac, dtype=float)
    reach = int(np.ceil(radius / np.min(np.linalg.norm(lattice, axis=1)))) + 1
    steps = range(-reach, reach + 1)
    offsets = np.floor(muon) + np.array(
        [(i, j, k) for i in steps for j in steps for k in steps], dtype=float
    )
    indices = np.repeat(np.arange(len(fractional)), len(offsets))
    cells = np.tile(offsets, (len(fractional), 1))
    positions = (fractional[indices] + cells) @ lattice
    muon_cart = muon @ lattice
    inside = np.linalg.norm(positions - muon_cart, axis=1) < radius
    for (atom, offset), shift in (displacements or {}).items():
        match = (indices == atom) & np.all(cells == np.asarray(offset, dtype=float), axis=1)
        positions[match] += np.asarray(shift, dtype=float)
    moments = moments_at_atoms(structure, model, indices[inside], cells[inside])
    return np.asarray(calculate_finite_dipolar_field(positions[inside], moments, muon_cart))


def _direct_contact_field(structure, model, muon_frac, coupling, nnn, rcont) -> np.ndarray:
    """muesr's contact field from a direct 1/r^3-weighted mean over the ``nnn`` nearest moments."""

    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    fractional = np.asarray(structure.fractional_positions, dtype=float)
    steps = range(-3, 4)
    offsets = np.floor(muon_frac) + np.array(
        [(i, j, k) for i in steps for j in steps for k in steps], dtype=float
    )
    indices = np.repeat(np.arange(len(fractional)), len(offsets))
    cells = np.tile(offsets, (len(fractional), 1))
    distances = np.linalg.norm(
        (fractional[indices] + cells) @ lattice - np.asarray(muon_frac) @ lattice, axis=1
    )
    order = np.argsort(distances, kind="stable")
    shell = order[distances[order] < rcont][:nnn]
    moments = moments_at_atoms(structure, model, indices[shell], cells[shell])
    weights = distances[shell] ** -3
    mean = np.sum(weights[:, np.newaxis] * moments, axis=0) / np.sum(weights)
    return coupling * CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB * mean


# Long-wavelength order along c in simple cubic, against a sum over whole ab planes
#
# The field of order that varies only along c is summed plane by plane: each ab
# plane of ions is summed directly over a disc around the muon and as a continuum
# sheet beyond it. A plane's field falls off exponentially with its distance, so
# a few planes either side of the muon give the field of the infinite crystal,
# with no sphere and no Lorentz construction. In the continuum limit a
# longitudinal mode gives -2 mu0 M / 3 at the body centre and a transverse one
# +mu0 M / 3 (the outside field -mu0 (3 q̂q̂ - 1) . M / 3 as qR -> 0).

_SC_LATTICE = 4.0


_SC_WAVEVECTOR = 0.0137  # r.l.u. along c, a 292 Å period


_SC_BODY_CENTRE = (0.5, 0.5, 0.5)


_sc_structure = partial(
    host_structure, label="Fe", lattice=_SC_LATTICE, species=("Fe",), positions=((0.0, 0.0, 0.0),)
)


@cache
def _ab_plane_tensors(muon_frac: tuple[float, float, float]) -> dict[int, np.ndarray]:
    """Dipolar tensor in T/μB of each nearby ab plane of the simple cubic lattice at the muon."""

    a = _SC_LATTICE
    lateral, planes = 200, 12
    muon = np.asarray(muon_frac, dtype=float) * a
    base = np.floor(muon_frac)
    steps = np.arange(-lateral, lateral + 1)
    i, j = np.meshgrid(steps, steps, indexing="ij")
    x = (i.ravel() + base[0]) * a - muon[0]
    y = (j.ravel() + base[1]) * a - muon[1]
    disc_radius = (lateral - 1) * a
    inside = x**2 + y**2 <= disc_radius**2
    x, y = x[inside], y[inside]
    tensors: dict[int, np.ndarray] = {}
    for n in range(int(base[2]) - planes, int(base[2]) + planes + 1):
        height = n * a - muon[2]
        r = np.column_stack([x, y, np.full_like(x, height)])
        r2 = np.sum(r**2, axis=1)
        tensor = 3.0 * np.einsum("ni,nj,n->ij", r, r, r2**-2.5) - np.eye(3) * np.sum(r2**-1.5)
        # The sheet beyond the disc, with 1 / a^2 ions per unit area.
        u = disc_radius**2 + height**2
        in_plane = np.pi * (u**-0.5 - height**2 * u**-1.5)
        tensor += np.diag([in_plane, in_plane, -2.0 * in_plane]) / a**2
        tensors[n] = DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 * tensor
    return tensors


def _ab_plane_field(model, muon_frac) -> np.ndarray:
    """Field in T at ``muon_frac`` of the moments ``model`` gives each ab plane."""

    structure = _sc_structure()
    return sum(
        tensor @ moments_at_atoms(structure, model, [0], [[0.0, 0.0, float(n)]])[0]
        for n, tensor in _ab_plane_tensors(tuple(float(v) for v in muon_frac)).items()
    )


def _ab_plane_field_ellipse(model, q, muon_frac) -> np.ndarray:
    """Semi-axes in T of the field ellipse traced as a single-q model's phase turns."""

    structure = _sc_structure()
    first, second = moments_at_atoms(structure, model, [0, 0], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    # Moments Re[F exp(-2 pi i q n)] on plane n.
    angle = 2.0 * np.pi * q
    coefficient = first + 1j * (second - first * np.cos(angle)) / np.sin(angle)
    field = sum(
        tensor @ (coefficient * np.exp(-2j * np.pi * q * n))
        for n, tensor in _ab_plane_tensors(tuple(float(v) for v in muon_frac)).items()
    )
    return np.linalg.svd(np.column_stack([field.real, field.imag]), compute_uv=False)


def _sc_options(radius: float, **changes) -> MagneticFieldOptions:
    return _single_site_options(radius=radius, **changes)


# Worked examples in docs/user_guide/magnetic_fields.rst, at the default calculation settings

_FACE_CENTRE = (0.5, 0.5, 0.0)


_EDGE_CENTRE = (0.5, 0.0, 0.0)


_DOC_PRECISION = 5e-5


# --- bcc Fe, the ferromagnet worked example ---------------------------------------
#
# a = 2.868 Å with 2.2 mu_B per Fe along c, so mu0 M = 2.17 T. The Lorentz field
# mu0 M / 3 = 0.72 T and the demagnetizing field of a sphere cancel. The
# dipolar field at the interstitial sites is a traceless tensor that averages
# to zero over the equivalent sites (Schmolz et al. 1986; Onuorah et al. 2018).
# An 80 x 80 x 80 lattice sum keeps the cubic symmetry of the Lorentz sphere
# exactly, so the components that vanish by symmetry are zero.

_FE_A = 2.868


_FE_CELLS = (80, 80, 80)


_FE_OCTAHEDRAL = (0.5, 0.0, 0.0)  # 6b, Fe-Fe axis along a


_FE_OCTAHEDRAL_ALONG_C = (0.0, 0.0, 0.5)  # 6b, Fe-Fe axis along the moment


_FE_TETRAHEDRAL = (0.5, 0.25, 0.0)  # 12d


_FE_TETRAHEDRAL_ALONG_C = (0.5, 0.0, 0.25)


# The contact field measured at low temperature, -1.11 T (Nishida et al. 1977),
# is the coupling times the 2.2 mu_B of the two nearest Fe.
_FE_CONTACT_T_PER_MUB = -1.11 / 2.2


def _iron() -> Structure:
    return host_structure(
        label="Fe",
        lattice=_FE_A,
        species=("Fe", "Fe"),
        positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
    )


def _iron_model() -> MagneticStructureModel:
    return _single_q_model((0.0, 0.0, 0.0), (0.0, 0.0, 2.2))


def _iron_options(**changes) -> MagneticFieldOptions:
    defaults: dict[str, object] = {
        "find_equivalent_sites": False,
        "group_equivalent_sites": False,
        "contact_coupling": contact_coupling_to_angstrom_minus3(_FE_CONTACT_T_PER_MUB, "T_per_muB"),
    }
    defaults.update(changes)
    return MagneticFieldOptions(**defaults)


# --- CoF2, the user guide's worked example ----------------------------------------
#
# Rutile CoF2 (a = 4.695 Å, c = 3.180 Å, F at 4f with x = 0.306; Baur and Khan
# 1971) with antiparallel 2.64 μB moments along c on the corner and body-centre
# Co (Lines 1965). The positive muon sits at the 4c site (0, 1/2, 0); the
# published rigid-lattice dipolar field there is 0.265 T (De Renzi et al. 1984;
# Huddart et al. 2022), and De Renzi et al. tabulate the sublattice dipolar
# tensors at the equivalent site (1/2, 0, 0) in Å⁻³ per μB.

_COF2_X = 0.306


_COF2_A = 4.695


_cof2 = partial(
    host_structure,
    label="CoF2",
    lattice=[[_COF2_A, 0.0, 0.0], [0.0, _COF2_A, 0.0], [0.0, 0.0, 3.180]],
    species=("Co", "Co", "F", "F", "F", "F"),
    positions=(
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (_COF2_X, _COF2_X, 0.0),
        (1.0 - _COF2_X, 1.0 - _COF2_X, 0.0),
        (0.5 + _COF2_X, 0.5 - _COF2_X, 0.5),
        (0.5 - _COF2_X, 0.5 + _COF2_X, 0.5),
    ),
)


_COF2_4C = (0.0, 0.5, 0.0)


def _cof2_antiferromagnet() -> MagneticStructureModel:
    def sublattice(index: int, moment: float) -> MagneticComponent:
        return MagneticComponent(
            component_id=f"co-{index}",
            label=f"Co {index}",
            kind="collinear",
            selector=AtomSelector.indices([index]),
            terms=(FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, moment])),),
        )

    return MagneticStructureModel(components=(sublattice(0, 2.64), sublattice(1, -2.64)))


# --- The contact shell: ties across its edge and one shell for every component ------
#
# B2 FeMn (a = 2.868 Å) with Fe up and Mn down along c. The tetrahedral site
# (1/2, 1/4, 0) has two Fe and two Mn tied at 1.603 Å; the octahedral site
# (1/2, 0, 0) has two Fe at 1.434 Å and four Mn behind them at 2.028 Å.

_B2_TETRAHEDRAL = (0.5, 0.25, 0.0)


_B2_OCTAHEDRAL = (0.5, 0.0, 0.0)


_b2_structure = partial(
    host_structure, label="B2", lattice=2.868, species=("Fe", "Mn"), positions=BODY_CENTRE
)


def _b2_component(species: str, moment: float, q_coeff=(0.0, 0.0, 0.0)) -> MagneticComponent:
    return MagneticComponent(
        component_id=species,
        label=species,
        kind="custom",
        selector=AtomSelector.species(species),
        terms=(FourierTerm(q_coeff, ComplexVector.from_vector([0.0, 0.0, moment])),),
    )


def _b2_antiferromagnet(mn_q=None) -> MagneticStructureModel:
    """Fe up and Mn down as two components; ``mn_q`` puts the Mn one at a reciprocal lattice vector."""

    if mn_q is None:
        return MagneticStructureModel(
            components=(_b2_component("Fe", 2.0), _b2_component("Mn", -2.0))
        )
    return MagneticStructureModel(
        q_basis_rlu=(tuple(mn_q), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(_b2_component("Fe", 2.0), _b2_component("Mn", -2.0, (1.0, 0.0, 0.0))),
    )


def _b2_ferromagnet() -> MagneticStructureModel:
    return MagneticStructureModel(components=(_b2_component("Fe", 2.0), _b2_component("Mn", 2.0)))


_B2_COUPLING = contact_coupling_to_angstrom_minus3(-0.5, "T_per_muB")


def _zero_locfield(sample, mode, *_args, **kwargs):
    rows = int(kwargs["nangles"]) if mode == "i" else 1
    return [_Field(Dipolar=np.zeros((rows, 3)), Contact=np.zeros((rows, 3))) for _ in sample.muons]


def _contact_warnings(result) -> list[str]:
    return list(result.calculation_parameters.get("contact_shell_warnings", []))


class TestMagneticFieldsRealMuesrAndWorkedExamples:
    def test_real_muesr_ferromagnet_body_centre_sees_only_the_lorentz_field(
        self, real_muesr
    ) -> None:
        # Cubic symmetry cancels the dipolar sum at the body centre, leaving the
        # Lorentz field mu0 M / 3 of 1 mu_B per (3 Å)^3, 0.1439 T.
        (result,) = calculate_commensurate_fields(_structure(), _model(), [(0.5, 0.5, 0.5)])

        lorentz = MU0_T_M_PER_A * BOHR_MAGNETON_J_PER_T / (3.0e-10) ** 3 / 3.0
        assert result.dipolar == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
        assert result.lorentz == pytest.approx((0.0, 0.0, lorentz), rel=5e-3)
        assert lorentz == pytest.approx(0.1439, abs=1e-4)
        assert result.contact == (0.0, 0.0, 0.0)

    @pytest.mark.parametrize(
        ("demag_shape", "factor"),
        [("sphere", 1 / 3), ("infinite_plate", 1.0)],
        ids=["sphere", "plate"],
    )
    def test_real_muesr_ferromagnet_demagnetizing_field_follows_the_muesr_convention(
        self, real_muesr, demag_shape, factor
    ) -> None:
        # muesr's convention: B_Lor = mu0 M_Lor / 3 from the moments inside the
        # Lorentz sphere, B_dem = -mu0 N M_meas from the bulk magnetisation, here
        # mu0 M_meas = 0.4316 T for 1 mu_B per (3 Å)^3. For a sphere the two cancel
        # up to muesr's finite-sphere count of the ions, 0.1437 T against 0.1439 T.
        options = MagneticFieldOptions(demag_shape=demag_shape, plate_normal_axis="c")
        (result,) = calculate_commensurate_fields(
            _structure(), _model(), [(0.5, 0.5, 0.5)], options=options
        )

        bulk = MU0_T_M_PER_A * BOHR_MAGNETON_J_PER_T / (3.0e-10) ** 3
        assert bulk == pytest.approx(0.4316, abs=1e-4)
        assert result.demag == pytest.approx((0.0, 0.0, -factor * bulk), rel=1e-12)
        assert result.lorentz[2] + result.demag[2] == pytest.approx(
            (1 / 3 - factor) * bulk, abs=5e-4
        )

    def test_real_muesr_antiferromagnet_has_no_demagnetizing_field(self, real_muesr) -> None:
        # muesr's finite Lorentz sphere leaves a small Lorentz field at a general
        # site, but the A-type order has no bulk magnetisation to demagnetize.
        model = _single_q_model((0.0, 0.0, 0.5), (0.0, 0.0, 1.0))
        options = MagneticFieldOptions(demag_shape="sphere")
        result, *_ = calculate_commensurate_fields(
            _structure(), model, [_GENERAL_SITE], options=options
        )

        assert np.linalg.norm(result.lorentz) > 0.0
        assert result.demag == (0.0, 0.0, 0.0)

    @pytest.mark.parametrize(
        ("structure", "model"),
        [
            (_structure, partial(_single_q_model, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
            (_structure, partial(_single_q_model, (0.0, 0.0, 0.5), (0.0, 0.0, 1.0))),
            (_structure, partial(_single_q_model, (0.5, 0.0, 0.5), (1.0, 0.0, 0.0))),
            (
                _structure,
                partial(_single_q_model, (0.0, 0.0, 0.25), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ),
            (
                _structure,
                partial(_single_q_model, (1 / 3, 1 / 6, 0.25), (0.0, 0.0, 1.0), (0.0, 0.5, 0.0)),
            ),
            (_bcc_structure, partial(_single_q_model, (0.0, 0.0, 1 / 3), (1.0, 0.0, 0.0))),
        ],
        ids=["ferromagnet", "a-type", "c-type", "quarter-helix", "elliptical-three-q", "bcc-third"],
    )
    def test_real_muesr_commensurate_dipolar_field_matches_a_direct_lattice_sum(
        self, real_muesr, structure, model
    ) -> None:
        results = calculate_commensurate_fields(
            structure(),
            model(),
            [_GENERAL_SITE],
            options=MagneticFieldOptions(radius=_RADIUS),
        )

        for result in results:
            expected = _direct_lattice_field(structure(), model(), result.muon_position, _RADIUS)
            np.testing.assert_allclose(result.dipolar, expected, rtol=1e-6, atol=1e-9)

    def test_real_muesr_commensurate_field_compensates_muesr_cell_origin_across_radii(
        self,
        real_muesr,
    ) -> None:
        # muesr puts the muon in cell floor(N / 2); varying radius steps N through all residues mod 3
        # (11, 13, 15 for a = 3 Å) so q = 1/3 lands on every magnetic phase unless compensated.
        model = _single_q_model((0.0, 0.0, 1 / 3), (0.0, 0.0, 1.0))

        for radius in (12.0, 15.0, 18.0):
            (result, *_) = calculate_commensurate_fields(
                _structure(),
                model,
                [_GENERAL_SITE],
                options=_single_site_options(radius=radius),
            )
            expected = _direct_lattice_field(_structure(), model, _GENERAL_SITE, radius)
            np.testing.assert_allclose(result.dipolar, expected, rtol=1e-6, atol=1e-9)

    def test_real_muesr_contact_field_converts_the_coupling_unit(self, real_muesr) -> None:
        # A uniform 1 mu_B ferromagnet gives a contact field equal to the coupling in T per mu_B.
        options = MagneticFieldOptions(
            radius=_RADIUS,
            contact_coupling=contact_coupling_to_angstrom_minus3(0.5, "T_per_muB"),
        )

        results = calculate_commensurate_fields(
            _structure(), _model(), [(0.5, 0.5, 0.5), _GENERAL_SITE], options=options
        )

        for result in results:
            assert result.contact == pytest.approx((0.0, 0.0, 0.5), rel=1e-6, abs=1e-9)

    @pytest.mark.parametrize(("nnn", "rcont"), [(1, 10.0), (2, 10.0), (4, 10.0), (4, 2.5)])
    def test_real_muesr_contact_field_follows_the_contact_shell(
        self, real_muesr, nnn, rcont
    ) -> None:
        model = _single_q_model((0.5, 0.0, 0.25), (0.0, 0.0, 1.0), (0.3, 0.0, 0.0))
        options = _single_site_options(radius=_RADIUS, contact_coupling=0.1, nnn=nnn, rcont=rcont)

        result, *_ = calculate_commensurate_fields(
            _structure(), model, [_GENERAL_SITE], options=options
        )

        expected = _direct_contact_field(_structure(), model, _GENERAL_SITE, 0.1, nnn, rcont)
        assert np.linalg.norm(expected) > 1e-3
        np.testing.assert_allclose(result.contact, expected, rtol=1e-6, atol=1e-9)
        assert result.calculation_parameters["nnn"] == nnn
        assert result.calculation_parameters["rcont"] == rcont

    @pytest.mark.parametrize(("nnn", "rcont"), [(1, 10.0), (6, 10.0), (3, 3.5)])
    def test_real_muesr_ferromagnet_contact_field_does_not_depend_on_the_shell(
        self, real_muesr, nnn, rcont
    ) -> None:
        options = _single_site_options(
            radius=_RADIUS,
            contact_coupling=contact_coupling_to_angstrom_minus3(0.5, "T_per_muB"),
            nnn=nnn,
            rcont=rcont,
        )

        (result,) = calculate_commensurate_fields(
            _structure(), _model(), [_GENERAL_SITE], options=options
        )

        assert result.contact == pytest.approx((0.0, 0.0, 0.5), rel=1e-6, abs=1e-9)

    def test_real_muesr_distortion_corrected_field_matches_the_distorted_lattice(
        self, real_muesr
    ) -> None:
        # The Fe one cell along +x moves 0.1 Å away from the muon in a q = 1/4 helix,
        # where the lattice sum and the correction must agree on that Fe's moment.
        model = _single_q_model((0.25, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _MU_X, {(1.0, 0.0, 0.0): (0.1, 0.0, 0.0)}
        )

        result, *_ = calculate_commensurate_fields(
            _structure(),
            model,
            [_MU_X],
            options=MagneticFieldOptions(radius=_RADIUS),
            distorted_structures=[relaxed],
        )

        distorted = _direct_lattice_field(
            _structure(),
            model,
            _MU_X,
            _RADIUS,
            displacements={(0, (1.0, 0.0, 0.0)): (0.1, 0.0, 0.0)},
        )
        assert np.linalg.norm(result.distortion) > 1e-3
        np.testing.assert_allclose(
            np.asarray(result.dipolar) + np.asarray(result.distortion),
            distorted,
            rtol=1e-6,
            atol=1e-9,
        )

    def test_real_muesr_distribution_correction_matches_commensurate_per_translation(
        self,
        real_muesr,
    ) -> None:
        # q = 1/4 counts as incommensurate below period 4, so the distribution path
        # evaluates exact harmonic phases while the commensurate path evaluates each
        # of the four translations. The 2^15 1D grid hits every quarter-turn exactly.
        model = _single_q_model((0.25, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        relaxed = relaxed_muon_supercell(
            _structure(), (3, 3, 3), _GENERAL_SITE, {(1.0, 0.0, 0.0): (0.1, 0.05, -0.05)}
        )
        common = {
            "radius": _RADIUS,
            "contact_coupling": 0.1,
            "nnn": 2,
            "rcont": 3.0,
            "include_lorentz": False,
        }
        distribution_options = _single_site_options(**common, commensurate_max_period=2)

        def _distribution(distorted):
            return calculate_incommensurate_field_distributions(
                _structure(),
                model,
                [_GENERAL_SITE],
                options=distribution_options,
                distorted_structures=distorted,
            )[0].fields_T

        plain = _distribution(None)
        corrected = _distribution([relaxed])
        translated = calculate_commensurate_fields(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(**common),
            distorted_structures=[relaxed],
        )

        assert len(translated) == 4
        for result in translated:
            uncorrected = np.asarray(result.dipolar) + np.asarray(result.contact)
            sample = int(np.argmin(np.linalg.norm(plain - uncorrected, axis=1)))
            np.testing.assert_allclose(plain[sample], uncorrected, rtol=1e-12, atol=1e-12)
            assert np.linalg.norm(result.distortion) > 1e-3
            np.testing.assert_allclose(
                corrected[sample] - plain[sample], result.distortion, rtol=1e-12, atol=1e-12
            )

    def test_real_muesr_contact_shell_matches_the_contact_field(self, real_muesr) -> None:
        # The pristine half of the contact correction must be muLFC's own contact
        # average, 1/r^3-weighted over the nnn nearest moments, or the correction
        # would not difference cleanly against muesr's contact field.
        model = _single_q_model((0.5, 0.0, 0.25), (0.0, 0.0, 1.0), (0.3, 0.0, 0.0))
        options = _single_site_options(radius=_RADIUS, contact_coupling=0.1, nnn=3, rcont=4.0)
        result, *_ = calculate_commensurate_fields(
            _structure(), model, [_GENERAL_SITE], options=options
        )
        distortion = map_muon_distortion(
            _structure(),
            relaxed_muon_supercell(_structure(), (4, 4, 4), _GENERAL_SITE),
            _GENERAL_SITE,
        )
        (model_data,) = module.get_muesr_model_data(_structure(), model)

        _dipolar, change = module._component_distortion_changes(model_data, distortion, options)
        coefficients = (
            model_data.fc[distortion.atom_indices]
            * np.exp(-2j * np.pi * (distortion.cell_offsets @ model_data.k_rlu))[:, np.newaxis]
        )
        shell = module.contact_shell_mean(
            distortion.pristine_vectors,
            coefficients,
            np.ones(len(coefficients), dtype=bool),
            nnn=3,
            rcont=4.0,
            reach_limit=6.0,
        )

        assert change == pytest.approx(np.zeros(3), abs=1e-15)
        expected = 0.1 * module.CONTACT_FIELD_T_PER_ANGSTROM_MINUS3_PER_MUB * shell.real
        assert np.linalg.norm(expected) > 1e-2
        np.testing.assert_allclose(result.contact, expected, rtol=1e-6, atol=1e-9)

    def test_real_muesr_commensurate_lists_the_field_at_each_translated_site(
        self, real_muesr
    ) -> None:
        model = _single_q_model((0.0, 0.0, 0.25), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

        results = calculate_commensurate_fields(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(radius=_RADIUS, contact_coupling=0.1, nnn=3, rcont=4.0),
        )

        assert [result.site_label for result in results] == [
            f"site 1 + (0, 0, {step})" for step in range(4)
        ]
        for result in results:
            expected = _direct_lattice_field(_structure(), model, result.muon_position, _RADIUS)
            np.testing.assert_allclose(result.dipolar, expected, rtol=1e-6, atol=1e-9)
            assert result.calculation_parameters["contact_coupling"] == 0.1
            assert result.calculation_parameters["nnn"] == 3
            assert result.calculation_parameters["rcont"] == 4.0
            assert result.calculation_parameters["modulated"] is True
            assert result.calculation_parameters["radius_ang"] == _RADIUS
            assert len(result.calculation_parameters["cells"]) == 3

    @pytest.mark.parametrize(
        ("real", "imaginary"),
        [
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((0.0, 0.0, 1.0), (0.0, 0.5, 0.0)),
            ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
        ],
        ids=["circular-helix", "elliptical", "spin-density-wave"],
    )
    def test_real_muesr_incommensurate_fields_trace_the_direct_sum_ellipse(
        self, real_muesr, real, imaginary
    ) -> None:
        # A single-q structure gives B(theta) = cos(theta) B0 + sin(theta) B90, where
        # B0 is the field of the model and B90 that of the model a quarter turn on.
        q = (0.1234, 0.0, 0.0)
        coefficient = np.asarray(real) + 1j * np.asarray(imaginary)
        quarter = -1j * coefficient
        options = _single_site_options(radius=_RADIUS, include_lorentz=False)

        (result,) = calculate_incommensurate_field_distributions(
            _structure(), _single_q_model(q, real, imaginary), [_GENERAL_SITE], options=options
        )

        basis = np.stack(
            [
                _direct_lattice_field(
                    _structure(), _single_q_model(q, real, imaginary), _GENERAL_SITE, _RADIUS
                ),
                _direct_lattice_field(
                    _structure(),
                    _single_q_model(q, quarter.real, quarter.imag),
                    _GENERAL_SITE,
                    _RADIUS,
                ),
            ],
            axis=1,
        )
        coefficients, *_ = np.linalg.lstsq(basis, result.fields_T.T, rcond=None)
        np.testing.assert_allclose(basis @ coefficients, result.fields_T.T, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(coefficients, axis=0), 1.0, rtol=0.0, atol=1e-6)

    def test_real_muesr_dipolar_tensor_maps_a_moment_onto_its_lattice_field(
        self, real_muesr
    ) -> None:
        options = _single_site_options(radius=_RADIUS)

        (result,) = calculate_dipolar_tensors_for_atoms(
            _structure(), [_GENERAL_SITE], magnetic_ion_indices=[0], options=options
        )

        tensor = np.asarray(result.tensor_T_per_muB)
        np.testing.assert_allclose(tensor, tensor.T, rtol=0.0, atol=1e-12)
        assert np.trace(tensor) == pytest.approx(0.0, abs=1e-9)
        for axis in np.eye(3):
            expected = _direct_lattice_field(
                _structure(), _single_q_model((0.0, 0.0, 0.0), axis), _GENERAL_SITE, _RADIUS
            )
            np.testing.assert_allclose(tensor @ axis, expected, rtol=1e-6, atol=1e-9)

    def test_ab_plane_sum_gives_the_continuum_fields_of_a_long_wavelength_mode(self) -> None:
        bulk = MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3 / _SC_LATTICE**3
        for moment, expected in (((0.0, 0.0, 1.0), 2.0 / 3.0), ((1.0, 0.0, 0.0), 1.0 / 3.0)):
            model = _single_q_model((0.0, 0.0, _SC_WAVEVECTOR), moment)
            major, _minor = _ab_plane_field_ellipse(model, _SC_WAVEVECTOR, _SC_BODY_CENTRE)
            assert major == pytest.approx(expected * bulk, rel=2e-3)

    @pytest.mark.parametrize("radius", [40.0, 100.0, 200.0])
    @pytest.mark.parametrize(
        ("real", "imaginary", "continuum"),
        [
            ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (2.0 / 3.0, 0.0)),
            ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0 / 3.0, 0.0)),
            ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (2.0 / 3.0, 1.0 / 3.0)),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0 / 3.0, 1.0 / 3.0)),
        ],
        ids=["longitudinal-sdw", "transverse-sdw", "cycloid", "helix"],
    )
    def test_real_muesr_long_wavelength_distribution_matches_the_plane_sum_at_any_radius(
        self, real_muesr, radius, real, imaginary, continuum
    ) -> None:
        model = _single_q_model((0.0, 0.0, _SC_WAVEVECTOR), real, imaginary)

        (result,) = calculate_incommensurate_field_distributions(
            _sc_structure(),
            model,
            [_SC_BODY_CENTRE],
            options=_sc_options(radius),
        )

        major, minor = _ab_plane_field_ellipse(model, _SC_WAVEVECTOR, _SC_BODY_CENTRE)
        magnitudes = result.magnitudes_T
        assert magnitudes.max() == pytest.approx(major, rel=1e-2)
        assert magnitudes.min() == pytest.approx(minor, abs=1e-2 * major)
        bulk = MAGNETIZATION_FIELD_T_PER_MUB_PER_ANGSTROM_MINUS3 / _SC_LATTICE**3
        np.testing.assert_allclose(
            [magnitudes.max(), magnitudes.min()],
            np.asarray(continuum) * bulk,
            rtol=0,
            atol=1e-2 * bulk,
        )
        assert result.calculation_parameters["modulated"] is True

    @pytest.mark.parametrize("radius", [40.0, 100.0, 200.0])
    @pytest.mark.parametrize(
        "moment", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)], ids=["longitudinal", "transverse"]
    )
    def test_real_muesr_commensurate_long_wavelength_field_matches_the_plane_sum(
        self, real_muesr, radius, moment
    ) -> None:
        model = _single_q_model((0.0, 0.0, 1 / 64), moment)

        result, *_ = calculate_commensurate_fields(
            _sc_structure(),
            model,
            [_SC_BODY_CENTRE],
            options=_sc_options(radius, commensurate_max_period=64),
        )

        expected = _ab_plane_field(model, _SC_BODY_CENTRE)
        np.testing.assert_allclose(
            np.add(result.dipolar, result.lorentz),
            expected,
            rtol=0,
            atol=1e-2 * np.linalg.norm(expected),
        )
        assert result.calculation_parameters["modulated"] is True

    @pytest.mark.parametrize(
        "moment", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)], ids=["longitudinal", "transverse"]
    )
    def test_real_muesr_commensurate_field_matches_the_plane_sum_at_each_translation(
        self, real_muesr, moment
    ) -> None:
        model = _single_q_model((0.0, 0.0, 1 / 12), moment)

        results = calculate_commensurate_fields(
            _sc_structure(), model, [_SC_BODY_CENTRE], options=_sc_options(40.0)
        )

        assert len(results) == 12
        scale = max(np.linalg.norm(_ab_plane_field(model, r.muon_position)) for r in results)
        for result in results:
            np.testing.assert_allclose(
                np.add(result.dipolar, result.lorentz),
                _ab_plane_field(model, result.muon_position),
                rtol=0,
                atol=1e-2 * scale,
            )

    def test_worked_example_iron_dipolar_fields(self, real_muesr) -> None:
        sites = [_FE_OCTAHEDRAL, _FE_OCTAHEDRAL_ALONG_C, _FE_TETRAHEDRAL, _FE_TETRAHEDRAL_ALONG_C]

        results = calculate_commensurate_fields(
            _iron(),
            _iron_model(),
            sites,
            options=MagneticFieldOptions(find_equivalent_sites=False, group_equivalent_sites=False),
        )

        # Octahedral: +1.85 T where the Fe-Fe axis lies along M, -0.93 T for the other two sublattices.
        assert [result.dipolar[2] for result in results[:2]] == pytest.approx(
            [-0.93, 1.85], abs=5e-3
        )
        # Tetrahedral: +0.26 T and -0.53 T.
        assert [result.dipolar[2] for result in results[2:]] == pytest.approx(
            [0.26, -0.53], abs=5e-3
        )
        for result in results:
            assert result.dipolar[:2] == pytest.approx((0.0, 0.0), abs=1e-9)
            assert result.lorentz[2] == pytest.approx(0.72, abs=5e-3)
            direct = _direct_lattice_field(_iron(), _iron_model(), result.muon_position, 100.0)
            np.testing.assert_allclose(result.dipolar, direct, atol=3e-4)

    @pytest.mark.parametrize(
        ("site", "multiplicity", "expected_counts"),
        [(_FE_OCTAHEDRAL, 6, (4, 2)), (_FE_TETRAHEDRAL, 12, (4, 8))],
        ids=["octahedral", "tetrahedral"],
    )
    def test_worked_example_iron_dipolar_field_averages_to_zero_over_the_equivalent_sites(
        self, real_muesr, site, multiplicity, expected_counts
    ) -> None:
        grouped = calculate_commensurate_fields(
            _iron(),
            _iron_model(),
            [site],
            options=MagneticFieldOptions(find_equivalent_sites=True),
        )

        assert len(grouped) == 2
        assert tuple(result.multiplicity for result in grouped) == expected_counts
        assert sum(result.multiplicity for result in grouped) == multiplicity
        members = [member for group in grouped for member in group.members]
        assert len(members) == multiplicity
        assert np.mean([member.dipolar for member in members], axis=0) == pytest.approx(
            (0.0, 0.0, 0.0), abs=5e-3
        )
        # Symmetry-equivalent orientations agree in |B_dip| to ~1e-13 T (float64 sum order) at R = 100 Å.
        for group in grouped:
            mags = [float(np.linalg.norm(m.dipolar)) for m in group.members]
            assert max(mags) - min(mags) < 2e-13

    def test_worked_example_iron_lorentz_and_demagnetizing_fields_cancel_for_a_sphere(
        self,
        real_muesr,
    ) -> None:
        sphere = calculate_commensurate_fields(
            _iron(), _iron_model(), [_FE_OCTAHEDRAL], options=_iron_options(demag_shape="sphere")
        )[0]
        bare = calculate_commensurate_fields(
            _iron(), _iron_model(), [_FE_OCTAHEDRAL], options=_iron_options()
        )[0]
        plate = calculate_commensurate_fields(
            _iron(),
            _iron_model(),
            [_FE_OCTAHEDRAL],
            options=_iron_options(demag_shape="infinite_plate"),
        )[0]

        assert bare.contact == pytest.approx((0.0, 0.0, -1.11), abs=1e-6)
        assert sphere.lorentz[2] == pytest.approx(0.7243, abs=5e-4)
        assert sphere.demag[2] == pytest.approx(-0.7246, abs=5e-4)
        # Total at the 6b site (axis along a) with the measured contact field: the sphere and a bare lattice differ by -0.72 T.
        assert bare.total[2] == pytest.approx(-1.3118, abs=5e-4)
        assert sphere.total[2] == pytest.approx(-2.0364, abs=5e-4)
        assert plate.demag[2] == pytest.approx(-2.1737, abs=5e-4)

    def test_worked_example_iron_measured_magnetisation_replaces_the_model_value(
        self, real_muesr
    ) -> None:
        options = _iron_options(demag_shape="sphere", measured_magnetization=(0.0, 0.0, 2.0))

        (result,) = calculate_commensurate_fields(
            _iron(), _iron_model(), [_FE_OCTAHEDRAL], options=options
        )

        assert result.demag[2] == pytest.approx(-0.6587, abs=5e-4)
        assert result.total[2] == pytest.approx(-1.9705, abs=5e-4)

    def test_worked_example_iron_dipolar_tensors(self, real_muesr) -> None:
        octahedral, tetrahedral = calculate_dipolar_tensors_for_atoms(
            _iron(),
            [_FE_OCTAHEDRAL, _FE_TETRAHEDRAL],
            magnetic_ion_indices=[0, 1],
            options=MagneticFieldOptions(find_equivalent_sites=False),
        )

        np.testing.assert_allclose(
            octahedral.tensor_T_per_muB,
            np.diag([0.8419, -0.4210, -0.4210]),
            atol=_DOC_PRECISION * 4,
        )
        np.testing.assert_allclose(
            tetrahedral.tensor_T_per_muB,
            np.diag([0.1194, -0.2387, 0.1194]),
            atol=_DOC_PRECISION * 4,
        )

    def test_worked_example_a_type_antiferromagnet(self, real_muesr) -> None:
        model = _single_q_model((0.0, 0.0, 0.5), (0.0, 0.0, 1.0))

        results = calculate_commensurate_fields(
            _structure(),
            model,
            [(0.5, 0.5, 0.5), _FACE_CENTRE, _EDGE_CENTRE],
            options=MagneticFieldOptions(find_equivalent_sites=False, group_equivalent_sites=False),
        )

        # Each site gives +B and, one cell along c, -B.
        assert len(results) == 6
        for (result, translated), total in zip(
            zip(results[::2], results[1::2], strict=True), (0.0, -0.5493, -0.8003), strict=True
        ):
            # The finite sphere's count of the alternating layers leaves ~0.3 mT at R = 100 Å.
            assert result.lorentz == pytest.approx((0.0, 0.0, 0.0), abs=5e-4)
            assert result.total == pytest.approx((0.0, 0.0, total), abs=2e-4)
            assert translated.total == pytest.approx((0.0, 0.0, -total), abs=2e-4)

    # --- MnSi, the incommensurate helix worked example (tests/support/mnsi.py) ---------

    def test_worked_example_mnsi_helix_is_left_handed(self, real_muesr) -> None:
        for handedness in (-1, 1):
            moments = moments_at_atoms(
                mnsi_structure(), mnsi_helix(handedness), [0] * 4, [(n, n, n) for n in range(4)]
            )
            axis = np.ones(3) / np.sqrt(3.0)

            assert np.linalg.norm(moments, axis=1) == pytest.approx(MNSI_MOMENT)
            assert moments @ axis == pytest.approx(0.0, abs=1e-12)
            # Left-handed: the moment turns against the screw sense along +q.
            turns = [
                float(np.cross(first, second) @ axis) for first, second in zip(moments, moments[1:])
            ]
            assert all(turn * handedness > 0.0 for turn in turns)

    def test_worked_example_mnsi_distribution_edges_match_the_amato_prediction(
        self, real_muesr
    ) -> None:
        site_one, continuum = calculate_incommensurate_field_distributions(
            mnsi_structure(), mnsi_helix(), [MNSI_MUON], options=mnsi_options()
        )

        # The grid of phases is deterministic. Site I, on the k axis, is one line at 88 mT (×1).
        assert site_one.multiplicity == 1
        np.testing.assert_allclose(site_one.magnitudes_T, 0.0879, atol=5e-4)
        # Sites II-IV are equivalent (×3) and span 90 mT to 207 mT, the two horns of the lineshape.
        assert continuum.multiplicity == 3
        assert len(continuum.members) == 3
        assert continuum.magnitudes_T.min() == pytest.approx(0.0901, abs=5e-4)
        assert continuum.magnitudes_T.max() == pytest.approx(0.2066, abs=5e-4)
        # The singleton lies below the continuum's lower edge, as measured (91 mT and 96 mT).
        assert site_one.magnitudes_T.max() < continuum.magnitudes_T.min()
        assert all(check.converged for check in site_one.convergence)

    def test_worked_example_mnsi_site_two_terms_average_to_zero_but_not_their_size(
        self,
        real_muesr,
    ) -> None:
        (site_two,) = calculate_incommensurate_field_distributions(
            mnsi_structure(),
            mnsi_helix(),
            [MNSI_SITE_II],
            options=mnsi_options(find_equivalent_sites=False),
        )

        # Every term of the helix averages to zero over phase; Dipolar + Lorentz is independent of R.
        for name in ("dipolar", "lorentz", "contact"):
            assert np.linalg.norm(site_two.terms[name].mean_T) < 1e-9
        assert site_two.terms["dipolar"].rms_T == pytest.approx(0.0742, abs=5e-4)
        assert site_two.terms["lorentz"].rms_T == pytest.approx(0.0128, abs=5e-4)
        assert site_two.dipolar_lorentz is not None
        assert site_two.dipolar_lorentz.rms_T == pytest.approx(0.0812, abs=5e-4)
        assert site_two.terms["contact"].rms_T == pytest.approx(0.1943, abs=5e-4)
        assert site_two.total_rms_T == pytest.approx(0.1594, abs=5e-4)

    def test_worked_example_mnsi_contact_term_is_applied_to_the_sampled_distribution(
        self,
        real_muesr,
    ) -> None:
        continuum, site_one = calculate_incommensurate_field_distributions(
            mnsi_structure(),
            mnsi_helix(),
            [MNSI_MUON],
            options=MagneticFieldOptions(find_equivalent_sites=True),
        )

        # Without the contact coupling the dipolar field alone gives 47.8 mT to 104.4 mT at II-IV (×3, lower mean |B|)
        # and 106.5 mT at site I (×1, higher mean |B|).
        assert continuum.multiplicity == 3
        assert continuum.magnitudes_T.min() == pytest.approx(0.0478, abs=5e-4)
        assert continuum.magnitudes_T.max() == pytest.approx(0.1044, abs=5e-4)
        assert site_one.multiplicity == 1
        np.testing.assert_allclose(site_one.magnitudes_T, 0.1065, atol=5e-4)

    def test_worked_example_mnsi_the_helix_sense_matters_for_sites_two_to_four(
        self, real_muesr
    ) -> None:
        right = calculate_incommensurate_field_distributions(
            mnsi_structure(), mnsi_helix(1), [MNSI_MUON], options=mnsi_options()
        )

        # Site I is on the k axis and does not tell the senses apart; sites II-IV do.
        np.testing.assert_allclose(right[0].magnitudes_T, 0.0879, atol=5e-4)
        assert right[1].magnitudes_T.min() == pytest.approx(0.0856, abs=5e-4)
        assert right[1].magnitudes_T.max() == pytest.approx(0.2086, abs=5e-4)

    def test_cof2_rigid_lattice_dipolar_field_at_the_4c_site(self, real_muesr) -> None:
        (result,) = calculate_commensurate_fields(_cof2(), _cof2_antiferromagnet(), [_COF2_4C])

        assert result.dipolar[2] == pytest.approx(-0.2655, abs=5e-4)
        assert abs(result.dipolar[0]) < 1e-9 and abs(result.dipolar[1]) < 1e-9
        assert result.magnitude == pytest.approx(0.265, abs=1e-3)

    def test_cof2_sublattice_dipolar_tensors_match_de_renzi(self, real_muesr) -> None:
        corner, body = (
            calculate_dipolar_tensors_for_atoms(
                _cof2(),
                [(0.5, 0.0, 0.0)],
                magnetic_ion_indices=[index],
                options=_single_site_options(),
            )[0]
            for index in (0, 1)
        )

        per_angstrom3 = 1.0 / DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3
        np.testing.assert_allclose(
            np.diag(corner.tensor_T_per_muB) * per_angstrom3, (0.292, -0.177, -0.115), atol=0.004
        )
        np.testing.assert_allclose(
            np.diag(body.tensor_T_per_muB) * per_angstrom3, (-0.152, 0.159, -0.006), atol=0.004
        )

    def test_cof2_distortion_correction_from_the_mufinder_paper_displacements(
        self, real_muesr
    ) -> None:
        # The two nearest F move in by 0.50 and 0.57 Å and the two nearest Co out by
        # 0.14 and 0.17 Å (Huddart et al. 2022), in a 2x2x2 supercell.
        lattice = np.diag([_COF2_A, _COF2_A, 3.180])
        muon = np.asarray(_COF2_4C) @ lattice

        def radial(site: tuple[float, float, float], change: float) -> tuple[float, ...]:
            vector = np.asarray(site) @ lattice - muon
            return tuple(change * vector / np.linalg.norm(vector))

        moves = {
            (_COF2_X, _COF2_X, 0.0): radial((_COF2_X, _COF2_X, 0.0), -0.50),
            (-_COF2_X, 1.0 - _COF2_X, 0.0): radial((-_COF2_X, 1.0 - _COF2_X, 0.0), -0.57),
            (0.0, 0.0, 0.0): radial((0.0, 0.0, 0.0), 0.14),
            (0.0, 1.0, 0.0): radial((0.0, 1.0, 0.0), 0.17),
        }
        relaxed = relaxed_muon_supercell(_cof2(), (2, 2, 2), _COF2_4C, moves)

        (result,) = calculate_commensurate_fields(
            _cof2(), _cof2_antiferromagnet(), [_COF2_4C], distorted_structures=[relaxed]
        )

        assert result.distortion is not None
        assert result.distortion[2] == pytest.approx(0.0660, abs=5e-4)
        assert result.magnitude == pytest.approx(0.1996, abs=5e-4)

        # A moderate rigid cell drift (0.0787 A) smaller than the local ligand distortion RMS
        # (~0.114 A) with the saved raw folded site must still preserve the 4c orbit (4 sites,
        # not 8 or 16) and recover the same distortion-corrected local field.
        drift_cart = np.array([0.07, 0.03, 0.02], dtype=float)
        drift_unit = drift_cart @ np.linalg.inv(lattice)
        drift_super = drift_unit / 2.0
        drifted = Structure(
            label="cof2-sub-rms-drift",
            lattice_vectors=relaxed.lattice_vectors,
            species=list(relaxed.species),
            fractional_positions=[
                list(np.mod(np.asarray(row, dtype=float) + drift_super, 1.0))
                for row in relaxed.fractional_positions
            ],
            parent_structure_id=_cof2().id,
        )
        saved_raw_site = tuple(float(v) for v in np.mod(np.asarray(_COF2_4C) + drift_unit, 1.0))

        (drifted_grouped,) = calculate_commensurate_fields(
            _cof2(), _cof2_antiferromagnet(), [saved_raw_site], distorted_structures=[drifted]
        )
        drifted_ungrouped = calculate_commensurate_fields(
            _cof2(),
            _cof2_antiferromagnet(),
            [saved_raw_site],
            options=MagneticFieldOptions(find_equivalent_sites=True, group_equivalent_sites=False),
            distorted_structures=[drifted],
        )
        assert len(drifted_ungrouped) == 4
        assert drifted_grouped.multiplicity == 4
        assert drifted_grouped.distortion is not None
        assert abs(drifted_grouped.distortion[2]) == pytest.approx(
            abs(result.distortion[2]), abs=5e-4
        )
        assert drifted_grouped.magnitude == pytest.approx(result.magnitude, abs=5e-4)
        np.testing.assert_allclose(
            sorted(m.distortion[2] for m in drifted_grouped.members if m.distortion is not None),
            sorted(m.distortion[2] for m in result.members if m.distortion is not None),
            atol=5e-4,
        )

    def test_a_contact_shell_that_splits_a_tie_of_different_moments_is_warned(
        self, monkeypatch
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)
        options = MagneticFieldOptions(contact_coupling=_B2_COUPLING, nnn=2)

        (result,) = calculate_commensurate_fields(
            _b2_structure(), _b2_antiferromagnet(), [_B2_TETRAHEDRAL], options=options
        )

        (warning,) = _contact_warnings(result)
        assert "Contact neighbours (nnn) = 2 keeps 2 of the 4 magnetic ions" in warning
        assert "1.603 Å" in warning
        assert "2 × Fe 1, 2 × Mn 2" in warning
        assert "nnn = 4 includes them all" in warning

    @pytest.mark.parametrize(
        ("model", "nnn", "coupling"),
        [
            (_b2_antiferromagnet, 4, _B2_COUPLING),
            (_b2_antiferromagnet, 8, _B2_COUPLING),
            (_b2_ferromagnet, 2, _B2_COUPLING),
            (_b2_antiferromagnet, 2, None),
        ],
        ids=["whole-tie", "two-whole-shells", "equal-moments", "no-contact-term"],
    )
    def test_a_contact_shell_that_keeps_a_tie_whole_or_ties_equal_moments_is_not_warned(
        self, monkeypatch, model, nnn, coupling
    ) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)
        options = MagneticFieldOptions(contact_coupling=coupling, nnn=nnn)

        (result,) = calculate_commensurate_fields(
            _b2_structure(), model(), [_B2_TETRAHEDRAL], options=options
        )

        assert _contact_warnings(result) == []

    def test_the_tie_warning_names_ions_within_the_tolerance(self, monkeypatch) -> None:
        # Moving the site 0.0004 Å along b leaves the four ions within 1e-3 Å of each other.
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)
        nudged = (0.5, 0.25 + 0.0004 / 2.868, 0.0)
        options = MagneticFieldOptions(contact_coupling=_B2_COUPLING, nnn=3)

        (result,) = calculate_commensurate_fields(
            _b2_structure(), _b2_antiferromagnet(), [nudged], options=options
        )

        (warning,) = _contact_warnings(result)
        assert "keeps 3 of the 4 magnetic ions" in warning
        assert module.CONTACT_SHELL_TIE_TOLERANCE_ANG == pytest.approx(1e-3)

    def test_the_mnsi_contact_shell_warns_at_two_neighbours_and_not_at_three(
        self, monkeypatch
    ) -> None:
        # The three nearest Mn tie at 1.760 Å. At site I, on the helix axis, they
        # share one helix phase and so one moment; at sites II to IV they differ.
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)

        def _warnings(nnn: int) -> tuple[list[str], list[list[str]]]:
            results = calculate_incommensurate_field_distributions(
                mnsi_structure(),
                mnsi_helix(),
                [MNSI_MUON],
                options=mnsi_options(nnn=nnn, group_equivalent_sites=False),
            )
            site_one = [
                _contact_warnings(result)
                for result in results
                if np.allclose(result.muon_position, MNSI_MUON, atol=1e-6)
            ]
            others = [
                _contact_warnings(result)
                for result in results
                if not np.allclose(result.muon_position, MNSI_MUON, atol=1e-6)
            ]
            assert len(site_one) == 1
            return site_one[0], others

        site_one, others = _warnings(2)
        assert site_one == []
        assert len(others) == 3
        assert all(
            len(site) == 1 and "keeps 2 of the 3 magnetic ions" in site[0] for site in others
        )
        assert "1.760 Å" in others[0][0] and "nnn = 3 includes them all" in others[0][0]
        site_one_3, others_3 = _warnings(3)
        assert site_one_3 == []
        assert others_3 == [[], [], []]

    def test_the_tie_checker_reports_each_site_for_a_live_setting(self) -> None:
        check = module.contact_shell_tie_checker(
            _b2_structure(), _b2_antiferromagnet(), [_B2_TETRAHEDRAL], find_equivalent_sites=False
        )

        (warning,) = check(2, 10.0)
        assert "nnn = 4 includes them all" in warning
        assert check(4, 10.0) == ()
        # A radius inside the tie leaves no ion to split.
        assert check(2, 1.5) == ()

    def test_the_tie_checker_labels_equivalent_sites(self) -> None:
        check = module.contact_shell_tie_checker(
            _b2_structure(), _b2_antiferromagnet(), [_B2_TETRAHEDRAL], find_equivalent_sites=True
        )

        warnings = check(2, 10.0)

        assert len(warnings) == 12
        assert warnings[0].startswith("site 1 equiv 1: ")

    def test_the_tie_checker_has_nothing_to_check_without_moments(self) -> None:
        check = module.contact_shell_tie_checker(
            _structure(), _empty_model(), [_MU_X], find_equivalent_sites=False
        )

        assert check(2, 10.0) == ()

    @pytest.mark.parametrize(
        ("model", "warned"), [(_antiferromagnet, True), (_ferromagnet, False)], ids=["afm", "fm"]
    )
    def test_contact_distortion_warns_of_a_tie_across_the_shell_edge(
        self, monkeypatch, model, warned
    ) -> None:
        # Two Fe tie 1.5 Å from the muon in the relaxed supercell for one contact place.
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 0)))
        relaxed = relaxed_muon_supercell(_structure(), (3, 3, 3), _MU_X)
        options = MagneticFieldOptions(contact_coupling=0.1, nnn=1, rcont=2.0)

        result, *_ = calculate_commensurate_fields(
            _structure(), model(), [_MU_X], options=options, distorted_structures=[relaxed]
        )

        warnings = _contact_warnings(result)
        if warned:
            assert any(
                text.startswith(
                    "In the relaxed supercell, Contact neighbours (nnn) = 1 keeps 1 of the 2"
                )
                for text in warnings
            )
        else:
            assert warnings == []
            assert result.distortion == pytest.approx((0.0, 0.0, 0.0), abs=1e-15)

    def test_contact_shell_warnings_survive_a_save(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)
        options = MagneticFieldOptions(contact_coupling=_B2_COUPLING, nnn=2)
        (result,) = calculate_commensurate_fields(
            _b2_structure(), _b2_antiferromagnet(), [_B2_TETRAHEDRAL], options=options
        )

        restored = MagneticFieldResult.from_json(json.loads(json.dumps(result.to_json())))

        assert _contact_warnings(restored) == _contact_warnings(result)

    def test_real_muesr_distribution_contact_averages_one_shell_over_every_component(
        self,
        real_muesr,
    ) -> None:
        # The Fe and Mn components are summed separately on the distribution path.
        # Averaging each component's own shell gave the Fe pair's -1000 mT plus the
        # Mn shell's +1000 mT; the octahedral shell holds only the two Fe.
        options = _single_site_options(contact_coupling=_B2_COUPLING)

        (commensurate,) = calculate_commensurate_fields(
            _b2_structure(), _b2_antiferromagnet(), [_B2_OCTAHEDRAL], options=options
        )
        (distribution,) = calculate_incommensurate_field_distributions(
            _b2_structure(), _b2_antiferromagnet(), [_B2_OCTAHEDRAL], options=options
        )

        assert commensurate.contact == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)
        assert distribution.terms["contact"].mean_T == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)
        assert distribution.terms["contact"].rms_T == pytest.approx(1.0, abs=1e-6)

    def test_real_muesr_commensurate_contact_averages_one_shell_over_every_wavevector(
        self,
        real_muesr,
    ) -> None:
        # The Mn component at q = (0, 0, 1) needs its own lattice sum; its moments
        # point up once the phase of its body-centre position is applied, so all
        # six ions are up and the octahedral shell gives -1000 mT, not twice that.
        model = _b2_antiferromagnet(mn_q=(0.0, 0.0, 1.0))
        options = _single_site_options(contact_coupling=_B2_COUPLING)

        (result,) = calculate_commensurate_fields(
            _b2_structure(), model, [_B2_OCTAHEDRAL], options=options
        )

        assert result.contact == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)

    def test_real_muesr_shared_shell_matches_the_backend_when_every_call_sees_the_shell(
        self, real_muesr, monkeypatch
    ) -> None:
        # A linear SDW is summed as two circular helices on the same ions, so the
        # backend's own per-call average is already right there; the shared shell
        # must reproduce it row for row, which pins its lookup phases.
        model = _single_q_model((0.3, 0.0, 0.0), (0.0, 0.0, 1.0))
        options = _single_site_options(
            radius=_RADIUS,
            contact_coupling=0.1,
            nnn=3,
        )

        def _contact():
            (result,) = calculate_incommensurate_field_distributions(
                _structure(), model, [_GENERAL_SITE], options=options
            )
            return result.terms["contact"]

        shared = _contact()
        monkeypatch.setattr(module, "_needs_shared_contact_shell", lambda entries: False)
        backend = _contact()

        assert backend.rms_T > 1e-3
        assert shared.mean_T == pytest.approx(backend.mean_T, abs=1e-9)
        assert shared.rms_T == pytest.approx(backend.rms_T, rel=1e-6)

    def test_the_tie_warning_does_not_call_every_tied_moment_different(self, monkeypatch) -> None:
        # The four ions tied at 1.603 Å are two Fe up and two Mn down: their
        # moments are not all different, only not all equal.
        _install_fake_muesr(monkeypatch, locfield=_zero_locfield)
        options = MagneticFieldOptions(contact_coupling=_B2_COUPLING, nnn=3)

        (result,) = calculate_commensurate_fields(
            _b2_structure(), _b2_antiferromagnet(), [_B2_TETRAHEDRAL], options=options
        )

        (warning,) = _contact_warnings(result)
        assert "magnetic ions that tie at 1.603 Å from the muon (2 × Fe 1, 2 × Mn 2)" in warning
        assert "whose moments are not all equal" in warning
        assert "with different moments" not in warning

    def test_the_tie_checker_of_a_commensurate_order_compares_the_summed_moments(self) -> None:
        # Fe and Mn both up, as two k = 0 components: the commensurate sum merges
        # them, so the four tied ions carry one moment and the result has no warning.
        check = module.contact_shell_tie_checker(
            _b2_structure(), _b2_ferromagnet(), [_B2_TETRAHEDRAL], find_equivalent_sites=False
        )

        assert check(2, 10.0) == ()


# --- Translations of a commensurate q != 0 order ------------------------------------


def _hand_helix_field(q_a: float, muon_frac) -> np.ndarray:
    """The dipolar field, in T, of a helix along a in the 3 Å cubic cell, written out by hand.

    One Fe per cell carries ``cos(2 pi q_a n_a) z + sin(2 pi q_a n_a) y`` mu_B, and the sum runs
    over every Fe closer to the muon than ``_RADIUS``.
    """

    muon = 3.0 * np.asarray(muon_frac, dtype=float)
    centre = np.floor(muon_frac).astype(int)
    field = np.zeros(3)
    span = range(-6, 7)
    for i in span:
        for j in span:
            for k in span:
                cell = centre + (i, j, k)
                r = 3.0 * cell - muon
                distance = np.linalg.norm(r)
                if not distance < _RADIUS:
                    continue
                angle = 2.0 * np.pi * q_a * cell[0]
                moment = np.array([0.0, np.sin(angle), np.cos(angle)])
                field += (3.0 * (moment @ r) * r / distance**2 - moment) / distance**3
    return DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 * field


def _two_q_model(q_long, q_short) -> MagneticStructureModel:
    """A helix at ``q_long`` and a collinear wave at ``q_short``, both along a, on every atom."""

    return MagneticStructureModel(
        q_basis_rlu=((q_long, 0.0, 0.0), (q_short, 0.0, 0.0), (0.0, 0.0, 0.0)),
        components=(
            MagneticComponent(
                component_id="long",
                label="Long",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(
                    FourierTerm(
                        (1.0, 0.0, 0.0),
                        ComplexVector(real=(0.0, 0.0, 1.0), imaginary=(0.0, 1.0, 0.0)),
                    ),
                ),
            ),
            MagneticComponent(
                component_id="short",
                label="Short",
                kind="custom",
                selector=AtomSelector.all(),
                terms=(FourierTerm((0.0, 1.0, 0.0), ComplexVector.from_vector([0.6, 0.0, 0.0])),),
            ),
        ),
    )


def _three_q_helix_model(q: float) -> MagneticStructureModel:
    return MagneticStructureModel(
        q_basis_rlu=((q, 0.0, 0.0), (0.0, q, 0.0), (0.0, 0.0, q)),
        components=(
            _helix("q1", (1.0, 0.0, 0.0)),
            _helix("q2", (0.0, 1.0, 0.0)),
            _helix("q3", (0.0, 0.0, 1.0)),
        ),
    )


def _explicit_magnetic_supercell(
    structure, model, repeats
) -> tuple[Structure, MagneticStructureModel]:
    """The host repeated ``repeats`` times, each moment written out as its own q = 0 component."""

    positions, moments, atoms = moments_in_supercell(structure, model, repeats)
    lattice = np.diag(repeats) @ np.asarray(structure.lattice_vectors, dtype=float)
    supercell = Structure(
        label="explicit",
        lattice_vectors=lattice.tolist(),
        species=[structure.species[atom] for atom in atoms],
        fractional_positions=(positions @ np.linalg.inv(lattice)).tolist(),
    )
    components = tuple(
        MagneticComponent(
            component_id=f"ion {index}",
            label=f"Ion {index}",
            kind="custom",
            selector=AtomSelector.indices((index,)),
            terms=(FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector(moment.tolist())),),
        )
        for index, moment in enumerate(moments)
        if np.any(moment)
    )
    return supercell, MagneticStructureModel(components=components)


_GD_SITE = (0.37, 0.12, 0.07)


def _gdru2si2() -> Structure:
    """The conventional I4/mmm cell of the GdRu2Si2 worked example."""

    z = 0.3682
    return Structure(
        label="GdRu2Si2",
        lattice_vectors=[[4.1634, 0.0, 0.0], [0.0, 4.1634, 0.0], [0.0, 0.0, 9.6102]],
        species=["Gd", "Gd", "Ru", "Ru", "Ru", "Ru", "Si", "Si", "Si", "Si"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.5, 0.25],
            [0.5, 0.0, 0.25],
            [0.0, 0.5, 0.75],
            [0.5, 0.0, 0.75],
            [0.0, 0.0, z],
            [0.0, 0.0, 1.0 - z],
            [0.5, 0.5, 0.5 + z],
            [0.5, 0.5, 0.5 - z],
        ],
    )


def _gd_double_q_model(q: float) -> MagneticStructureModel:
    """Two perpendicular Gd helices at (q, 0, 0) and (0, q, 0), a double-q order."""

    def helix(name, q_coeff, real, imaginary):
        return MagneticComponent(
            component_id=name,
            label=name,
            kind="custom",
            selector=AtomSelector.species("Gd"),
            terms=(
                FourierTerm(q_coeff, ComplexVector(real=tuple(real), imaginary=tuple(imaginary))),
            ),
        )

    return MagneticStructureModel(
        q_basis_rlu=((q, 0.0, 0.0), (0.0, q, 0.0), (0.0, 0.0, 0.0)),
        components=(
            helix("q1", (1.0, 0.0, 0.0), (0.0, 0.0, 5.0), (0.0, 5.0, 0.0)),
            helix("q2", (0.0, 1.0, 0.0), (0.0, 0.0, 5.0), (5.0, 0.0, 0.0)),
        ),
    )


class TestMagneticFieldsMultiQHarmonicsAndGrouping:
    @pytest.mark.parametrize("period", [3, 4])
    def test_real_muesr_helix_lists_one_hand_checked_field_per_translation(
        self, real_muesr, period
    ) -> None:
        model = _single_q_model((1.0 / period, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))

        results = calculate_commensurate_fields(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(radius=_RADIUS),
        )

        assert [result.site_label for result in results] == [
            f"site 1 + ({n}, 0, 0)" for n in range(period)
        ]
        np.testing.assert_allclose(
            [result.muon_position for result in results],
            [np.add(_GENERAL_SITE, (n, 0, 0)) for n in range(period)],
        )
        dipolar = np.array([result.dipolar for result in results])
        for row, n in zip(dipolar, range(period), strict=True):
            expected = _hand_helix_field(1.0 / period, np.add(_GENERAL_SITE, (n, 0, 0)))
            np.testing.assert_allclose(row, expected, rtol=1e-6, atol=1e-9)
        assert len({round(float(np.linalg.norm(row)), 6) for row in dipolar}) > 1
        if period == 3:
            np.testing.assert_allclose(dipolar.sum(axis=0), 0.0, atol=1e-12)
        else:
            # Half a period along q reverses the moments, and so the field.
            np.testing.assert_allclose(dipolar[2], -dipolar[0], atol=1e-12)
            np.testing.assert_allclose(dipolar[3], -dipolar[1], atol=1e-12)

    def test_real_muesr_collinear_antiferromagnet_lists_plus_and_minus_the_field(
        self, real_muesr
    ) -> None:
        model = _single_q_model((0.0, 0.0, 0.5), (0.0, 0.0, 1.0))

        plus, minus = calculate_commensurate_fields(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(radius=_RADIUS),
        )

        assert plus.site_label == "site 1 + (0, 0, 0)"
        assert minus.site_label == "site 1 + (0, 0, 1)"
        assert np.linalg.norm(plus.total) > 0.1
        np.testing.assert_allclose(minus.total, -np.asarray(plus.total), atol=1e-12)
        assert minus.magnitude == pytest.approx(plus.magnitude)

    def test_real_muesr_period_twelve_is_listed_and_period_thirteen_is_a_distribution(
        self,
        real_muesr,
    ) -> None:
        options = _single_site_options(radius=_RADIUS, include_lorentz=False)
        twelve = _single_q_model((1.0 / 12.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        thirteen = _single_q_model((1.0 / 13.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))

        assert classify_magnetic_model(_structure(), twelve) == "commensurate"
        assert classify_magnetic_model(_structure(), thirteen) == "incommensurate"
        results = calculate_commensurate_fields(
            _structure(), twelve, [_GENERAL_SITE], options=options
        )
        assert len(results) == 12
        for result in results:
            expected = _direct_lattice_field(_structure(), twelve, result.muon_position, _RADIUS)
            np.testing.assert_allclose(result.dipolar, expected, rtol=1e-6, atol=1e-9)
        with pytest.raises(MagneticFieldError, match="received an incommensurate model"):
            calculate_commensurate_fields(_structure(), thirteen, [_GENERAL_SITE], options=options)

    @pytest.mark.parametrize(
        ("q", "commensurate"),
        [
            ((0.0, 0.0, 0.0), True),
            ((1.0, 0.0, 0.0), True),
            ((1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0), True),
            # The period is the least common multiple across the axes.
            ((1.0 / 3.0, 1.0 / 4.0, 0.0), True),
            ((1.0 / 3.0, 1.0 / 5.0, 0.0), False),
            ((1.0 / 13.0, 0.0, 0.0), False),
            ((0.22, 0.0, 0.0), False),
        ],
        ids=[
            "zero",
            "lattice-vector",
            "twelve",
            "twelve-across-axes",
            "fifteen",
            "thirteen",
            "fifty",
        ],
    )
    def test_a_period_above_twelve_counts_as_incommensurate(self, q, commensurate) -> None:
        assert is_commensurate_propagation_vector(q) is commensurate

    @pytest.mark.parametrize("q", [1.0 / 13.0, 0.22], ids=["period-13", "period-50"])
    def test_real_muesr_long_period_distribution_matches_the_sum_at_every_translation(
        self, real_muesr, q
    ) -> None:
        model = _single_q_model((q, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        period = 13 if q < 0.1 else 50

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(radius=_RADIUS, include_lorentz=False),
        )

        direct = np.linalg.norm(
            [
                _direct_lattice_field(
                    _structure(), model, np.add(_GENERAL_SITE, (n, 0, 0)), _RADIUS
                )
                for n in range(period)
            ],
            axis=1,
        )
        # |B|^2 of one q holds only the second harmonic, which equally spaced phases average exactly.
        assert result.total_rms_T == pytest.approx(np.sqrt(np.mean(direct**2)), rel=1e-6)
        sampled = np.linalg.norm(result.fields_T, axis=1)
        assert sampled.min() <= direct.min() + 1e-6
        assert sampled.max() >= direct.max() - 1e-6
        # Every translation's field is on the sampled curve.
        assert np.max(np.min(np.abs(direct[:, np.newaxis] - sampled[::16]), axis=1)) < 2e-3

    @pytest.mark.parametrize(
        ("q", "period"),
        [(1.0 / 13.0, 13), (0.22, 50), (0.44, 25)],
        ids=["period-13", "period-50", "period-25"],
    )
    @pytest.mark.parametrize("reverse", [False, True], ids=["q-first", "complement-first"])
    @pytest.mark.parametrize("dependent", [False, True], ids=["basis-pair", "dependent-pair"])
    def test_real_muesr_complementary_q_fields_match_every_translation(
        self, real_muesr, q, period, reverse, dependent
    ) -> None:
        first, second = (1.0 - q, q) if reverse else (q, 1.0 - q)
        site = _GENERAL_SITE
        model = _two_q_model(first, second)
        basis_q = first
        if dependent:
            # Both members of the complementary pair depend on a third component's phase.
            basis_q = q / 2.0
            period *= 2
            model = replace(
                model,
                q_basis_rlu=((first, 0.0, 0.0), (second, 0.0, 0.0), (basis_q, 0.0, 0.0)),
                components=(
                    replace(
                        model.components[0],
                        component_id="fundamental",
                        terms=(
                            FourierTerm(
                                (0.0, 0.0, 1.0), ComplexVector.from_vector([0.2, 0.3, 0.4])
                            ),
                        ),
                    ),
                    *model.components,
                ),
            )
        # A non-origin atom and nonzero phases pin the original Fourier amplitudes too.
        structure = replace(_structure(), fractional_positions=[[0.37, 0.43, 0.51]])
        model = replace(
            model,
            global_phase_turns=0.19,
            components=tuple(
                replace(c, phase_turns=0.07 * i) for i, c in enumerate(model.components)
            ),
        )
        (result,) = calculate_incommensurate_field_distributions(
            structure,
            model,
            [site],
            options=_single_site_options(
                radius=_RADIUS,
                include_lorentz=False,
            ),
        )
        direct = np.array(
            [
                _direct_lattice_field(structure, model, np.add(site, (n, 0, 0)), _RADIUS)
                for n in range(period)
            ]
        )
        phases = regenerate_phase_samples(result)
        assert phases is not None
        assert phases.component_phase_coefficients.shape[1] == 1
        assert set(phases.component_phase_coefficients[:, 0]) == (
            {-2.0, 1.0, 2.0} if dependent else {-1.0, 1.0}
        )
        assert result.fields_T_harmonics is not None
        # Evaluate exact harmonic decomposition at every translation's exact phase.
        translation_phases = np.mod(basis_q * np.arange(period), 1.0)[:, np.newaxis]
        evaluated = module._evaluate_harmonic_fields(
            result.fields_T_harmonics,
            translation_phases,
            phases.component_phase_coefficients,
            np.zeros((period, 0), dtype=float),
        )
        np.testing.assert_allclose(evaluated, direct, rtol=1e-6, atol=3e-7)

        restored = MagneticFieldDistributionResult.from_json(result.to_json())
        np.testing.assert_array_equal(restored.fields_T, result.fields_T)
        restored_phases = regenerate_phase_samples(restored)
        assert restored_phases is not None
        np.testing.assert_allclose(
            restored_phases.component_phase_coefficients, phases.component_phase_coefficients
        )

    @pytest.mark.parametrize(
        ("q_long", "q_short", "period"),
        [(1.0 / 13.0, 0.25, 52), (1.0 / 24.0, 1.0 / 12.0, 24)],
        ids=["independent", "harmonic"],
    )
    def test_real_muesr_a_short_period_beside_a_long_one_is_sampled_at_every_translation(
        self, real_muesr, q_long, q_short, period
    ) -> None:
        # Period 13 with 4 meets every pair of phases over 52 cells; the harmonic at 1/12 keeps
        # twice the phase of 1/24, so 24 cells give every field.
        model = _two_q_model(q_long, q_short)
        assert classify_magnetic_model(_structure(), model) == "incommensurate"

        (result,) = calculate_incommensurate_field_distributions(
            _structure(),
            model,
            [_GENERAL_SITE],
            options=_single_site_options(radius=_RADIUS, include_lorentz=False),
        )

        direct = np.array(
            [
                _direct_lattice_field(
                    _structure(), model, np.add(_GENERAL_SITE, (n, 0, 0)), _RADIUS
                )
                for n in range(period)
            ]
        )
        sampled = np.asarray(result.fields_T)
        # A harmonic rides on the continuous phase; any other short period has its own exact phases.
        harmonic = period == 24
        assert result.calculation_parameters["listed_phase_q_rlu"] == (
            [] if harmonic else [[q_short, 0.0, 0.0]]
        )
        # The short wave averages to zero over its translations, as over the direct ones.
        np.testing.assert_allclose(sampled.mean(axis=0), direct.mean(axis=0), atol=1e-6)
        assert result.total_rms_T == pytest.approx(
            np.sqrt(np.mean(np.sum(direct**2, axis=1))), rel=1e-6
        )
        # Every translation's field vector is one of the samples.
        nearest = [np.min(np.linalg.norm(sampled - row, axis=1)) for row in direct]
        assert max(nearest) < 2e-3

    def test_real_muesr_too_many_phase_sets_to_list_are_a_distribution_over_all_of_them(
        self,
        real_muesr,
    ) -> None:
        # Three helices of period 9 give 729 phase sets, more than the 512 a list holds.
        model = _three_q_helix_model(1.0 / 9.0)
        options = _single_site_options(radius=_RADIUS, include_lorentz=False)

        assert classify_magnetic_model(_structure(), model) == "incommensurate"
        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_GENERAL_SITE], options=options
        )

        direct = np.array(
            [
                _direct_lattice_field(
                    _structure(), model, np.add(_GENERAL_SITE, (a, b, c)), _RADIUS
                )
                for a in range(9)
                for b in range(9)
                for c in range(9)
            ]
        )
        sampled = np.asarray(result.fields_T)
        # Every phase set once: the samples are the direct fields, in some order.
        assert sampled.shape == direct.shape
        np.testing.assert_allclose(
            np.sort(np.linalg.norm(sampled, axis=1)),
            np.sort(np.linalg.norm(direct, axis=1)),
            rtol=1e-6,
            atol=1e-9,
        )
        assert result.calculation_parameters["resolved_phase_sampling"] == "grid"

    @pytest.mark.parametrize(
        ("q", "repeats"),
        [((0.25, 0.25, 0.25), (4, 4, 4)), ((0.5, 0.5, 0.5), (2, 2, 2))],
        ids=["period-4", "period-2"],
    )
    def test_real_muesr_mnsi_helix_translations_match_its_explicit_magnetic_supercell(
        self, real_muesr, q, repeats
    ) -> None:
        # The MnSi worked example's helix, contact shell and site, at a short period. The supercell has
        # no wavevector and no translations: the backend sums every moment where it stands.
        radius = 15.0
        model = mnsi_helix(q=q)
        results = calculate_commensurate_fields(
            mnsi_structure(),
            model,
            [MNSI_SITE_II],
            options=mnsi_options(
                find_equivalent_sites=False, group_equivalent_sites=False, radius=radius
            ),
        )
        assert len(results) == repeats[0]
        supercell, explicit = _explicit_magnetic_supercell(mnsi_structure(), model, repeats)

        sites = [np.asarray(result.muon_position) / repeats for result in results]
        references = calculate_commensurate_fields(
            supercell,
            explicit,
            sites,
            options=mnsi_options(
                find_equivalent_sites=False, group_equivalent_sites=False, radius=radius
            ),
        )

        assert len(references) == len(results)
        for result, reference in zip(results, references, strict=True):
            np.testing.assert_allclose(result.dipolar, reference.dipolar, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(result.contact, reference.contact, rtol=1e-6, atol=1e-7)
            # The sphere's count of the ions leaves the Lorentz terms under 1 mT at this radius.
            np.testing.assert_allclose(result.total, reference.total, atol=1e-3)
            direct = _direct_lattice_field(mnsi_structure(), model, result.muon_position, radius)
            np.testing.assert_allclose(result.dipolar, direct, rtol=1e-6, atol=1e-7)

    def test_real_muesr_mnsi_distribution_matches_the_direct_sum_over_translations(
        self, real_muesr
    ) -> None:
        # The worked example itself, q = 0.0147: translations along a sweep the helix's phase.
        radius = 15.0
        (result,) = calculate_incommensurate_field_distributions(
            mnsi_structure(),
            mnsi_helix(),
            [MNSI_SITE_II],
            options=_single_site_options(radius=radius, include_lorentz=False),
        )

        direct = np.linalg.norm(
            [
                _direct_lattice_field(
                    mnsi_structure(), mnsi_helix(), np.add(MNSI_SITE_II, (n, 0, 0)), radius
                )
                for n in range(0, 68)
            ],
            axis=1,
        )
        sampled = np.linalg.norm(result.fields_T, axis=1)
        assert sampled.mean() == pytest.approx(direct.mean(), abs=5e-4)
        assert sampled.min() == pytest.approx(direct.min(), abs=5e-4)
        assert sampled.max() == pytest.approx(direct.max(), abs=5e-4)

    def test_real_muesr_double_q_lists_every_pair_of_phases_with_one_contact_shell(
        self, real_muesr
    ) -> None:
        model = _gd_double_q_model(0.25)
        contact = {"contact_coupling": 0.1, "nnn": 3, "rcont": 10.0}

        results = calculate_commensurate_fields(
            _gdru2si2(),
            model,
            [_GD_SITE],
            options=_single_site_options(radius=_RADIUS, **contact),
        )

        assert len(results) == 16
        assert {result.site_label for result in results} == {
            f"site 1 + ({a}, {b}, 0)" for a in range(4) for b in range(4)
        }
        # The contact shell holds magnetic ions only, so the direct mean sees the Gd alone.
        gd_only = Structure(
            label="Gd",
            lattice_vectors=_gdru2si2().lattice_vectors,
            species=["Gd", "Gd"],
            fractional_positions=_gdru2si2().fractional_positions[:2],
        )
        for result in results:
            np.testing.assert_allclose(
                result.dipolar,
                _direct_lattice_field(_gdru2si2(), model, result.muon_position, _RADIUS),
                rtol=1e-6,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                result.contact,
                _direct_contact_field(gd_only, model, result.muon_position, 0.1, 3, 10.0),
                rtol=1e-6,
                atol=1e-8,
            )

    def test_real_muesr_long_period_double_q_samples_both_phases(self, real_muesr) -> None:
        q = 1.0 / 13.0
        model = _gd_double_q_model(q)

        assert classify_magnetic_model(_gdru2si2(), model) == "incommensurate"
        (result,) = calculate_incommensurate_field_distributions(
            _gdru2si2(),
            model,
            [_GD_SITE],
            options=_single_site_options(radius=_RADIUS, include_lorentz=False),
        )

        assert len(result.calculation_parameters["phase_basis_rlu"]) == 2
        direct = np.array(
            [
                _direct_lattice_field(_gdru2si2(), model, np.add(_GD_SITE, (a, b, 0)), _RADIUS)
                for a in range(13)
                for b in range(13)
            ]
        )
        assert result.total_rms_T == pytest.approx(
            np.sqrt(np.mean(np.sum(direct**2, axis=1))), rel=1e-3
        )

    def test_a_uniform_order_takes_one_lattice_sum_and_lists_one_row(self, monkeypatch) -> None:
        calls: list[object] = []

        def _locfield(sample, *_args, **_kwargs):
            calls.append(sample.mm.k)
            return [_Field(Dipolar=(0, 0, 1), Lorentz=(0, 0, 0), Contact=(0, 0, 0))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        (result,) = calculate_commensurate_fields(
            _structure(), _model(), [_SITE_A], options=_single_site_options()
        )

        assert len(calls) == 1
        assert result.site_label == "A"
        assert result.dipolar == (0.0, 0.0, 1.0)

    @pytest.mark.parametrize(("q", "sums"), [(0.5, 1), (0.25, 2), (1.0 / 3.0, 2)])
    def test_a_modulated_order_needs_the_second_sum_only_when_a_phase_can_read_it(
        self, monkeypatch, q, sums
    ) -> None:
        calls: list[object] = []

        def _locfield(sample, *_args, **_kwargs):
            calls.append(sample.mm.k)
            return [_Field(Dipolar=(0, 0, 1), Lorentz=(0, 0, 0), Contact=(0, 0, 0))]

        _install_fake_muesr(monkeypatch, locfield=_locfield)

        calculate_commensurate_fields(
            _structure(),
            _model([q, 0.0, 0.0]),
            [_SITE_A],
            options=MagneticFieldOptions(),
        )

        assert len(calls) == sums

    def test_equivalent_sites_and_translations_multiply(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_fields_per_muon(Dipolar=(0, 0, 1)))

        ungrouped = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [MuonSite(label="Mu", initial_fractional_position=[0.25, 0.25, 0.25])],
            options=MagneticFieldOptions(find_equivalent_sites=True, group_equivalent_sites=False),
        )

        assert len(ungrouped) == 16
        assert ungrouped[0].site_label == "Mu equiv 1 + (0, 0, 0)"
        assert ungrouped[1].site_label == "Mu equiv 1 + (0, 0, 1)"
        assert len({result.site_label for result in ungrouped}) == 16

        grouped = calculate_commensurate_fields(
            _structure(),
            _model([0.0, 0.0, 0.5]),
            [MuonSite(label="Mu", initial_fractional_position=[0.25, 0.25, 0.25])],
            options=MagneticFieldOptions(find_equivalent_sites=True),
        )
        assert len(grouped) == 1
        assert grouped[0].multiplicity == 16
        assert len(grouped[0].members) == 16

    def test_too_many_translations_are_refused_by_name(self, monkeypatch) -> None:
        _install_fake_muesr(monkeypatch, locfield=_phase_recording_locfield)
        q = 1.0 / 9.0
        model = MagneticStructureModel(
            q_basis_rlu=((q, 0.0, 0.0), (0.0, q, 0.0), (0.0, 0.0, q)),
            components=(
                _helix("q1", (1.0, 0.0, 0.0)),
                _helix("q2", (0.0, 1.0, 0.0)),
                _helix("q3", (0.0, 0.0, 1.0)),
            ),
        )

        with pytest.raises(MagneticFieldError, match="more than 512 inequivalent translations"):
            calculate_commensurate_fields(
                _structure(), model, [_SITE_A], options=MagneticFieldOptions()
            )

    def test_rational_half_turn_harmonic_preserves_exact_translation_locking(
        self, monkeypatch
    ) -> None:
        """Fix 1: rational q1=1/24 + q2=1/2 locks to the 24 real lattice translations where q2.T ∈ {0, 1/2}."""

        def _locfield(sample, _mode, cells, _radius, *_args, **_kwargs):
            origin = np.asarray(cells, dtype=float) // 2
            phase = np.exp(-2j * np.pi * float(np.dot(sample.mm.k, origin)))
            fc = np.asarray(sample.mm.fc, dtype=complex)[0] * phase
            return [
                _Field(
                    Dipolar=tuple(float(v) for v in np.real(fc)),
                    Lorentz=(0, 0, 0),
                    Contact=(0, 0, 0),
                )
            ]

        _install_fake_muesr(monkeypatch, locfield=_locfield)
        q_fund = (1.0 / 24.0, 0.0, 0.0)
        fundamental = MagneticComponent(
            component_id="fund",
            label="Fundamental",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(1.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(1.0, 0.0, 0.0), imaginary=(0.0, 0.0, 0.0)),
                ),
            ),
        )
        # Purely imaginary q=1/2 harmonic has Re[2i * exp(-i pi T_x)] = 0 at every lattice translation,
        # while real q=1/2 has Re[0.5 * exp(-i pi T_x)] = 0.5 * (-1)^T_x (mean-square 0.25, not 0.125).
        twelfth = MagneticComponent(
            component_id="h12",
            label="12th harmonic",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(12.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(0.0, 0.0, 0.5), imaginary=(0.0, 2.0, 0.0)),
                ),
            ),
        )
        model = MagneticStructureModel(
            q_basis_rlu=(q_fund, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(fundamental, twelfth),
        )

        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=_single_site_options()
        )

        translations = np.arange(24, dtype=float)
        expected = np.column_stack(
            [
                np.cos(2.0 * np.pi * translations / 24.0),
                np.zeros_like(translations),
                0.5 * np.cos(np.pi * translations),
            ]
        )
        assert result.fields_T.shape == (24, 3)
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)
        np.testing.assert_allclose(result.fields_T[:, 1], 0.0, atol=1e-12)
        assert result.total_rms_T == pytest.approx(np.sqrt(0.5 + 0.25), rel=1e-12)
        reloaded = MagneticFieldDistributionResult.from_json(result.to_json())
        np.testing.assert_array_equal(reloaded.fields_T, result.fields_T)

    def test_irrational_fundamental_with_complex_harmonic_evaluates_sine_coefficient(
        self,
        monkeypatch,
    ) -> None:
        """Fix 1: an irrational fundamental with a complex harmonic keeps continuous C and S evaluation."""

        def _locfield(sample, _mode, cells, _radius, *_args, **_kwargs):
            origin = np.asarray(cells, dtype=float) // 2
            phase = np.exp(-2j * np.pi * float(np.dot(sample.mm.k, origin)))
            fc = np.asarray(sample.mm.fc, dtype=complex)[0] * phase
            return [
                _Field(
                    Dipolar=tuple(float(v) for v in np.real(fc)),
                    Lorentz=(0, 0, 0),
                    Contact=(0, 0, 0),
                )
            ]

        _install_fake_muesr(monkeypatch, locfield=_locfield)
        q_irr = (float(np.sqrt(2.0) / 10.0), 0.0, 0.0)
        fundamental = MagneticComponent(
            component_id="fund",
            label="Fundamental",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(1.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(1.0, 0.0, 0.0), imaginary=(0.0, 0.0, 0.0)),
                ),
            ),
        )
        second_harmonic = MagneticComponent(
            component_id="h2",
            label="2nd harmonic",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(2.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(0.0, 0.0, 0.0), imaginary=(0.0, 2.0, 0.0)),
                ),
            ),
        )
        model = MagneticStructureModel(
            q_basis_rlu=(q_irr, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            components=(fundamental, second_harmonic),
        )

        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=_single_site_options()
        )

        phases = regenerate_phase_samples(result).phases_turns[:, 0]
        expected = np.column_stack(
            [
                np.cos(2.0 * np.pi * phases),
                2.0 * np.sin(2.0 * np.pi * 2.0 * phases),
                np.zeros_like(phases),
            ]
        )
        np.testing.assert_allclose(result.fields_T, expected, atol=1e-12)
        assert result.total_rms_T == pytest.approx(np.sqrt(0.5 + 2.0), rel=1e-6)

    def test_compact_harmonic_json_round_trip_reconstructs_exact_fields(self, monkeypatch) -> None:
        """Fix 3: public to_json()/from_json() and distribution_fields_from_json() reload deterministically."""

        def _locfield(sample, _mode, cells, _radius, *_args, **_kwargs):
            origin = np.asarray(cells, dtype=float) // 2
            phase = np.exp(-2j * np.pi * float(np.dot(sample.mm.k, origin)))
            fc = np.asarray(sample.mm.fc, dtype=complex)[0] * phase
            return [
                _Field(
                    Dipolar=tuple(float(v) for v in np.real(fc)),
                    Lorentz=(0, 0, 0),
                    Contact=(0, 0, 0),
                )
            ]

        _install_fake_muesr(monkeypatch, locfield=_locfield)
        model = MagneticStructureModel(
            q_basis_rlu=((0.137, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.0, 0.0)),
            components=(
                MagneticComponent(
                    component_id="inc",
                    label="Incommensurate",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm(
                            q_coeff=(1.0, 0.0, 0.0),
                            coefficient=ComplexVector(
                                real=(0.3, -0.1, 0.2), imaginary=(0.2, 0.6, -0.5)
                            ),
                        ),
                    ),
                ),
                MagneticComponent(
                    component_id="listed",
                    label="Listed quarter",
                    kind="custom",
                    selector=AtomSelector.all(),
                    terms=(
                        FourierTerm(
                            q_coeff=(0.0, 1.0, 0.0),
                            coefficient=ComplexVector(
                                real=(0.05, -0.02, 0.03), imaginary=(-0.01, 0.04, -0.06)
                            ),
                        ),
                    ),
                ),
            ),
        )
        applied = (0.125, -0.25, 0.5)
        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=_single_site_options(applied_field=applied)
        )
        payload = result.to_json()
        assert "fields_T" not in payload
        assert "fields_T_harmonics" in payload

        reloaded = MagneticFieldDistributionResult.from_json(payload)
        np.testing.assert_array_equal(reloaded.fields_T, result.fields_T)
        np.testing.assert_array_equal(distribution_fields_from_json(payload), result.fields_T)

        regen = regenerate_phase_samples(reloaded)
        t_inc = 2.0 * np.pi * regen.phases_turns[:, 0]
        t_list = 2.0 * np.pi * regen.listed_phases_turns[:, 0]
        expected = (
            np.asarray(applied, dtype=float)
            + np.cos(t_inc)[:, None] * np.array([0.3, -0.1, 0.2])
            + np.sin(t_inc)[:, None] * np.array([0.2, 0.6, -0.5])
            + np.cos(t_list)[:, None] * np.array([0.05, -0.02, 0.03])
            + np.sin(t_list)[:, None] * np.array([-0.01, 0.04, -0.06])
        )
        np.testing.assert_allclose(reloaded.fields_T, expected, atol=1e-14, rtol=0.0)

    def test_2d_high_order_harmonic_avoids_512_grid_aliasing_via_sobol(self, monkeypatch) -> None:
        """Fix 5: a 512*q1 harmonic in a 2D model must not alias onto integer turns of a 512x512 grid."""

        def _locfield(sample, _mode, cells, _radius, *_args, **_kwargs):
            origin = np.asarray(cells, dtype=float) // 2
            phase = np.exp(-2j * np.pi * float(np.dot(sample.mm.k, origin)))
            fc = np.asarray(sample.mm.fc, dtype=complex)[0] * phase
            return [
                _Field(
                    Dipolar=tuple(float(v) for v in np.real(fc)),
                    Lorentz=(0, 0, 0),
                    Contact=(0, 0, 0),
                )
            ]

        _install_fake_muesr(monkeypatch, locfield=_locfield)
        q1 = (0.00073, 0.0, 0.0)
        q2 = (0.0, 0.00117, 0.0)
        c1 = MagneticComponent(
            component_id="c1",
            label="q1",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(1.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(1.0, 0.0, 0.0), imaginary=(0.0, 0.0, 0.0)),
                ),
            ),
        )
        c2 = MagneticComponent(
            component_id="c2",
            label="q2",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(0.0, 1.0, 0.0),
                    coefficient=ComplexVector(real=(0.0, 1.0, 0.0), imaginary=(0.0, 0.0, 0.0)),
                ),
            ),
        )
        c512 = MagneticComponent(
            component_id="c512",
            label="512*q1",
            kind="custom",
            selector=AtomSelector.all(),
            terms=(
                FourierTerm(
                    q_coeff=(512.0, 0.0, 0.0),
                    coefficient=ComplexVector(real=(0.0, 0.0, 0.0), imaginary=(0.0, 0.0, 2.0)),
                ),
            ),
        )
        model = MagneticStructureModel(
            q_basis_rlu=(q1, q2, (0.0, 0.0, 0.0)),
            components=(c1, c2, c512),
        )

        (result,) = calculate_incommensurate_field_distributions(
            _structure(), model, [_SITE_A], options=_single_site_options(random_seed=42)
        )

        assert result.calculation_parameters["phase_sampling"] == "sobol"
        assert result.total_rms_T == pytest.approx(np.sqrt(3.0), rel=5e-3)

    def test_distribution_fields_from_json_rejects_oversized_and_missing_offset_harmonics(
        self,
    ) -> None:
        """Fixes 7 & 8: corrupt harmonic payloads raise ValueError without allocating huge arrays."""

        from mufinder.science.magnetic_fields import (
            MAX_HARMONIC_SAMPLE_COUNT,
            distribution_has_samples,
        )

        valid_harmonics = {
            "offset_T": [0.0, 0.0, 0.0],
            "continuous_cos_T": [[1.0, 0.0, 0.0]],
            "continuous_sin_T": [[0.0, 1.0, 0.0]],
            "listed_cos_T": [],
            "listed_sin_T": [],
        }
        oversized = {
            "fields_T_harmonics": valid_harmonics,
            "calculation_parameters": {
                "phase_basis_rlu": [[0.13, 0.0, 0.0]],
                "listed_phase_q_rlu": [],
                "component_phase_coefficients": [[1.0]],
                "phase_sample_count": MAX_HARMONIC_SAMPLE_COUNT + 1,
                "phase_sampling": "grid",
                "phase_sampling_seed": 1,
            },
        }
        assert distribution_has_samples(oversized) is False
        with pytest.raises(ValueError, match="exceeds maximum"):
            distribution_fields_from_json(oversized)

        too_many_dims = {
            "fields_T_harmonics": valid_harmonics,
            "calculation_parameters": {
                "phase_basis_rlu": [[0.13, 0.0, 0.0]] * 20,
                "listed_phase_q_rlu": [],
                "component_phase_coefficients": [[1.0] * 20],
                "phase_sample_count": 100,
                "phase_sampling": "sobol",
                "phase_sampling_seed": 1,
            },
        }
        assert distribution_has_samples(too_many_dims) is False
        with pytest.raises(ValueError, match="exceeds maximum"):
            distribution_fields_from_json(too_many_dims)

        missing_offset = {
            "fields_T_harmonics": {
                "continuous_cos_T": [[1.0, 0.0, 0.0]],
                "continuous_sin_T": [[0.0, 1.0, 0.0]],
                "listed_cos_T": [],
                "listed_sin_T": [],
            },
            "calculation_parameters": {
                "phase_basis_rlu": [[0.13, 0.0, 0.0]],
                "listed_phase_q_rlu": [],
                "component_phase_coefficients": [[1.0]],
                "phase_sample_count": 16,
                "phase_sampling": "grid",
                "phase_sampling_seed": 1,
            },
        }
        assert distribution_has_samples(missing_offset) is False
        with pytest.raises(ValueError, match="offset_T"):
            distribution_fields_from_json(missing_offset)

        # Fix 5: corrupt 2D grid geometry (10 is not a perfect square) returns False in
        # distribution_has_samples() and raises ValueError on decode.
        bad_2d_grid = {
            "fields_T_harmonics": {
                "offset_T": [0.0, 0.0, 0.0],
                "continuous_cos_T": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "continuous_sin_T": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "listed_cos_T": [],
                "listed_sin_T": [],
            },
            "calculation_parameters": {
                "phase_basis_rlu": [[0.13, 0.0, 0.0], [0.0, 0.17, 0.0]],
                "listed_phase_q_rlu": [],
                "component_phase_coefficients": [[1.0, 0.0], [0.0, 1.0]],
                "phase_sample_count": 10,
                "phase_sampling": "grid",
                "phase_sampling_seed": None,
            },
        }
        assert distribution_has_samples(bad_2d_grid) is False
        with pytest.raises(ValueError, match="2-dimensional phase grid"):
            distribution_fields_from_json(bad_2d_grid)

    def test_regenerate_phase_samples_allows_valid_legacy_sample_counts_above_harmonic_cap(
        self,
    ) -> None:
        """Fix 4: public regenerate_phase_samples keeps valid legacy Monte Carlo counts above 2^20."""

        legacy = MagneticFieldDistributionResult(
            site_label="legacy",
            muon_position=(0.1, 0.2, 0.3),
            fields_T=np.zeros((1, 3), dtype=float),
            histogram_centres_T=np.asarray([0.0], dtype=float),
            histogram_counts=np.asarray([1.0], dtype=float),
            calculation_parameters={
                "phase_basis_rlu": [[0.13, 0.0, 0.0]],
                "listed_phase_q_rlu": [],
                "component_phase_coefficients": [[1.0]],
                "phase_sample_count": 2_000_000,
                "phase_sampling": "montecarlo",
                "phase_sampling_seed": 7,
            },
        )

        regen = regenerate_phase_samples(legacy)
        assert regen.phases_turns.shape == (2_000_000, 1)

    # Issue #258: near-special-position merge and unique |B| grouping

    def test_near_special_position_merges_within_0_05_angstrom_without_snapping(self) -> None:
        fe = _iron()
        # 0.02 Å off the bcc Fe octahedral site (0.5, 0, 0): pairs around each special
        # position are 0.028–0.040 Å apart (<= 0.05 Å) and must merge into 6 orbit sites.
        delta_in = 0.02 / _FE_A
        displaced_in = (0.5, delta_in, 0.0)
        orbit = find_equivalent_muon_sites(fe, displaced_in)

        assert len(orbit) == 6
        # Every canonical representative sits unsnapped at 0.02 Å from its octahedral site.
        assert any(pos == pytest.approx((0.5, 0.0, delta_in), abs=1e-15) for pos in orbit)
        # Orbit size, exact canonical coordinates and exact ordering are strictly invariant.
        for image in (displaced_in, *orbit):
            from_image = find_equivalent_muon_sites(fe, image)
            assert len(from_image) == 6
            for left, right in zip(orbit, from_image, strict=True):
                assert left == pytest.approx(right, abs=1e-14)

        # 0.08 Å off (0.5, 0, 0): adjacent 4-fold images are ~0.113 Å apart (> 0.05 Å),
        # so they stay unmerged (24-site Wyckoff 24g orbit).
        delta_out = 0.08 / _FE_A
        orbit_out = find_equivalent_muon_sites(fe, (0.5, delta_out, 0.0))
        assert len(orbit_out) == 24
        assert any(pos == pytest.approx((0.5, delta_out, 0.0), abs=1e-15) for pos in orbit_out)

    def test_merged_orbit_fields_are_independent_of_starting_image_for_displaced_fe(
        self, real_muesr
    ) -> None:
        fe = _iron()
        model = _iron_model()
        d = 0.032 / _FE_A
        opts = MagneticFieldOptions(radius=12.0)

        from_y = calculate_commensurate_fields(fe, model, [(0.5, d, 0.0)], options=opts)
        from_z = calculate_commensurate_fields(fe, model, [(d, 0.0, 0.5)], options=opts)

        assert [g.multiplicity for g in from_y] == [g.multiplicity for g in from_z]
        assert sum(g.multiplicity for g in from_y) == 6
        for left, right in zip(from_y, from_z, strict=True):
            assert left.magnitude == pytest.approx(right.magnitude, abs=1e-12)
            assert left.total == pytest.approx(right.total, abs=1e-12)
            assert [m.site_label for m in left.members] == [m.site_label for m in right.members]
            # Coordinates remain unsnapped (each sits 0.032 Å from its octahedral site).
            for member in left.members:
                assert any(
                    abs(coord - round(coord * 2.0) / 2.0) > 1e-4 for coord in member.muon_position
                )

    def test_site_distortions_carries_generating_operation_for_close_fractional_images(
        self,
        real_muesr,
    ) -> None:
        # On a 100 Å axis, 0.5 + 0.0004 and 0.5 - 0.0004 are 0.08 Å apart (> 0.05 Å merge tolerance)
        # yet only 8e-4 apart in fractional coordinates (< 1e-3). Exercised through public
        # calculate_commensurate_fields, the inversion-related site must receive the inverted
        # distortion pattern rather than short-circuiting to identity.
        pristine = Structure(
            label="LongCell",
            lattice_vectors=[[100.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Fe", "O", "O"],
            fractional_positions=[[0.5, 0.0, 0.0], [0.48, 0.5, 0.5], [0.52, 0.5, 0.5]],
        )
        muon_pos = (0.5004, 0.5, 0.5)
        # Displace the Fe ion along +x (toward +x muon, away from -x muon) in the distorted cell.
        distorted = Structure(
            label="LongCellDistorted",
            lattice_vectors=[[100.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Fe", "O", "O", "H:mu"],
            fractional_positions=[
                [0.502, 0.0, 0.0],
                [0.48, 0.5, 0.5],
                [0.52, 0.5, 0.5],
                list(muon_pos),
            ],
        )
        model = MagneticStructureModel(
            components=(
                MagneticComponent(
                    component_id="fe",
                    label="Fe",
                    kind="collinear",
                    selector=AtomSelector.species("Fe"),
                    terms=(
                        FourierTerm((0.0, 0.0, 0.0), ComplexVector.from_vector([0.0, 0.0, 2.0])),
                    ),
                ),
            )
        )
        opts = MagneticFieldOptions(
            radius=12.0,
            find_equivalent_sites=True,
            group_equivalent_sites=False,
            orbit_merge_tolerance_ang=0.05,
        )
        results = calculate_commensurate_fields(
            pristine, model, [muon_pos], distorted_structures=[distorted], options=opts
        )
        assert len(results) == 2
        assert results[0].distortion is not None and results[1].distortion is not None
        # Under spatial inversion r -> -r, the dipolar tensor is even and a collinear [001] moment is
        # axial (even), so the inversion-transported distortion gives the exact same correction vector
        # at both sites (failing to invert moves Fe in the wrong direction and breaks the match).
        assert abs(results[0].distortion[2]) > 1e-4
        np.testing.assert_allclose(
            results[1].distortion, results[0].distortion, rtol=1e-6, atol=1e-9
        )
        # Cross-check: without inverting the displacement, the opposite-site correction differs strongly.
        wrong_distorted = Structure(
            label="WrongSign",
            lattice_vectors=[[100.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Fe", "O", "O", "H:mu"],
            fractional_positions=[
                [0.502, 0.0, 0.0],
                [0.48, 0.5, 0.5],
                [0.52, 0.5, 0.5],
                [0.4996, 0.5, 0.5],
            ],
        )
        (uninverted,) = calculate_commensurate_fields(
            pristine,
            model,
            [(0.4996, 0.5, 0.5)],
            distorted_structures=[wrong_distorted],
            options=_single_site_options(radius=12.0),
        )
        assert uninverted.distortion is not None
        assert abs(results[1].distortion[0] - uninverted.distortion[0]) > 1e-4

    def test_magnetic_field_options_honors_explicit_legacy_equivalent_tolerance(
        self, real_muesr
    ) -> None:
        fe = _iron()
        model = _iron_model()
        # 0.02 Å off (0.5, 0, 0) is ~0.007 fractional: legacy equivalent_tolerance=1e-4 does NOT
        # merge the 4-fold cluster (24 sites), while default 0.05 Å Cartesian merge merges to 6 sites.
        delta = 0.02 / _FE_A
        legacy_opts = MagneticFieldOptions(
            radius=12.0,
            find_equivalent_sites=True,
            group_equivalent_sites=False,
            equivalent_tolerance=1e-4,
        )
        legacy_results = calculate_commensurate_fields(
            fe, model, [(0.5, delta, 0.0)], options=legacy_opts
        )
        assert len(legacy_results) == 24

        conflict_opts = MagneticFieldOptions(
            radius=12.0,
            find_equivalent_sites=True,
            equivalent_tolerance=1e-4,
            orbit_merge_tolerance_ang=0.02,
        )
        with pytest.raises(MagneticFieldError, match="not both"):
            calculate_commensurate_fields(fe, model, [(0.5, delta, 0.0)], options=conflict_opts)

    def test_group_incommensurate_prevents_chaining_and_incompatible_applied_and_keeps_weights(
        self,
    ) -> None:
        # 1. Single-valued distributions at 200.0, 200.2, 200.4 mT must not transitively chain.
        def _const_dist(label: str, pos, bz: float, *, applied=(0.0, 0.0, 0.0), mult: int = 1):
            fields = np.tile(np.asarray([[0.0, 0.0, bz]], dtype=float), (8, 1))
            return MagneticFieldDistributionResult(
                site_label=label,
                muon_position=pos,
                fields_T=fields,
                histogram_centres_T=np.asarray([abs(bz)]),
                histogram_counts=np.asarray([8.0]),
                applied_T=applied,
                multiplicity=mult,
            )

        chain = [
            _const_dist("s1", (0.1, 0.0, 0.0), 0.2000),
            _const_dist("s2", (0.2, 0.0, 0.0), 0.2002),
            _const_dist("s3", (0.3, 0.0, 0.0), 0.2004),
        ]
        grouped_chain = module.group_incommensurate_field_distributions(chain)
        assert len(grouped_chain) == 2
        assert [g.multiplicity for g in grouped_chain] == [2, 1]

        # 2. Distributions with incompatible stored applied_T must not merge.
        a_zero = _const_dist("a", (0.1, 0.0, 0.0), 0.2000, applied=(0.0, 0.0, 0.0))
        a_ext = _const_dist("b", (0.2, 0.0, 0.0), 0.2000, applied=(0.0, 0.0, 0.1))
        grouped_app = module.group_incommensurate_field_distributions([a_zero, a_ext])
        assert len(grouped_app) == 2

        # 3. Regrouping multiplicity=3 (empty members) + multiplicity=1 preserves 3:1 member weights.
        d3 = _const_dist("g3", (0.1, 0.0, 0.0), 0.2000, mult=3)
        d1 = _const_dist("g1", (0.2, 0.0, 0.0), -0.2000, mult=1)
        (regrouped,) = module.group_incommensurate_field_distributions([d3, d1])
        assert regrouped.multiplicity == 4
        assert [m.multiplicity for m in regrouped.members] == [3, 1]
        restored = MagneticFieldDistributionResult.from_json(
            json.loads(json.dumps(regrouped.to_json()))
        )
        assert [m.multiplicity for m in restored.members] == [3, 1]

    def test_group_commensurate_field_results_respects_0_25_mT_tolerance_and_order(self) -> None:
        zero = (0.0, 0.0, 0.0)
        r_high = MagneticFieldResult(
            "s equiv 1", (0.0, 0.0, 0.5), (0.0, 0.0, 0.5000), zero, zero, zero
        )
        r_low_a = MagneticFieldResult(
            "s equiv 2", (0.5, 0.0, 0.0), (0.0, 0.0, -0.2000), zero, zero, zero
        )
        r_low_b = MagneticFieldResult(
            "s equiv 3", (0.0, 0.5, 0.0), (0.0, 0.0, 0.2002), zero, zero, zero
        )
        # 0.30 mT above r_low_b (> 0.25 mT): forms its own group.
        r_mid = MagneticFieldResult(
            "s equiv 4", (0.5, 0.5, 0.0), (0.0, 0.0, 0.2005), zero, zero, zero
        )

        grouped = module.group_commensurate_field_results([r_high, r_low_b, r_mid, r_low_a])

        assert len(grouped) == 3
        assert [g.multiplicity for g in grouped] == [2, 1, 1]
        assert sum(g.multiplicity for g in grouped) == 4
        # Representative magnitude matches |total|; group_mean_magnitude is exposed separately.
        assert grouped[0].magnitude == pytest.approx(np.linalg.norm(grouped[0].total), abs=1e-15)
        assert grouped[0].magnitude == pytest.approx(0.2002, abs=1e-12)
        assert grouped[0].group_mean_magnitude == pytest.approx(0.2001, abs=1e-12)
        assert grouped[0].to_json()["group_mean_magnitude_T"] == pytest.approx(0.2001, abs=1e-12)
        assert grouped[1].magnitude == pytest.approx(0.2005, abs=1e-12)
        assert "group_mean_magnitude_T" not in grouped[1].to_json()
        assert grouped[2].magnitude == pytest.approx(0.5000, abs=1e-12)
        assert len(grouped[0].members) == 2
        assert {m.total[2] for m in grouped[0].members} == {-0.2, 0.2002}
        # Round-trips losslessly through JSON with multiplicity and members preserved.
        restored = tuple(
            MagneticFieldResult.from_json(json.loads(json.dumps(g.to_json()))) for g in grouped
        )
        assert restored == grouped

    def test_group_commensurate_field_results_bounds_full_group_span_without_chaining(self) -> None:
        zero = (0.0, 0.0, 0.0)
        chain = [
            MagneticFieldResult(
                f"s equiv {i}", (0.1 * i, 0.0, 0.0), (0.0, 0.0, mag), zero, zero, zero
            )
            for i, mag in enumerate((0.1000, 0.1002, 0.1004, 0.1006), start=1)
        ]
        grouped = module.group_commensurate_field_results(chain)
        assert len(grouped) == 2
        assert [g.multiplicity for g in grouped] == [2, 2]
        assert all(
            g.group_magnitude_spread <= module.FIELD_GROUP_TOLERANCE_T + 1e-15 for g in grouped
        )

    def test_find_equivalent_muon_sites_keeps_deprecated_fractional_tolerance(self) -> None:
        structure = _structure()
        with pytest.warns(DeprecationWarning, match="merge_tolerance_ang"):
            legacy = find_equivalent_muon_sites(structure, [1e-4, 0.0, 0.0], tolerance=1e-3)
        assert len(legacy) == 1
        with pytest.raises(MagneticFieldError, match="not both"):
            find_equivalent_muon_sites(
                structure, [1e-4, 0.0, 0.0], merge_tolerance_ang=0.05, tolerance=1e-3
            )

    def test_magnetic_field_options_preserves_legacy_positional_arguments(self) -> None:
        opts = MagneticFieldOptions(
            50.0,
            False,
            "sphere",
            "c",
            None,
            None,
            3,
            8.0,
            -0.5,
            (0.0, 0.0, 0.0),
            False,
            1e-4,
            1e-7,
            8,
            42,
        )
        assert opts.commensurate_tolerance == 1e-7
        assert opts.commensurate_max_period == 8
        assert opts.random_seed == 42
        assert opts.orbit_merge_tolerance_ang == module.ORBIT_MERGE_TOLERANCE_ANG
        assert opts.group_equivalent_sites is True
        assert opts.field_group_tolerance_T == module.FIELD_GROUP_TOLERANCE_T

    def test_field_directions_vary_uses_unit_vectors_and_handles_zero_fields(self) -> None:
        assert module.field_directions_vary([(0.0, 0.0, 0.2000), (0.0, 0.0, 0.2002)]) is False
        assert module.field_directions_vary([(0.0, 0.0, 1e-6), (0.0, 0.0, -1e-6)]) is True
        assert module.field_directions_vary([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]) is False
        assert module.field_directions_vary([(0.0, 0.0, 0.0), (0.0, 0.0, 1e-6)]) is True

    def test_group_incommensurate_preserves_legacy_samples_and_member_sampling_params(self) -> None:
        # Legacy raw fields_T distributions without fields_T_harmonics keep lossless member fields.
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        fields_a = np.column_stack(
            (0.1 * np.cos(angles), 0.1 * np.sin(angles), np.zeros_like(angles))
        )
        fields_b = np.column_stack(
            (-0.1 * np.cos(angles), 0.1 * np.sin(angles), np.zeros_like(angles))
        )
        centres, counts = module.field_magnitude_histogram(
            np.linalg.norm(fields_a, axis=1), bins=16
        )
        legacy_a = MagneticFieldDistributionResult(
            site_label="s equiv 1",
            muon_position=(0.1, 0.2, 0.3),
            fields_T=fields_a,
            histogram_centres_T=centres,
            histogram_counts=counts,
        )
        legacy_b = MagneticFieldDistributionResult(
            site_label="s equiv 2",
            muon_position=(0.2, 0.3, 0.1),
            fields_T=fields_b,
            histogram_centres_T=centres,
            histogram_counts=counts,
        )
        (grouped_legacy,) = module.group_incommensurate_field_distributions([legacy_a, legacy_b])
        assert grouped_legacy.multiplicity == 2
        restored_legacy = MagneticFieldDistributionResult.from_json(
            json.loads(json.dumps(grouped_legacy.to_json()))
        )
        rebuilt_a = module.distribution_member_fields(restored_legacy, restored_legacy.members[0])
        rebuilt_b = module.distribution_member_fields(restored_legacy, restored_legacy.members[1])
        assert rebuilt_a is not None and rebuilt_b is not None
        np.testing.assert_allclose(rebuilt_a, fields_a, atol=1e-12)
        np.testing.assert_allclose(rebuilt_b, fields_b, atol=1e-12)

        # Cross-calculation harmonic grouping with different seeds/component counts retains each
        # member's sampling parameters so reconstruction never fails or mismatches.
        params_1 = {
            "phase_sampling": "grid",
            "resolved_phase_sampling": "grid",
            "phase_sampling_seed": 1,
            "phase_sample_count": 64,
            "phase_basis_rlu": [[0.11, 0.0, 0.0]],
            "component_phase_coefficients": [[1.0]],
            "listed_phase_q_rlu": [],
        }
        params_2 = {
            "phase_sampling": "grid",
            "resolved_phase_sampling": "grid",
            "phase_sampling_seed": 2,
            "phase_sample_count": 64,
            "phase_basis_rlu": [[0.11, 0.0, 0.0]],
            "component_phase_coefficients": [[1.0], [1.0]],
            "listed_phase_q_rlu": [],
        }
        h1 = module.FieldHarmonicDecomposition(
            offset_T=(0.0, 0.0, 0.0),
            continuous_cos_T=np.asarray([[0.1, 0.0, 0.0]]),
            continuous_sin_T=np.asarray([[0.0, 0.1, 0.0]]),
            listed_cos_T=np.zeros((0, 3)),
            listed_sin_T=np.zeros((0, 3)),
        )
        h2 = module.FieldHarmonicDecomposition(
            offset_T=(0.0, 0.0, 0.0),
            continuous_cos_T=np.asarray([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0]]),
            continuous_sin_T=np.asarray([[0.0, 0.05, 0.0], [0.0, 0.05, 0.0]]),
            listed_cos_T=np.zeros((0, 3)),
            listed_sin_T=np.zeros((0, 3)),
        )
        f1 = distribution_fields_from_json(
            {"fields_T_harmonics": h1.to_json(), "calculation_parameters": params_1}
        )
        f2 = distribution_fields_from_json(
            {"fields_T_harmonics": h2.to_json(), "calculation_parameters": params_2}
        )
        d1 = MagneticFieldDistributionResult(
            "s equiv 1", (0.1, 0.0, 0.0), f1, centres, counts, params_1, fields_T_harmonics=h1
        )
        d2 = MagneticFieldDistributionResult(
            "s equiv 2", (0.2, 0.0, 0.0), f2, centres, counts, params_2, fields_T_harmonics=h2
        )
        (grouped_cross,) = module.group_incommensurate_field_distributions([d1, d2])
        restored_cross = MagneticFieldDistributionResult.from_json(
            json.loads(json.dumps(grouped_cross.to_json()))
        )
        assert len(restored_cross.members) == 2
        r1 = module.distribution_member_fields(restored_cross, restored_cross.members[0])
        r2 = module.distribution_member_fields(restored_cross, restored_cross.members[1])
        assert r1 is not None and r2 is not None
        np.testing.assert_allclose(r1, f1, atol=1e-14)
        np.testing.assert_allclose(r2, f2, atol=1e-14)

        # Cancellation callback stops pairwise grouping immediately.
        with pytest.raises(MagneticFieldCancelled):
            module.group_incommensurate_field_distributions([d1, d2], should_cancel=lambda: True)

    def test_commensurate_grouping_is_invariant_to_starting_symmetry_image(
        self, real_muesr
    ) -> None:
        fe = _iron()
        model = _iron_model()
        opts = MagneticFieldOptions(radius=12.0)

        for site, expected_counts in ((_FE_OCTAHEDRAL, (4, 2)), (_FE_TETRAHEDRAL, (4, 8))):
            orbit = find_equivalent_muon_sites(fe, site)
            reference = calculate_commensurate_fields(fe, model, [site], options=opts)
            assert tuple(g.multiplicity for g in reference) == expected_counts
            assert sum(g.multiplicity for g in reference) == len(orbit)
            # Check two non-trivial images spanning both magnetic sub-orbits.
            probe_images = [
                next(
                    member.muon_position
                    for member in group.members
                    if not np.allclose(member.muon_position, site, atol=1e-9)
                )
                for group in reference
            ]
            for image in probe_images:
                from_image = calculate_commensurate_fields(fe, model, [image], options=opts)
                assert tuple(g.multiplicity for g in from_image) == expected_counts
                for g_ref, g_img in zip(reference, from_image, strict=True):
                    assert g_img.magnitude == pytest.approx(g_ref.magnitude, abs=1e-12)

    def test_cof2_4c_groups_all_four_sites_into_one_group_with_both_signs(self, real_muesr) -> None:
        from tests.support.magnetic_field_sites import cof2_antiferromagnet, cof2_host

        (group,) = calculate_commensurate_fields(
            cof2_host(),
            cof2_antiferromagnet(),
            [(0.5, 0.0, 0.0)],
            options=MagneticFieldOptions(radius=12.0),
        )
        assert group.multiplicity == 4
        assert len(group.members) == 4
        signs = sorted(1 if m.total[2] > 0 else -1 for m in group.members)
        assert signs == [-1, -1, 1, 1]

    def test_mnsi_incommensurate_grouping_is_invariant_and_round_trips(self, real_muesr) -> None:
        host = mnsi_structure()
        model = mnsi_helix()
        opts = mnsi_options(radius=12.0)
        orbit = find_equivalent_muon_sites(host, MNSI_MUON)
        assert len(orbit) == 4

        reference = calculate_incommensurate_field_distributions(
            host, model, [MNSI_MUON], options=opts
        )
        assert len(reference) == 2
        assert [g.multiplicity for g in reference] == [1, 3]
        assert [len(g.members) for g in reference] == [1, 3]
        assert all(m.fields_T_harmonics is not None for g in reference for m in g.members)

        probe_images = [image for image in orbit if not np.allclose(image, MNSI_MUON, atol=1e-9)][
            :2
        ]
        for image in probe_images:
            from_image = calculate_incommensurate_field_distributions(
                host, model, [image], options=opts
            )
            assert [g.multiplicity for g in from_image] == [1, 3]

        # Round-trip grouped distribution through JSON preserves multiplicity and compact member harmonics.
        payload = json.loads(json.dumps(reference[1].to_json()))
        assert payload["multiplicity"] == 3
        assert len(payload["members"]) == 3
        restored = MagneticFieldDistributionResult.from_json(payload)
        assert restored.multiplicity == 3
        assert len(restored.members) == 3
        assert all(m.fields_T_harmonics is not None for m in restored.members)
        np.testing.assert_array_equal(restored.fields_T, reference[1].fields_T)

    def test_legacy_payloads_without_multiplicity_or_applied_load_cleanly(self) -> None:
        legacy_commensurate = {
            "site_label": "old",
            "muon_position": [0.5, 0.0, 0.0],
            "dipolar_T": [0.0, 0.0, 0.25],
            "lorentz_T": [0.0, 0.0, 0.0],
            "contact_T": [0.0, 0.0, 0.0],
            "demag_T": [0.0, 0.0, 0.0],
        }
        restored = MagneticFieldResult.from_json(legacy_commensurate)
        assert restored.applied == (0.0, 0.0, 0.0)
        assert restored.multiplicity == 1
        assert restored.members == ()

        # Distribution payload with internal-only 4-term breakdown (no "applied") loads cleanly.
        internal_dist = {
            "site_label": "internal",
            "muon_position": [0.1, 0.2, 0.3],
            "fields_T": [[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
            "histogram_centres_T": [0.1],
            "histogram_counts": [2.0],
            "terms": {
                name: {"mean_T": [0.0, 0.0, 0.0], "rms_T": 0.1 if name == "dipolar" else 0.0}
                for name in module.INTERNAL_DISTRIBUTION_FIELD_TERMS
            },
            "total_rms_T": 0.1,
        }
        restored_dist = MagneticFieldDistributionResult.from_json(internal_dist)
        assert restored_dist.multiplicity == 1
        assert set(restored_dist.terms) == set(module.INTERNAL_DISTRIBUTION_FIELD_TERMS)

    @pytest.mark.parametrize("drift_ang", [0.2, 0.6], ids=["small-0.2A-drift", "large-0.6A-drift"])
    def test_real_muesr_saved_raw_drifted_site_matches_pristine_representative_in_commensurate_and_incommensurate(
        self,
        real_muesr,
        drift_ang: float,
    ) -> None:
        # Symmetrically push the two nearest Fe ions outward around _MU_X = (0.5, 0, 0) so the host
        # centroid is unchanged while the local distortion correction is nonzero, then rigidly translate
        # the entire relaxed supercell by drift_ang and pass the raw drifted site coordinate.
        host = _structure()
        relaxed = relaxed_muon_supercell(
            host,
            (3, 3, 3),
            _MU_X,
            {
                (1.0, 0.0, 0.0): (0.1, 0.0, 0.0),
                (0.0, 0.0, 0.0): (-0.1, 0.0, 0.0),
            },
        )
        drift_unit = np.array([drift_ang / 3.0, -0.35 * drift_ang / 3.0, 0.25 * drift_ang / 3.0])
        drift_super = drift_unit / 3.0
        drifted = Structure(
            label=f"drifted-{drift_ang}",
            lattice_vectors=relaxed.lattice_vectors,
            species=list(relaxed.species),
            fractional_positions=[
                list(np.mod(np.asarray(row) + drift_super, 1.0))
                for row in relaxed.fractional_positions
            ],
            parent_structure_id=host.id,
        )
        saved_raw_site = tuple(float(v) for v in np.mod(np.asarray(_MU_X) + drift_unit, 1.0))

        # 1. Commensurate path with equivalent-site expansion AND contact coupling.
        comm_model = _single_q_model((0.25, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
        comm_opts = MagneticFieldOptions(
            radius=_RADIUS,
            find_equivalent_sites=True,
            group_equivalent_sites=False,
            contact_coupling=0.1,
            nnn=2,
            rcont=3.0,
        )
        ref_comm = calculate_commensurate_fields(
            host, comm_model, [_MU_X], options=comm_opts, distorted_structures=[relaxed]
        )
        drifted_comm = calculate_commensurate_fields(
            host, comm_model, [saved_raw_site], options=comm_opts, distorted_structures=[drifted]
        )

        # 3 octahedral cubic equivalent sites x 4 commensurate translations = 12 entries (NOT 48 x 4).
        assert len(ref_comm) == 12
        assert len(drifted_comm) == len(ref_comm)
        assert any(np.linalg.norm(r.distortion) > 1e-3 for r in drifted_comm)
        for expected, actual in zip(ref_comm, drifted_comm, strict=True):
            assert actual.site_label == expected.site_label
            assert actual.muon_position == pytest.approx(expected.muon_position, abs=1e-12)
            assert actual.dipolar == pytest.approx(expected.dipolar, rel=1e-9, abs=1e-12)
            assert actual.lorentz == pytest.approx(expected.lorentz, rel=1e-9, abs=1e-12)
            assert actual.contact == pytest.approx(expected.contact, rel=1e-9, abs=1e-12)
            assert actual.distortion == pytest.approx(expected.distortion, rel=1e-9, abs=1e-12)
            assert actual.total == pytest.approx(expected.total, rel=1e-9, abs=1e-12)

        # 2. Incommensurate distribution path with equivalent-site expansion AND contact coupling.
        incomm_opts = MagneticFieldOptions(
            radius=_RADIUS,
            find_equivalent_sites=True,
            group_equivalent_sites=False,
            contact_coupling=0.1,
            nnn=2,
            rcont=3.0,
            include_lorentz=False,
            commensurate_max_period=2,
        )
        ref_incomm = calculate_incommensurate_field_distributions(
            host, comm_model, [_MU_X], options=incomm_opts, distorted_structures=[relaxed]
        )
        drifted_incomm = calculate_incommensurate_field_distributions(
            host, comm_model, [saved_raw_site], options=incomm_opts, distorted_structures=[drifted]
        )

        assert len(ref_incomm) == 3
        assert len(drifted_incomm) == len(ref_incomm)
        for expected, actual in zip(ref_incomm, drifted_incomm, strict=True):
            assert actual.site_label == expected.site_label
            assert actual.muon_position == pytest.approx(expected.muon_position, abs=1e-12)
            np.testing.assert_allclose(actual.fields_T, expected.fields_T, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(
                actual.histogram_centres_T, expected.histogram_centres_T, rtol=1e-9, atol=1e-12
            )
            np.testing.assert_allclose(
                actual.histogram_counts, expected.histogram_counts, rtol=1e-9, atol=1e-12
            )
