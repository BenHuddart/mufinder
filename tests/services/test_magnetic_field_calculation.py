"""The Magnetic Fields calculations the page runs off the GUI thread."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

import mufinder.services.magnetic_field_calculation as calculation_module
from mufinder.science.magnetic_fields import (
    DEFAULT_SPHERE_RADIUS_ANG,
    MagneticFieldError,
    MagneticFieldOptions,
    calculate_commensurate_fields,
    calculate_dipolar_tensors_for_atoms,
    calculate_incommensurate_field_distributions,
)
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
    build_magnetic_preset_component,
)
from mufinder.science.nuclear_relaxation import (
    NuclearRelaxationError,
    NuclearRelaxationOptions,
    calculate_nuclear_relaxation,
)
from mufinder.services.magnetic_field_calculation import (
    COMMENSURATE_RESULTS,
    DISTRIBUTION_RESULTS,
    NonFiniteFieldError,
    cancelled_status,
    equivalent_site_count,
    non_finite_field_label,
    prepare_dipolar_tensor_calculation,
    prepare_magnetic_field_calculation,
    prepare_nuclear_relaxation_calculation,
    run_dipolar_tensor_calculation,
    run_magnetic_field_calculation,
    run_nuclear_relaxation_calculation,
    run_prepared_magnetic_field_calculation,
    site_count_text,
)
from mufinder.services.magnetic_field_results import UEP_SITE_SOURCE, UNRELAXED_ESTIMATE_SUFFIX
from mufinder.services.magnetic_field_sites import MagneticMuonSiteOption
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_fields import custom_muon_site
from tests.support.mnsi import MNSI_MUON, mnsi_helix, mnsi_options, mnsi_structure
from tests.support.structures import host_structure

_FE_TETRAHEDRAL = (0.5, 0.25, 0.0)


def _fe():
    return host_structure(
        label="Fe",
        lattice=2.868,
        species=("Fe", "Fe"),
        positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
    )


def _fe_ferromagnet() -> MagneticStructureModel:
    return MagneticStructureModel(
        components=(
            build_collinear_component(
                label="m",
                selector=AtomSelector.species("Fe"),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 2.2),
            ),
        )
    )


def _site(position) -> MagneticMuonSiteOption:
    return custom_muon_site(tuple(float(value) for value in position))


def test_fe_fields_are_those_of_the_science_call(real_muesr) -> None:
    options = MagneticFieldOptions(find_equivalent_sites=True, radius=30.0)
    expected = calculate_commensurate_fields(
        _fe(), _fe_ferromagnet(), [_FE_TETRAHEDRAL], options=options, distorted_structures=[None]
    )

    calculation = run_magnetic_field_calculation(
        None, _fe(), _fe_ferromagnet(), _site(_FE_TETRAHEDRAL), options
    )

    assert calculation.kind == COMMENSURATE_RESULTS
    assert calculation.results == expected
    assert len(expected) == 2
    assert sum(item.multiplicity for item in expected) == 12
    assert (
        calculation.status
        == "Results: calculated 2 unique commensurate field values across 12 equivalent sites."
    )


def test_mnsi_distributions_are_those_of_the_science_call(real_muesr) -> None:
    options = mnsi_options(radius=30.0)
    expected = calculate_incommensurate_field_distributions(
        mnsi_structure(), mnsi_helix(), [MNSI_MUON], options=options, distorted_structures=[None]
    )

    calculation = run_magnetic_field_calculation(
        None, mnsi_structure(), mnsi_helix(), _site(MNSI_MUON), options
    )

    assert calculation.kind == DISTRIBUTION_RESULTS
    assert [result.site_label for result in calculation.results] == [
        result.site_label for result in expected
    ]
    assert [result.multiplicity for result in calculation.results] == [1, 3]
    for result, reference in zip(calculation.results, expected, strict=True):
        np.testing.assert_array_equal(result.fields_T, reference.fields_T)
    assert (
        calculation.status
        == "Results: sampled 2 unique incommensurate field distributions across 4 equivalent sites."
    )


def test_a_field_at_a_uep_site_is_marked_as_an_estimate(real_muesr) -> None:
    site = replace(_site((0.5, 0.0, 0.0)), source=UEP_SITE_SOURCE)

    calculation = run_magnetic_field_calculation(
        None,
        _fe(),
        _fe_ferromagnet(),
        site,
        MagneticFieldOptions(radius=20.0),
    )

    assert calculation.status.endswith(UNRELAXED_ESTIMATE_SUFFIX)


def test_a_non_finite_field_is_refused_with_its_site(monkeypatch) -> None:
    class _Result:
        site_label = "Custom site equiv 2"
        total = (np.nan, 0.0, 0.0)
        magnitude = np.nan

    monkeypatch.setattr(
        calculation_module, "classify_magnetic_model", lambda *_a, **_k: "commensurate"
    )
    monkeypatch.setattr(
        calculation_module, "calculate_commensurate_fields", lambda *_a, **_k: (_Result(),)
    )

    with pytest.raises(NonFiniteFieldError, match="Custom site equiv 2"):
        run_magnetic_field_calculation(
            None,
            _fe(),
            _fe_ferromagnet(),
            _site((0.5, 0.0, 0.0)),
            MagneticFieldOptions(),
        )
    assert non_finite_field_label([{"site_label": "saved", "total_T": [0.0, np.inf, 0.0]}]) == (
        "saved"
    )
    factored = {
        "site_label": "factored",
        "fields_T_factors": {"continuous_T": [[0.0, 0.0, 1.0]], "listed_T": [[np.nan, 0.0, 0.0]]},
    }
    assert non_finite_field_label([factored]) == "factored"
    harmonics = {
        "site_label": "harmonics",
        "fields_T_harmonics": {
            "offset_T": [0.0, 0.0, 0.0],
            "continuous_cos_T": [[np.nan, 0.0, 0.0]],
            "continuous_sin_T": [[0.0, 0.0, 0.0]],
        },
    }
    assert non_finite_field_label([harmonics]) == "harmonics"


def test_a_prepared_calculation_does_not_see_later_changes_to_the_host() -> None:
    host = _fe()
    request = prepare_magnetic_field_calculation(
        None,
        host,
        _fe_ferromagnet(),
        _site(_FE_TETRAHEDRAL),
        MagneticFieldOptions(find_equivalent_sites=True),
    )
    host.species[0] = "Co"

    assert request.host.species == ["Fe", "Fe"]
    assert request.site_count == 12


def test_a_distortion_correction_needs_its_relaxed_structure(tmp_path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "fields.mufinder", "Fields")
    site = replace(_site((0.5, 0.0, 0.0)), include_distortion=True)

    with pytest.raises(MagneticFieldError, match="no longer available"):
        prepare_magnetic_field_calculation(
            document,
            _fe(),
            _fe_ferromagnet(),
            site,
            MagneticFieldOptions(),
        )


def test_backend_errors_reach_the_caller(monkeypatch) -> None:
    def _fail(*_args, **_kwargs):
        raise RuntimeError("muLFC refused the cell")

    monkeypatch.setattr(
        calculation_module, "classify_magnetic_model", lambda *_a, **_k: "commensurate"
    )
    monkeypatch.setattr(calculation_module, "calculate_commensurate_fields", _fail)
    request = prepare_magnetic_field_calculation(
        None,
        _fe(),
        _fe_ferromagnet(),
        _site((0.5, 0.0, 0.0)),
        MagneticFieldOptions(),
    )

    with pytest.raises(RuntimeError, match="muLFC refused the cell"):
        run_prepared_magnetic_field_calculation(request)


@pytest.mark.parametrize(
    ("kind", "science_call"),
    [
        ("commensurate", "calculate_commensurate_fields"),
        ("incommensurate", "calculate_incommensurate_field_distributions"),
    ],
)
def test_every_field_calculation_is_given_the_cancel_check(monkeypatch, kind, science_call) -> None:
    given: list[object] = []

    def _record(*_args, should_cancel=None, **_kwargs):
        given.append(should_cancel)
        return ()

    monkeypatch.setattr(calculation_module, "classify_magnetic_model", lambda *_a, **_k: kind)
    for name in (
        "calculate_commensurate_fields",
        "calculate_incommensurate_field_distributions",
    ):
        monkeypatch.setattr(
            calculation_module,
            name,
            _record if name == science_call else partial(pytest.fail, f"{name} was called"),
        )
    request = prepare_magnetic_field_calculation(
        None,
        _fe(),
        _fe_ferromagnet(),
        _site((0.5, 0.0, 0.0)),
        MagneticFieldOptions(),
    )

    def stop() -> bool:
        return False

    run_prepared_magnetic_field_calculation(request, should_cancel=stop)
    run_prepared_magnetic_field_calculation(request)

    assert given == [stop, None]


def test_site_counts_follow_the_equivalent_sites_option() -> None:
    site = _site(_FE_TETRAHEDRAL)

    every = MagneticFieldOptions(find_equivalent_sites=True)

    assert equivalent_site_count(_fe(), site, every) == 12
    assert (
        equivalent_site_count(_fe(), site, MagneticFieldOptions(find_equivalent_sites=False)) == 1
    )
    unknown = host_structure(species=("Xx", "Xx"))
    assert equivalent_site_count(unknown, site, every) is None
    assert site_count_text(12) == "12 muon sites"
    assert site_count_text(1) == "1 muon site"
    assert site_count_text(None) == "the muon site"


def test_dipolar_tensors_are_those_of_the_science_call(real_muesr) -> None:
    expected = calculate_dipolar_tensors_for_atoms(
        _fe(),
        [_FE_TETRAHEDRAL],
        magnetic_ion_indices=[0, 1],
        options=MagneticFieldOptions(find_equivalent_sites=True, include_lorentz=False),
    )

    tensors = run_dipolar_tensor_calculation(
        _fe(),
        _site(_FE_TETRAHEDRAL),
        magnetic_ion_indices=(0, 1),
        include_equivalent_sites=True,
    )

    assert len(tensors) == len(expected) == 12
    for tensor, reference in zip(tensors, expected, strict=True):
        assert tensor.site_label == reference.site_label
        np.testing.assert_array_equal(tensor.tensor_T_per_muB, reference.tensor_T_per_muB)


def test_nuclear_relaxation_is_that_of_the_science_call() -> None:
    options = NuclearRelaxationOptions()
    site = _site((0.5, 0.0, 0.0))
    expected = calculate_nuclear_relaxation(
        _fe(), site.fractional_position, site_label=site.label, options=options
    )

    result = run_nuclear_relaxation_calculation(None, _fe(), site, options)

    assert result.sigma == expected.sigma
    assert result.site_label == "Custom site"


def test_a_nuclear_distortion_correction_needs_a_relaxed_structure() -> None:
    options = NuclearRelaxationOptions(use_distortion_correction=True)

    with pytest.raises(NuclearRelaxationError, match="no distortion structure"):
        prepare_nuclear_relaxation_calculation(None, _fe(), _site((0.5, 0.0, 0.0)), options)


def test_a_prepared_tensor_calculation_copies_the_host_and_counts_its_sites() -> None:
    host = _fe()
    request = prepare_dipolar_tensor_calculation(
        host,
        _site(_FE_TETRAHEDRAL),
        magnetic_ion_indices=[0, 1],
        include_equivalent_sites=True,
    )
    host.species[0] = "Co"

    assert request.host.species == ["Fe", "Fe"]
    assert request.magnetic_ion_indices == (0, 1)
    assert request.options.radius == DEFAULT_SPHERE_RADIUS_ANG
    assert not request.options.include_lorentz
    assert request.site_count == 12


def test_the_cancelled_status_says_whether_results_are_kept() -> None:
    assert cancelled_status(keeps_results=True) == (
        "Calculation cancelled; the earlier results are kept"
    )
    assert cancelled_status(keeps_results=False) == "Calculation cancelled"


def _fe_helix(q: float) -> MagneticStructureModel:
    component = build_magnetic_preset_component(
        "helix",
        lattice_vectors=_fe().lattice_vectors,
        q_rlu=(q, 0.0, 0.0),
        q_coeff=(1.0, 0.0, 0.0),
        moment=2.2,
        reference_axis="b",
        selector=AtomSelector.all(),
    )
    return MagneticStructureModel(
        q_basis_rlu=((q, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), components=(component,)
    )


def test_the_calculation_classifies_q_with_the_options_it_was_given(real_muesr) -> None:
    calculation = run_magnetic_field_calculation(
        None,
        _fe(),
        _fe_helix(1.0 / 13.0),
        _site((0.1, 0.2, 0.3)),
        MagneticFieldOptions(
            radius=20.0,
            commensurate_max_period=13,
            find_equivalent_sites=False,
            group_equivalent_sites=False,
        ),
    )

    assert calculation.kind == COMMENSURATE_RESULTS
    assert len(calculation.results) == 13


@pytest.mark.parametrize(
    ("q", "kind", "rows", "status"),
    [
        (1.0 / 3.0, COMMENSURATE_RESULTS, 3, "Results: calculated 3 commensurate field values."),
        (1.0 / 12.0, COMMENSURATE_RESULTS, 12, "Results: calculated 12 commensurate field values."),
        (
            1.0 / 13.0,
            DISTRIBUTION_RESULTS,
            1,
            "Results: sampled 1 incommensurate field distribution.",
        ),
        (0.22, DISTRIBUTION_RESULTS, 1, "Results: sampled 1 incommensurate field distribution."),
    ],
    ids=["period-3", "period-12", "period-13", "period-50"],
)
def test_the_period_of_q_chooses_between_a_list_and_a_distribution(
    real_muesr, q, kind, rows, status
) -> None:
    calculation = run_magnetic_field_calculation(
        None,
        _fe(),
        _fe_helix(q),
        _site((0.1, 0.2, 0.3)),
        MagneticFieldOptions(
            radius=20.0, find_equivalent_sites=False, group_equivalent_sites=False
        ),
    )

    assert calculation.kind == kind
    assert len(calculation.results) == rows
    assert calculation.status == status


def test_more_phase_sets_than_a_list_holds_are_a_distribution_over_every_set(real_muesr) -> None:
    # Three helices of period 9, along a, b and c: 729 sets of phases, beyond the 512 listed.
    q = 1.0 / 9.0
    components = tuple(
        build_magnetic_preset_component(
            "helix",
            lattice_vectors=_fe().lattice_vectors,
            q_rlu=tuple(q if axis == index else 0.0 for axis in range(3)),
            q_coeff=tuple(1.0 if axis == index else 0.0 for axis in range(3)),
            moment=1.0,
            reference_axis="abc"[(index + 1) % 3],
            selector=AtomSelector.all(),
        )
        for index in range(3)
    )
    model = MagneticStructureModel(
        q_basis_rlu=((q, 0.0, 0.0), (0.0, q, 0.0), (0.0, 0.0, q)), components=components
    )

    calculation = run_magnetic_field_calculation(
        None,
        _fe(),
        model,
        _site((0.1, 0.2, 0.3)),
        MagneticFieldOptions(radius=20.0, find_equivalent_sites=False),
    )

    assert calculation.kind == DISTRIBUTION_RESULTS
    (distribution,) = calculation.results
    assert np.asarray(distribution.fields_T).shape == (729, 3)
    assert distribution.calculation_parameters["resolved_phase_sampling"] == "grid"
    assert calculation.status == "Results: sampled 1 incommensurate field distribution."


def test_non_finite_field_label_validates_distribution_member_samples() -> None:
    from mufinder.science.magnetic_fields import (
        FieldHarmonicDecomposition,
        MagneticFieldDistributionMember,
        MagneticFieldDistributionResult,
    )
    from mufinder.services.magnetic_field_calculation import non_finite_field_label

    good_fields = [[0.0, 0.0, 0.1]]
    base_payload = {
        "site_label": "grouped site",
        "fields_T": good_fields,
        "members": [{"site_label": "m1", "mean_T": [0.0, 0.0, 0.1], "fields_T": good_fields}],
    }
    assert non_finite_field_label([base_payload]) is None

    nan_raw = {
        **base_payload,
        "members": [{"site_label": "m1", "fields_T": [[0.0, float("nan"), 0.1]]}],
    }
    assert non_finite_field_label([nan_raw]) == "grouped site"

    nan_factors = {
        **base_payload,
        "members": [
            {
                "site_label": "m1",
                "fields_T_factors": {
                    "continuous_T": [[0.0, 0.0, float("inf")]],
                    "listed_T": [[0.0, 0.0, 0.0]],
                },
            }
        ],
    }
    assert non_finite_field_label([nan_factors]) == "grouped site"

    nan_harmonics = {
        **base_payload,
        "members": [
            {
                "site_label": "m1",
                "fields_T_harmonics": {
                    "offset_T": [0.0, 0.0, 0.0],
                    "continuous_cos_T": [[0.0, float("nan"), 0.0]],
                    "continuous_sin_T": [[0.0, 0.0, 0.0]],
                    "listed_cos_T": [],
                    "listed_sin_T": [],
                },
            }
        ],
    }
    assert non_finite_field_label([nan_harmonics]) == "grouped site"

    # Object form also checks member harmonics coefficients.
    bad_harmonics = FieldHarmonicDecomposition(
        offset_T=(0.0, 0.0, 0.0),
        continuous_cos_T=np.asarray([[0.0, float("nan"), 0.0]]),
        continuous_sin_T=np.asarray([[0.0, 0.0, 0.0]]),
        listed_cos_T=np.zeros((0, 3)),
        listed_sin_T=np.zeros((0, 3)),
    )
    bad_obj = MagneticFieldDistributionResult(
        site_label="obj site",
        muon_position=(0.1, 0.2, 0.3),
        fields_T=np.asarray(good_fields, dtype=float),
        histogram_centres_T=np.asarray([0.1]),
        histogram_counts=np.asarray([1.0]),
        multiplicity=2,
        members=(
            MagneticFieldDistributionMember(
                site_label="m1",
                muon_position=(0.1, 0.2, 0.3),
                mean_T=(0.0, 0.0, 0.1),
                std_T=(0.0, 0.0, 0.0),
                fields_T_harmonics=bad_harmonics,
            ),
        ),
    )
    assert non_finite_field_label([bad_obj]) == "obj site"
