"""Tests for polarisation simulations of stored magnetic-field results."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mufinder.science.magnetic_fields import MagneticFieldDistributionResult
from mufinder.science.nuclear_relaxation import calculate_nuclear_width_tensors
from mufinder.science.polarisation import (
    PolarisationCancelledError,
    PolarisationError,
    calculate_polarisation,
    calculate_tf_polarisation,
)
from mufinder.science.polarisation_simulation import (
    DEFAULT_TIME_POINTS,
    PolarisationSettings,
    simulate_polarisation,
)
from mufinder.services.magnetic_field_results import (
    CALCULATION_METHOD_VERSION,
    HOST_MOMENT_METHOD_VERSION,
    HOST_MOMENT_METHOD_VERSION_KEY,
    MAGNETIC_FIELD_RESULT_TYPE,
    PLATE_METHOD_NOT_USED,
    PLATE_METHOD_VERSION,
    SPHERE_METHOD_VERSION,
    SPHERE_METHOD_VERSION_KEY,
    TRANSLATION_METHOD_NOT_USED,
    TRANSLATION_METHOD_VERSION,
    TRANSLATION_METHOD_VERSION_KEY,
    magnetic_field_result,
    PLATE_METHOD_VERSION_KEY,
    CALCULATION_VERSION_KEY,
    MAGNETIC_FIELD_PAGE_OWNER,
    UEP_SITE_SOURCE,
    polarisation_result,
    remove_magnetic_field_results,
    store_magnetic_field_results,
)
from mufinder.services.polarisation_simulations import (
    PolarisationSimulationRequest,
    SimulationSource,
    default_simulation_title,
    duplicate_simulation_title,
    field_results_for_source,
    field_sources,
    format_experiment_summary,
    format_relaxation_summary,
    older_method_sources,
    polarisation_export_table,
    polarisation_simulation,
    polarisation_simulation_summaries,
    polarisation_simulations,
    prepare_polarisation_simulation,
    recommended_initial_time_limit_us,
    remove_polarisation_simulation,
    removed_sources,
    rename_polarisation_simulation,
    run_polarisation_simulation,
    run_prepared_polarisation_simulation,
    simulation_owner,
    stale_sources,
    store_polarisation_simulation,
)
from mufinder.services.project_service import ProjectService
from tests.support.structures import muon_host_document
from tests.support.field_results import field_result
from tests.support.magnetic_fields import (
    collinear_waves_model,
    host_with_spin_record,
    spin_host_project,
)

ZERO = (0.0, 0.0, 0.0)
SETTINGS = PolarisationSettings(
    polycrystalline=False, include_nuclear_fields=False, end_time_us=4.0
)


def _field(total, *, label: str = "site 1", applied=ZERO, position=(0.25, 0.25, 0.25)):
    return field_result(total, applied, label, position)


def _commensurate(*results, site_source: str | None = None) -> dict[str, object]:
    value: dict[str, object] = {
        "kind": "commensurate",
        "results": [result.to_json() for result in results],
    }
    if site_source:
        value["site_source"] = site_source
    return value


def _store_fields(document, owner: str, value: dict[str, object]) -> None:
    store_magnetic_field_results(document, owner, {"magnetic_field_results": value})


def _add_workspace(document, workspace_id: str, title: str) -> None:
    document.ui_state.setdefault("magnetic_field_workspaces", []).append(
        {"id": workspace_id, "title": title}
    )


@pytest.fixture
def document(tmp_path: Path):
    document, _host = muon_host_document(ProjectService(), tmp_path)
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(_field((0.0, 0.0, 0.01))))
    _add_workspace(document, "ws-1", "Site B")
    _store_fields(
        document,
        "ws-1",
        _commensurate(
            _field((0.02, 0.0, 0.0), label="B1"),
            _field((0.0, 0.02, 0.0), label="B2"),
            site_source=UEP_SITE_SOURCE,
        ),
    )
    return document


def _simulate_page(document):
    record = run_polarisation_simulation(
        document,
        title="ZF",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    store_polarisation_simulation(document, record)
    return record


def _current_fields() -> dict[str, object]:
    return {
        **_commensurate(_field((0.0, 0.0, 0.01))),
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
        SPHERE_METHOD_VERSION_KEY: SPHERE_METHOD_VERSION,
    }


def test_a_simulation_records_the_method_of_the_fields_it_ran_from(document) -> None:
    older = _simulate_page(document)
    assert older.sources[0].calculation_version is None
    assert older_method_sources(older, document) == list(older.sources)

    # Recalculating the fields leaves the stored traces old: stale, and still older.
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    stored = polarisation_simulation(document, older.simulation_id)
    assert stale_sources(document, stored) == list(stored.sources)
    assert older_method_sources(stored, document) == list(stored.sources)

    current = _simulate_page(document)
    assert current.sources[0].calculation_version == CALCULATION_METHOD_VERSION
    assert older_method_sources(current, document) == []


def test_a_simulation_of_a_plate_is_marked_and_one_without_is_not(document) -> None:
    document.ui_state["magnetic_field_form"] = {"demag_shape": "sphere"}
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    no_plate = _simulate_page(document)
    assert no_plate.sources[0].plate_method_version == PLATE_METHOD_NOT_USED
    assert older_method_sources(no_plate, document) == []
    # Choosing a plate afterwards does not change what this simulation ran from.
    document.ui_state["magnetic_field_form"] = {"demag_shape": "image_plate"}
    assert older_method_sources(no_plate, document) == []
    assert SimulationSource.from_json(no_plate.sources[0].to_json()) == no_plate.sources[0]

    # Fields from before the plate method was recorded, under a plate from a photo.
    document.ui_state["magnetic_field_form"] = {"demag_shape": "image_plate"}
    old_plate = _simulate_page(document)
    assert old_plate.sources[0].plate_method_version == 1
    assert older_method_sources(old_plate, document) == list(old_plate.sources)

    # Once it has run, the mark follows the simulation and not the form.
    document.ui_state["magnetic_field_form"] = {"demag_shape": "sphere"}
    stored = polarisation_simulation(document, old_plate.simulation_id)
    assert older_method_sources(stored, document) == list(stored.sources)

    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {**_current_fields(), PLATE_METHOD_VERSION_KEY: PLATE_METHOD_VERSION},
    )
    document.ui_state["magnetic_field_form"] = {"demag_shape": "image_plate"}
    fresh = _simulate_page(document)
    assert fresh.sources[0].plate_method_version == PLATE_METHOD_VERSION
    assert older_method_sources(fresh, document) == []


def test_a_simulation_saved_before_the_plate_method_decides_from_the_saved_form(document) -> None:
    record = SimpleNamespace(
        sources=[
            SimulationSource(
                MAGNETIC_FIELD_PAGE_OWNER,
                "id",
                "Page",
                calculation_version=CALCULATION_METHOD_VERSION,
                sphere_method_version=SPHERE_METHOD_VERSION,
            )
        ]
    )
    document.ui_state["magnetic_field_form"] = {"demag_shape": "sphere"}

    assert older_method_sources(record, document) == []
    document.ui_state["magnetic_field_form"] = {"demag_shape": "image_plate"}
    assert older_method_sources(record, document) == list(record.sources)


def _modulated_fields(*translations: int, **extra) -> dict[str, object]:
    return {
        **_current_fields(),
        "results": [
            {
                **_field((0.0, 0.0, 0.01), position=(0.25 + n, 0.25, 0.25)).to_json(),
                "calculation_parameters": {"modulated": True},
            }
            for n in translations
        ],
        **extra,
    }


def test_a_simulation_of_one_translation_is_marked_and_one_of_all_of_them_is_not(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    uniform = _simulate_page(document)
    assert uniform.sources[0].translation_method_version == TRANSLATION_METHOD_NOT_USED
    assert older_method_sources(uniform, document) == []

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _modulated_fields(0))
    one_row = _simulate_page(document)
    assert one_row.sources[0].translation_method_version == 1
    assert older_method_sources(one_row, document) == list(one_row.sources)

    # Recalculating the fields leaves the stored traces old, and still older.
    listed = _modulated_fields(0, 1, **{TRANSLATION_METHOD_VERSION_KEY: TRANSLATION_METHOD_VERSION})
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, listed)
    stored = polarisation_simulation(document, one_row.simulation_id)
    assert older_method_sources(stored, document) == list(stored.sources)

    fresh = _simulate_page(document)
    assert fresh.sources[0].translation_method_version == TRANSLATION_METHOD_VERSION
    assert older_method_sources(fresh, document) == []


def test_a_simulation_saved_before_the_translation_method_reads_the_record_it_ran_from(
    document,
) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _modulated_fields(0))
    record_id = magnetic_field_result(
        document, MAGNETIC_FIELD_PAGE_OWNER, MAGNETIC_FIELD_RESULT_TYPE
    ).id
    record = SimpleNamespace(
        sources=[
            SimulationSource(
                MAGNETIC_FIELD_PAGE_OWNER,
                record_id,
                "Page",
                calculation_version=CALCULATION_METHOD_VERSION,
                sphere_method_version=SPHERE_METHOD_VERSION,
            )
        ]
    )

    assert older_method_sources(record, document) == list(record.sources)
    # Once that record is replaced nothing says what it held, and the simulation is stale instead.
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    assert older_method_sources(record, document) == []
    assert stale_sources(document, record) == list(record.sources)


def test_a_distribution_from_before_the_translation_method_reads_its_owners_model(
    document,
) -> None:
    distribution = MagneticFieldDistributionResult(
        site_label="helix",
        muon_position=(0.5, 0.5, 0.5),
        fields_T=np.array([[0.0, 0.0, 0.01], [0.0, 0.01, 0.0]]),
        histogram_centres_T=np.array([0.01]),
        histogram_counts=np.array([2.0]),
        applied_T=ZERO,
    )
    entry = {
        **distribution.to_json(),
        "calculation_parameters": {"commensurate_max_period": 12},
    }
    keyless = {"kind": "distribution", "results": [entry]}
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, {**_current_fields(), **keyless})

    # A helix alone sampled every phase before the key existed.
    document.project.magnetic_structure = collinear_waves_model((0.22, 0.0, 0.0)).to_json()
    helix = _simulate_page(document)
    assert helix.sources[0].translation_method_version == TRANSLATION_METHOD_NOT_USED
    assert older_method_sources(helix, document) == []

    # Beside a period 4 wave, that wave stayed at T = 0.
    document.project.magnetic_structure = collinear_waves_model(
        (0.22, 0.0, 0.0), (0.25, 0.0, 0.0)
    ).to_json()
    frozen = _simulate_page(document)
    assert frozen.sources[0].translation_method_version == 1
    assert older_method_sources(frozen, document) == list(frozen.sources)


@pytest.mark.parametrize("aliased", [False, True])
@pytest.mark.parametrize("version", [None, 2, TRANSLATION_METHOD_VERSION])
def test_simulation_sources_keep_the_reciprocal_phase_method_status(
    document, aliased, version
) -> None:
    distribution = MagneticFieldDistributionResult(
        site_label="helix",
        muon_position=(0.5, 0.5, 0.5),
        fields_T=np.array([[0.0, 0.0, 0.01], [0.0, 0.01, 0.0]]),
        histogram_centres_T=np.array([0.01]),
        histogram_counts=np.array([2.0]),
        applied_T=ZERO,
        calculation_parameters={"commensurate_max_period": 12},
    )
    fields = {**_current_fields(), "kind": "distribution", "results": [distribution.to_json()]}
    if version is not None:
        fields[TRANSLATION_METHOD_VERSION_KEY] = version
    document.project.magnetic_structure = collinear_waves_model(
        (0.22, 0.0, 0.0), (0.78 if aliased else 0.44, 0.0, 0.0)
    ).to_json()
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, fields)
    record = _simulate_page(document)
    older = aliased and version != TRANSLATION_METHOD_VERSION
    assert bool(older_method_sources(record, document)) is older
    # Historical simulations already recorded version 2; their original field record scopes it.
    if version in (None, 2):
        historical_version = TRANSLATION_METHOD_NOT_USED if version is None else 2
        historical = replace(
            record,
            sources=tuple(
                replace(source, translation_method_version=historical_version)
                for source in record.sources
            ),
        )
        assert bool(older_method_sources(historical, document)) is older
    restored = polarisation_simulation(document, record.simulation_id)
    assert restored is not None
    assert bool(older_method_sources(restored, document)) is older


def test_removed_sources_are_those_with_no_fields_left(document) -> None:
    record = run_polarisation_simulation(
        document,
        title="Both",
        settings=SETTINGS,
        sources=[
            SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", ""),
            SimulationSource("ws-1", "", ""),
        ],
    )
    assert removed_sources(document, record) == []

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    remove_magnetic_field_results(document, "ws-1")

    assert [source.owner for source in removed_sources(document, record)] == ["ws-1"]
    assert stale_sources(document, record) == list(record.sources)


def test_a_recorded_method_version_survives_save_and_reopen(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    record = _simulate_page(document)
    service = ProjectService()
    service.save_project(document)

    reloaded = service.load_project(document.project_root)

    restored_sources = polarisation_simulation(reloaded, record.simulation_id).sources
    assert len(restored_sources) == 1
    assert restored_sources[0].owner.startswith("magnetic_field_row:")
    assert replace(restored_sources[0], owner=record.sources[0].owner) == record.sources[0]
    assert older_method_sources(polarisation_simulation_summaries(reloaded)[0], reloaded) == []


def test_a_simulation_stored_with_no_version_counts_as_older(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    record = _simulate_page(document)
    stored = next(
        result
        for result in document.results.values()
        if result.data.get("simulation_id") == record.simulation_id
    )
    assert stored.data["sources"][0][CALCULATION_VERSION_KEY] == CALCULATION_METHOD_VERSION
    del stored.data["sources"][0][CALCULATION_VERSION_KEY]

    assert len(older_method_sources(polarisation_simulation_summaries(document)[0], document)) == 1


def test_field_sources_list_the_page_then_each_workspace(document) -> None:
    _add_workspace(document, "ws-empty", "No fields yet")

    sources = field_sources(document)

    assert [source.owner for source in sources] == [MAGNETIC_FIELD_PAGE_OWNER, "ws-1"]
    page, workspace = sources
    assert page.label == "Magnetic Fields · 1 field at site 1"
    assert not page.estimate
    assert page.applied_T == ZERO
    assert workspace.site_labels == ("B1", "B2")
    assert workspace.estimate
    assert workspace.label == "Site B · 2 fields (B1, …) (unrelaxed estimate)"


def test_a_distribution_source_decodes_to_distribution_results(document) -> None:
    distribution = MagneticFieldDistributionResult(
        site_label="helix",
        muon_position=(0.5, 0.5, 0.5),
        fields_T=np.array([[0.0, 0.0, 0.01], [0.0, 0.01, 0.0]]),
        histogram_centres_T=np.array([0.01]),
        histogram_counts=np.array([2.0]),
        applied_T=ZERO,
    )
    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {"kind": "distribution", "results": [distribution.to_json()]},
    )

    (result,) = field_results_for_source(document, MAGNETIC_FIELD_PAGE_OWNER)

    assert isinstance(result, MagneticFieldDistributionResult)
    assert field_sources(document)[0].label == "Magnetic Fields · 1 distribution at helix"


def test_a_distribution_stored_as_factors_is_offered_and_decodes_every_sample(document) -> None:
    distribution = MagneticFieldDistributionResult(
        site_label="helix",
        muon_position=(0.5, 0.5, 0.5),
        fields_T=np.zeros((4, 3)),
        histogram_centres_T=np.array([0.01]),
        histogram_counts=np.array([4.0]),
        applied_T=ZERO,
        fields_T_factors=(
            np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.02]]),
            np.array([[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0]]),
        ),
    )
    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {"kind": "distribution", "results": [distribution.to_json()]},
    )

    (result,) = field_results_for_source(document, MAGNETIC_FIELD_PAGE_OWNER)

    np.testing.assert_allclose(
        result.fields_T,
        [[0.001, 0.0, 0.01], [-0.001, 0.0, 0.01], [0.001, 0.0, 0.02], [-0.001, 0.0, 0.02]],
    )
    assert field_sources(document)[0].label == "Magnetic Fields · 1 distribution at helix"


def test_a_malformed_field_record_is_not_offered(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, {"kind": "commensurate", "results": [{}]})

    assert [source.owner for source in field_sources(document)] == ["ws-1"]
    with pytest.raises(PolarisationError, match="malformed"):
        field_results_for_source(document, MAGNETIC_FIELD_PAGE_OWNER)


def test_a_simulation_weights_each_source_and_shares_it_among_its_equivalents(document) -> None:
    record = run_polarisation_simulation(
        document,
        title="  ZF  ",
        settings=SETTINGS,
        sources=[
            SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "", weight=1.0),
            SimulationSource("ws-1", "", "", weight=3.0),
        ],
    )

    fields = [
        _field((0.0, 0.0, 0.01)),
        _field((0.02, 0.0, 0.0), label="B1"),
        _field((0.0, 0.02, 0.0), label="B2"),
    ]
    expected = calculate_polarisation(
        fields, record.simulation.static.times_us, site_weights=(1.0, 1.5, 1.5)
    )
    np.testing.assert_allclose(record.simulation.static.polarisation, expected.polarisation)
    assert record.title == "ZF"
    assert record.estimate
    assert [source.title for source in record.sources] == ["Magnetic Fields", "Site B"]
    assert stale_sources(document, record) == []


def test_nuclear_widths_are_summed_at_each_field_position(tmp_path: Path) -> None:
    document, host = muon_host_document(ProjectService(), tmp_path)
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(_field((0.05, 0.0, 0.0))))

    record = run_polarisation_simulation(
        document,
        title="widths",
        settings=PolarisationSettings(
            polycrystalline=False, include_nuclear_fields=True, end_time_us=4.0
        ),
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )

    expected = simulate_polarisation(
        record.settings,
        [_field((0.05, 0.0, 0.0))],
        lattice_vectors=host.lattice_vectors,
        nuclear_width_tensors=[calculate_nuclear_width_tensors(host, (0.25, 0.25, 0.25))],
    )
    np.testing.assert_allclose(record.simulation.static.polarisation, expected.static.polarisation)
    assert record.simulation.static.parameters["sigma_nuclear"] == "auto"


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ([], "at least one"),
        ([SimulationSource("ws-missing", "", "Gone")], "Gone has no field results"),
        ([SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "", weight=0.0)], "positive weight"),
        ([SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "", weight=-1.0)], "≥ 0"),
    ],
)
def test_a_simulation_refuses_unusable_sources(document, sources, message: str) -> None:
    with pytest.raises(PolarisationError, match=message):
        run_polarisation_simulation(document, title="x", settings=SETTINGS, sources=sources)


def test_a_simulation_needs_a_host(tmp_path: Path) -> None:
    document = ProjectService().create_project(tmp_path / "p.mufinder", "P")

    with pytest.raises(PolarisationError, match="host"):
        run_polarisation_simulation(
            document,
            title="x",
            settings=SETTINGS,
            sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
        )


def test_simulations_are_stored_listed_replaced_and_removed(document) -> None:
    source = [SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")]
    first = run_polarisation_simulation(document, title="A", settings=SETTINGS, sources=source)
    second = run_polarisation_simulation(document, title="B", settings=SETTINGS, sources=source)
    stored = store_polarisation_simulation(document, first)
    stored_second = store_polarisation_simulation(document, second)
    # Give A an earlier creation time even when both stores share a clock tick.
    stored.created_at = stored_second.created_at - timedelta(seconds=1)

    assert store_polarisation_simulation(document, first) is stored
    assert [record.title for record in polarisation_simulations(document)] == ["A", "B"]
    # The static trace stays readable through the record-owner helper.
    assert polarisation_result(document, simulation_owner(first.simulation_id)) is not None

    again = run_polarisation_simulation(
        document,
        title="A, damped",
        settings=PolarisationSettings(
            polycrystalline=False,
            dynamics_model="phenomenological",
            end_time_us=4.0,
            lambda_z_per_us=0.5,
        ),
        sources=source,
        simulation_id=first.simulation_id,
    )
    replaced = store_polarisation_simulation(document, again)
    assert replaced.id != stored.id
    assert replaced.created_at == stored.created_at
    assert [record.title for record in polarisation_simulations(document)] == ["A, damped", "B"]

    remove_polarisation_simulation(document, first.simulation_id)
    assert polarisation_simulation(document, first.simulation_id) is None
    assert [record.title for record in polarisation_simulations(document)] == ["B"]
    remove_polarisation_simulation(document, first.simulation_id)


def test_a_simulation_survives_a_save_and_reload(document) -> None:
    service = ProjectService()
    record = run_polarisation_simulation(
        document,
        title="dynamic",
        settings=PolarisationSettings(
            end_time_us=4.0,
            dynamics_model="strong_collision",
            collision_rate_per_us=1.0,
            polycrystalline=True,
        ),
        sources=[SimulationSource("ws-1", "", "")],
    )
    store_polarisation_simulation(document, record)
    service.save_project(document)

    (restored,) = polarisation_simulations(service.load_project(document.project_root))

    assert restored.simulation_id == record.simulation_id
    assert restored.settings == record.settings
    assert len(restored.sources) == 1
    assert restored.sources[0].owner.startswith("magnetic_field_row:")
    assert replace(restored.sources[0], owner=record.sources[0].owner) == record.sources[0]
    assert restored.site_source == UEP_SITE_SOURCE
    assert restored.simulation.dynamic is not None
    np.testing.assert_allclose(
        restored.simulation.spectrum.amplitudes, record.simulation.spectrum.amplitudes
    )


def test_recalculated_or_removed_fields_make_a_simulation_stale(document) -> None:
    record = run_polarisation_simulation(
        document,
        title="both",
        settings=SETTINGS,
        sources=[
            SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", ""),
            SimulationSource("ws-1", "", ""),
        ],
    )
    store_polarisation_simulation(document, record)

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(_field((0.0, 0.0, 0.03))))
    remove_magnetic_field_results(document, "ws-1")

    stale = stale_sources(document, record)
    assert [source.owner for source in stale] == [MAGNETIC_FIELD_PAGE_OWNER, "ws-1"]
    # The simulation itself is kept.
    assert polarisation_simulation(document, record.simulation_id) is not None


def test_a_malformed_simulation_record_is_skipped(document) -> None:
    record = run_polarisation_simulation(
        document,
        title="x",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    stored = store_polarisation_simulation(document, record)
    stored.data["settings"] = {"end_time_us": "many"}

    assert polarisation_simulations(document) == []
    assert polarisation_simulation(document, record.simulation_id) is None


def test_a_source_listed_twice_is_refused(document) -> None:
    with pytest.raises(PolarisationError, match="more than once"):
        run_polarisation_simulation(
            document,
            title="x",
            settings=SETTINGS,
            sources=[
                SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", ""),
                SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", ""),
            ],
        )


def test_nuclear_widths_are_summed_once_per_symmetry_orbit_and_cached(
    tmp_path: Path, monkeypatch
) -> None:
    from mufinder.science import nuclear_relaxation as nr
    from tests.support.magnetic_field_sites import cof2_host

    nr.clear_nuclear_width_tensors_cache()
    try:
        document, _host = muon_host_document(ProjectService(), tmp_path)
        translations = [
            _field((0.0, 0.0, 0.01 * (n + 1)), label=f"t{n}", position=(0.25 + n, 0.25, 0.25))
            for n in range(5)
        ]
        _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(*translations))
        calls: list[tuple[float, ...]] = []
        real = nr.calculate_nuclear_width_tensors

        def counting(host, position, **kwargs):
            calls.append(tuple(float(v) for v in position))
            return real(host, position, **kwargs)

        monkeypatch.setattr(nr, "calculate_nuclear_width_tensors", counting)

        settings = PolarisationSettings(
            polycrystalline=False, include_nuclear_fields=True, end_time_us=4.0
        )
        run_polarisation_simulation(
            document,
            title="widths",
            settings=settings,
            sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
        )
        assert calls == [(0.25, 0.25, 0.25)]

        # Warm rerun reuses the bounded LRU cache with zero new lattice sums.
        run_polarisation_simulation(
            document,
            title="widths warm",
            settings=settings,
            sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
        )
        assert len(calls) == 1

        # Four symmetry-equivalent CoF2 4c sites share one symmetry orbit: 1 lattice sum cold, 0 warm.
        cof2 = cof2_host()
        cof2_sites = [
            _field((0.0, 0.0, 0.1), label=f"4c {i}", position=pos)
            for i, pos in enumerate(
                ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
            )
        ]
        req = PolarisationSimulationRequest(
            simulation_id="cof2-orbit",
            title="CoF2 orbit",
            settings=settings,
            sources=(SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "r1", "Page", 1.0),),
            field_results=(tuple(cof2_sites),),
            site_sources=(None,),
            lattice_vectors=tuple(
                (float(x), float(y), float(z)) for x, y, z in cof2.lattice_vectors
            ),
            host=cof2,
        )
        calls.clear()
        run_prepared_polarisation_simulation(req)
        assert len(calls) == 1
        run_prepared_polarisation_simulation(req)
        assert len(calls) == 1
    finally:
        nr.clear_nuclear_width_tensors_cache()


def test_a_simulation_decodes_only_the_sources_it_uses(document, monkeypatch) -> None:
    from mufinder.services import polarisation_simulations as module

    decoded: list[str] = []
    real = module.MagneticFieldResult.from_json

    def counting(payload):
        decoded.append(str(payload.get("site_label")))
        return real(payload)

    monkeypatch.setitem(module._FIELD_KINDS, "commensurate", counting)

    run_polarisation_simulation(
        document,
        title="page only",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )

    assert decoded == ["site 1"]


@pytest.mark.parametrize("samples", [None, 3, "fields", []])
def test_a_distribution_with_malformed_samples_is_not_offered(document, samples) -> None:
    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {"kind": "distribution", "results": [{"site_label": "x", "fields_T": samples}]},
    )

    assert [source.owner for source in field_sources(document)] == ["ws-1"]


def test_summaries_list_simulations_without_their_traces(document) -> None:
    from mufinder.services.polarisation_simulations import polarisation_simulation_summaries

    record = run_polarisation_simulation(
        document,
        title="ZF",
        settings=SETTINGS,
        sources=[SimulationSource("ws-1", "", "")],
    )
    store_polarisation_simulation(document, record)

    (summary,) = polarisation_simulation_summaries(document)

    assert summary.simulation_id == record.simulation_id
    assert summary.settings == record.settings
    assert summary.sources == record.sources
    assert summary.estimate
    assert stale_sources(document, summary) == []
    # The record id stays while the simulation is stored unchanged and moves with new data.
    store_polarisation_simulation(document, record)
    assert polarisation_simulation_summaries(document)[0].result_id == summary.result_id
    changed = run_polarisation_simulation(
        document,
        title="Renamed",
        settings=SETTINGS,
        sources=[SimulationSource("ws-1", "", "")],
        simulation_id=record.simulation_id,
    )
    store_polarisation_simulation(document, changed)
    assert polarisation_simulation_summaries(document)[0].result_id not in {"", summary.result_id}


def test_a_prepared_simulation_keeps_the_fields_it_was_made_with(document) -> None:
    sources = [SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")]
    expected = run_polarisation_simulation(
        document, title="ZF", settings=SETTINGS, sources=sources, simulation_id="sim"
    )
    request = prepare_polarisation_simulation(
        document, title=" ZF ", settings=SETTINGS, sources=sources, simulation_id="sim"
    )

    # The project changes, and loses its host, while the request is simulated.
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(_field((0.0, 0.05, 0.0))))
    document.structures.clear()
    record = run_prepared_polarisation_simulation(request)

    assert record.title == "ZF"
    assert record.sources == expected.sources
    assert stale_sources(document, record) == list(record.sources)
    np.testing.assert_allclose(
        record.simulation.static.polarisation, expected.simulation.static.polarisation
    )


def test_preparing_a_simulation_refuses_what_it_cannot_run(document) -> None:
    with pytest.raises(PolarisationError, match="select at least one field result"):
        prepare_polarisation_simulation(document, title="", settings=SETTINGS, sources=[])
    with pytest.raises(PolarisationError, match="weights must be ≥ 0"):
        prepare_polarisation_simulation(
            document,
            title="",
            settings=SETTINGS,
            sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "", weight=-1.0)],
        )


def _stored_finding_count(document) -> int:
    return sum(record.action == "polarisation_simulated" for record in document.provenance)


def test_each_distinct_simulation_records_one_finding(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(_field((0.0, 0.0, 0.1))))
    source = SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "Magnetic Fields")
    settings = PolarisationSettings(polycrystalline=True, end_time_us=1.0)

    def simulate(simulation_settings: PolarisationSettings, simulation_id: str | None = None):
        return store_and_return(
            document,
            run_polarisation_simulation(
                document,
                title="Simulation 1",
                settings=simulation_settings,
                sources=[source],
                simulation_id=simulation_id,
            ),
        )

    first = simulate(settings)
    simulate(settings, first.simulation_id)
    assert _stored_finding_count(document) == 1

    finding = next(r for r in document.provenance if r.action == "polarisation_simulated")
    assert finding.parameters["settings"]["geometry"] == "zero_field"
    assert finding.parameters["settings"]["polycrystalline"] is True
    assert finding.parameters["site_count"] == 1
    assert finding.parameters["sources"][0]["title"] == "Magnetic Fields"

    # A new simulation is its own subject, even with the same inputs.
    simulate(settings)
    assert _stored_finding_count(document) == 2

    changed = replace(settings, end_time_us=5.0)
    simulate(changed, first.simulation_id)
    assert _stored_finding_count(document) == 3
    # Back to the earlier settings: the last entry about this simulation stays current.
    simulate(settings, first.simulation_id)
    assert _stored_finding_count(document) == 4


def store_and_return(document, record):
    store_polarisation_simulation(document, record)
    return record


def _moved_host_document(tmp_path: Path):
    """A project whose page fields came from a host moment the label rule now moves."""

    service, document = spin_host_project(tmp_path)
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    return service, document


def test_a_simulation_of_fields_from_a_moved_host_moment_is_marked(tmp_path: Path) -> None:
    service, document = _moved_host_document(tmp_path)

    moved = _simulate_page(document)

    assert moved.sources[0].host_moment_method_version == 1
    assert older_method_sources(moved, document) == list(moved.sources)
    assert SimulationSource.from_json(moved.sources[0].to_json()) == moved.sources[0]
    # The mark follows the simulation after a spin edit rewrites the host record.
    service.set_host_magnetic_configuration(document, [0.0, 3.0], [0.0, 0.0, 0.0])
    stored = polarisation_simulation(document, moved.simulation_id)
    assert older_method_sources(stored, document) == list(stored.sources)

    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        {**_current_fields(), HOST_MOMENT_METHOD_VERSION_KEY: HOST_MOMENT_METHOD_VERSION},
    )
    fresh = _simulate_page(document)
    assert fresh.sources[0].host_moment_method_version == HOST_MOMENT_METHOD_VERSION
    assert older_method_sources(fresh, document) == []


def test_a_simulation_of_fields_from_an_unmoved_host_is_not_marked(document) -> None:
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())

    record = _simulate_page(document)

    assert record.sources[0].host_moment_method_version == HOST_MOMENT_METHOD_VERSION
    assert older_method_sources(record, document) == []


def test_a_simulation_saved_before_the_host_moment_method_reads_the_host(tmp_path: Path) -> None:
    service, document = _moved_host_document(tmp_path)
    record = SimpleNamespace(
        sources=[
            SimulationSource(
                MAGNETIC_FIELD_PAGE_OWNER,
                "id",
                "Page",
                calculation_version=CALCULATION_METHOD_VERSION,
                sphere_method_version=SPHERE_METHOD_VERSION,
            )
        ]
    )

    assert older_method_sources(record, document) == list(record.sources)
    service.set_host_magnetic_configuration(document, [0.0, 3.0], [0.0, 0.0, 0.0])
    assert older_method_sources(record, document) == []


def test_a_simulation_saved_before_the_host_moment_method_keeps_its_mark_on_a_host_switch(
    tmp_path: Path,
) -> None:
    service, document = _moved_host_document(tmp_path)
    record = _simulate_page(document)
    legacy = replace(
        record,
        sources=tuple(
            replace(source, host_moment_method_version=None) for source in record.sources
        ),
    )
    other = host_with_spin_record(atom_index=True)
    service.add_structure(document, other)

    service.set_active_host_structure(document, other.id)

    assert older_method_sources(legacy, document) == list(legacy.sources)


def test_a_simulation_from_pre_sphere_fields_is_marked_until_fields_and_simulation_update(
    document,
) -> None:
    box_era = {
        **_commensurate(_field((0.0, 0.0, 0.01))),
        CALCULATION_VERSION_KEY: CALCULATION_METHOD_VERSION,
    }
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, box_era)
    older = _simulate_page(document)
    assert older.sources[0].sphere_method_version == 1
    assert older_method_sources(older, document) == list(older.sources)
    assert SimulationSource.from_json(older.sources[0].to_json()) == older.sources[0]

    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _current_fields())
    stored = polarisation_simulation(document, older.simulation_id)
    assert older_method_sources(stored, document) == list(stored.sources)

    fresh = _simulate_page(document)
    assert fresh.sources[0].sphere_method_version == SPHERE_METHOD_VERSION
    assert older_method_sources(fresh, document) == []


def test_grouped_commensurate_and_incommensurate_fields_weight_by_multiplicity(
    real_muesr, tmp_path: Path
) -> None:
    from mufinder.domain.models import Structure
    from mufinder.science.magnetic_fields import (
        MagneticFieldOptions,
        calculate_commensurate_fields,
        calculate_incommensurate_field_distributions,
    )
    from mufinder.science.magnetic_structure import (
        AtomSelector,
        MagneticStructureModel,
        build_collinear_component,
    )
    from tests.support.mnsi import MNSI_MUON, mnsi_helix, mnsi_options, mnsi_structure

    # 1. bcc Fe octahedral [001]: 2 groups (×4, ×2) vs ungrouped 6 sites.
    fe = Structure(
        label="Fe",
        lattice_vectors=[[2.868, 0.0, 0.0], [0.0, 2.868, 0.0], [0.0, 0.0, 2.868]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    fe_model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="FM",
                selector=AtomSelector.all(),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 2.2),
            ),
        )
    )
    fe_grp = calculate_commensurate_fields(
        fe, fe_model, [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=30.0)
    )
    fe_raw = calculate_commensurate_fields(
        fe,
        fe_model,
        [(0.5, 0.0, 0.0)],
        options=MagneticFieldOptions(radius=30.0, group_equivalent_sites=False),
    )

    def _sim(host: Structure, entries, settings: PolarisationSettings, *, with_host: bool = False):
        req = PolarisationSimulationRequest(
            simulation_id="sim",
            title="Sim",
            settings=settings,
            sources=(SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "r1", "Page", 1.0),),
            field_results=(tuple(entries),),
            site_sources=(None,),
            lattice_vectors=tuple(
                (float(x), float(y), float(z)) for x, y, z in host.lattice_vectors
            ),
            host=host if with_host else None,
        )
        return run_prepared_polarisation_simulation(req).simulation.static

    zf_poly = PolarisationSettings(
        polycrystalline=True, include_nuclear_fields=False, end_time_us=2.0
    )
    zf_sc = PolarisationSettings(
        polycrystalline=False, include_nuclear_fields=False, end_time_us=2.0
    )
    # Polycrystal ZF does not repeat identical per-image traces: 2 traces weighted (4/6, 2/6).
    fe_poly_grp = _sim(fe, fe_grp, zf_poly)
    assert len(fe_poly_grp.site_labels) == 2
    np.testing.assert_allclose(fe_poly_grp.site_weights, [4.0 / 6.0, 2.0 / 6.0])
    fe_rep = [replace(fe_grp[0], multiplicity=1, members=())] * 4 + [
        replace(fe_grp[1], multiplicity=1, members=())
    ] * 2
    np.testing.assert_allclose(
        fe_poly_grp.polarisation, _sim(fe, fe_rep, zf_poly).polarisation, atol=1e-14
    )
    # Single-crystal Fe matches ungrouped raw sites to machine precision.
    np.testing.assert_allclose(
        _sim(fe, fe_grp, zf_sc).polarisation,
        _sim(fe, fe_raw, zf_sc).polarisation,
        atol=1e-14,
    )

    # 2. CoF2 4c: 1 group (×4) with +Bz and -Bz members (reusing shared CoF2 fixtures).
    from tests.support.magnetic_field_sites import cof2_antiferromagnet, cof2_host

    cof2 = cof2_host()
    cof2_model = cof2_antiferromagnet()
    cof2_grp = calculate_commensurate_fields(
        cof2, cof2_model, [(0.5, 0.0, 0.0)], options=MagneticFieldOptions(radius=30.0)
    )
    cof2_raw = calculate_commensurate_fields(
        cof2,
        cof2_model,
        [(0.5, 0.0, 0.0)],
        options=MagneticFieldOptions(radius=30.0, group_equivalent_sites=False),
    )
    # Single-crystal TF expands +Bz and -Bz members so both precession frequencies appear exactly.
    tf_sc = PolarisationSettings(
        geometry="transverse",
        polycrystalline=False,
        include_nuclear_fields=False,
        applied_field_mT=100.0,
        end_time_us=2.0,
    )
    np.testing.assert_allclose(
        _sim(cof2, cof2_grp, tf_sc).polarisation,
        _sim(cof2, cof2_raw, tf_sc).polarisation,
        atol=1e-14,
    )
    # With include_nuclear_fields=True (default), grouped and ungrouped CoF2 4c match identically.
    tf_sc_nuc = PolarisationSettings(
        geometry="transverse",
        polycrystalline=False,
        include_nuclear_fields=True,
        applied_field_mT=100.0,
        end_time_us=2.0,
    )
    np.testing.assert_allclose(
        _sim(cof2, cof2_grp, tf_sc_nuc, with_host=True).polarisation,
        _sim(cof2, cof2_raw, tf_sc_nuc, with_host=True).polarisation,
        atol=1e-14,
    )

    # 2b. Grouped pair with 0.2 mT spread (0.2000 vs 0.2002 T) beats over 10 us in ZF powder:
    #     must expand members rather than collapsing to one representative trace.
    from mufinder.science.magnetic_fields import group_commensurate_field_results

    near_a = _field((0.0, 0.0, 0.2000), label="near 1", position=(0.1, 0.0, 0.0))
    near_b = _field((0.0, 0.0, 0.2002), label="near 2", position=(0.2, 0.0, 0.0))
    near_grp = group_commensurate_field_results([near_a, near_b])
    zf_long = PolarisationSettings(
        polycrystalline=True, include_nuclear_fields=False, end_time_us=10.0
    )
    np.testing.assert_allclose(
        _sim(fe, near_grp, zf_long).polarisation,
        _sim(fe, [near_a, near_b], zf_long).polarisation,
        atol=1e-14,
    )

    # 3. MnSi 4a: 2 grouped distributions (×1, ×3).
    mnsi = mnsi_structure()
    mnsi_grp = calculate_incommensurate_field_distributions(
        mnsi, mnsi_helix(), [MNSI_MUON], options=mnsi_options(radius=30.0)
    )
    mnsi_raw = calculate_incommensurate_field_distributions(
        mnsi,
        mnsi_helix(),
        [MNSI_MUON],
        options=mnsi_options(radius=30.0, group_equivalent_sites=False),
    )
    mnsi_poly_grp = _sim(mnsi, mnsi_grp, zf_poly)
    assert len(mnsi_poly_grp.site_labels) == 2
    np.testing.assert_allclose(mnsi_poly_grp.site_weights, [0.25, 0.75])
    mnsi_rep = [replace(mnsi_grp[0], multiplicity=1, members=())] + [
        replace(mnsi_grp[1], multiplicity=1, members=())
    ] * 3
    np.testing.assert_allclose(
        mnsi_poly_grp.polarisation, _sim(mnsi, mnsi_rep, zf_poly).polarisation, atol=1e-14
    )
    # Single-crystal ZF expands member harmonics and matches raw 4 sites to < 1e-14.
    np.testing.assert_allclose(
        _sim(mnsi, mnsi_grp, zf_sc).polarisation,
        _sim(mnsi, mnsi_raw, zf_sc).polarisation,
        atol=1e-14,
    )
    # Grouped vs ungrouped MnSi 4a also matches identically with nuclear convolution enabled.
    zf_poly_nuc = PolarisationSettings(
        polycrystalline=True, include_nuclear_fields=True, end_time_us=2.0
    )
    np.testing.assert_allclose(
        _sim(mnsi, mnsi_grp, zf_poly_nuc, with_host=True).polarisation,
        _sim(mnsi, mnsi_raw, zf_poly_nuc, with_host=True).polarisation,
        atol=1e-13,
    )


def test_legacy_saved_result_with_nonzero_applied_field_simulates_identically(document) -> None:
    legacy = _field((0.0, 0.0, 0.25), applied=(0.0, 0.0, 0.1), label="legacy")
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(legacy))

    source = next(s for s in field_sources(document) if s.owner == MAGNETIC_FIELD_PAGE_OWNER)
    assert source.applied_T == (0.0, 0.0, 0.1)

    settings = PolarisationSettings(
        geometry="transverse",
        polycrystalline=False,
        include_nuclear_fields=False,
        end_time_us=1.0,
    )
    record = run_polarisation_simulation(
        document,
        title="Legacy TF",
        settings=settings,
        sources=[SimulationSource(source.owner, source.record_id, source.title, 1.0)],
    )
    expected = calculate_tf_polarisation([legacy], record.simulation.static.times_us)
    np.testing.assert_allclose(
        record.simulation.static.polarisation, expected.polarisation, atol=1e-14
    )
    # Adopted legacy magnitude is recorded on the saved simulation, journal entry, and summaries.
    assert record.settings.applied_field_mT == pytest.approx(100.0)
    store_polarisation_simulation(document, record)
    (summary,) = polarisation_simulation_summaries(document)
    assert summary.settings.applied_field_mT == pytest.approx(100.0)
    from mufinder.services.journal import build_journal, entry_details

    journal = build_journal(document.project.name, document.provenance)
    entries = [entry for day in journal.days for entry in day.entries]
    assert any("applied field 100 mT" in line for line in entry_details(entries[-1]).lines)

    # Explicit applied_field_mT overrides legacy applied_T cleanly without double-applying.
    override = run_polarisation_simulation(
        document,
        title="Override TF",
        settings=PolarisationSettings(
            geometry="transverse",
            applied_field_mT=200.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            end_time_us=1.0,
        ),
        sources=[SimulationSource(source.owner, source.record_id, source.title, 1.0)],
    )
    internal_only = _field((0.0, 0.0, 0.15), label="internal")
    expected_override = calculate_tf_polarisation(
        [internal_only], override.simulation.static.times_us, applied_field=(0.0, 0.0, 0.2)
    )
    np.testing.assert_allclose(
        override.simulation.static.polarisation, expected_override.polarisation, atol=1e-14
    )


def test_polarisation_simulation_supports_magnetic_field_row_owners_and_tracks_staleness(
    document,
) -> None:
    from uuid import uuid4

    from mufinder.domain.models import StoppingSite
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import (
        add_row_from_stopping_site,
        magnetic_field_row_owner,
        remove_rows,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from mufinder.services.polarisation_simulations import simulation_source_job_ids
    from tests.support.magnetic_fields import z_moment_component

    host_id = document.project.host_structure_id
    job_id = uuid4()
    stop = StoppingSite(
        name="4a · site 1",
        host_structure_id=host_id,
        fractional_position=[0.5, 0.0, 0.0],
        representative_job_id=job_id,
    )
    document.stopping_sites[stop.id] = stop
    mag = create_magnetic_structure(
        document,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    row = add_row_from_stopping_site(
        document, stop.id, label="Row 4a", magnetic_structure_id=mag.id
    )
    row_owner = magnetic_field_row_owner(row.id)
    field_a = _field((0.0, 0.0, 0.2), label="Row 4a")
    store_row_field_result(document, row.id, kind="commensurate", results=[field_a])

    sources = field_sources(document)
    row_source = next(src for src in sources if src.owner == row_owner)
    assert row_source.title == "Row 4a"
    assert {src.owner for src in sources} >= {row_owner, MAGNETIC_FIELD_PAGE_OWNER, "ws-1"}

    settings = PolarisationSettings(end_time_us=1.0)
    sim = run_polarisation_simulation(
        document,
        title="Row sim",
        settings=settings,
        sources=[SimulationSource(row_owner, "", "", 1.0)],
    )
    store_polarisation_simulation(document, sim)
    assert stale_sources(document, sim) == []
    assert removed_sources(document, sim) == []
    assert older_method_sources(sim, document) == []
    assert simulation_source_job_ids(document, sim) == [job_id]

    # Recalculating the row marks the simulation stale (but not removed).
    field_b = _field((0.0, 0.0, 0.35), label="Row 4a")
    store_row_field_result(document, row.id, kind="commensurate", results=[field_b])
    assert [s.owner for s in stale_sources(document, sim)] == [row_owner]
    assert removed_sources(document, sim) == []

    # Removing the row deletes its result, so the simulation source is removed.
    remove_rows(document, [row.id])
    assert [s.owner for s in removed_sources(document, sim)] == [row_owner]


def test_polarisation_restricts_row_sources_to_active_host_and_guards_edited_job_links(
    document,
) -> None:
    from uuid import uuid4

    from mufinder.domain.models import MagneticFieldRow, StoppingSite
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        add_row_from_stopping_site,
        magnetic_field_row_owner,
        store_row_field_result,
        update_row,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from mufinder.services.polarisation_simulations import (
        prepare_polarisation_simulation,
        simulation_source_job_ids,
    )
    from tests.support.magnetic_fields import z_moment_component
    from tests.support.structures import silicon_oxide_host

    host_a_id = document.project.host_structure_id
    host_b = silicon_oxide_host()
    document.structures[host_b.id] = host_b

    mag_a = create_magnetic_structure(
        document,
        name="FM A",
        host_structure_id=host_a_id,
        model=MagneticStructureModel(components=(z_moment_component("ca", "Co1", 0),)),
    )
    mag_b = create_magnetic_structure(
        document,
        name="FM B",
        host_structure_id=host_b.id,
        model=MagneticStructureModel(components=(z_moment_component("cb", "Si1", 0),)),
    )

    job_a, job_b = uuid4(), uuid4()
    stop_a = StoppingSite(
        name="Site A",
        host_structure_id=host_a_id,
        fractional_position=[0.5, 0.0, 0.0],
        representative_job_id=job_a,
    )
    stop_b = StoppingSite(
        name="Site B",
        host_structure_id=host_a_id,
        fractional_position=[0.25, 0.25, 0.25],
        representative_job_id=job_b,
    )
    document.stopping_sites[stop_a.id] = stop_a
    document.stopping_sites[stop_b.id] = stop_b

    row_a = add_row_from_stopping_site(
        document, stop_a.id, label="Active host row", magnetic_structure_id=mag_a.id
    )
    row_other = add_manual_row(
        document,
        (0.5, 0.5, 0.0),
        label="Other host row",
        host_structure_id=host_b.id,
        magnetic_structure_id=mag_b.id,
    )
    store_row_field_result(
        document, row_a.id, kind="commensurate", results=[_field((0.0, 0.0, 0.2), label="Row A")]
    )
    store_row_field_result(
        document,
        row_other.id,
        kind="commensurate",
        results=[_field((0.0, 0.0, 0.3), label="Row B")],
    )

    # Active host only lists row_a; row_other (host_b) is excluded and rejected by prepare.
    listed_owners = {src.owner for src in field_sources(document)}
    assert magnetic_field_row_owner(row_a.id) in listed_owners
    assert magnetic_field_row_owner(row_other.id) not in listed_owners

    settings = PolarisationSettings(end_time_us=1.0)
    with pytest.raises(PolarisationError, match="different host structure"):
        prepare_polarisation_simulation(
            document,
            title="Wrong host",
            settings=settings,
            sources=[SimulationSource(magnetic_field_row_owner(row_other.id), "", "", 1.0)],
        )

    # Simulate row_a at stop_a -> linked to job_a.
    sim = run_polarisation_simulation(
        document,
        title="Site A sim",
        settings=settings,
        sources=[SimulationSource(magnetic_field_row_owner(row_a.id), "", "", 1.0)],
    )
    store_polarisation_simulation(document, sim)
    assert simulation_source_job_ids(document, sim) == [job_a]

    # Regrouping stop_a onto a new representative job must NOT retroactively re-attribute
    # the earlier simulation to job_b (calculation-time source_job_id is preserved on the record).
    stop_a.representative_job_id = job_b
    assert simulation_source_job_ids(document, sim) == [job_a]

    # Editing row_a to point at stop_b (without recalculating) keeps calculation-time job_a
    # (and never links job_b); when a migrated record lacks source_job_id, edited rows omit job_b.
    update_row(document, row_a.id, stopping_site_id=stop_b.id)
    assert stale_sources(document, sim) == []
    assert simulation_source_job_ids(document, sim) == [job_a]

    # Remove source_job_id to simulate a migrated legacy record: edited row omits job_b.
    field_rec = magnetic_field_result(
        document, magnetic_field_row_owner(row_a.id), MAGNETIC_FIELD_RESULT_TYPE
    )
    assert field_rec is not None
    field_rec.data.pop("source_job_id", None)
    assert simulation_source_job_ids(document, sim) == []

    # Switching active host to host_b must NOT expose host_a's migrated legacy alias!
    migrated_host_a_row = MagneticFieldRow(
        label="Migrated Host A page",
        host_structure_id=host_a_id,
        manual_fractional_position=(0.5, 0.0, 0.0),
        magnetic_structure_id=mag_a.id,
        legacy_owner=MAGNETIC_FIELD_PAGE_OWNER,
    )
    document.magnetic_field_rows[migrated_host_a_row.id] = migrated_host_a_row
    store_row_field_result(
        document,
        migrated_host_a_row.id,
        kind="commensurate",
        results=[_field((0.0, 0.0, 0.25), label="Host A page")],
    )
    document.project.host_structure_id = host_b.id
    host_b_owners = {src.owner for src in field_sources(document)}
    assert magnetic_field_row_owner(row_other.id) in host_b_owners
    assert magnetic_field_row_owner(migrated_host_a_row.id) not in host_b_owners
    assert MAGNETIC_FIELD_PAGE_OWNER not in host_b_owners


def test_polarisation_excludes_durable_row_without_calculated_fingerprint(tmp_path: Path) -> None:
    """A durable row with a saved result but no fingerprint is out of date and excluded from Polarisation."""

    from mufinder.science.magnetic_structure import (
        AtomSelector,
        MagneticStructureModel,
        build_collinear_component,
    )
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowStatus,
        add_manual_row,
        magnetic_field_row_owner,
        magnetic_field_row_status,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure

    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="FM",
                selector=AtomSelector.all(),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 1.0),
            ),
        )
    )
    mag_struct = create_magnetic_structure(document, name="FM", model=model)
    row = add_manual_row(
        document,
        (0.5, 0.0, 0.0),
        label="Unfingerprinted site",
        magnetic_structure_id=mag_struct.id,
    )
    store_row_field_result(
        document,
        row.id,
        kind="commensurate",
        results=[_field((0.0, 0.0, 0.15), label="site 1", position=(0.5, 0.0, 0.0))],
    )
    owner = magnetic_field_row_owner(row.id)
    assert [src.owner for src in field_sources(document)] == [owner]

    # Simulate a migrated row whose fingerprint was left unset (e.g. distortion mismatch).
    row.calculated_fingerprint = None
    assert magnetic_field_row_status(document, row) is MagneticFieldRowStatus.EDITED
    assert field_sources(document) == []
    with pytest.raises(PolarisationError, match="out of date"):
        prepare_polarisation_simulation(
            document,
            title="Stale",
            settings=SETTINGS,
            sources=[SimulationSource(owner, "", "", 1.0)],
        )


def test_service_emits_grain_isotropy_warning_only_for_anisotropic_grains_and_surfaces_legacy_notes(
    document,
) -> None:
    from mufinder.science.magnetic_fields import (
        MagneticFieldResult,
        group_commensurate_field_results,
    )
    from mufinder.science.polarisation_simulation import GRAIN_ISOTROPY_WARNING

    strong = PolarisationSettings(
        polycrystalline=True,
        dynamics_model="strong_collision",
        collision_rate_per_us=2.0,
        end_time_us=2.0,
    )
    aniso = run_polarisation_simulation(
        document,
        title="Anisotropic",
        settings=strong,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    assert GRAIN_ISOTROPY_WARNING in aniso.simulation.warnings

    # Grouped symmetric cubic orbit [+/-x, +/-y, +/-z] with identical |B| stays unexpanded for
    # ZF powder trace, yet the isotropy check expands members and emits no warning.
    px = MagneticFieldResult("+x", (0.5, 0.0, 0.0), (0.1, 0.0, 0.0), ZERO, ZERO, ZERO)
    mx = MagneticFieldResult("-x", (0.5, 0.5, 0.0), (-0.1, 0.0, 0.0), ZERO, ZERO, ZERO)
    py = MagneticFieldResult("+y", (0.0, 0.5, 0.0), (0.0, 0.1, 0.0), ZERO, ZERO, ZERO)
    my = MagneticFieldResult("-y", (0.0, 0.5, 0.5), (0.0, -0.1, 0.0), ZERO, ZERO, ZERO)
    pz = MagneticFieldResult("+z", (0.0, 0.0, 0.5), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO)
    mz = MagneticFieldResult("-z", (0.5, 0.0, 0.5), (0.0, 0.0, -0.1), ZERO, ZERO, ZERO)
    (grouped_cubic,) = group_commensurate_field_results([px, mx, py, my, pz, mz])
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(grouped_cubic))
    iso = run_polarisation_simulation(
        document,
        title="Cubic isotropic",
        settings=strong,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    assert GRAIN_ISOTROPY_WARNING not in iso.simulation.warnings

    # Legacy stored simulation carrying a perpendicular detector surfaces its load warning.
    stored = store_polarisation_simulation(document, iso)
    stored.data["settings"] = {
        "geometry": "zero_field",
        "polycrystalline": False,
        "polarisation_direction": [0.0, 0.0, 1.0],
        "detector_direction": [1.0, 0.0, 0.0],
        "end_time_us": 2.0,
        "time_points": 201,
    }
    loaded = polarisation_simulation(document, iso.simulation_id)
    assert loaded is not None
    assert any("detector" in warning.lower() for warning in loaded.simulation.warnings)

    # sources_applied_field_summary matches science magnitude rules (equal |B| in orthogonal
    # directions is uniform; grouped members with differing |B| are mixed).
    from mufinder.science.magnetic_fields import MagneticFieldGroupMember
    from mufinder.services.polarisation_simulations import sources_applied_field_summary

    _store_fields(
        document,
        MAGNETIC_FIELD_PAGE_OWNER,
        _commensurate(
            _field((0.05, 0.0, 0.0), applied=(0.05, 0.0, 0.0), label="s1"),
            _field((0.0, 0.05, 0.0), applied=(0.0, 0.05, 0.0), label="s2"),
        ),
    )
    equal_mag_src = next(s for s in field_sources(document) if s.owner == MAGNETIC_FIELD_PAGE_OWNER)
    assert equal_mag_src.applied_T is None
    equal_summary = sources_applied_field_summary([equal_mag_src])
    assert equal_summary.status == "uniform"
    assert equal_summary.magnitude_T == pytest.approx(0.05)

    mixed_member_entry = MagneticFieldResult(
        "g",
        (0.1, 0.0, 0.0),
        (0.0, 0.0, 0.1),
        ZERO,
        ZERO,
        ZERO,
        applied=(0.0, 0.0, 0.05),
        multiplicity=2,
        members=(
            MagneticFieldGroupMember(
                "m1", (0.1, 0.0, 0.0), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, applied=(0.0, 0.0, 0.05)
            ),
            MagneticFieldGroupMember(
                "m2", (0.2, 0.0, 0.0), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, applied=ZERO
            ),
        ),
    )
    _store_fields(document, MAGNETIC_FIELD_PAGE_OWNER, _commensurate(mixed_member_entry))
    mixed_src = next(s for s in field_sources(document) if s.owner == MAGNETIC_FIELD_PAGE_OWNER)
    assert sources_applied_field_summary([mixed_src]).status == "mixed"

    # Decoding a legacy ZF spin simulation uses the active host's non-cubic lattice vectors.
    host = document.structures[document.project.host_structure_id]
    host.lattice_vectors = [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]]
    stored.data["settings"] = {
        "geometry": "zero_field",
        "polycrystalline": False,
        "polarisation_direction": [1.0, 1.0, 0.0],
        "crystal_along_z_uvw": [0.0, 0.0, 1.0],
        "crystal_along_x_uvw": [1.0, 0.0, 0.0],
        "end_time_us": 2.0,
        "time_points": 201,
    }
    ortho_loaded = polarisation_simulation(document, iso.simulation_id)
    assert ortho_loaded is not None
    beam_cart = np.asarray(ortho_loaded.settings.crystal_along_beam_uvw) @ np.asarray(
        host.lattice_vectors
    )
    np.testing.assert_allclose(
        beam_cart / np.linalg.norm(beam_cart),
        np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        atol=1e-12,
    )
    assert not any("cubic cell" in w.lower() for w in ortho_loaded.simulation.warnings)


def test_legacy_saved_simulations_resolve_source_host_lattice_and_trace_applied_field(
    document,
) -> None:
    from mufinder.domain.models import MagneticFieldRow, Structure, magnetic_field_row_owner

    # Multi-host project: orthorhombic host A (source host) and cubic host B (active host).
    ortho_host = document.structures[document.project.host_structure_id]
    ortho_host.lattice_vectors = [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]]
    ortho_row = MagneticFieldRow(label="Ortho row", host_structure_id=ortho_host.id)
    document.magnetic_field_rows[ortho_row.id] = ortho_row
    ortho_owner = magnetic_field_row_owner(ortho_row.id)
    _store_fields(document, ortho_owner, _commensurate(_field((0.0, 0.0, 0.1))))
    ortho_field_record = magnetic_field_result(document, ortho_owner, MAGNETIC_FIELD_RESULT_TYPE)
    assert ortho_field_record is not None

    cubic_host = Structure(
        label="Cubic host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    document.structures[cubic_host.id] = cubic_host
    document.project.host_structure_id = cubic_host.id

    # Create a baseline simulation record, then rewrite it as a legacy ZF single-crystal record
    # pointing to ortho_row (even though cubic_host is now active).
    base_sim = run_polarisation_simulation(
        document,
        title="Legacy multi-host",
        settings=PolarisationSettings(end_time_us=1.0),
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    stored_ortho = store_polarisation_simulation(document, base_sim)
    # Remove host_structure_id to simulate a pre-host-scoped legacy stored record.
    stored_ortho.data.pop("host_structure_id", None)
    stored_ortho.data["sources"] = [
        SimulationSource(ortho_owner, str(ortho_field_record.id), "Ortho row").to_json()
    ]
    stored_ortho.data["settings"] = {
        "geometry": "zero_field",
        "polycrystalline": False,
        "polarisation_direction": [1.0, 1.0, 0.0],
        "crystal_along_z_uvw": [0.0, 0.0, 1.0],
        "crystal_along_x_uvw": [1.0, 0.0, 0.0],
        "end_time_us": 1.0,
        "time_points": 51,
    }

    reloaded = polarisation_simulation(document, base_sim.simulation_id)
    assert reloaded is not None
    assert reloaded.settings.crystal_along_beam_uvw == pytest.approx((1.0, 0.5, 0.0))
    assert not any("cubic cell" in w.lower() for w in reloaded.simulation.warnings)
    # Inferred host is ortho_host, so active cubic_host hides it while all_hosts/ortho_host shows it.
    assert polarisation_simulation_summaries(document) == []
    (summary,) = polarisation_simulation_summaries(document, all_hosts=True)
    assert summary.host_structure_id == ortho_host.id
    assert summary.settings.crystal_along_beam_uvw == pytest.approx((1.0, 0.5, 0.0))

    # An unmigrated legacy page-owner simulation in a multi-host project cannot identify its host,
    # so it stays visible on the active host and falls back with the cubic-cell warning.
    stored_ortho.data["sources"] = [
        SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "rec-legacy", "Magnetic Fields").to_json()
    ]
    ambiguous = polarisation_simulation(document, base_sim.simulation_id)
    assert ambiguous is not None
    assert ambiguous.host_structure_id is None
    assert len(polarisation_simulation_summaries(document)) == 1
    assert ambiguous.settings.crystal_along_beam_uvw == pytest.approx((1.0, 1.0, 0.0))
    assert any("cubic cell" in w.lower() for w in ambiguous.simulation.warnings)

    # Legacy LF single-crystal record whose settings had no applied_field_mT or added_applied_field_T
    # recovers the applied field from data["result"]["applied_field_T"] and checks beam alignment.
    stored_ortho.data["sources"] = [
        SimulationSource(ortho_owner, str(ortho_field_record.id), "Ortho row").to_json()
    ]
    stored_ortho.data["settings"] = {
        "geometry": "longitudinal",
        "polycrystalline": False,
        "crystal_along_z_uvw": [1.0, 0.0, 0.0],
        "crystal_along_x_uvw": [0.0, 1.0, 0.0],
        "added_applied_field_T": [0.0, 0.0, 0.0],
        "end_time_us": 1.0,
        "time_points": 51,
    }
    stored_ortho.data["result"]["applied_field_T"] = [0.0, 0.0, 0.05]

    lf_loaded = polarisation_simulation(document, base_sim.simulation_id)
    assert lf_loaded is not None
    assert lf_loaded.settings.applied_field_mT == pytest.approx(50.0)
    assert any("beam" in w.lower() for w in lf_loaded.simulation.warnings)
    (lf_summary,) = polarisation_simulation_summaries(document, host_structure_id=ortho_host.id)
    assert lf_summary.settings.applied_field_mT == pytest.approx(50.0)


# --- Wave 3: enriched FieldSource, host scoping, helpers, initial zoom, and export ------


def test_field_sources_enrich_durable_rows_and_legacy_records(document) -> None:
    from mufinder.domain.models import STOPPING_SITE_UEP_ORIGIN, StoppingSite
    from mufinder.science.demagnetization import DemagnetizingSample
    from mufinder.science.magnetic_fields import group_commensurate_field_results
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        add_row_from_stopping_site,
        magnetic_field_row_owner,
        store_row_field_result,
    )
    from mufinder.services.magnetic_samples import create_sample
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component

    host_id = document.project.host_structure_id
    stop = StoppingSite(
        name="Site A",
        origin_kind=STOPPING_SITE_UEP_ORIGIN,
        host_structure_id=host_id,
        fractional_position=[0.25, 0.25, 0.25],
    )
    document.stopping_sites[stop.id] = stop
    mag = create_magnetic_structure(
        document,
        name="Collinear FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    sample = create_sample(
        document,
        name="Sphere sample",
        sample=DemagnetizingSample(shape="sphere").to_json(),
    )
    row_uep = add_row_from_stopping_site(
        document,
        stop.id,
        label="UEP row",
        magnetic_structure_id=mag.id,
        sample_id=sample.id,
    )
    m1 = _field((0.0, 0.0, 0.2), label="m1", position=(0.25, 0.25, 0.25))
    m2 = _field((0.0, 0.0, -0.2), label="m2", position=(0.75, 0.75, 0.75))
    (grouped,) = group_commensurate_field_results([m1, m2])
    store_row_field_result(
        document,
        row_uep.id,
        kind="commensurate",
        results=[grouped],
        site_source=UEP_SITE_SOURCE,
    )

    row_manual = add_manual_row(
        document,
        (0.5, 0.0, 0.0),
        label="Manual row",
        magnetic_structure_id=mag.id,
    )
    store_row_field_result(
        document,
        row_manual.id,
        kind="commensurate",
        results=[_field((0.0, 0.0, 0.1234), label="man", position=(0.5, 0.0, 0.0))],
    )

    by_owner = {src.owner: src for src in field_sources(document)}
    uep_src = by_owner[magnetic_field_row_owner(row_uep.id)]
    assert uep_src.row_id == row_uep.id
    assert uep_src.site_text == "Site A (UEP)"
    assert uep_src.magnetic_structure_name == "Collinear FM"
    assert uep_src.sample_name == "Sphere sample"
    assert "0.2000" in uep_src.field_summary
    assert uep_src.has_warning is True
    assert uep_src.muon_positions == ((0.25, 0.25, 0.25), (0.75, 0.75, 0.75))

    manual_src = by_owner[magnetic_field_row_owner(row_manual.id)]
    assert manual_src.row_id == row_manual.id
    assert manual_src.site_text == "Manual (0.500, 0.000, 0.000)"
    assert manual_src.magnetic_structure_name == "Collinear FM"
    assert manual_src.sample_name == ""
    assert "0.1234" in manual_src.field_summary
    assert manual_src.has_warning is False
    assert manual_src.muon_positions == ((0.5, 0.0, 0.0),)

    # Legacy page source still populates site_text, field_summary, and muon_positions cleanly.
    legacy_src = by_owner[MAGNETIC_FIELD_PAGE_OWNER]
    assert legacy_src.row_id is None
    assert legacy_src.site_text == "site 1"
    assert legacy_src.magnetic_structure_name == ""
    assert legacy_src.sample_name == ""
    assert "0.0100" in legacy_src.field_summary
    assert legacy_src.muon_positions == ((0.25, 0.25, 0.25),)


def test_simulations_record_host_structure_id_and_filter_to_active_host(document) -> None:
    from mufinder.domain.models import PROJECT_SCHEMA_VERSION
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        magnetic_field_row_owner,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component
    from tests.support.structures import silicon_oxide_host

    assert PROJECT_SCHEMA_VERSION == 11
    host_a_id = document.project.host_structure_id
    host_b = silicon_oxide_host()
    document.structures[host_b.id] = host_b

    mag_a = create_magnetic_structure(
        document,
        name="FM A",
        host_structure_id=host_a_id,
        model=MagneticStructureModel(components=(z_moment_component("ca", "Co1", 0),)),
    )
    mag_b = create_magnetic_structure(
        document,
        name="FM B",
        host_structure_id=host_b.id,
        model=MagneticStructureModel(components=(z_moment_component("cb", "Si1", 0),)),
    )
    row_a = add_manual_row(
        document,
        (0.25, 0.25, 0.25),
        label="Row A",
        host_structure_id=host_a_id,
        magnetic_structure_id=mag_a.id,
    )
    row_b = add_manual_row(
        document,
        (0.5, 0.0, 0.0),
        label="Row B",
        host_structure_id=host_b.id,
        magnetic_structure_id=mag_b.id,
    )
    store_row_field_result(document, row_a.id, kind="commensurate", results=[_field((0, 0, 0.05))])
    store_row_field_result(document, row_b.id, kind="commensurate", results=[_field((0, 0, 0.08))])

    # Run sim A on host A.
    sim_a = run_polarisation_simulation(
        document,
        title="Sim A",
        settings=SETTINGS,
        sources=[SimulationSource(magnetic_field_row_owner(row_a.id), "", "")],
    )
    stored_a = store_polarisation_simulation(document, sim_a)
    assert stored_a.data["host_structure_id"] == str(host_a_id)

    # Create an unscoped legacy simulation (no host_structure_id, legacy page owner).
    legacy_sim = run_polarisation_simulation(
        document,
        title="Legacy unscoped",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    stored_legacy = store_polarisation_simulation(document, legacy_sim)
    stored_legacy.data.pop("host_structure_id", None)

    # Switch to host B and run sim B.
    document.project.host_structure_id = host_b.id
    sim_b = run_polarisation_simulation(
        document,
        title="Sim B",
        settings=SETTINGS,
        sources=[SimulationSource(magnetic_field_row_owner(row_b.id), "", "")],
    )
    stored_b = store_polarisation_simulation(document, sim_b)
    assert stored_b.data["host_structure_id"] == str(host_b.id)

    # On host B: sees Sim B + unscoped legacy, NOT Sim A.
    assert [r.title for r in polarisation_simulations(document)] == ["Legacy unscoped", "Sim B"]
    assert [s.title for s in polarisation_simulation_summaries(document)] == [
        "Legacy unscoped",
        "Sim B",
    ]
    # On host A: sees Sim A + unscoped legacy, NOT Sim B.
    assert [r.title for r in polarisation_simulations(document, host_structure_id=host_a_id)] == [
        "Sim A",
        "Legacy unscoped",
    ]
    # all_hosts=True sees all three.
    assert [r.title for r in polarisation_simulations(document, all_hosts=True)] == [
        "Sim A",
        "Legacy unscoped",
        "Sim B",
    ]


def test_rename_polarisation_simulation_and_title_and_summary_helpers(document) -> None:
    record = run_polarisation_simulation(
        document,
        title="Original",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    stored = store_polarisation_simulation(document, record)
    findings_before = sum(r.action == "polarisation_simulated" for r in document.provenance)

    # No-op rename returns the same Result untouched.
    assert rename_polarisation_simulation(document, record.simulation_id, "  Original ") is stored

    # Real rename updates title, keeps created_at and traces, changes result id, adds no finding.
    renamed_result = rename_polarisation_simulation(
        document, record.simulation_id, "  Renamed sim  "
    )
    assert renamed_result.id != stored.id
    assert renamed_result.created_at == stored.created_at
    assert sum(r.action == "polarisation_simulated" for r in document.provenance) == findings_before
    loaded = polarisation_simulation(document, record.simulation_id)
    assert loaded is not None
    assert loaded.title == "Renamed sim"
    np.testing.assert_allclose(
        loaded.simulation.static.polarisation, record.simulation.static.polarisation
    )

    with pytest.raises(PolarisationError, match="empty"):
        rename_polarisation_simulation(document, record.simulation_id, "   ")
    with pytest.raises(PolarisationError, match="does not exist"):
        rename_polarisation_simulation(document, "missing-id", "Title")

    # duplicate_simulation_title
    assert duplicate_simulation_title(["ZF powder"], "ZF powder") == "ZF powder copy"
    assert (
        duplicate_simulation_title(["ZF powder", "zf powder copy"], "ZF powder")
        == "ZF powder copy 2"
    )
    assert (
        duplicate_simulation_title(["ZF powder", "ZF powder copy"], "ZF powder copy")
        == "ZF powder copy 2"
    )
    assert duplicate_simulation_title([], "   ") == "Simulation copy"

    # default_simulation_title
    s1 = SimulationSource("o1", "r1", "4a site")
    s2 = SimulationSource("o2", "r2", "4b site")
    assert default_simulation_title([s1], PolarisationSettings()) == "4a site · ZF powder"
    assert (
        default_simulation_title(
            [s1],
            PolarisationSettings(
                geometry="longitudinal", applied_field_mT=50.0, polycrystalline=True
            ),
        )
        == "4a site · LF 50 mT powder"
    )
    assert (
        default_simulation_title(
            [s1, s2],
            PolarisationSettings(
                geometry="transverse", applied_field_mT=100.0, polycrystalline=False
            ),
        )
        == "2 sources · TF 100 mT single crystal"
    )
    assert (
        default_simulation_title(
            [s1],
            PolarisationSettings(
                dynamics_model="strong_collision", collision_rate_per_us=2.0, polycrystalline=True
            ),
        )
        == "4a site · ZF powder, ν = 2 μs⁻¹"
    )
    assert default_simulation_title([], PolarisationSettings()) == "ZF powder"

    # format_experiment_summary
    assert format_experiment_summary(PolarisationSettings()) == "ZF · polycrystal"
    assert (
        format_experiment_summary(
            PolarisationSettings(
                geometry="longitudinal", applied_field_mT=50.0, polycrystalline=True
            )
        )
        == "LF 50 mT · polycrystal"
    )
    assert (
        format_experiment_summary(
            PolarisationSettings(
                geometry="zero_field",
                polycrystalline=False,
                crystal_along_beam_uvw=(1.0, 1.0, 1.0),
            )
        )
        == "ZF · single crystal ([1 1 1] ∥ beam)"
    )
    assert (
        format_experiment_summary(
            PolarisationSettings(
                geometry="transverse",
                applied_field_mT=100.0,
                polycrystalline=False,
                crystal_along_beam_uvw=(0.0, 0.0, 1.0),
                crystal_along_spin_uvw=(1.0, 0.0, 1.0),
            )
        )
        == "TF 100 mT · single crystal ([0 0 1] ∥ beam, [1 0 1] → spin)"
    )

    # format_relaxation_summary
    assert format_relaxation_summary(PolarisationSettings()) == "Static · nuclear fields"
    assert format_relaxation_summary(PolarisationSettings(include_nuclear_fields=False)) == "Static"
    assert (
        format_relaxation_summary(
            PolarisationSettings(
                include_nuclear_fields=False,
                dynamics_model="phenomenological",
                lambda_z_per_us=0.2,
                sigma_per_us=0.5,
            )
        )
        == "λz = 0.2 μs⁻¹, σ = 0.5 μs⁻¹"
    )
    assert (
        format_relaxation_summary(
            PolarisationSettings(
                include_nuclear_fields=True,
                dynamics_model="strong_collision",
                collision_rate_per_us=2.0,
            )
        )
        == "Strong collision (ν = 2 μs⁻¹) · nuclear fields"
    )


def test_run_prepared_polarisation_simulation_honours_should_stop(document) -> None:
    req = prepare_polarisation_simulation(
        document,
        title="Cancel me",
        settings=PolarisationSettings(
            geometry="longitudinal", applied_field_mT=50.0, polycrystalline=True
        ),
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    with pytest.raises(PolarisationCancelledError):
        run_prepared_polarisation_simulation(req, should_stop=lambda: True)


def test_recommended_initial_time_limit_us_on_oscillatory_and_non_oscillatory_traces(
    real_muesr,
) -> None:
    from mufinder.domain.models import Structure
    from mufinder.science.magnetic_fields import (
        MagneticFieldOptions,
        calculate_commensurate_fields,
        calculate_incommensurate_field_distributions,
    )
    from mufinder.science.magnetic_structure import (
        AtomSelector,
        MagneticStructureModel,
        build_collinear_component,
    )
    from mufinder.science.nuclear_relaxation import cached_nuclear_width_tensors
    from tests.support.mnsi import MNSI_MUON, mnsi_helix, mnsi_options, mnsi_structure
    from tests.support.structures import fcc_cu_host

    cubic = np.eye(3) * 4.0

    # 1. MnSi ZF powder (10 μs, with nuclear fields): dominant edge ~12 MHz -> ~1.68 μs in [0.7, 2.0].
    mnsi = mnsi_structure()
    mnsi_fields = calculate_incommensurate_field_distributions(
        mnsi, mnsi_helix(), [MNSI_MUON], options=mnsi_options(group_equivalent_sites=False)
    )
    mnsi_tensors = cached_nuclear_width_tensors(mnsi, [f.muon_position for f in mnsi_fields])
    mnsi_sim = simulate_polarisation(
        PolarisationSettings(end_time_us=10.0, polycrystalline=True, include_nuclear_fields=True),
        mnsi_fields,
        lattice_vectors=mnsi.lattice_vectors,
        nuclear_width_tensors=mnsi_tensors,
    )
    mnsi_limit = recommended_initial_time_limit_us(mnsi_sim)
    assert mnsi_limit is not None
    assert 0.7 <= mnsi_limit <= 2.0

    # 2. bcc Fe ZF powder (10 μs): dominant peak at 27.3 MHz -> ~0.73 μs.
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
        fe,
        fe_model,
        [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)],
        options=MagneticFieldOptions(find_equivalent_sites=False),
    )
    fe_sim = simulate_polarisation(
        PolarisationSettings(end_time_us=10.0, polycrystalline=True, include_nuclear_fields=False),
        fe_fields,
        lattice_vectors=fe.lattice_vectors,
    )
    fe_limit = recommended_initial_time_limit_us(fe_sim)
    assert fe_limit is not None
    assert fe_limit == pytest.approx(0.733, abs=0.05)

    # 3. TF 100 mT (~13.55 MHz -> ~1.48 μs) vs TF 10 mT (~1.355 MHz -> 14.8 μs >= 8 μs -> None).
    zero_field_site = _field(ZERO)
    tf100_settings = PolarisationSettings(
        geometry="transverse",
        applied_field_mT=100.0,
        polycrystalline=False,
        include_nuclear_fields=False,
        end_time_us=10.0,
    )
    tf100_sim = simulate_polarisation(
        tf100_settings,
        [zero_field_site],
        lattice_vectors=cubic,
    )
    tf10_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="transverse",
            applied_field_mT=10.0,
            polycrystalline=False,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        [zero_field_site],
        lattice_vectors=cubic,
    )
    tf100_zoom = recommended_initial_time_limit_us(tf100_sim)
    assert tf100_zoom == pytest.approx(1.476, abs=0.05)
    assert recommended_initial_time_limit_us(tf10_sim) is None

    # 4. Static Cu Kubo-Toyabe -> None.
    cu = fcc_cu_host()
    t_cu = calculate_nuclear_width_tensors(cu, (0.5, 0.5, 0.5))
    cu_sim = simulate_polarisation(
        PolarisationSettings(end_time_us=10.0, polycrystalline=True, include_nuclear_fields=True),
        [_field(ZERO, position=(0.5, 0.5, 0.5))],
        lattice_vectors=cu.lattice_vectors,
        nuclear_width_tensors=[t_cu],
    )
    assert recommended_initial_time_limit_us(cu_sim) is None

    # 5. Pure exponential relaxation (zero field + lambda_z) -> None.
    exp_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=False,
            include_nuclear_fields=False,
            dynamics_model="phenomenological",
            lambda_z_per_us=1.0,
            end_time_us=10.0,
        ),
        [zero_field_site],
        lattice_vectors=cubic,
    )
    assert recommended_initial_time_limit_us(exp_sim) is None

    # 6. Flat trace (zero field, static) -> None.
    flat_sim = simulate_polarisation(
        PolarisationSettings(
            geometry="zero_field",
            polycrystalline=False,
            include_nuclear_fields=False,
            end_time_us=10.0,
        ),
        [zero_field_site],
        lattice_vectors=cubic,
    )
    assert recommended_initial_time_limit_us(flat_sim) is None

    # 7. Legacy oscillatory trace replayed with short Gaussian apodisation still zooms onto ~20 periods.
    from mufinder.science.polarisation_simulation import PolarisationSimulation

    apod_payload = {
        **tf100_sim.to_json(),
        "static": {
            **tf100_sim.static.to_json(),
            "parameters": {
                **tf100_sim.static.parameters,
                "apodisation_sigma_us": 0.15,
            },
        },
    }
    apod_sim = PolarisationSimulation.from_json(apod_payload, tf100_settings)
    assert apod_sim.apodisation_sigma_us == pytest.approx(0.15)
    apod_zoom = recommended_initial_time_limit_us(apod_sim)
    assert apod_zoom is not None
    assert apod_zoom == pytest.approx(tf100_zoom, rel=1e-6)


def test_polarisation_export_table_records_auto_numerics_and_legacy_replay_notes(document) -> None:
    from mufinder.science.polarisation_simulation import PolarisationSimulation
    from mufinder.services.polarisation_simulations import PolarisationSimulationRecord

    # 1. Powder LF simulation records auto time_points, converged sphere_points, padding=4, etc.
    lf_rec = run_polarisation_simulation(
        document,
        title="LF auto",
        settings=PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=50.0,
            polycrystalline=True,
            include_nuclear_fields=False,
            end_time_us=4.0,
        ),
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    exported = polarisation_export_table(lf_rec)
    assert f"time_points: {DEFAULT_TIME_POINTS}" in exported.notes
    assert f"sphere_points: {lf_rec.simulation.sphere_points}" in exported.notes
    assert "dynamics_method: exact" in exported.notes
    assert "subtract_baseline: True" in exported.notes
    assert "padding_factor: 4" in exported.notes
    assert "geometry: longitudinal" in exported.notes
    assert "applied_field_mT: 50.0" in exported.notes

    # 2. ZF simulation records sphere_points: not used.
    zf_rec = run_polarisation_simulation(
        document,
        title="ZF auto",
        settings=SETTINGS,
        sources=[SimulationSource(MAGNETIC_FIELD_PAGE_OWNER, "", "")],
    )
    zf_export = polarisation_export_table(zf_rec)
    assert "sphere_points: not used" in zf_export.notes

    # 3. Legacy replayed simulation with custom apodisation/padding records its historical values.
    legacy_payload = {
        **zf_rec.simulation.to_json(),
        "static": {
            **zf_rec.simulation.static.to_json(),
            "parameters": {
                k: v
                for k, v in zf_rec.simulation.static.parameters.items()
                if k
                not in {
                    "subtract_baseline",
                    "apodisation_sigma_us",
                    "apodisation_lambda_us",
                    "padding_factor",
                }
            },
        },
        "settings": {
            "subtract_baseline": False,
            "apodisation_sigma_us": 5.0,
            "padding_factor": 2,
        },
    }
    legacy_sim = PolarisationSimulation.from_json(legacy_payload, zf_rec.settings)
    legacy_rec = PolarisationSimulationRecord(
        simulation_id=zf_rec.simulation_id,
        title="Legacy replay",
        settings=zf_rec.settings,
        sources=zf_rec.sources,
        simulation=legacy_sim,
    )
    legacy_export = polarisation_export_table(legacy_rec)
    assert "subtract_baseline: False" in legacy_export.notes
    assert "padding_factor: 2" in legacy_export.notes
    assert "apodisation_sigma_us: 5.0" in legacy_export.notes


def test_field_sources_keeps_compact_distributions_compact_without_decoding_samples(
    tmp_path: Path, monkeypatch
) -> None:
    from mufinder.domain.models import Structure
    from mufinder.science import magnetic_fields as mf_mod
    from mufinder.science.magnetic_fields import (
        FieldHarmonicDecomposition,
        MagneticFieldDistributionResult,
    )
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component

    service = ProjectService()
    doc = service.create_project(tmp_path / "compact_dist.mufinder", "CompactDist")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    mag = create_magnetic_structure(
        doc,
        name="FM",
        host_structure_id=host.id,
        model=MagneticStructureModel(components=(z_moment_component("c", "Fe1", 0),)),
    )

    # 1. Compact harmonic distribution with histogram metadata.
    row_harm = add_manual_row(
        doc, (0.25, 0.25, 0.25), label="Harmonic dist", magnetic_structure_id=mag.id
    )
    harmonics = FieldHarmonicDecomposition(
        offset_T=(0.0, 0.0, 0.0),
        continuous_cos_T=np.asarray([[0.2, 0.0, 0.0]]),
        continuous_sin_T=np.asarray([[0.0, 0.2, 0.0]]),
        listed_cos_T=np.zeros((0, 3)),
        listed_sin_T=np.zeros((0, 3)),
    )
    harm_result = MagneticFieldDistributionResult(
        site_label="s_harm",
        muon_position=(0.25, 0.25, 0.25),
        fields_T=np.tile(np.asarray([[0.2, 0.0, 0.0]]), (16, 1)),
        histogram_centres_T=np.asarray([0.15, 0.25]),
        histogram_counts=np.asarray([8.0, 8.0]),
        calculation_parameters={
            "phase_sampling": "grid",
            "resolved_phase_sampling": "grid",
            "phase_sampling_seed": 1,
            "phase_sample_count": 16,
            "phase_basis_rlu": [[0.1, 0.0, 0.0]],
            "component_phase_coefficients": [[1.0]],
            "listed_phase_q_rlu": [],
        },
        fields_T_harmonics=harmonics,
        total_rms_T=0.2,
    )
    store_row_field_result(doc, row_harm.id, kind="distribution", results=[harm_result.to_json()])

    # 2. Compact factorised distribution with only total_rms_T (no histogram arrays).
    row_fac = add_manual_row(
        doc, (0.5, 0.0, 0.0), label="Factorised dist", magnetic_structure_id=mag.id
    )
    fac_payload = {
        "site_label": "s_fac",
        "muon_position": [0.5, 0.0, 0.0],
        "fields_T_factors": {
            "continuous_T": [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
            "listed_T": [[0.0, 0.0, 0.0]],
        },
        "total_rms_T": 0.1581,
    }
    store_row_field_result(doc, row_fac.id, kind="distribution", results=[fac_payload])

    # 3. Compact factorised distribution with malformed histogram falls back cleanly to RMS.
    row_bad_hist = add_manual_row(
        doc, (0.5, 0.5, 0.0), label="Malformed hist dist", magnetic_structure_id=mag.id
    )
    bad_hist_payload = {
        "site_label": "s_bad",
        "muon_position": [0.5, 0.5, 0.0],
        "fields_T_factors": {
            "continuous_T": [[0.2, 0.0, 0.0]],
            "listed_T": [[0.0, 0.0, 0.0]],
        },
        "histogram_centres_T": [0.1, 0.2],
        "histogram_counts": ["bad", "entry"],
        "total_rms_T": 0.22,
    }
    store_row_field_result(doc, row_bad_hist.id, kind="distribution", results=[bad_hist_payload])

    decode_calls = 0

    def _forbid_decode(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        raise AssertionError("distribution_fields_from_json must not run during field_sources()")

    monkeypatch.setattr(mf_mod, "distribution_fields_from_json", _forbid_decode)

    sources = field_sources(doc)
    by_title = {source.title: source for source in sources}
    assert decode_calls == 0
    # Compact harmonic distribution uses outer occupied bin edges ([0.10, 0.30]) and approximate marker.
    assert by_title["Harmonic dist"].field_summary == "~0.2000 (0.100–0.300)"
    # Compact distributions without valid histograms keep RMS distinct from mean(|B|).
    assert by_title["Factorised dist"].field_summary == "RMS 0.1581 T"
    assert by_title["Malformed hist dist"].field_summary == "RMS 0.2200 T"


def test_polarisation_simulations_skips_inactive_host_decoding(tmp_path: Path, monkeypatch) -> None:
    from mufinder.domain.models import Structure
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services import polarisation_simulations as ps_service
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        magnetic_field_row_owner,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component

    service = ProjectService()
    doc = service.create_project(tmp_path / "skip_decode.mufinder", "SkipDecode")
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host_a)
    mag_a = create_magnetic_structure(
        doc,
        name="FM A",
        host_structure_id=host_a.id,
        model=MagneticStructureModel(components=(z_moment_component("ca", "Fe1", 0),)),
    )
    row_a = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Site A",
        host_structure_id=host_a.id,
        magnetic_structure_id=mag_a.id,
    )
    store_row_field_result(
        doc, row_a.id, kind="commensurate", results=[_field((0.0, 0.0, 0.1)).to_json()]
    )
    sim_a = run_polarisation_simulation(
        doc,
        title="Sim A",
        settings=SETTINGS,
        sources=[SimulationSource(magnetic_field_row_owner(row_a.id), "", "Site A")],
    )
    store_polarisation_simulation(doc, sim_a)

    service.add_structure(doc, host_b)
    doc.project.host_structure_id = host_b.id
    mag_b = create_magnetic_structure(
        doc,
        name="FM B",
        host_structure_id=host_b.id,
        model=MagneticStructureModel(components=(z_moment_component("cb", "Fe1", 0),)),
    )
    row_b = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Site B",
        host_structure_id=host_b.id,
        magnetic_structure_id=mag_b.id,
    )
    store_row_field_result(
        doc, row_b.id, kind="commensurate", results=[_field((0.0, 0.0, 0.2)).to_json()]
    )
    sim_b = run_polarisation_simulation(
        doc,
        title="Sim B",
        settings=SETTINGS,
        sources=[SimulationSource(magnetic_field_row_owner(row_b.id), "", "Site B")],
    )
    store_polarisation_simulation(doc, sim_b)

    decoded_titles: list[str] = []
    real_from_json = ps_service.PolarisationSimulation.from_json

    def _spy(payload, settings):
        decoded_titles.append(str(payload.get("title", "")))
        return real_from_json(payload, settings)

    monkeypatch.setattr(ps_service.PolarisationSimulation, "from_json", staticmethod(_spy))

    # Active host is Host B -> only Sim B should be decoded; Sim A must be skipped before decode.
    active_b = polarisation_simulations(doc)
    assert [r.title for r in active_b] == ["Sim B"]
    assert decoded_titles == ["Sim B"]

    decoded_titles.clear()
    active_a = polarisation_simulations(doc, host_structure_id=host_a.id)
    assert [r.title for r in active_a] == ["Sim A"]
    assert decoded_titles == ["Sim A"]


def test_partially_identifiable_legacy_sources_stay_unscoped_across_hosts(tmp_path: Path) -> None:
    from mufinder.domain.models import Structure
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        magnetic_field_row_owner,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import z_moment_component

    service = ProjectService()
    doc = service.create_project(tmp_path / "partial_legacy.mufinder", "PartialLegacy")
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host_a)
    mag_a = create_magnetic_structure(
        doc,
        name="FM A",
        host_structure_id=host_a.id,
        model=MagneticStructureModel(components=(z_moment_component("ca", "Fe1", 0),)),
    )
    row_a = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Site A",
        host_structure_id=host_a.id,
        magnetic_structure_id=mag_a.id,
    )
    store_row_field_result(
        doc, row_a.id, kind="commensurate", results=[_field((0.0, 0.0, 0.1)).to_json()]
    )

    # Legacy record without host_structure_id mixing one known Host A row + one removed/unmigrated source.
    sim_a = run_polarisation_simulation(
        doc,
        title="Mixed legacy",
        settings=SETTINGS,
        sources=[SimulationSource(magnetic_field_row_owner(row_a.id), "", "Site A")],
    )
    stored = store_polarisation_simulation(doc, sim_a)
    stored.data.pop("host_structure_id", None)
    stored.data["sources"] = [
        {
            "owner": magnetic_field_row_owner(row_a.id),
            "record_id": "",
            "title": "Site A",
            "weight": 1.0,
        },
        {
            "owner": "legacy-unmigrated-workspace",
            "record_id": "",
            "title": "Removed",
            "weight": 1.0,
        },
    ]
    service.add_structure(doc, host_b)

    # Must remain unscoped (host_structure_id is None) and visible on both hosts.
    summaries_a = polarisation_simulation_summaries(doc, host_structure_id=host_a.id)
    summaries_b = polarisation_simulation_summaries(doc, host_structure_id=host_b.id)
    assert [s.title for s in summaries_a] == ["Mixed legacy"]
    assert [s.title for s in summaries_b] == ["Mixed legacy"]
    assert summaries_a[0].host_structure_id is None
    assert summaries_b[0].host_structure_id is None

    # Re-storing a loaded unscoped legacy simulation keeps it unscoped (does not stamp active host).
    doc.project.host_structure_id = host_b.id
    loaded_legacy = polarisation_simulation(doc, sim_a.simulation_id)
    assert loaded_legacy is not None and loaded_legacy.host_structure_id is None
    re_stored = store_polarisation_simulation(doc, loaded_legacy)
    assert "host_structure_id" not in re_stored.data
    assert [
        s.title for s in polarisation_simulation_summaries(doc, host_structure_id=host_a.id)
    ] == ["Mixed legacy"]
    assert [
        s.title for s in polarisation_simulation_summaries(doc, host_structure_id=host_b.id)
    ] == ["Mixed legacy"]


def test_polarisation_export_table_disambiguates_colliding_site_labels() -> None:
    from mufinder.science.magnetic_fields import MagneticFieldResult
    from mufinder.science.polarisation_simulation import simulate_polarisation
    from mufinder.services.polarisation_simulations import PolarisationSimulationRecord

    sites = [
        MagneticFieldResult(label, (0.25, 0.25, 0.25), (0.0, 0.0, 0.05 * idx), ZERO, ZERO, ZERO)
        for idx, label in enumerate(["site 1", "site-1", "?", "site_1"], start=1)
    ]
    settings = PolarisationSettings(end_time_us=1.0, include_nuclear_fields=False)
    sim = simulate_polarisation(settings, sites, lattice_vectors=np.eye(3) * 4.0)
    record = PolarisationSimulationRecord(
        simulation_id="collide",
        title="Colliding labels",
        settings=settings,
        sources=(),
        simulation=sim,
    )
    exported = polarisation_export_table(record)
    site_columns = [
        column.name
        for column in exported.sections[0].columns
        if column.name.startswith("P_") and column.name != "P_average"
    ]
    assert site_columns == ["P_site_1", "P_site_1_2", "P_site3", "P_site_1_3"]


def test_flatten_weighted_field_results_and_sources_grain_isotropy_warning() -> None:
    from mufinder.science.magnetic_fields import MagneticFieldResult
    from mufinder.science.polarisation_simulation import GRAIN_ISOTROPY_WARNING
    from mufinder.services.polarisation_simulations import (
        flatten_weighted_field_results,
        sources_grain_isotropy_warning,
    )

    single = MagneticFieldResult("s1", (0.25, 0.25, 0.25), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO)
    triple = MagneticFieldResult(
        "s3", (0.5, 0.5, 0.5), (0.0, 0.0, 0.1), ZERO, ZERO, ZERO, multiplicity=3
    )
    flat_results, flat_weights = flatten_weighted_field_results([(2.0, [single, triple])])
    assert flat_results == [single, triple]
    assert flat_weights == pytest.approx([0.5, 1.5])

    with pytest.raises(PolarisationError, match="≥ 0"):
        flatten_weighted_field_results([(-1.0, [single])])
    with pytest.raises(PolarisationError, match="positive weight"):
        flatten_weighted_field_results([(0.0, [single])])

    assert sources_grain_isotropy_warning([(1.0, [single])]) == GRAIN_ISOTROPY_WARNING
