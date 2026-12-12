"""Tests for the static workflow-stage and calc_type metadata registry."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import (
    BASE_JOB_OUTPUT_SUFFIXES,
    CALC_TYPE_SPECS,
    CONFIGURE_ACTIONS,
    CONVERGENCE_CUTOFF_CALC_TYPE,
    CONVERGENCE_KPOINT_CALC_TYPE,
    DEFINITION_JOB_MAPPINGS,
    ENCODED_ROW_KEY_STAGES,
    HYPERFINE_CALC_TYPE,
    HYPERFINE_SET_CALC_TYPE,
    JOB_IDS_BY_CUTOFF,
    JOB_IDS_BY_GRID,
    JOB_IDS_BY_LABEL,
    LABELLED_ROW_STAGES,
    MUON_RELAXATION_DEFINITION_CALC_TYPE,
    MUONIUM_RELAXATION_CALC_TYPE,
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
    POSITIVE_MUON_RELAXATION_CALC_TYPE,
    PRISTINE_RELAXATION_CALC_TYPE,
    QUANTUM_PHONON_CALC_TYPE,
    QUANTUM_PHONON_JOB_MAPPING,
    QUANTUM_PHONON_SET_CALC_TYPE,
    QUANTUM_SINGLEPOINT_CALC_TYPE,
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
    ROW_JOB_MAPPING_KEYS,
    STAGE_SPECS,
    STANDARD_JOB_OUTPUT_SUFFIXES,
    SWEEP_JOB_MAPPING_KEYS,
    TRANSITION_STATE_SEARCH_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    UEP_SOURCE_CALC_TYPE,
    calc_type_spec,
    is_known_definition_calc_type,
    stage_page_name,
    stage_spec,
    stage_spec_for_route,
)


def test_stage_registry_covers_every_workflow_stage_and_route_lookup() -> None:
    assert set(STAGE_SPECS) == set(WorkflowStage)
    for stage in WorkflowStage:
        spec = stage_spec(stage)
        assert spec.stage == stage
        assert stage_spec_for_route(spec.route_key) is spec
    assert stage_spec_for_route("nonexistent_route") is None


def test_stage_page_name_with_and_without_its_section() -> None:
    assert (
        stage_page_name(WorkflowStage.CONVERGENCE_CUTOFF) == "Convergence Testing > Cutoff Energy"
    )
    assert stage_page_name(WorkflowStage.MUON_RELAXATION) == "Muon Sites > Relaxations"
    assert stage_page_name(WorkflowStage.CONVERGENCE_CUTOFF, with_section=False) == "Cutoff Energy"
    assert stage_page_name(WorkflowStage.MUON_RELAXATION, with_section=False) == "Relaxations"
    for stage, spec in STAGE_SPECS.items():
        assert stage_page_name(stage, with_section=False) == spec.title
        if spec.section is None:
            assert stage_page_name(stage) == spec.title
    short_names = [stage_page_name(stage, with_section=False) for stage in STAGE_SPECS]
    assert len(set(short_names)) == len(short_names)


def test_registries_and_specs_are_immutable() -> None:
    with pytest.raises(TypeError):
        STAGE_SPECS[WorkflowStage.UEP] = stage_spec(WorkflowStage.UEP)  # type: ignore[index]
    with pytest.raises(TypeError):
        CALC_TYPE_SPECS["custom"] = CALC_TYPE_SPECS[UEP_SOURCE_CALC_TYPE]  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        stage_spec(WorkflowStage.UEP).route_key = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        CALC_TYPE_SPECS[UEP_SOURCE_CALC_TYPE].retrieve_den_fmt = False  # type: ignore[misc]


def test_calc_type_lookup_and_definition_calc_types() -> None:
    expected_calc_types = {
        CONVERGENCE_CUTOFF_CALC_TYPE,
        CONVERGENCE_KPOINT_CALC_TYPE,
        PRISTINE_RELAXATION_CALC_TYPE,
        UEP_SOURCE_CALC_TYPE,
        POSITIVE_MUON_RELAXATION_CALC_TYPE,
        MUONIUM_RELAXATION_CALC_TYPE,
        HYPERFINE_CALC_TYPE,
        QUANTUM_PHONON_CALC_TYPE,
        QUANTUM_SINGLEPOINT_CALC_TYPE,
        NUDGED_ELASTIC_BAND_CALC_TYPE,
        TRANSITION_STATE_SEARCH_CALC_TYPE,
    }
    assert set(CALC_TYPE_SPECS) == expected_calc_types
    assert calc_type_spec("unknown_calc_type") is None

    assert CALC_TYPE_SPECS[QUANTUM_SINGLEPOINT_CALC_TYPE].legacy is True
    assert CALC_TYPE_SPECS[TRANSITION_STATE_SEARCH_CALC_TYPE].legacy is True
    assert CALC_TYPE_SPECS[QUANTUM_PHONON_CALC_TYPE].legacy is False
    assert CALC_TYPE_SPECS[NUDGED_ELASTIC_BAND_CALC_TYPE].legacy is False

    assert POSITIVE_MUON_RELAXATION_CALC_TYPE == MUON_RELAXATION_CALC_TYPES["positive_muon"]
    assert MUONIUM_RELAXATION_CALC_TYPE == MUON_RELAXATION_CALC_TYPES["muonium"]

    for def_calc_type in (
        CONVERGENCE_CUTOFF_CALC_TYPE,
        CONVERGENCE_KPOINT_CALC_TYPE,
        PRISTINE_RELAXATION_CALC_TYPE,
        UEP_SOURCE_CALC_TYPE,
        MUON_RELAXATION_DEFINITION_CALC_TYPE,
        HYPERFINE_SET_CALC_TYPE,
        QUANTUM_PHONON_SET_CALC_TYPE,
        NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    ):
        assert is_known_definition_calc_type(def_calc_type)
    assert not is_known_definition_calc_type("castep_unknown")
    assert stage_spec(WorkflowStage.ENERGY_BARRIERS).all_definition_calc_types == (
        NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    )
    assert stage_spec(WorkflowStage.MUON_GENERATION).all_definition_calc_types == ()


def test_mapping_keys_row_stages_and_configure_actions() -> None:
    assert SWEEP_JOB_MAPPING_KEYS == (JOB_IDS_BY_CUTOFF, JOB_IDS_BY_GRID)
    assert ROW_JOB_MAPPING_KEYS == (QUANTUM_PHONON_JOB_MAPPING, JOB_IDS_BY_LABEL)
    assert DEFINITION_JOB_MAPPINGS == (
        JOB_IDS_BY_CUTOFF,
        JOB_IDS_BY_GRID,
        JOB_IDS_BY_LABEL,
        QUANTUM_SINGLEPOINT_JOB_MAPPING,
        QUANTUM_PHONON_JOB_MAPPING,
    )
    assert stage_spec(WorkflowStage.QUANTUM_CORRECTIONS).all_job_mapping_keys == (
        QUANTUM_SINGLEPOINT_JOB_MAPPING,
        QUANTUM_PHONON_JOB_MAPPING,
        JOB_IDS_BY_LABEL,
    )
    assert LABELLED_ROW_STAGES == frozenset(
        {
            WorkflowStage.PRISTINE_RELAXATION,
            WorkflowStage.UEP,
            WorkflowStage.MUON_RELAXATION,
            WorkflowStage.HYPERFINE_COUPLING,
            WorkflowStage.QUANTUM_CORRECTIONS,
        }
    )
    assert ENCODED_ROW_KEY_STAGES == frozenset(
        {
            WorkflowStage.MUON_RELAXATION,
            WorkflowStage.HYPERFINE_COUPLING,
            WorkflowStage.QUANTUM_CORRECTIONS,
        }
    )
    assert CONFIGURE_ACTIONS == frozenset(
        {
            "configure_convergence_cutoff",
            "configure_convergence_kpoint",
            "configure_pristine_relaxation",
            "configure_uep",
            "configure_muon_relaxation",
            "configure_hyperfine_coupling",
            "configure_quantum_corrections",
            "configure_energy_barriers",
        }
    )


def test_standard_job_output_suffixes_preserve_order_and_cover_every_calc_type() -> None:
    assert STANDARD_JOB_OUTPUT_SUFFIXES == (
        ".cell",
        ".param",
        ".castep",
        "_farm001.castep",
        ".den_fmt",
        "-out.cell",
        ".phonon",
        ".ts",
        "_farm001.ts",
        ".magres",
    )
    assert STANDARD_JOB_OUTPUT_SUFFIXES[: len(BASE_JOB_OUTPUT_SUFFIXES)] == BASE_JOB_OUTPUT_SUFFIXES
    all_secondary = {
        suffix for spec in CALC_TYPE_SPECS.values() for suffix in spec.secondary_output_suffixes
    }
    assert all_secondary == set(STANDARD_JOB_OUTPUT_SUFFIXES) - set(BASE_JOB_OUTPUT_SUFFIXES)


def test_calc_type_retrieval_checkpoint_and_progress_flags() -> None:
    expected_retrieval: dict[str, tuple[bool, bool, bool, bool, bool]] = {
        CONVERGENCE_CUTOFF_CALC_TYPE: (False, False, False, False, False),
        CONVERGENCE_KPOINT_CALC_TYPE: (False, False, False, False, False),
        PRISTINE_RELAXATION_CALC_TYPE: (False, True, False, False, False),
        UEP_SOURCE_CALC_TYPE: (True, False, False, False, False),
        POSITIVE_MUON_RELAXATION_CALC_TYPE: (False, True, False, False, False),
        MUONIUM_RELAXATION_CALC_TYPE: (False, True, False, False, False),
        HYPERFINE_CALC_TYPE: (False, False, False, False, True),
        QUANTUM_PHONON_CALC_TYPE: (False, False, True, False, False),
        QUANTUM_SINGLEPOINT_CALC_TYPE: (False, False, False, False, False),
        NUDGED_ELASTIC_BAND_CALC_TYPE: (False, False, False, True, False),
        TRANSITION_STATE_SEARCH_CALC_TYPE: (False, False, False, True, False),
    }
    for calc_type, flags in expected_retrieval.items():
        spec = calc_type_spec(calc_type)
        assert spec is not None
        assert (
            spec.retrieve_den_fmt,
            spec.retrieve_out_cell,
            spec.retrieve_phonon,
            spec.retrieve_ts,
            spec.retrieve_magres,
        ) == flags

    resuming_calc_types = {
        calc_type for calc_type, spec in CALC_TYPE_SPECS.items() if spec.resumes_from_checkpoint
    }
    assert resuming_calc_types == {
        PRISTINE_RELAXATION_CALC_TYPE,
        POSITIVE_MUON_RELAXATION_CALC_TYPE,
        MUONIUM_RELAXATION_CALC_TYPE,
        QUANTUM_PHONON_CALC_TYPE,
    }
    geometry_stages = {
        stage for stage, spec in STAGE_SPECS.items() if spec.reports_geometry_progress
    }
    assert geometry_stages == {
        WorkflowStage.PRISTINE_RELAXATION,
        WorkflowStage.MUON_RELAXATION,
    }
