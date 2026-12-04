"""Tests for the workflow expansion contract documentation module."""

from __future__ import annotations

from mufinder.workflow import (
    expand_convergence_sweep_jobs,
    expand_muon_site_jobs,
    expand_nudged_elastic_band_jobs,
    expand_relaxation_jobs,
)
from mufinder.workflow import base


def test_base_documents_function_expansion_contract() -> None:
    # base.py is documentation only: the former Workflow Protocol was retired.
    assert not hasattr(base, "Workflow")
    assert "expand_" in base.__doc__
    assert "MERGE_PRECEDENCE_ORDER" in base.__doc__


def test_expand_functions_are_public_and_callable() -> None:
    for expand in (
        expand_convergence_sweep_jobs,
        expand_muon_site_jobs,
        expand_nudged_elastic_band_jobs,
        expand_relaxation_jobs,
    ):
        assert callable(expand)


def test_workflow_modules_reexport_domain_calc_type_constants() -> None:
    from mufinder.domain.workflows import (
        HYPERFINE_CALC_TYPE,
        HYPERFINE_SET_CALC_TYPE,
        MUON_RELAXATION_DEFINITION_CALC_TYPE,
        NUDGED_ELASTIC_BAND_CALC_TYPE,
        NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        QUANTUM_PHONON_CALC_TYPE,
        QUANTUM_PHONON_SET_CALC_TYPE,
        QUANTUM_SINGLEPOINT_CALC_TYPE,
        TRANSITION_STATE_SEARCH_CALC_TYPE,
        TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
    )
    from mufinder.workflow import (
        NUDGED_ELASTIC_BAND_CALC_TYPE as INIT_NEB_CALC_TYPE,
        NUDGED_ELASTIC_BAND_SET_CALC_TYPE as INIT_NEB_SET_CALC_TYPE,
        TRANSITION_STATE_SEARCH_CALC_TYPE as INIT_TS_CALC_TYPE,
        TRANSITION_STATE_SEARCH_SET_CALC_TYPE as INIT_TS_SET_CALC_TYPE,
    )
    from mufinder.workflow import energy_barriers, hyperfine, muon_site, quantum

    assert muon_site.MUON_RELAXATION_DEFINITION_CALC_TYPE == MUON_RELAXATION_DEFINITION_CALC_TYPE
    assert quantum.QUANTUM_SINGLEPOINT_CALC_TYPE == QUANTUM_SINGLEPOINT_CALC_TYPE
    assert quantum.QUANTUM_PHONON_CALC_TYPE == QUANTUM_PHONON_CALC_TYPE
    assert quantum.QUANTUM_PHONON_SET_CALC_TYPE == QUANTUM_PHONON_SET_CALC_TYPE
    assert hyperfine.HYPERFINE_CALC_TYPE == HYPERFINE_CALC_TYPE
    assert hyperfine.HYPERFINE_SET_CALC_TYPE == HYPERFINE_SET_CALC_TYPE
    assert energy_barriers.TRANSITION_STATE_SEARCH_CALC_TYPE == TRANSITION_STATE_SEARCH_CALC_TYPE
    assert (
        energy_barriers.TRANSITION_STATE_SEARCH_SET_CALC_TYPE
        == TRANSITION_STATE_SEARCH_SET_CALC_TYPE
    )
    assert energy_barriers.NUDGED_ELASTIC_BAND_CALC_TYPE == NUDGED_ELASTIC_BAND_CALC_TYPE
    assert energy_barriers.NUDGED_ELASTIC_BAND_SET_CALC_TYPE == NUDGED_ELASTIC_BAND_SET_CALC_TYPE
    assert INIT_TS_CALC_TYPE == TRANSITION_STATE_SEARCH_CALC_TYPE
    assert INIT_TS_SET_CALC_TYPE == TRANSITION_STATE_SEARCH_SET_CALC_TYPE
    assert INIT_NEB_CALC_TYPE == NUDGED_ELASTIC_BAND_CALC_TYPE
    assert INIT_NEB_SET_CALC_TYPE == NUDGED_ELASTIC_BAND_SET_CALC_TYPE
