"""Shared hyperfine hand-off fixtures for controller and main-window tests."""

from __future__ import annotations

from pathlib import Path

from mufinder.castep_io.magres import hyperfine_tensor_for_species, parse_magres_hyperfine
from mufinder.domain.models import Result, Structure
from mufinder.services.hyperfine_results import contact_shell_inputs, hyperfine_result_payload
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE

HYPERFINE_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "hyperfine"


def add_hyperfine_handoff_result(
    document,
    relaxation_job_id: str,
    *,
    with_shell: bool = True,
    tied: bool = False,
) -> Result:
    """Store and return a synthetic hyperfine ``Result`` for Magnetic Fields hand-off tests.

    ``tied=True`` places the muon halfway between two Fe atoms with distinct
    Mulliken moments so a 1-neighbour contact shell splits a tie.
    """

    relaxed = Structure(
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe", "Fe", "H:mu"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0] if tied else [0.1, 0.0, 0.0],
            [0.25, 0.0, 0.0] if tied else [0.25, 0.25, 0.25],
        ],
    )
    tensor = hyperfine_tensor_for_species(
        parse_magres_hyperfine(HYPERFINE_FIXTURES / "fe_tetrahedral_muon.magres"), "H:mu"
    )
    shell = contact_shell_inputs(relaxed, (2.2, 2.0, 0.0)) if with_shell else None
    result = Result(
        result_type=HYPERFINE_CALC_TYPE,
        data=hyperfine_result_payload(
            tensor,
            pseudo_spin_density_angstrom3=None,
            shell=shell,
            source={
                "source_site_id": None,
                "source_relaxation_job_id": relaxation_job_id,
                "relaxed_structure_id": str(relaxed.id),
                "charge_state": "positive_muon",
            },
        ),
    )
    document.results[result.id] = result
    return result


def hyperfine_selected_site(relaxation_job_id: str) -> dict[str, object]:
    """Return a Magnetic Fields ``selected_muon_site`` dict linked to ``relaxation_job_id``."""

    return {
        "source": "relaxation_clustering",
        "label": "Analysis cluster 1",
        "fractional_position": [0.25, 0.25, 0.25],
        "properties": {"cluster": {"representative_job_id": relaxation_job_id}},
    }
