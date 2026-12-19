"""Tests for convergence workflow expansion."""

from __future__ import annotations

import pytest

from mufinder.castep_io.types import KPoint, KeywordAssignment, ValueWithUnit
from mufinder.domain.models import Structure
from mufinder.workflow.bridge import structure_to_spec
from mufinder.workflow.convergence import expand_convergence_sweep_jobs
from mufinder.workflow.types import CellTemplate, InputTemplate, ParamTemplate


def _base_structure_spec() -> object:
    structure = Structure(
        label="Si",
        lattice_vectors=[[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    return structure_to_spec(structure)


def _workflow_defaults() -> InputTemplate:
    return InputTemplate(
        param=ParamTemplate(
            keywords=(
                KeywordAssignment("task", "SINGLEPOINT"),
                KeywordAssignment("xc_functional", "PBE"),
            )
        )
    )


def _find_value(keywords: tuple[KeywordAssignment, ...], name: str) -> object:
    for item in keywords:
        if item.name == name:
            return item.value
    raise AssertionError(f"Keyword {name} missing")


def test_expand_convergence_sweep_jobs_expands_cutoff_sweep() -> None:
    jobs = expand_convergence_sweep_jobs(
        structure=_base_structure_spec(),
        sweep_parameter="cut_off_energy",
        sweep_values=[300.0, 360.0],
        name_prefix="conv",
        workflow_defaults=_workflow_defaults(),
    )

    assert [job.name for job in jobs] == ["conv_ecut_300", "conv_ecut_360"]
    assert len(jobs) == 2

    first_cutoff = _find_value(jobs[0].param_file.keywords, "cut_off_energy")
    assert isinstance(first_cutoff, ValueWithUnit)
    assert first_cutoff.value == 300.0


def test_expand_convergence_sweep_jobs_rejects_empty_sweep() -> None:
    try:
        expand_convergence_sweep_jobs(
            structure=_base_structure_spec(),
            sweep_parameter="cut_off_energy",
            sweep_values=[],
        )
    except ValueError as exc:
        assert str(exc) == "At least one convergence sweep value must be configured."
    else:
        raise AssertionError("Expected ValueError for empty sweep")


@pytest.mark.parametrize(
    ("sweep_parameter", "sweep_values", "user_overrides", "match"),
    [
        pytest.param(
            "cut_off_energy",
            [300.0, 360.0],
            InputTemplate(
                param=ParamTemplate(keywords=(KeywordAssignment("basis_precision", "FINE"),))
            ),
            "basis_precision conflicts with cut_off_energy",
            id="cutoff_sweep_rejects_basis_precision",
        ),
        pytest.param(
            "cut_off_energy",
            [300.0, 360.0],
            InputTemplate(
                param=ParamTemplate(
                    keywords=(KeywordAssignment("cut_off_energy", ValueWithUnit(500.0, "eV")),)
                )
            ),
            "cut_off_energy is controlled by the sweep list",
            id="cutoff_sweep_rejects_cut_off_energy",
        ),
        pytest.param(
            "kpoint_mp_grid",
            [(2, 2, 2), (4, 4, 4)],
            InputTemplate(cell=CellTemplate(kpoint_mp_spacing=ValueWithUnit(0.05, "1/ang"))),
            "kpoint_mp_spacing conflicts with kpoint_mp_grid",
            id="kpoint_sweep_rejects_spacing",
        ),
        pytest.param(
            "kpoint_mp_grid",
            [(2, 2, 2), (4, 4, 4)],
            InputTemplate(cell=CellTemplate(kpoints_list=(KPoint((0.0, 0.0, 0.0), 1.0),))),
            "kpoints_list conflicts with kpoint_mp_grid",
            id="kpoint_sweep_rejects_kpoints_list",
        ),
        pytest.param(
            "kpoint_mp_grid",
            [(2, 2, 2), (4, 4, 4)],
            InputTemplate(cell=CellTemplate(kpoint_mp_grid=(3, 3, 3))),
            "kpoint_mp_grid is controlled by the sweep list",
            id="kpoint_sweep_rejects_kpoint_mp_grid",
        ),
    ],
)
def test_expand_convergence_sweep_jobs_rejects_conflicting_user_overrides(
    sweep_parameter: str,
    sweep_values: list[float] | list[tuple[int, int, int]],
    user_overrides: InputTemplate,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        expand_convergence_sweep_jobs(
            structure=_base_structure_spec(),
            sweep_parameter=sweep_parameter,
            sweep_values=sweep_values,
            workflow_defaults=_workflow_defaults(),
            user_overrides=user_overrides,
        )
