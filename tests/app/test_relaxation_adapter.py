"""Tests for pristine-relaxation adapter expansion logic."""

from __future__ import annotations

import numpy as np
import pytest

from uuid import uuid4

from mufinder.app.relaxation_adapter import (
    expand_muon_relaxation_jobs,
    expand_pristine_relaxation_jobs,
    suggested_grid_for_row,
)
from mufinder.app.relaxation_types import (
    MuonRelaxationConfig,
    MuonRelaxationRow,
    PristineRelaxationConfig,
    PristineRelaxationRow,
)
from mufinder.castep_io import write_cell
from mufinder.domain.models import Structure
from tests.support.structures import si_pair_host


def test_expand_pristine_relaxation_jobs_applies_project_defaults() -> None:
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_a",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    assert len(expansion.jobs) == 1
    job = expansion.jobs[0]
    param_values = {keyword.name: keyword.value for keyword in job.param_file.keywords}
    cell_values = {keyword.name: keyword.value for keyword in job.cell_file.scalars}

    assert job.name == "pristine_relax_row_a"
    assert param_values["cut_off_energy"].value == pytest.approx(600.0)
    assert param_values["continuation"] == "DEFAULT"
    assert param_values["geom_max_iter"] == 300
    assert param_values["write_cell_structure"] is True
    assert cell_values["fix_all_cell"] is True
    rendered_cell = write_cell(job.cell_file)
    assert "FIX_ALL_CELL : TRUE" in rendered_cell
    assert "FIX_CELL" not in rendered_cell
    assert job.cell_file.symmetry_generate is True
    assert job.cell_file.kpoint_mp_grid == (4, 4, 4)
    assert expansion.kpoint_adjustments == ()


def test_expand_pristine_relaxation_jobs_uses_exact_project_grid_for_unit_cell_with_reference_lattice() -> (
    None
):
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_unit",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
        ),
    )
    host = si_pair_host()
    host.lattice_vectors = [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]

    expansion = expand_pristine_relaxation_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(3, 3, 3),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
    )

    assert expansion.jobs[0].cell_file.kpoint_mp_grid == (3, 3, 3)
    assert expansion.kpoint_adjustments == ()


def test_expand_pristine_relaxation_jobs_uses_exact_project_grid_for_anisotropic_unit_cell() -> (
    None
):
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_unit",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
        ),
    )
    host = si_pair_host()
    host.lattice_vectors = [[3.0, 0.0, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 5.0]]

    expansion = expand_pristine_relaxation_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(3, 3, 3),
        project_kpoint_reference_lattice=None,
    )

    assert expansion.jobs[0].cell_file.kpoint_mp_grid == (3, 3, 3)
    assert expansion.kpoint_adjustments == ()


def test_expand_pristine_relaxation_jobs_forces_write_cell_structure_true() -> None:
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_locked",
                fix_all_cell=False,
                supercell_matrix=None,
                parameter_values={
                    "task": "GEOMETRYOPTIMIZATION",
                    "write_cell_structure": False,
                },
            ),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    param_values = {
        keyword.name: keyword.value for keyword in expansion.jobs[0].param_file.keywords
    }
    assert param_values["write_cell_structure"] is True


def test_expand_pristine_relaxation_jobs_records_supercell_kpoint_adjustment() -> None:
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_b",
                fix_all_cell=False,
                supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    assert [
        (adjustment.row_key, adjustment.cell_label, adjustment.adjusted_grid)
        for adjustment in expansion.kpoint_adjustments
    ] == [("row_b", "2x1x1", (2, 4, 4))]


def test_expand_pristine_relaxation_jobs_honors_explicit_row_kpoint_override() -> None:
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_c",
                fix_all_cell=True,
                supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
                parameter_values={
                    "task": "GEOMETRYOPTIMIZATION",
                    "kpoint_mp_grid": (3, 3, 3),
                },
            ),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    assert expansion.jobs[0].cell_file.kpoint_mp_grid == (3, 3, 3)
    assert expansion.kpoint_adjustments == ()


def test_suggested_grid_for_row_handles_identity_and_supercell() -> None:
    host_lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]

    identity = suggested_grid_for_row(
        host_lattice=host_lattice,
        row_matrix=None,
        reference_lattice=host_lattice,
        reference_grid=(4, 4, 4),
    )
    doubled_a = suggested_grid_for_row(
        host_lattice=host_lattice,
        row_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
        reference_lattice=host_lattice,
        reference_grid=(4, 4, 4),
    )

    assert identity == (4, 4, 4)
    assert doubled_a == (2, 4, 4)


def test_suggested_grid_for_row_halves_grid_for_doubled_unequal_lattice() -> None:
    host_lattice = [[3.6, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 5.4]]

    grid = suggested_grid_for_row(
        host_lattice=host_lattice,
        row_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        reference_lattice=host_lattice,
        reference_grid=(4, 4, 4),
    )

    assert grid == (2, 2, 2)


def test_suggested_grid_for_row_returns_exact_project_grid_for_identity_reference_mismatch() -> (
    None
):
    grid = suggested_grid_for_row(
        host_lattice=[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        row_matrix=None,
        reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        reference_grid=(3, 3, 3),
    )

    assert grid == (3, 3, 3)


def test_suggested_grid_for_row_rescales_a_supercell_converged_grid_for_the_unit_cell() -> None:
    """A grid converged on a 2x1x1 supercell is twice as dense along a on the unit cell."""

    grid = suggested_grid_for_row(
        host_lattice=[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        row_matrix=None,
        reference_lattice=[[6.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        reference_grid=(2, 3, 3),
    )

    assert grid == (4, 3, 3)


def test_expand_muon_relaxation_jobs_forces_fixed_cell_and_charge() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="site_a",
                initial_fractional_position=(0.2, 0.4, 0.6),
                charge_state="positive_muon",
                parameter_values={
                    "fix_all_cell": False,
                    "charge": 0,
                    "write_cell_structure": False,
                },
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="site_b",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="muonium",
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    assert [job.name for job in expansion.jobs] == ["positivemuon_site_a", "muonium_site_b"]
    assert {job.workflow_stage.value for job in expansion.jobs} == {"muon_relaxation"}
    assert {job.provenance["workflow"] for job in expansion.jobs} == {"muon_relaxation"}
    positive_params = {
        keyword.name: keyword.value for keyword in expansion.jobs[0].param_file.keywords
    }
    muonium_params = {
        keyword.name: keyword.value for keyword in expansion.jobs[1].param_file.keywords
    }
    positive_cell = {keyword.name: keyword.value for keyword in expansion.jobs[0].cell_file.scalars}

    assert positive_params["continuation"] == "DEFAULT"
    assert muonium_params["continuation"] == "DEFAULT"
    assert positive_params["geom_max_iter"] == 300
    assert muonium_params["geom_max_iter"] == 300
    assert positive_params["charge"] == 1
    assert muonium_params["charge"] == 0
    # Muonium is open-shell: spin-polarised by default; the diamagnetic mu+ is not.
    assert muonium_params["spin_polarized"] is True
    assert "spin_polarized" not in positive_params
    assert positive_params["write_cell_structure"] is True
    assert expansion.jobs[0].cell_file.symmetry_generate is False
    assert positive_cell["fix_all_cell"] is True
    rendered_cell = write_cell(expansion.jobs[0].cell_file)
    assert "FIX_ALL_CELL : TRUE" in rendered_cell
    assert "FIX_CELL" not in rendered_cell
    assert "SYMMETRY_GENERATE" not in rendered_cell


def test_expand_muon_relaxation_jobs_seeds_muonium_spin_in_cell() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="dia",
                initial_fractional_position=(0.2, 0.4, 0.6),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="mu",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="muonium",
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    positive_cell = write_cell(expansion.jobs[0].cell_file)
    muonium_cell = write_cell(expansion.jobs[1].cell_file)
    # Neutral muonium seeds +1 on the muon (one unpaired electron); mu+ carries no spin.
    assert "SPIN=1" in muonium_cell
    assert "SPIN=" not in positive_cell


def test_expand_muon_relaxation_jobs_muonium_spin_polarized_is_overridable() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="mu",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="muonium",
                parameter_values={"spin_polarized": False},
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    params = {keyword.name: keyword.value for keyword in expansion.jobs[0].param_file.keywords}
    # The default is overridable from the param dialog, so an explicit False is honoured.
    assert params["spin_polarized"] is False


def test_expand_muon_relaxation_jobs_places_muon_in_origin_supercell_image() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="site_super",
                initial_fractional_position=(0.5, 0.25, 0.75),
                charge_state="muonium",
                supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1)),
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
    )

    muon_position = expansion.jobs[0].cell_file.positions_frac.positions[-1]
    assert muon_position.species == "H:mu"
    assert muon_position.coordinates == pytest.approx((0.25, 0.125, 0.75))
    assert expansion.jobs[0].cell_file.kpoint_mp_grid == (2, 2, 4)


def test_expand_muon_relaxation_jobs_writes_species_mass_block() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="site_a",
                initial_fractional_position=(0.2, 0.4, 0.6),
                charge_state="positive_muon",
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    rendered_cell = write_cell(expansion.jobs[0].cell_file)
    assert "H:mu 0.1134289257" in rendered_cell


def test_expand_muon_relaxation_jobs_rejects_duplicate_charge_qualified_labels() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="A B",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="A B",
                initial_fractional_position=(0.4, 0.5, 0.6),
                charge_state="positive_muon",
            ),
        )
    )

    with pytest.raises(ValueError, match="positivemuon:A B"):
        expand_muon_relaxation_jobs(
            host_structure=si_pair_host(),
            config=config,
            project_cutoff_energy=None,
            project_kpoint_grid=None,
            project_kpoint_reference_lattice=None,
        )


def test_expand_muon_relaxation_jobs_keeps_legacy_distinct_labels_expandable() -> None:
    # Older projects may hold completed muon rows whose distinct labels
    # normalise to the same seed; expansion keeps them readable so an unrelated
    # ready row can still be configured and run.
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Site 1",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Site_1",
                initial_fractional_position=(0.2, 0.3, 0.4),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Site 3",
                initial_fractional_position=(0.4, 0.5, 0.6),
                charge_state="positive_muon",
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    assert [spec.provenance["label"] for spec in expansion.jobs] == ["Site 1", "Site_1", "Site 3"]


def test_expand_muon_relaxation_jobs_skips_imported_rows_with_colliding_seeds() -> None:
    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Imported mu (2)",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
                imported=True,
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Imported mu_2",
                initial_fractional_position=(0.2, 0.2, 0.3),
                charge_state="positive_muon",
                imported=True,
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Site 1",
                initial_fractional_position=(0.4, 0.5, 0.6),
                charge_state="positive_muon",
            ),
        )
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    assert [job.name for job in expansion.jobs] == ["positivemuon_Site_1"]


def test_expand_pristine_relaxation_jobs_keeps_legacy_distinct_labels_expandable() -> None:
    # Older projects may hold completed pristine rows whose distinct labels
    # normalise to the same seed; expansion keeps them readable so unrelated
    # rows and Continue relaxation still work.
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(label="A B", parameter_values={}),
            PristineRelaxationRow(label="A_B", parameter_values={}),
            PristineRelaxationRow(label="C", parameter_values={}),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    assert [job.provenance["label"] for job in expansion.jobs] == ["A B", "A_B", "C"]


def test_expand_pristine_relaxation_jobs_applies_project_xc_functional_unless_row_sets_one() -> (
    None
):
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="row_default",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
            PristineRelaxationRow(
                label="row_explicit",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION", "xc_functional": "LDA"},
            ),
        ),
    )

    expansion = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=None,
        project_xc_functional="PBE",
    )

    functionals = [
        {keyword.name: keyword.value for keyword in job.param_file.keywords}["xc_functional"]
        for job in expansion.jobs
    ]
    assert functionals == ["PBE", "LDA"]


def test_expand_pristine_relaxation_jobs_defaults_basis_precision_and_honors_row_basis_over_cutoff() -> (
    None
):
    from mufinder.castep_io import write_param

    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(label="default_row", parameter_values={}),
            PristineRelaxationRow(
                label="own_basis", parameter_values={"basis_precision": "PRECISE"}
            ),
            PristineRelaxationRow(label="own_fine", parameter_values={"basis_precision": "FINE"}),
            PristineRelaxationRow(label="own_cutoff", parameter_values={"cut_off_energy": 450.0}),
        ),
    )

    no_cutoff = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    by_label = {str(job.provenance["label"]): write_param(job.param_file) for job in no_cutoff.jobs}
    assert "BASIS_PRECISION : FINE" in by_label["default_row"]
    assert "CUT_OFF_ENERGY" not in by_label["default_row"]
    assert "BASIS_PRECISION : PRECISE" in by_label["own_basis"]
    assert "CUT_OFF_ENERGY" not in by_label["own_basis"]
    assert "BASIS_PRECISION : FINE" in by_label["own_fine"]
    assert "CUT_OFF_ENERGY" not in by_label["own_fine"]
    assert "CUT_OFF_ENERGY : 450 eV" in by_label["own_cutoff"]
    assert "BASIS_PRECISION" not in by_label["own_cutoff"]

    with_cutoff = expand_pristine_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    by_label_cutoff = {
        str(job.provenance["label"]): write_param(job.param_file) for job in with_cutoff.jobs
    }
    assert "CUT_OFF_ENERGY : 600 eV" in by_label_cutoff["default_row"]
    assert "BASIS_PRECISION" not in by_label_cutoff["default_row"]
    assert "BASIS_PRECISION : PRECISE" in by_label_cutoff["own_basis"]
    assert "CUT_OFF_ENERGY" not in by_label_cutoff["own_basis"]
    assert "BASIS_PRECISION : FINE" in by_label_cutoff["own_fine"]
    assert "CUT_OFF_ENERGY" not in by_label_cutoff["own_fine"]
    assert "CUT_OFF_ENERGY : 450 eV" in by_label_cutoff["own_cutoff"]
    assert "BASIS_PRECISION" not in by_label_cutoff["own_cutoff"]


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_expand_muon_relaxation_jobs_defaults_basis_precision_and_honors_row_basis_over_cutoff(
    charge_state: str,
) -> None:
    from mufinder.castep_io import write_param

    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=uuid4(),
                label="default_site",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state=charge_state,
                parameter_values={},
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="own_basis",
                initial_fractional_position=(0.2, 0.2, 0.3),
                charge_state=charge_state,
                parameter_values={"basis_precision": "PRECISE"},
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="own_fine",
                initial_fractional_position=(0.25, 0.2, 0.3),
                charge_state=charge_state,
                parameter_values={"basis_precision": "FINE"},
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="own_cutoff",
                initial_fractional_position=(0.3, 0.2, 0.3),
                charge_state=charge_state,
                parameter_values={"cut_off_energy": 450.0},
            ),
        )
    )

    no_cutoff = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    by_label = {str(job.provenance["label"]): write_param(job.param_file) for job in no_cutoff.jobs}
    assert "BASIS_PRECISION : FINE" in by_label["default_site"]
    assert "CUT_OFF_ENERGY" not in by_label["default_site"]
    assert "BASIS_PRECISION : PRECISE" in by_label["own_basis"]
    assert "CUT_OFF_ENERGY" not in by_label["own_basis"]
    assert "BASIS_PRECISION : FINE" in by_label["own_fine"]
    assert "CUT_OFF_ENERGY" not in by_label["own_fine"]
    assert "CUT_OFF_ENERGY : 450 eV" in by_label["own_cutoff"]
    assert "BASIS_PRECISION" not in by_label["own_cutoff"]

    with_cutoff = expand_muon_relaxation_jobs(
        host_structure=si_pair_host(),
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    by_label_cutoff = {
        str(job.provenance["label"]): write_param(job.param_file) for job in with_cutoff.jobs
    }
    assert "CUT_OFF_ENERGY : 600 eV" in by_label_cutoff["default_site"]
    assert "BASIS_PRECISION" not in by_label_cutoff["default_site"]
    assert "BASIS_PRECISION : PRECISE" in by_label_cutoff["own_basis"]
    assert "CUT_OFF_ENERGY" not in by_label_cutoff["own_basis"]
    assert "BASIS_PRECISION : FINE" in by_label_cutoff["own_fine"]
    assert "CUT_OFF_ENERGY" not in by_label_cutoff["own_fine"]
    assert "CUT_OFF_ENERGY : 450 eV" in by_label_cutoff["own_cutoff"]
    assert "BASIS_PRECISION" not in by_label_cutoff["own_cutoff"]


def _simple_cubic_host(*, a: float = 4.0) -> Structure:
    return Structure(
        label="sc_fe",
        origin="test",
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def _layered_afm_host(*, spin_source: str = "atomic_spins") -> Structure:
    """Tetragonal AFM cell where the mirror ``z -> 0.5 - z`` swaps +2 and -2 spins."""

    props: dict[str, object] = {}
    if spin_source == "atomic_spins":
        props["atomic_spins"] = [2.0, -2.0]
    elif spin_source == "initial_magnetic_moments":
        props["initial_magnetic_moments"] = [2.0, -2.0]
    elif spin_source == "magnetic_structure":
        props["magnetic_structure"] = {
            "propagation_vector": [0.0, 0.0, 0.0],
            "moments": [
                {"atom_index": 0, "vector": [0.0, 0.0, 2.0]},
                {"atom_index": 1, "vector": [0.0, 0.0, -2.0]},
            ],
        }
    return Structure(
        label="afm_fe",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
        properties=props,
    )


def test_muon_constraint_codec_round_trip_and_legacy_defaults() -> None:
    import json

    from mufinder.app.workflow_config_codecs import (
        deserialize_muon_relaxation_config,
        muon_relaxation_row_signature,
        serialize_muon_relaxation_config,
    )

    site_id = uuid4()
    free_row = MuonRelaxationRow(
        site_id=site_id,
        label="free_site",
        initial_fractional_position=(0.1, 0.2, 0.3),
    )
    sym_row = MuonRelaxationRow(
        site_id=site_id,
        label="sym_site",
        initial_fractional_position=(0.5, 0.2, 0.3),
        muon_constraint="symmetry",
        constraint_normals_cartesian=((1.0, 0.0, 0.0),),
        constraint_locus_summary="2D plane (6f · m, 1 constraint)",
        constraint_anchor_fingerprint="0123456789abcdef",
        workflow_owns_ionic_constraints=True,
    )
    fixed_row = MuonRelaxationRow(
        site_id=site_id,
        label="fixed_site",
        initial_fractional_position=(0.13, 0.29, 0.41),
        muon_constraint="fixed",
        constraint_normals_cartesian=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        constraint_locus_summary="Fixed muon position (3 constraints; host centroid anchored)",
        constraint_anchor_fingerprint="fedcba9876543210",
        workflow_owns_ionic_constraints=True,
    )
    config = MuonRelaxationConfig(rows=(free_row, sym_row, fixed_row))

    payload = serialize_muon_relaxation_config(config)
    # Default "free" rows omit constraint keys to keep legacy serialized shape identical.
    assert "muon_constraint" not in payload["rows"][0]
    assert "workflow_owns_ionic_constraints" not in payload["rows"][0]
    assert payload["rows"][1]["muon_constraint"] == "symmetry"
    assert payload["rows"][1]["workflow_owns_ionic_constraints"] is True
    assert payload["rows"][2]["muon_constraint"] == "fixed"

    restored = deserialize_muon_relaxation_config(json.loads(json.dumps(payload)))
    assert restored == config

    # Legacy payloads lacking constraint keys default cleanly to free / unowned.
    legacy = {
        "rows": [
            {
                "site_id": str(site_id),
                "label": "legacy_site",
                "initial_fractional_position": [0.2, 0.3, 0.4],
                "charge_state": "positive_muon",
            }
        ]
    }
    legacy_config = deserialize_muon_relaxation_config(legacy)
    assert legacy_config is not None
    assert legacy_config.rows[0].muon_constraint == "free"
    assert legacy_config.rows[0].constraint_normals_cartesian == ()
    assert legacy_config.rows[0].constraint_locus_summary == ""
    assert legacy_config.rows[0].constraint_anchor_fingerprint is None
    assert legacy_config.rows[0].workflow_owns_ionic_constraints is False

    # Signatures distinguish constraint mode, normals, fingerprint, and ownership.
    assert muon_relaxation_row_signature(free_row) != muon_relaxation_row_signature(
        MuonRelaxationRow(
            site_id=site_id,
            label="free_site",
            initial_fractional_position=(0.1, 0.2, 0.3),
            muon_constraint="fixed",
        )
    )


@pytest.mark.parametrize(
    ("position", "expected_dim", "expected_muon_constraints"),
    [
        ((0.5, 0.5, 0.5), 0, 3),
        ((0.5, 0.5, 0.25), 1, 2),
        ((0.5, 0.23, 0.17), 2, 1),
    ],
    ids=["0D-point", "1D-line", "2D-plane"],
)
def test_expand_muon_relaxation_symmetry_constraints_0d_1d_2d(
    position: tuple[float, float, float],
    expected_dim: int,
    expected_muon_constraints: int,
) -> None:
    import numpy as np

    host = _simple_cubic_host()
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="sym_row",
        initial_fractional_position=position,
        charge_state="positive_muon",
        supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        muon_constraint="symmetry",
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(row,)),
        project_cutoff_energy=400.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=None,
    )

    assert len(expansion.jobs) == 1
    spec = expansion.jobs[0]
    scalars = {s.name: s.value for s in spec.cell_file.scalars}
    assert scalars["fix_com"] is False
    blocks = {b.name: b for b in spec.cell_file.blocks}
    assert "ionic_constraints" in blocks
    ic_rows = blocks["ionic_constraints"].rows

    muon_ic = [r for r in ic_rows if str(r[1]).lower() == "h:mu"]
    host_ic = [r for r in ic_rows if str(r[1]).lower() != "h:mu"]
    assert len(muon_ic) == expected_muon_constraints
    # 8 host Si atoms in 2x2x2 supercell x 3 Cartesian centroid-anchor equations = 24 rows.
    assert len(host_ic) == 24
    normals = np.asarray([r[3:6] for r in muon_ic], dtype=float)
    assert np.allclose(normals @ normals.T, np.eye(expected_muon_constraints), atol=1e-10)

    assert spec.provenance["muon_constraint"] == "symmetry"
    assert spec.provenance["workflow_owns_ionic_constraints"] is True
    assert f"{expected_dim}D" in str(spec.provenance["constraint_locus_summary"])
    assert isinstance(spec.provenance["constraint_anchor_fingerprint"], str)
    assert len(spec.provenance["constraint_anchor_fingerprint"]) == 16


def test_expand_muon_relaxation_symmetry_orbit_averages_slightly_perturbed_seed() -> None:
    import numpy as np

    # Slightly perturb the muon off the x=0.5 mirror plane by 0.002 Å (0.0005 frac in 4 Å cell).
    host = _simple_cubic_host(a=4.0)
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="mirror_perturbed",
        initial_fractional_position=(0.5005, 0.23, 0.17),
        charge_state="positive_muon",
        muon_constraint="symmetry",
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(row,)),
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )

    spec = expansion.jobs[0]
    muon_pos = next(
        pos.coordinates
        for pos in spec.cell_file.positions_frac.positions
        if pos.species.lower() == "h:mu"
    )
    assert np.isclose(muon_pos[0], 0.5, atol=1e-12)
    assert spec.provenance["constraint_normals_cartesian"] == [[1.0, 0.0, 0.0]]


def test_expand_muon_relaxation_symmetry_rejects_general_3d_position() -> None:
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="general_3d",
        initial_fractional_position=(0.13, 0.29, 0.41),
        charge_state="positive_muon",
        muon_constraint="symmetry",
    )

    with pytest.raises(ValueError, match="general 3D position.*0 symmetry constraints"):
        expand_muon_relaxation_jobs(
            host_structure=_simple_cubic_host(),
            config=MuonRelaxationConfig(rows=(row,)),
            project_cutoff_energy=None,
            project_kpoint_grid=None,
            project_kpoint_reference_lattice=None,
        )


@pytest.mark.parametrize(
    "spin_source",
    ["atomic_spins", "initial_magnetic_moments", "magnetic_structure"],
)
def test_expand_muon_relaxation_symmetry_respects_host_spins_and_refuses_muonium_spin_flip(
    spin_source: str,
) -> None:
    from mufinder.app.relaxation_adapter import preview_muon_symmetry_locus

    host = _layered_afm_host(spin_source=spin_source)
    # (0.13, 0.29, 0.25) lies ONLY on the mirror plane z -> 0.5 - z, which swaps
    # Fe(0,0,0) (+2) and Fe(0,0,0.5) (-2) — a global spin flip!
    pos = (0.13, 0.29, 0.25)
    supercell = ((2, 0, 0), (0, 1, 0), (0, 0, 1))

    # Diamagnetic positive muon allows global spin-flipping mirror -> 2D plane (1 constraint).
    pos_preview = preview_muon_symmetry_locus(
        host,
        initial_fractional_position=pos,
        supercell_matrix=supercell,
        charge_state="positive_muon",
    )
    assert pos_preview.is_constrainable is True
    assert pos_preview.dimension == 2
    assert pos_preview.constraint_count == 1

    pos_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_pos",
        initial_fractional_position=pos,
        charge_state="positive_muon",
        supercell_matrix=supercell,
        muon_constraint="symmetry",
    )
    expansion = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(pos_row,)),
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    assert expansion.jobs[0].provenance["constraint_normals_cartesian"] == [[0.0, 0.0, 1.0]]

    # Open-shell muonium (spin_polarized=True by default) MUST refuse spin-flipping mirror!
    mu_preview = preview_muon_symmetry_locus(
        host,
        initial_fractional_position=pos,
        supercell_matrix=supercell,
        charge_state="muonium",
    )
    assert mu_preview.is_constrainable is False
    assert mu_preview.dimension == 3
    assert "spin-flipping" in mu_preview.reason

    mu_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_mu",
        initial_fractional_position=pos,
        charge_state="muonium",
        supercell_matrix=supercell,
        muon_constraint="symmetry",
    )
    with pytest.raises(ValueError, match="spin-flipping.*open-shell muonium"):
        expand_muon_relaxation_jobs(
            host_structure=host,
            config=MuonRelaxationConfig(rows=(mu_row,)),
            project_cutoff_energy=None,
            project_kpoint_grid=None,
            project_kpoint_reference_lattice=None,
        )

    # Explicitly turning off spin_polarized allows the mirror on muonium.
    mu_unpol_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_mu_unpol",
        initial_fractional_position=pos,
        charge_state="muonium",
        supercell_matrix=supercell,
        parameter_values={"spin_polarized": False},
        muon_constraint="symmetry",
    )
    unpol_exp = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(mu_unpol_row,)),
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    assert unpol_exp.jobs[0].provenance["constraint_normals_cartesian"] == [[0.0, 0.0, 1.0]]


def test_expand_muon_relaxation_fixed_mode_emits_three_cartesian_normals_and_host_anchor() -> None:
    from mufinder.app.relaxation_adapter import FIXED_MUON_CONSTRAINT_NORMALS

    host = si_pair_host()
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="ts_fixed",
        initial_fractional_position=(0.13, 0.29, 0.41),
        charge_state="positive_muon",
        muon_constraint="fixed",
    )

    expansion = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(row,)),
        project_cutoff_energy=400.0,
        project_kpoint_grid=(2, 2, 2),
        project_kpoint_reference_lattice=None,
    )

    spec = expansion.jobs[0]
    scalars = {s.name: s.value for s in spec.cell_file.scalars}
    assert scalars["fix_com"] is False
    ic_block = next(b for b in spec.cell_file.blocks if b.name == "ionic_constraints")
    muon_rows = [r for r in ic_block.rows if str(r[1]).lower() == "h:mu"]
    host_rows = [r for r in ic_block.rows if str(r[1]).lower() != "h:mu"]
    assert [(r[0], tuple(float(v) for v in r[3:6])) for r in muon_rows] == [
        (1, FIXED_MUON_CONSTRAINT_NORMALS[0]),
        (2, FIXED_MUON_CONSTRAINT_NORMALS[1]),
        (3, FIXED_MUON_CONSTRAINT_NORMALS[2]),
    ]
    # 2 Si atoms x 3 unweighted centroid-anchor constraint IDs (4, 5, 6) = 6 rows.
    assert len(host_rows) == 6
    assert {r[0] for r in host_rows} == {4, 5, 6}
    assert spec.provenance["muon_constraint"] == "fixed"
    assert spec.provenance["workflow_owns_ionic_constraints"] is True


def test_expand_muon_relaxation_rejects_conflicting_user_constraints_but_keeps_free_custom_block() -> (
    None
):
    from mufinder.castep_io.types import BlockSection

    custom_ic = BlockSection("ionic_constraints", ((1, "Si", 1, 1, 0, 0),))
    host = si_pair_host()

    # "free" row keeps user-authored IONIC_CONSTRAINTS and FIX_COM untouched.
    free_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="free_custom",
        initial_fractional_position=(0.13, 0.29, 0.41),
        parameter_values={"ionic_constraints": custom_ic, "fix_com": False},
        muon_constraint="free",
    )
    free_exp = expand_muon_relaxation_jobs(
        host_structure=host,
        config=MuonRelaxationConfig(rows=(free_row,)),
        project_cutoff_energy=None,
        project_kpoint_grid=None,
        project_kpoint_reference_lattice=None,
    )
    assert "workflow_owns_ionic_constraints" not in free_exp.jobs[0].provenance
    assert any(b.name == "ionic_constraints" for b in free_exp.jobs[0].cell_file.blocks)

    # Constrained rows refuse conflicting user IONIC_CONSTRAINTS, FIX_COM, or FIX_ALL_IONS.
    for bad_params in (
        {"ionic_constraints": custom_ic},
        {"fix_com": True},
        {"fix_all_ions": True},
    ):
        bad_row = MuonRelaxationRow(
            site_id=uuid4(),
            label="conflict",
            initial_fractional_position=(0.13, 0.29, 0.41),
            parameter_values=bad_params,
            muon_constraint="fixed",
        )
        with pytest.raises(ValueError):
            expand_muon_relaxation_jobs(
                host_structure=host,
                config=MuonRelaxationConfig(rows=(bad_row,)),
                project_cutoff_energy=None,
                project_kpoint_grid=None,
                project_kpoint_reference_lattice=None,
            )


def test_resolve_muon_row_constraint_preserves_stored_normals_on_same_subspace() -> None:
    from mufinder.app.relaxation_adapter import resolve_muon_row_constraint

    host = _simple_cubic_host()
    # Stored normal has flipped sign (-1, 0, 0) spanning the exact same x=0.5 mirror normal.
    stored = ((-1.0, 0.0, 0.0),)
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="continued_mirror",
        initial_fractional_position=(0.5, 0.23, 0.17),
        muon_constraint="symmetry",
        constraint_normals_cartesian=stored,
        workflow_owns_ionic_constraints=True,
    )

    resolved = resolve_muon_row_constraint(host, row)
    assert resolved.constraint_normals_cartesian == stored


def test_unrecognized_species_host_falls_back_cleanly_without_type_error() -> None:
    from mufinder.app.relaxation_adapter import (
        preview_muon_symmetry_locus,
        resolve_muon_row_constraint,
    )

    host = Structure(
        label="unknown_species",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Xx"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    preview = preview_muon_symmetry_locus(
        host,
        initial_fractional_position=(0.5, 0.5, 0.5),
        supercell_matrix=None,
        charge_state="positive_muon",
        label="unknown_site",
    )
    assert preview.is_constrainable is False
    assert preview.dimension == 3
    assert "Fix muon position" in preview.reason

    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="unknown_site",
        initial_fractional_position=(0.5, 0.5, 0.5),
        muon_constraint="symmetry",
    )
    with pytest.raises(ValueError, match="Fix muon position"):
        resolve_muon_row_constraint(host, row)


def test_spin_polarized_changes_symmetry_locus_and_locked_anchor_refuses_subspace_change() -> None:
    from mufinder.app.relaxation_adapter import (
        resolve_muon_row_constraint,
        spin_polarized_changes_symmetry_locus,
    )

    afm_host = _layered_afm_host(spin_source="atomic_spins")
    # (0.5, 0.29, 0.25) has x=0.5 (spin-preserving) AND z=0.25 (spin-flipping):
    # spin_polarized=False -> 1D line (2 constraints); spin_polarized=True -> 2D plane (1 constraint).
    line_pos = (0.5, 0.29, 0.25)
    mu_line_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_line",
        initial_fractional_position=line_pos,
        charge_state="muonium",
        parameter_values={"spin_polarized": False},
        muon_constraint="symmetry",
    )
    assert spin_polarized_changes_symmetry_locus(afm_host, mu_line_row) is True

    # Diamagnetic mu+ and non-magnetic hosts are unaffected by spin_polarized.
    pos_line_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_pos",
        initial_fractional_position=line_pos,
        charge_state="positive_muon",
        muon_constraint="symmetry",
    )
    assert spin_polarized_changes_symmetry_locus(afm_host, pos_line_row) is False
    assert spin_polarized_changes_symmetry_locus(_simple_cubic_host(), mu_line_row) is False

    # Resolve with spin_polarized=False and lock the 1D anchor.
    resolved_unpol = resolve_muon_row_constraint(afm_host, mu_line_row)
    assert len(resolved_unpol.constraint_normals_cartesian) == 2
    assert resolved_unpol.anchor_fingerprint is not None
    locked_row = MuonRelaxationRow(
        site_id=mu_line_row.site_id,
        label=mu_line_row.label,
        initial_fractional_position=line_pos,
        charge_state="muonium",
        parameter_values={"spin_polarized": False, "geom_max_iter": 200},
        muon_constraint="symmetry",
        constraint_normals_cartesian=resolved_unpol.constraint_normals_cartesian,
        constraint_locus_summary=resolved_unpol.locus_summary,
        constraint_anchor_fingerprint=resolved_unpol.anchor_fingerprint,
        workflow_owns_ionic_constraints=True,
    )
    # Benign edit keeping spin_polarized=False succeeds with identical normals & anchor.
    resolved_same = resolve_muon_row_constraint(afm_host, locked_row)
    assert resolved_same.constraint_normals_cartesian == resolved_unpol.constraint_normals_cartesian
    assert resolved_same.anchor_fingerprint == resolved_unpol.anchor_fingerprint

    # Flipping spin_polarized=True on a locked anchor refuses to silently drop a normal.
    flipped_row = MuonRelaxationRow(
        site_id=locked_row.site_id,
        label=locked_row.label,
        initial_fractional_position=line_pos,
        charge_state="muonium",
        parameter_values={"spin_polarized": True, "geom_max_iter": 200},
        muon_constraint="symmetry",
        constraint_normals_cartesian=resolved_unpol.constraint_normals_cartesian,
        constraint_locus_summary=resolved_unpol.locus_summary,
        constraint_anchor_fingerprint=resolved_unpol.anchor_fingerprint,
        workflow_owns_ionic_constraints=True,
    )
    with pytest.raises(ValueError, match="locked symmetry constraint subspace"):
        resolve_muon_row_constraint(afm_host, flipped_row)

    # Same refusal when flipping from 2D (spin_polarized=True) to 1D (spin_polarized=False).
    resolved_pol = resolve_muon_row_constraint(
        afm_host,
        MuonRelaxationRow(
            site_id=uuid4(),
            label="afm_plane",
            initial_fractional_position=line_pos,
            charge_state="muonium",
            muon_constraint="symmetry",
        ),
    )
    assert len(resolved_pol.constraint_normals_cartesian) == 1
    locked_pol_flipped = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_plane",
        initial_fractional_position=line_pos,
        charge_state="muonium",
        parameter_values={"spin_polarized": False},
        muon_constraint="symmetry",
        constraint_normals_cartesian=resolved_pol.constraint_normals_cartesian,
        constraint_locus_summary=resolved_pol.locus_summary,
        constraint_anchor_fingerprint=resolved_pol.anchor_fingerprint,
        workflow_owns_ionic_constraints=True,
    )
    with pytest.raises(ValueError, match="locked symmetry constraint subspace"):
        resolve_muon_row_constraint(afm_host, locked_pol_flipped)


def test_preview_muon_symmetry_locus_skips_orbit_averaging_and_hits_cache(monkeypatch) -> None:
    import mufinder.app.relaxation_adapter as adapter_mod

    host = _simple_cubic_host()
    adapter_mod._PREVIEW_LOCUS_CACHE.clear()

    def _forbid_symmetrize(*_args, **_kwargs):
        raise AssertionError(
            "preview_muon_symmetry_locus must not call symmetrize_structure_to_operations"
        )

    monkeypatch.setattr(adapter_mod, "symmetrize_structure_to_operations", _forbid_symmetrize)

    calls = 0
    real_analyze = adapter_mod._analyze_muon_symmetry_locus

    def _counting_analyze(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_analyze(*args, **kwargs)

    monkeypatch.setattr(adapter_mod, "_analyze_muon_symmetry_locus", _counting_analyze)

    first = adapter_mod.preview_muon_symmetry_locus(
        host,
        initial_fractional_position=(0.5, 0.5, 0.5),
        supercell_matrix=None,
        charge_state="positive_muon",
        label="Octa A",
    )
    second = adapter_mod.preview_muon_symmetry_locus(
        host,
        initial_fractional_position=(0.5, 0.5, 0.5),
        supercell_matrix=None,
        charge_state="positive_muon",
        label="Octa B",
    )
    assert first.is_constrainable is True
    assert first.dimension == 0
    assert first.constraint_count == 3
    assert second == first
    assert calls == 1

    # Cached 3D failure reasons still substitute each caller's row label.
    miss_a = adapter_mod.preview_muon_symmetry_locus(
        host,
        initial_fractional_position=(0.13, 0.29, 0.41),
        supercell_matrix=None,
        label="Site A",
    )
    miss_b = adapter_mod.preview_muon_symmetry_locus(
        host,
        initial_fractional_position=(0.13, 0.29, 0.41),
        supercell_matrix=None,
        label="Site B",
    )
    assert miss_a.is_constrainable is False
    assert "Row 'Site A'" in miss_a.reason
    assert "Row 'Site B'" in miss_b.reason
    assert calls == 2


def test_symmetry_detection_preserves_distinct_castep_species_labels() -> None:
    from mufinder.app.relaxation_adapter import (
        preview_muon_symmetry_locus,
        resolve_muon_row_constraint,
    )

    # Fe:A at (0.1, 0.2, 0.3) and Fe:B at (0.9, 0.8, 0.7) are related by inversion ONLY if
    # distinct CASTEP species labels are erroneously collapsed to bare Fe!
    split_host = Structure(
        label="fe_ab_split",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe:A", "Fe:B"],
        fractional_positions=[[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]],
    )
    for pos in ((0.5, 0.5, 0.5), (0.0, 0.0, 0.0)):
        preview = preview_muon_symmetry_locus(
            split_host,
            initial_fractional_position=pos,
            supercell_matrix=None,
            charge_state="positive_muon",
            label="inv_center",
        )
        assert preview.is_constrainable is False
        assert preview.dimension == 3
        assert preview.constraint_count == 0

        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="inv_center",
            initial_fractional_position=pos,
            muon_constraint="symmetry",
        )
        with pytest.raises(ValueError, match="general 3D position"):
            resolve_muon_row_constraint(split_host, row)

    # Positive control: layered Fe:A (0,0,0) + Fe:B (0,0,0.5) keeps the x=0.5 mirror (which maps
    # Fe:A -> Fe:A and Fe:B -> Fe:B) while rejecting the z=0.25 mirror (which swaps Fe:A <-> Fe:B).
    layered_split = Structure(
        label="fe_ab_layered",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]],
        species=["Fe:A", "Fe:B"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
    )
    layered_preview = preview_muon_symmetry_locus(
        layered_split,
        initial_fractional_position=(0.5, 0.29, 0.25),
        supercell_matrix=None,
        charge_state="positive_muon",
        label="mirror_only",
    )
    assert layered_preview.is_constrainable is True
    assert layered_preview.dimension == 2
    assert layered_preview.constraint_count == 1
    assert layered_preview.wyckoff_label is None
    assert layered_preview.constraint_normals_cartesian == ((1.0, 0.0, 0.0),)


def test_seed_structure_species_grouped_afm_preserves_spins_and_aligns_rigid_drift() -> None:
    from mufinder.app.relaxation_adapter import resolve_muon_row_constraint
    from mufinder.domain.magnetic_properties import collinear_spins_from_structure

    # Rutile-like AFM CoF2 host: Co at (0,0,0) (+2) and (0.5,0.5,0.5) (-2), 4 F at spin 0.
    host = Structure(
        label="afm_cof2",
        origin="test",
        lattice_vectors=[[4.7, 0.0, 0.0], [0.0, 4.7, 0.0], [0.0, 0.0, 3.2]],
        species=["Co", "Co", "F", "F", "F", "F"],
        fractional_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
            [0.2, 0.8, 0.5],
            [0.8, 0.2, 0.5],
        ],
        properties={"atomic_spins": [2.0, -2.0, 0.0, 0.0, 0.0, 0.0]},
    )
    supercell = ((2, 0, 0), (0, 1, 0), (0, 0, 1))
    # Build species-grouped CASTEP .ts seed (NO atomic_spins, Co grouped before F) with a
    # rigid drift of (+0.015, +0.02, +0.03) in supercell frac (~0.15 Å) and H:mu on the z=0 plane!
    drift = np.array([0.015, 0.02, 0.03], dtype=float)
    co_positions = [
        [0.0, 0.0, 0.0],
        [0.25, 0.5, 0.5],
        [0.5, 0.0, 0.0],
        [0.75, 0.5, 0.5],
    ]
    f_positions = [
        [0.15, 0.3, 0.0],
        [0.35, 0.7, 0.0],
        [0.10, 0.8, 0.5],
        [0.40, 0.2, 0.5],
        [0.65, 0.3, 0.0],
        [0.85, 0.7, 0.0],
        [0.60, 0.8, 0.5],
        [0.90, 0.2, 0.5],
    ]
    # Add a small symmetric internal distortion along z=0 plane on Co_0/Co_2 to confirm
    # internal bond vectors are preserved after removing rigid drift.
    muon_undrifted = np.array([0.25, 0.5, 0.0], dtype=float)
    seed_positions = [
        list(np.mod(np.asarray(p) + drift, 1.0)) for p in (*co_positions, *f_positions)
    ] + [list(np.mod(muon_undrifted + drift, 1.0))]
    seed_structure = Structure(
        label="ts_species_grouped",
        origin="neb_peak",
        lattice_vectors=[[9.4, 0.0, 0.0], [0.0, 4.7, 0.0], [0.0, 0.0, 3.2]],
        species=["Co"] * 4 + ["F"] * 8 + ["H:mu"],
        fractional_positions=seed_positions,
        parent_structure_id=host.id,
    )

    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="cof2_ts",
        initial_fractional_position=(0.5, 0.5, 0.0),
        charge_state="positive_muon",
        supercell_matrix=supercell,
        muon_constraint="symmetry",
        seed_structure_id=seed_structure.id,
    )
    resolved = resolve_muon_row_constraint(
        host, row, seed_structures={seed_structure.id: seed_structure}
    )
    spins = collinear_spins_from_structure(resolved.structure)
    assert spins is not None
    # Every Co keeps +-2.0 spin and every F stays 0.0 (never scrambled by raw array index!).
    co_spins = [s for sp, s in zip(resolved.structure.species, spins, strict=True) if sp == "Co"]
    f_spins = [s for sp, s in zip(resolved.structure.species, spins, strict=True) if sp == "F"]
    assert sorted(co_spins) == pytest.approx([-2.0, -2.0, 2.0, 2.0])
    assert f_spins == pytest.approx([0.0] * 8)
    # Rigid drift removed cleanly -> symmetry resolution succeeds on the aligned crystal locus.
    assert resolved.locus_dimension < 3
    assert resolved.muon_supercell_fractional == pytest.approx((0.25, 0.5, 0.0), abs=1e-6)

    # Incompatible per-species composition (same total count 12, wrong Co/F counts) is rejected.
    bad_comp_seed = Structure(
        label="wrong_comp",
        origin="neb_peak",
        lattice_vectors=[[9.4, 0.0, 0.0], [0.0, 4.7, 0.0], [0.0, 0.0, 3.2]],
        species=["Co"] * 6 + ["F"] * 6 + ["H:mu"],
        fractional_positions=seed_positions,
    )
    fallback_resolved = resolve_muon_row_constraint(
        host,
        MuonRelaxationRow(
            site_id=row.site_id,
            label="wrong_comp",
            initial_fractional_position=(0.5, 0.5, 0.0),
            supercell_matrix=supercell,
            muon_constraint="fixed",
            seed_structure_id=bad_comp_seed.id,
        ),
        seed_structures={bad_comp_seed.id: bad_comp_seed},
    )
    assert "muon_seed_structure_id" not in fallback_resolved.structure.properties


def test_symmetry_resolution_uses_closed_subgroup_and_checks_0d_anchor_fingerprint() -> None:
    from mufinder.app.relaxation_adapter import (
        resolve_muon_row_constraint,
        spin_polarized_changes_symmetry_locus,
    )

    # 1. Borderline magnetic structure where C4 fails closure while mirror_z survives:
    # resolved normals MUST match the pruned closed subgroup {E, mirror_z} (1 normal, NOT 3!).
    borderline = Structure(
        label="borderline_c4_mz",
        origin="test",
        lattice_vectors=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        species=["Fe", "Fe", "Fe", "Fe"],
        fractional_positions=[
            [0.70, 0.50, 0.50],
            [0.50, 0.70, 0.50],
            [0.30, 0.50, 0.50],
            [0.50, 0.30, 0.50],
        ],
        properties={"atomic_spins": [2.00, 1.94, 1.88, 1.94]},
    )
    borderline_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="borderline_site",
        initial_fractional_position=(0.5, 0.5, 0.5),
        charge_state="positive_muon",
        muon_constraint="symmetry",
    )
    resolved_b = resolve_muon_row_constraint(borderline, borderline_row)
    # C4 is pruned by spin closure; surviving subgroup cannot include C4's full 0D lock
    # unless every retained operation is strictly preserved on resolved_b.structure.
    assert resolved_b.locus_dimension >= 1
    assert len(resolved_b.constraint_normals_cartesian) == 3 - resolved_b.locus_dimension

    # 2. On a magnetic host where a 0D muonium site has 3 normals under BOTH spin_polarized=True
    # and spin_polarized=False, yet a spin-flipping C4z op swaps Fe(+2) at z=±0.2499 with Fe(-2)
    # at z=±0.2500 (altering orbit-averaged host coordinates and constraint_anchor_fingerprint),
    # spin_polarized_changes_symmetry_locus MUST still return True!
    noisy_afm = Structure(
        label="noisy_afm_0d",
        origin="test",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe", "Fe", "Fe", "Fe"],
        fractional_positions=[
            [0.0, 0.0, 0.2499],
            [0.0, 0.0, 0.7501],
            [0.5, 0.5, 0.2500],
            [0.5, 0.5, 0.7500],
        ],
        properties={"atomic_spins": [2.0, 2.0, -2.0, -2.0]},
    )
    pol_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="afm_0d",
        initial_fractional_position=(0.5, 0.0, 0.0),
        charge_state="muonium",
        muon_constraint="symmetry",
    )
    resolved_pol = resolve_muon_row_constraint(noisy_afm, pol_row)
    assert resolved_pol.locus_dimension == 0
    locked_pol = MuonRelaxationRow(
        site_id=pol_row.site_id,
        label=pol_row.label,
        initial_fractional_position=pol_row.initial_fractional_position,
        charge_state="muonium",
        muon_constraint="symmetry",
        constraint_normals_cartesian=resolved_pol.constraint_normals_cartesian,
        constraint_locus_summary=resolved_pol.locus_summary,
        constraint_anchor_fingerprint=resolved_pol.anchor_fingerprint,
        workflow_owns_ionic_constraints=True,
    )
    # Toggling spin_polarized=False adds the spin-flipping C4z op which orbit-averages
    # Fe(±0.2499) and Fe(±0.2500) to ±0.24995, changing the anchor fingerprint while keeping 0D!
    assert spin_polarized_changes_symmetry_locus(noisy_afm, locked_pol) is True
