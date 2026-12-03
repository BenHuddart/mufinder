"""Tests for pristine-relaxation adapter expansion logic."""

from __future__ import annotations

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
