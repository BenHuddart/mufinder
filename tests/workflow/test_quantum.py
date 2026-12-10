"""Tests for quantum-corrections CASTEP phonon workflow expansion."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest

from mufinder.castep_io import write_cell, write_param
from mufinder.castep_io.types import BlockSection, KeywordAssignment, ValueWithUnit
from mufinder.domain.constants import MUON_MASS_AMU
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, MuonSite, Structure
from mufinder.workflow.bridge import structure_to_spec
from mufinder.workflow.types import CellTemplate, ParamTemplate
from mufinder.workflow.quantum import (
    QUANTUM_PHONON_CALC_TYPE,
    QuantumPhononJobConfig,
    QuantumPhononSource,
    expand_quantum_phonon_jobs,
    quantum_source_eligibility,
)
from tests.support.structures import QUARTER_DIAGONAL, host_structure

_RUN_ID = UUID("11111111-1111-1111-1111-111111111111")
_SITE_ID = UUID("22222222-2222-2222-2222-222222222222")
_JOB_ID = UUID("33333333-3333-3333-3333-333333333333")


def _relaxed_muon_structure(species: tuple[str, ...] = ("Si", "H:mu")) -> Structure:
    return host_structure(
        label="relaxed site",
        origin="muon_relaxation",
        species=species,
        positions=QUARTER_DIAGONAL,
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )


def _source(
    label: str = "site1", charge_state: str | None = "positive_muon"
) -> QuantumPhononSource:
    return QuantumPhononSource(
        label=label,
        structure=structure_to_spec(_relaxed_muon_structure()),
        source_site_id=_SITE_ID,
        source_relaxation_run_id=_RUN_ID,
        source_relaxation_job_id=_JOB_ID,
        charge_state=charge_state,
        total_energy_eV=-10.0,
    )


def _muonium_source() -> QuantumPhononSource:
    return _source(label="mu1", charge_state="muonium")


def test_expand_quantum_phonon_jobs_seeds_muonium_spin_polarized() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_muonium_source()),),
        name_prefix="quantum_phonon",
    )
    job = jobs[0]
    param_text = write_param(job.param_file)
    cell_text = write_cell(job.cell_file)
    # Open-shell muonium: neutral, spin-polarised, with +1 seeded on the muon.
    assert "CHARGE : 0" in param_text
    assert "SPIN_POLARIZED : TRUE" in param_text
    assert "SPIN=1" in cell_text


def test_expand_quantum_phonon_jobs_positive_muon_has_no_spin() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source()),),
        name_prefix="quantum_phonon",
    )
    job = jobs[0]
    # Diamagnetic mu+ binds no electron: not spin-polarised, no per-atom spin.
    assert "SPIN_POLARIZED" not in write_param(job.param_file)
    assert "SPIN=" not in write_cell(job.cell_file)


def test_expand_quantum_phonon_jobs_omits_charge_without_a_charge_state() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(charge_state=None)),),
        name_prefix="quantum_phonon",
    )

    assert "CHARGE" not in write_param(jobs[0].param_file)


def test_expand_quantum_phonon_jobs_muonium_rejects_missing_muon_species() -> None:
    config = QuantumPhononJobConfig(source=_muonium_source(), muon_species="H:other")
    with pytest.raises(ValueError, match="no atom matching muon species"):
        expand_quantum_phonon_jobs(jobs=(config,), name_prefix="quantum_phonon")


def test_expand_quantum_phonon_jobs_muonium_spin_polarized_is_overridable() -> None:
    overrides = ParamTemplate(keywords=(KeywordAssignment("spin_polarized", False),))
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_muonium_source(), param_overrides=overrides),),
        name_prefix="quantum_phonon",
    )
    job = jobs[0]
    assert "SPIN_POLARIZED : FALSE" in write_param(job.param_file)


def test_expand_quantum_phonon_jobs_merges_param_overrides_into_the_phonon_task() -> None:
    overrides = ParamTemplate(
        keywords=(KeywordAssignment("cut_off_energy", ValueWithUnit(500.0, "eV")),)
    )
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(), param_overrides=overrides),),
        name_prefix="quantum_phonon",
    )

    param_text = write_param(jobs[0].param_file)
    assert "TASK : PHONON" in param_text
    assert "CUT_OFF_ENERGY : 500 eV" in param_text


def test_expand_quantum_phonon_jobs_writes_muon_species_mass_in_its_own_cell() -> None:
    """The one phonon job carries the muon mass and gamma: a fresh run reads them."""

    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source()),),
        name_prefix="quantum_phonon",
    )

    cell_text = write_cell(jobs[0].cell_file)
    assert "%BLOCK SPECIES_MASS" in cell_text
    assert f"H:mu {MUON_MASS_AMU}" in cell_text
    assert "%BLOCK SPECIES_GAMMA" in cell_text
    gamma_block = cell_text.split("%BLOCK SPECIES_GAMMA")[1].split("%ENDBLOCK SPECIES_GAMMA")[0]
    unit, species, gamma = gamma_block.split()
    assert (unit, species) == ("radsectesla", "H:mu")
    # CODATA gamma_mu = 2 |mu_mu| / hbar (2 pi x 135.538 81 MHz/T), not the old 851586494.1.
    assert float(gamma) == pytest.approx(851_615_456.6, rel=1e-8)
    assert jobs[0].provenance["muon_mass_amu"] == MUON_MASS_AMU


def test_expand_quantum_phonon_jobs_allows_overriding_species_mass() -> None:
    """A caller-supplied SPECIES_MASS block still wins over the base template."""

    override = BlockSection("species_mass", (("H:mu", 0.5),), unit="AMU")
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=_source(),
                cell_overrides=CellTemplate(extra_blocks=(override,)),
            ),
        ),
        name_prefix="quantum_phonon",
    )

    cell_text = write_cell(jobs[0].cell_file)
    assert "H:mu 0.5" in cell_text
    assert f"H:mu {MUON_MASS_AMU}" not in cell_text


def test_expand_quantum_phonon_jobs_omits_num_farms_for_a_single_farm() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(), num_farms=1),),
        name_prefix="quantum_phonon",
    )

    param_text = write_param(jobs[0].param_file)
    assert "NUM_FARMS" not in param_text
    assert "TASK : PHONON" in param_text
    assert jobs[0].provenance["num_farms"] == 1


def test_expand_quantum_phonon_jobs_writes_gamma_phonon_inputs() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(), num_farms=4),),
        name_prefix="quantum_phonon",
    )

    assert len(jobs) == 1
    job = jobs[0]
    assert job.name == "quantum_phonon_site1"
    assert job.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
    assert job.provenance["calc_type"] == QUANTUM_PHONON_CALC_TYPE

    cell_text = write_cell(job.cell_file)
    param_text = write_param(job.param_file)
    assert "PHONON_KPOINT_MP_GRID 1 1 1" in cell_text
    assert "%BLOCK SPECIES_MASS" in cell_text
    assert "H:mu 0.1134289257" in cell_text
    assert "%BLOCK SPECIES_GAMMA" in cell_text
    assert "TASK : PHONON" in param_text
    assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
    assert "CONTINUATION : DEFAULT" in param_text
    assert "NONSCF_EIGENVALUE_TOL : 1e-09 eV" in param_text
    assert "NUM_FARMS : 4" in param_text
    assert "CHARGE : 1" in param_text


@pytest.mark.parametrize(
    ("num_farms", "override_name", "expected_line"),
    [
        (4, "num_farms", "NUM_FARMS : 4"),
        (1, "num_farms", None),
        (4, "NUM_FARMS", "NUM_FARMS : 4"),
        (1, "NUM_FARMS", None),
    ],
    ids=["farmed-lower", "single-lower", "farmed-upper", "single-upper"],
)
def test_expand_quantum_phonon_jobs_ignores_num_farms_in_param_overrides(
    num_farms: int, override_name: str, expected_line: str | None
) -> None:
    overrides = ParamTemplate(
        keywords=(
            KeywordAssignment(override_name, 7),
            KeywordAssignment("max_scf_cycles", 120),
        )
    )
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=_source(), num_farms=num_farms, param_overrides=overrides
            ),
        ),
        name_prefix="quantum_phonon",
    )

    param_text = write_param(jobs[0].param_file)
    assert "MAX_SCF_CYCLES : 120" in param_text
    assert "NUM_FARMS : 7" not in param_text
    if expected_line is None:
        assert "NUM_FARMS" not in param_text
    else:
        assert param_text.count("NUM_FARMS") == 1
        assert expected_line in param_text
    assert jobs[0].provenance["num_farms"] == num_farms


@pytest.mark.parametrize(
    "layer_name",
    ["global_defaults", "workflow_defaults", "structure_defaults", "user_overrides"],
)
@pytest.mark.parametrize(
    ("num_farms", "expected_line"),
    [(1, None), (4, "NUM_FARMS : 4")],
    ids=["single-farm", "farmed"],
)
def test_expand_quantum_phonon_jobs_ignores_num_farms_in_template_layers(
    layer_name: str, num_farms: int, expected_line: str | None
) -> None:
    from mufinder.workflow.types import InputTemplate

    layer = InputTemplate(
        param=ParamTemplate(
            keywords=(
                KeywordAssignment("NUM_FARMS", 7),
                KeywordAssignment("max_scf_cycles", 120),
            )
        )
    )
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=QuantumPhononSource(
                    label="site1",
                    structure=structure_to_spec(_relaxed_muon_structure()),
                    source_site_id=_SITE_ID,
                    source_relaxation_run_id=_RUN_ID,
                    source_relaxation_job_id=_JOB_ID,
                    charge_state="positive_muon",
                    total_energy_eV=-10.0,
                    provenance={"num_farms": 7},
                ),
                num_farms=num_farms,
            ),
        ),
        name_prefix="quantum_phonon",
        **{layer_name: layer},
    )

    param_text = write_param(jobs[0].param_file)
    assert "MAX_SCF_CYCLES : 120" in param_text
    assert "NUM_FARMS : 7" not in param_text
    if expected_line is None:
        assert "NUM_FARMS" not in param_text
    else:
        assert param_text.count("NUM_FARMS") == 1
        assert expected_line in param_text
    assert jobs[0].provenance["num_farms"] == num_farms


def test_expand_quantum_phonon_jobs_merges_cell_and_param_overrides() -> None:
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=_source(),
                cell_overrides=CellTemplate(kpoint_mp_grid=(2, 2, 2)),
                param_overrides=ParamTemplate(keywords=(KeywordAssignment("max_scf_cycles", 120),)),
            ),
        ),
        name_prefix="quantum_phonon",
    )

    cell_text = write_cell(jobs[0].cell_file)
    param_text = write_param(jobs[0].param_file)
    assert "KPOINT_MP_GRID 2 2 2" in cell_text
    # The base species blocks survive the override merge.
    assert "%BLOCK SPECIES_MASS" in cell_text
    assert "%BLOCK SPECIES_GAMMA" in cell_text
    assert "TASK : PHONON" in param_text
    assert "MAX_SCF_CYCLES : 120" in param_text


@pytest.mark.parametrize(
    ("elec_energy_tol", "expected"),
    [
        (ValueWithUnit(1e-12, "eV"), "NONSCF_EIGENVALUE_TOL : 1e-12 eV"),
        (ValueWithUnit(1e-3, "eV"), "NONSCF_EIGENVALUE_TOL : 1e-09 eV"),
        (ValueWithUnit(1e-12, "hartree"), "NONSCF_EIGENVALUE_TOL : 1e-09 eV"),
        (1e-11, "NONSCF_EIGENVALUE_TOL : 1e-11 eV"),
        (None, "NONSCF_EIGENVALUE_TOL : 1e-09 eV"),
    ],
    ids=["tighter-ev", "looser-ev-capped", "non-ev-unit", "bare-number", "no-elec-energy-tol"],
)
def test_expand_quantum_phonon_jobs_derives_nonscf_tolerance_from_elec_energy_tol(
    elec_energy_tol: object, expected: str
) -> None:
    keywords = [KeywordAssignment("max_scf_cycles", 120)]
    if elec_energy_tol is not None:
        keywords.append(KeywordAssignment("elec_energy_tol", elec_energy_tol))
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=_source(), param_overrides=ParamTemplate(keywords=tuple(keywords))
            ),
        ),
        name_prefix="quantum_phonon",
    )

    assert expected in write_param(jobs[0].param_file)
    assert "PHONON_KPOINT_MP_GRID 1 1 1" in write_cell(jobs[0].cell_file)


def test_expand_quantum_phonon_jobs_ignores_boolean_elec_energy_tol() -> None:
    overrides = ParamTemplate(keywords=(KeywordAssignment("elec_energy_tol", True),))
    jobs = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(), param_overrides=overrides),),
        name_prefix="quantum_phonon",
    )

    nonscf = {kw.name: kw.value for kw in jobs[0].param_file.keywords}["nonscf_eigenvalue_tol"]
    assert nonscf == ValueWithUnit(1e-9, "eV")


def test_quantum_expansion_always_writes_finite_displacement() -> None:
    (job,) = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source()),), name_prefix="quantum_phonon"
    )

    keywords = {kw.name: kw.value for kw in job.param_file.keywords}
    assert keywords["phonon_method"] == "FINITEDISPLACEMENT"
    assert job.provenance["phonon_method"] == "finite_displacement"
    assert "method_warning" not in job.provenance


@pytest.mark.parametrize("method", ["DFPT", "LINEARRESPONSE", "FINITEDISPLACEMENT"])
def test_quantum_expansion_refuses_a_phonon_method_override(method: str) -> None:
    overrides = ParamTemplate(keywords=(KeywordAssignment("phonon_method", method),))

    with pytest.raises(ValueError, match="remove the PHONON_METHOD override"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source(), param_overrides=overrides),),
            name_prefix="quantum_phonon",
        )


def test_quantum_expansion_refuses_a_phonon_method_in_the_user_overrides() -> None:
    from mufinder.workflow.types import InputTemplate

    overrides = InputTemplate(
        param=ParamTemplate(keywords=(KeywordAssignment("phonon_method", "DFPT"),))
    )

    with pytest.raises(ValueError, match="remove the PHONON_METHOD override"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source()),),
            name_prefix="quantum_phonon",
            user_overrides=overrides,
        )


def test_quantum_expansion_writes_its_own_method_over_a_default_layer() -> None:
    from mufinder.workflow.types import InputTemplate

    defaults = InputTemplate(
        param=ParamTemplate(keywords=(KeywordAssignment("phonon_method", "DFPT"),))
    )

    (job,) = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source()),),
        name_prefix="quantum_phonon",
        global_defaults=defaults,
        workflow_defaults=defaults,
    )

    assert "PHONON_METHOD : FINITEDISPLACEMENT" in write_param(job.param_file)
    assert "DFPT" not in write_param(job.param_file)


def test_quantum_expansion_requires_at_least_one_job() -> None:
    with pytest.raises(ValueError, match="At least one quantum"):
        expand_quantum_phonon_jobs(jobs=(), name_prefix="q")


def test_quantum_expansion_rejects_blank_labels() -> None:
    with pytest.raises(ValueError, match="labels must not be empty"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source(label="   ")),), name_prefix="q"
        )


def _eligibility_inputs(**overrides: Any) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "site": MuonSite(status="relaxed", relaxation_run_id=_RUN_ID),
        "run": CalculationRun(id=_RUN_ID, status=JobStatus.COMPLETED),
        "job": Job(workflow_stage=WorkflowStage.MUON_RELAXATION, status=JobStatus.COMPLETED),
        "relaxed_structure": _relaxed_muon_structure(),
    }
    inputs.update(overrides)
    return inputs


def test_quantum_source_eligibility_requires_completed_muon_relaxation() -> None:
    verdict = quantum_source_eligibility(**_eligibility_inputs())

    assert verdict.eligible is True
    uep_job = Job(workflow_stage=WorkflowStage.UEP, status=JobStatus.COMPLETED)
    verdict = quantum_source_eligibility(**_eligibility_inputs(job=uep_job))
    assert verdict.eligible is False


def _imported_structure() -> Structure:
    structure = _relaxed_muon_structure()
    structure.origin = "imported"
    return structure


def _structure_without_stage_provenance() -> Structure:
    structure = _relaxed_muon_structure()
    structure.properties.clear()
    return structure


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"site": MuonSite(status="candidate", relaxation_run_id=_RUN_ID)},
            "structurally relaxed",
        ),
        (
            {"site": MuonSite(status="relaxed", relaxation_run_id=None)},
            "no structural-relaxation run provenance",
        ),
        ({"run": None}, "recorded relaxation run is missing"),
        (
            {"run": CalculationRun(id=uuid4(), status=JobStatus.COMPLETED)},
            "recorded relaxation run is missing",
        ),
        (
            {"run": CalculationRun(id=_RUN_ID, status=JobStatus.ACTIVE)},
            "relaxation run is not complete",
        ),
        ({"job": None}, "not a MuFinder muon structural relaxation"),
        (
            {
                "job": Job(
                    workflow_stage=WorkflowStage.MUON_RELAXATION,
                    status=JobStatus.ACTIVE,
                    activity=JobActivity.RUNNING,
                )
            },
            "muon relaxation job is not complete",
        ),
        ({"relaxed_structure": None}, "no parsed relaxed structure"),
        (
            {"relaxed_structure": _imported_structure()},
            "not produced by muon structural relaxation",
        ),
        (
            {"relaxed_structure": _structure_without_stage_provenance()},
            "does not carry muon-relaxation provenance",
        ),
        (
            {"relaxed_structure": _relaxed_muon_structure(species=("Si", "Si"))},
            "does not contain an H:mu atom",
        ),
    ],
    ids=[
        "unrelaxed-site",
        "no-run-provenance",
        "run-missing",
        "run-mismatch",
        "run-incomplete",
        "job-missing",
        "job-incomplete",
        "no-relaxed-structure",
        "wrong-origin",
        "no-stage-provenance",
        "no-muon",
    ],
)
def test_quantum_source_eligibility_names_the_rejection_reason(
    overrides: dict[str, Any], reason: str
) -> None:
    verdict = quantum_source_eligibility(**_eligibility_inputs(**overrides))

    assert verdict.eligible is False
    assert reason in verdict.reason


def test_quantum_source_eligibility_off_the_site_link_checks_the_run_belongs_to_the_job() -> None:
    # A relaxation in another charge state is found through the site's row, not
    # its link, so the site's status and link are not what is checked.
    job = Job(id=_JOB_ID, workflow_stage=WorkflowStage.MUON_RELAXATION, status=JobStatus.COMPLETED)
    run = CalculationRun(job_id=_JOB_ID, status=JobStatus.COMPLETED)
    site = MuonSite(status="staged", relaxation_run_id=None)

    verdict = quantum_source_eligibility(
        **_eligibility_inputs(site=site, run=run, job=job), site_link=False
    )
    assert verdict.eligible is True

    foreign_run = CalculationRun(job_id=uuid4(), status=JobStatus.COMPLETED)
    verdict = quantum_source_eligibility(
        **_eligibility_inputs(site=site, run=foreign_run, job=job), site_link=False
    )
    assert verdict.eligible is False
    assert "recorded relaxation run is missing" in verdict.reason
    verdict = quantum_source_eligibility(
        **_eligibility_inputs(site=site, run=None, job=job), site_link=False
    )
    assert verdict.eligible is False


def test_expand_quantum_phonon_jobs_bounds_overlong_labels_without_collisions() -> None:
    from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, validate_job_folder_name

    shared_prefix = "imported_" + "q" * 111  # 120 characters
    first_label = f"{shared_prefix}_alpha"
    second_label = f"{shared_prefix}_beta"

    first, second = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(source=_source(label=first_label)),
            QuantumPhononJobConfig(source=_source(label=second_label)),
        ),
        name_prefix="quantum_phonon",
    )

    assert len(first.name) <= MAX_JOB_NAME_LENGTH
    assert len(second.name) <= MAX_JOB_NAME_LENGTH
    assert first.name != second.name
    validate_job_folder_name(first.name)
    validate_job_folder_name(second.name)
    assert first.provenance["label"] == first_label
    assert second.provenance["label"] == second_label


# --- Frozen-host muon-only phonon scope and nullable relaxation provenance -------


def test_frozen_host_phonon_constraints_block_preserves_positions_frac_order_and_species_indices(
    interleaved_muon_structure_spec,
) -> None:
    from mufinder.workflow._common import frozen_host_phonon_constraints_block

    block = frozen_host_phonon_constraints_block(interleaved_muon_structure_spec, "H:mu")

    assert block.name == "ionic_constraints"
    assert block.rows == (
        (1, "Fe", 1, 1, 1, 1),
        (2, "O", 1, 1, 1, 1),
        (3, "H", 1, 1, 1, 1),
        (4, "Fe", 2, 1, 1, 1),
        (5, "O", 2, 1, 1, 1),
    )


def test_frozen_host_phonon_constraints_block_normalizes_mixed_atomic_number_and_symbol_species() -> (
    None
):
    from mufinder.workflow._common import frozen_host_phonon_constraints_block

    mixed = structure_to_spec(
        Structure(
            label="mixed_h_mu",
            origin="muon_relaxation",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["1", " H ", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
            properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
        )
    )
    block = frozen_host_phonon_constraints_block(mixed, " H:mu ")
    assert block.rows == (
        (1, "H", 1, 1, 1, 1),
        (2, "H", 2, 1, 1, 1),
    )

    (job,) = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=QuantumPhononSource(
                    label="mixed_h",
                    structure=mixed,
                    source_site_id=_SITE_ID,
                ),
                scope="muon_only",
            ),
        ),
        name_prefix="quantum_phonon",
    )
    cell_text = write_cell(job.cell_file)
    assert "1 H 1 1 1 1" in cell_text
    assert "2 H 2 1 1 1" in cell_text


def test_frozen_host_phonon_constraints_block_validates_muon_and_host_presence() -> None:
    from mufinder.workflow._common import frozen_host_phonon_constraints_block

    no_muon = structure_to_spec(_relaxed_muon_structure(species=("Si", "Si")))
    with pytest.raises(ValueError, match="no atom matching muon species"):
        frozen_host_phonon_constraints_block(no_muon, "H:mu")

    two_muons = structure_to_spec(
        Structure(
            label="two_mu",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "H:mu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
        )
    )
    with pytest.raises(ValueError, match="Expected exactly one"):
        frozen_host_phonon_constraints_block(two_muons, "H:mu")

    muon_only = structure_to_spec(
        Structure(
            label="mu_only",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["H:mu"],
            fractional_positions=[[0.25, 0.25, 0.25]],
        )
    )
    with pytest.raises(ValueError, match="contains no host atoms"):
        frozen_host_phonon_constraints_block(muon_only, "H:mu")


def test_expand_quantum_phonon_jobs_full_cell_records_scope_without_constraints() -> None:
    (job,) = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source()),),
        name_prefix="quantum_phonon",
    )

    assert job.provenance["phonon_scope"] == "full_cell"
    cell_text = write_cell(job.cell_file)
    param_text = write_param(job.param_file)
    assert "IONIC_CONSTRAINTS" not in cell_text
    assert "FIX_COM" not in cell_text
    assert "PHONON_SUM_RULE_METHOD" not in param_text


def test_expand_quantum_phonon_jobs_muon_only_emits_frozen_host_fix_com_and_sum_rule() -> None:
    import json

    from mufinder.castep_io import parse_cell_text, parse_param_text
    from mufinder.workflow.types import InputTemplate

    structure = structure_to_spec(
        Structure(
            label="FeO_mu",
            origin="muon_relaxation",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Fe", "O", "Fe", "H:mu"],
            fractional_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.25, 0.25, 0.25],
            ],
            properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
        )
    )
    source = QuantumPhononSource(
        label="site_muon_only",
        structure=structure,
        source_site_id=_SITE_ID,
        source_relaxation_run_id=None,
        source_relaxation_job_id=None,
        charge_state="muonium",
        provenance={
            "phonon_scope": "full_cell",
            "source_relaxation_run_id": "stale-run-id",
            "source_relaxation_job_id": "stale-job-id",
        },
    )
    defaults = InputTemplate(
        cell=CellTemplate(
            extra_scalars=(KeywordAssignment("fix_com", True),),
            extra_blocks=(BlockSection("ionic_constraints", ((1, "H:mu", 1, 1, 0, 0),)),),
        ),
        param=ParamTemplate(
            keywords=(KeywordAssignment("phonon_sum_rule_method", "REAL-RECIP"),),
        ),
    )

    (job,) = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=source, scope="muon_only"),),
        name_prefix="quantum_phonon",
        global_defaults=defaults,
        workflow_defaults=defaults,
    )

    assert job.provenance["phonon_scope"] == "muon_only"
    assert job.provenance["source_relaxation_run_id"] is None
    assert job.provenance["source_relaxation_job_id"] is None
    serialized = json.loads(json.dumps(job.provenance))
    assert serialized["source_relaxation_run_id"] is None

    cell_text = write_cell(job.cell_file)
    param_text = write_param(job.param_file)
    assert "FIX_COM : FALSE" in cell_text
    assert "FIX_COM : TRUE" not in cell_text
    assert "%BLOCK IONIC_CONSTRAINTS" in cell_text
    assert "1 Fe 1 1 1 1" in cell_text
    assert "2 O 1 1 1 1" in cell_text
    assert "3 Fe 2 1 1 1" in cell_text
    assert "H:mu 1 1 1 1" not in cell_text
    assert "PHONON_SUM_RULE_METHOD : NONE" in param_text
    assert "REAL-RECIP" not in param_text
    assert "SPIN_POLARIZED : TRUE" in param_text
    assert "CHARGE : 0" in param_text
    assert "SPIN=1" in cell_text

    reparsed_cell = parse_cell_text(cell_text)
    block_map = {block.name: block for block in reparsed_cell.cell_file.blocks}
    assert block_map["ionic_constraints"].rows == (
        (1, "Fe", 1, 1, 1, 1),
        (2, "O", 1, 1, 1, 1),
        (3, "Fe", 2, 1, 1, 1),
    )
    reparsed_param = parse_param_text(param_text)
    assert reparsed_param.unmapped == ()
    param_map = {item.name: item.value for item in reparsed_param.param_file.keywords}
    assert param_map["phonon_sum_rule_method"] == "NONE"


@pytest.mark.parametrize(
    ("cell_override", "param_override"),
    [
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("fix_com", True),)),
            None,
            id="fix-com-true",
        ),
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("FIX_COM", None),)),
            None,
            id="fix-com-clear",
        ),
        pytest.param(
            CellTemplate(
                extra_blocks=(BlockSection("ionic_constraints", ((1, "Si", 1, 1, 0, 0),)),)
            ),
            None,
            id="ionic-constraints-block",
        ),
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("ionic_constraints", None),)),
            None,
            id="ionic-constraints-clear",
        ),
        pytest.param(
            None,
            ParamTemplate(keywords=(KeywordAssignment("phonon_sum_rule_method", "REALSPACE"),)),
            id="sum-rule-realspace",
        ),
        pytest.param(
            None,
            ParamTemplate(keywords=(KeywordAssignment("PHONON_SUM_RULE_METHOD", "NONE"),)),
            id="sum-rule-none",
        ),
        pytest.param(
            None,
            ParamTemplate(cleared_keywords=("phonon_sum_rule_method",)),
            id="sum-rule-clear",
        ),
    ],
)
def test_expand_quantum_phonon_jobs_muon_only_rejects_controlled_overrides_and_clears(
    cell_override: CellTemplate | None,
    param_override: ParamTemplate | None,
) -> None:
    from mufinder.workflow.types import InputTemplate

    with pytest.raises(ValueError, match="cannot be overridden or cleared"):
        expand_quantum_phonon_jobs(
            jobs=(
                QuantumPhononJobConfig(
                    source=_source(),
                    scope="muon_only",
                    cell_overrides=cell_override,
                    param_overrides=param_override,
                ),
            ),
            name_prefix="quantum_phonon",
        )

    with pytest.raises(ValueError, match="cannot be overridden or cleared"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source(), scope="muon_only"),),
            name_prefix="quantum_phonon",
            user_overrides=InputTemplate(cell=cell_override, param=param_override),
        )


def test_expand_quantum_phonon_jobs_rejects_invalid_scope_and_phonon_method_clear() -> None:
    with pytest.raises(ValueError, match="Unsupported phonon scope"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source(), scope="invalid"),),  # type: ignore[arg-type]
            name_prefix="quantum_phonon",
        )

    cleared = ParamTemplate(cleared_keywords=("phonon_method",))
    with pytest.raises(ValueError, match="remove the PHONON_METHOD clear"):
        expand_quantum_phonon_jobs(
            jobs=(QuantumPhononJobConfig(source=_source(), param_overrides=cleared),),
            name_prefix="quantum_phonon",
        )


def test_expand_quantum_phonon_jobs_muon_only_rejects_position_block_overrides() -> None:
    from mufinder.castep_io import AtomicPosition, PositionBlock
    from mufinder.workflow.types import InputTemplate

    replacement_frac = CellTemplate(
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.25, 0.25, 0.25)),
            )
        )
    )
    replacement_abs = CellTemplate(
        positions_abs=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("H:mu", (1.0, 1.0, 1.0)),
            ),
            unit="ang",
        )
    )

    for cell_template in (replacement_frac, replacement_abs):
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_quantum_phonon_jobs(
                jobs=(
                    QuantumPhononJobConfig(
                        source=_source(), scope="muon_only", cell_overrides=cell_template
                    ),
                ),
                name_prefix="quantum_phonon",
            )
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_quantum_phonon_jobs(
                jobs=(QuantumPhononJobConfig(source=_source(), scope="muon_only"),),
                name_prefix="quantum_phonon",
                global_defaults=InputTemplate(cell=cell_template),
            )
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_quantum_phonon_jobs(
                jobs=(QuantumPhononJobConfig(source=_source(), scope="muon_only"),),
                name_prefix="quantum_phonon",
                user_overrides=InputTemplate(cell=cell_template),
            )


@pytest.mark.parametrize(
    "layer_name",
    [
        "global_defaults",
        "workflow_defaults",
        "structure_defaults",
        "cell_overrides",
        "user_overrides",
    ],
)
@pytest.mark.parametrize("raw_value", [True, None, "TRUE"], ids=["bool-true", "bare-flag", "str"])
def test_expand_quantum_phonon_jobs_muon_only_rejects_effective_fix_all_ions_across_all_layers(
    layer_name: str,
    raw_value: object,
) -> None:
    from mufinder.workflow.types import InputTemplate

    fix_all_cell = CellTemplate(extra_scalars=(KeywordAssignment("FIX_ALL_IONS", raw_value),))
    kwargs: dict[str, object] = {}
    cell_overrides = None
    if layer_name == "cell_overrides":
        cell_overrides = fix_all_cell
    else:
        kwargs[layer_name] = InputTemplate(cell=fix_all_cell)

    with pytest.raises(ValueError, match="FIX_ALL_IONS : TRUE cannot be used"):
        expand_quantum_phonon_jobs(
            jobs=(
                QuantumPhononJobConfig(
                    source=_source(),
                    scope="muon_only",
                    cell_overrides=cell_overrides,
                ),
            ),
            name_prefix="quantum_phonon",
            **kwargs,  # type: ignore[arg-type]
        )


def test_expand_quantum_phonon_jobs_muon_only_allows_fix_all_ions_false_overriding_lower_true() -> (
    None
):
    from mufinder.workflow.types import InputTemplate

    (job,) = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(
                source=_source(),
                scope="muon_only",
                cell_overrides=CellTemplate(
                    extra_scalars=(KeywordAssignment("fix_all_ions", False),)
                ),
            ),
        ),
        name_prefix="quantum_phonon",
        global_defaults=InputTemplate(
            cell=CellTemplate(extra_scalars=(KeywordAssignment("fix_all_ions", True),))
        ),
    )
    scalars = {item.name.lower(): item.value for item in job.cell_file.scalars}
    assert scalars["fix_all_ions"] is False

    # full_cell scope is unaffected by the muon_only FIX_ALL_IONS guard.
    (full_job,) = expand_quantum_phonon_jobs(
        jobs=(QuantumPhononJobConfig(source=_source(), scope="full_cell"),),
        name_prefix="quantum_phonon",
        global_defaults=InputTemplate(
            cell=CellTemplate(extra_scalars=(KeywordAssignment("fix_all_ions", True),))
        ),
    )
    full_scalars = {item.name.lower(): item.value for item in full_job.cell_file.scalars}
    assert full_scalars["fix_all_ions"] is True
