"""Tests for building a saved comparison table from completed relaxations."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.castep_io.types import BlockSection, ValueWithUnit
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, ComparisonTable, Job, Structure
from mufinder.science.structure_comparison import DftComparisonInput
from mufinder.science.structure_metrics import metric_definitions
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import CompletedPristineJob
from mufinder.science.structure_metrics import LATTICE_METRIC_KEYS
from mufinder.services.structure_comparison import (
    UNAVAILABLE_PARAMETER_TEXT,
    UNSET_PARAMETER_TEXT,
    build_comparison_table,
    comparison_inputs,
    parameter_difference_rows,
    relaxed_cell_change,
)


def _cubic(label: str, a: float) -> Structure:
    return Structure(
        label=label,
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def _job(
    label: str,
    structure: Structure,
    *,
    job_id=None,
    fix_all_cell: bool | None = None,
    **parameter_values: object,
) -> CompletedPristineJob:
    return CompletedPristineJob(
        job_id=job_id or uuid4(),
        job_label=label,
        structure_id=structure.id,
        supercell_label="Unit cell",
        status="completed",
        total_energy=None,
        lattice_a=None,
        lattice_b=None,
        lattice_c=None,
        parameter_values=dict(parameter_values),
        fix_all_cell=fix_all_cell,
    )


def test_a_new_table_stores_values_only() -> None:
    host = _cubic("Host", 5.0)
    relaxed = _cubic("Relaxed", 5.1)
    job = _job("alpha", relaxed)

    table = build_comparison_table(
        label="Comparison 1",
        host=host,
        inputs=[
            DftComparisonInput(label="DFT (alpha)", structure=relaxed, structure_id=relaxed.id)
        ],
        jobs=[job],
    )

    assert table.label == "Comparison 1"
    assert table.experimental_structure_id == host.id
    assert table.dft_structure_ids == [relaxed.id]
    assert table.dft_labels == ["DFT (alpha)"]

    data = table.result_data
    assert set(data) == {
        "experimental_values",
        "dft_columns",
        "parameter_differences",
        "warnings",
    }
    keys = {definition.key for definition in metric_definitions()}
    assert set(data["experimental_values"]) == keys
    assert data["experimental_values"]["a"] == {"value": 5.0, "display": "5", "warning": None}
    column = data["dft_columns"][0]
    assert column["label"] == "DFT (alpha)"
    assert column["structure_id"] == str(relaxed.id)
    assert column["supercell_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert set(column["values"]) == keys
    assert column["values"]["a"]["display"] == "5.1 (+2.00 %)"
    # What is saved must survive the project's JSON files, and holds no help text.
    text = json.dumps(data)
    assert "tooltip" not in text and "meaning" not in text


def test_a_table_that_cannot_be_compared_raises() -> None:
    with pytest.raises(ValueError):
        build_comparison_table(label="Empty", host=_cubic("Host", 5.0), inputs=[], jobs=[])


def test_comparison_inputs_skip_a_job_whose_structure_is_gone(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "inputs.mufinder", "Inputs")
    kept = _cubic("Relaxed", 5.1)
    service.add_structure(document, kept)

    inputs = comparison_inputs(document, [_job("gone", _cubic("Gone", 5.2)), _job("kept", kept)])

    assert [item.label for item in inputs] == ["DFT (kept)"]
    assert inputs[0].structure is kept


def test_parameter_differences_cover_only_the_jobs_that_have_a_column() -> None:
    host = _cubic("Host", 5.0)
    first = _cubic("First", 5.1)
    third = _cubic("Third", 5.2)
    jobs = [
        _job("first", first, cut_off_energy=600, only_the_gone_job_differs=1),
        _job("gone", _cubic("Gone", 5.3), cut_off_energy=700, only_the_gone_job_differs=2),
        _job("third", third, cut_off_energy=800, only_the_gone_job_differs=1),
    ]
    inputs = [
        DftComparisonInput(label=f"DFT ({label})", structure=structure, structure_id=structure.id)
        for label, structure in (("first", first), ("third", third))
    ]

    table = build_comparison_table(label="Table", host=host, inputs=inputs, jobs=jobs)

    assert table.dft_labels == ["DFT (first)", "DFT (third)"]
    assert table.result_data["parameter_differences"] == [
        {"name": "Cutoff Energy (eV)", "values": ["600", "800"]}
    ]


def test_parameter_differences_need_two_jobs_and_list_only_what_differs() -> None:
    structure = _cubic("Relaxed", 5.1)
    same = _job("a", structure, xc_functional="PBE", cut_off_energy=600)
    other = _job("b", structure, xc_functional="PBE", cut_off_energy=800)

    assert parameter_difference_rows([same]) == []
    assert parameter_difference_rows([same, other]) == [
        {"name": "Cutoff Energy (eV)", "values": ["600", "800"]}
    ]


def test_parameter_differences_fallback_includes_fix_all_cell_and_human_labels() -> None:
    structure = _cubic("Relaxed", 5.1)
    free = _job(
        "free",
        structure,
        fix_all_cell=False,
        kpoint_mp_grid=[4, 4, 6],
        kpoint_mp_spacing=None,
    )
    fixed = _job(
        "fixed",
        structure,
        fix_all_cell=True,
        kpoint_mp_grid=None,
        kpoint_mp_spacing=ValueWithUnit(0.05, "1/ang"),
    )

    assert parameter_difference_rows([free, fixed]) == [
        {"name": "Fix All Cell", "values": ["False", "True"]},
        {"name": "K-Point MP Grid", "values": ["4×4×6", UNSET_PARAMETER_TEXT]},
        {"name": "K-Point MP Spacing (Å⁻¹)", "values": [UNSET_PARAMETER_TEXT, "0.05"]},
    ]


def test_parameter_differences_read_rendered_cell_and_param_files_from_disk(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "disk_diffs.mufinder", "DiskDiffs")
    relaxed_a = _cubic("Relaxed A", 5.1)
    relaxed_b = _cubic("Relaxed B", 5.2)
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)

    job_a = Job(
        label="pristine_relax_a",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="pristine_relax_b",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    document.jobs[job_a.id] = job_a
    document.jobs[job_b.id] = job_b

    dir_a = tmp_path / "jobs" / "a"
    dir_b = tmp_path / "jobs" / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    # Geometry blocks differ (unit cell vs supercell) and must be excluded;
    # identical formatted values (600 eV vs 600.0 eV) must not appear as diffs.
    (dir_a / "seed_a.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n5.0 0 0\n0 5.0 0\n0 0 5.0\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
        "FIX_ALL_CELL : FALSE\n"
        "KPOINT_MP_GRID : 4 4 6\n"
        "SYMMETRY_GENERATE\n",
        encoding="utf-8",
    )
    (dir_a / "seed_a.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\n"
        "XC_FUNCTIONAL : PBE\n"
        "CUT_OFF_ENERGY : 600 eV\n"
        "ELEC_ENERGY_TOL : 1e-6 eV\n",
        encoding="utf-8",
    )

    (dir_b / "seed_b.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n10.0 0 0\n0 10.0 0\n0 0 10.0\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\nSi 0.5 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
        "FIX_ALL_CELL : TRUE\n"
        "KPOINT_MP_GRID : 2 2 3\n",
        encoding="utf-8",
    )
    # Includes a Continue-relaxation edit (GEOM_FORCE_TOL) and different cutoff/basis.
    (dir_b / "seed_b.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\n"
        "XC_FUNCTIONAL : PBE\n"
        "BASIS_PRECISION : FINE\n"
        "ELEC_ENERGY_TOL : 1.0e-06 eV\n"
        "GEOM_FORCE_TOL : 0.01 eV/ang\n",
        encoding="utf-8",
    )

    directories = {job_a.id: dir_a, job_b.id: dir_b}
    seeds = {job_a.id: "seed_a", job_b.id: "seed_b"}
    completed = [
        _job("unit_free", relaxed_a, job_id=job_a.id, fix_all_cell=False),
        _job("super_fixed", relaxed_b, job_id=job_b.id, fix_all_cell=True),
    ]

    rows = parameter_difference_rows(
        completed,
        document=document,
        job_output_directory=lambda record: directories.get(record.id),
        job_seed_name=lambda record: seeds[record.id],
    )

    assert rows == [
        {"name": "Basis Precision", "values": [UNSET_PARAMETER_TEXT, "FINE"]},
        {"name": "Cutoff Energy (eV)", "values": ["600", UNSET_PARAMETER_TEXT]},
        {"name": "Fix All Cell", "values": ["False", "True"]},
        {"name": "Generate Symmetry", "values": ["True", UNSET_PARAMETER_TEXT]},
        {"name": "Geometry Force Tolerance (eV/Å)", "values": [UNSET_PARAMETER_TEXT, "0.01"]},
        {"name": "K-Point MP Grid", "values": ["4×4×6", "2×2×3"]},
    ]


@pytest.mark.parametrize(
    ("value", "display"),
    [
        (ValueWithUnit(600.0, "eV"), "600 eV"),
        (
            BlockSection(name="EXTERNAL_PRESSURE", rows=("0 0 0", "0 0", "0")),
            "0 0 0; 0 0; 0",
        ),
        ([1, 2, 3], "1, 2, 3"),
        ({"x": 1, "y": 2}, "x=1, y=2"),
        (None, UNSET_PARAMETER_TEXT),
        (True, "True"),
    ],
)
def test_parameter_differences_format_each_kind_of_value(value: object, display: str) -> None:
    structure = _cubic("Relaxed", 5.1)
    rows = parameter_difference_rows(
        [_job("a", structure, keyword=value), _job("b", structure, keyword="other")]
    )

    assert rows == [{"name": "KEYWORD", "values": [display, "other"]}]


def test_parameter_differences_resolve_disk_files_from_document_without_callbacks(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "default_paths.mufinder", "DefaultPaths")
    relaxed_a = _cubic("Relaxed A", 5.1)
    relaxed_b = _cubic("Relaxed B", 5.2)
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)

    job_a = Job(
        label="pristine_relax_a",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="pristine_relax_b",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    document.jobs[job_a.id] = job_a
    document.jobs[job_b.id] = job_b
    definition = CalculationDefinition(
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "output_directory": "files/pristine_relaxation",
            "job_ids_by_label": {"a": str(job_a.id), "b": str(job_b.id)},
        },
    )
    document.calculations[definition.id] = definition

    for label, seed, cutoff in (
        ("a", job_a.label, "600 eV"),
        ("b", job_b.label, "750 eV"),
    ):
        folder = document.project_root / "files" / "pristine_relaxation" / seed
        folder.mkdir(parents=True)
        (folder / f"{seed}.cell").write_text("FIX_ALL_CELL : FALSE\n", encoding="utf-8")
        (folder / f"{seed}.param").write_text(
            f"TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : {cutoff}\n",
            encoding="utf-8",
        )

    rows = parameter_difference_rows(
        [_job("a", relaxed_a, job_id=job_a.id), _job("b", relaxed_b, job_id=job_b.id)],
        document=document,
    )

    assert rows == [{"name": "Cutoff Energy (eV)", "values": ["600", "750"]}]


def test_parameter_differences_mark_missing_disk_inputs_unavailable_without_false_diffs(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "mixed_sources.mufinder", "MixedSources")
    relaxed_a = _cubic("Relaxed A", 5.1)
    relaxed_b = _cubic("Relaxed B", 5.2)
    relaxed_c = _cubic("Relaxed C", 5.3)
    for structure in (relaxed_a, relaxed_b, relaxed_c):
        service.add_structure(document, structure)

    job_a = Job(
        label="relax_a",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="relax_b",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_c = Job(
        label="relax_c",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    for record in (job_a, job_b, job_c):
        document.jobs[record.id] = record

    dir_a = tmp_path / "jobs" / "a"
    dir_b = tmp_path / "jobs" / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    (dir_a / "relax_a.cell").write_text("FIX_ALL_CELL : FALSE\n", encoding="utf-8")
    (dir_a / "relax_a.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCONTINUATION : DEFAULT\nCUT_OFF_ENERGY : 600 eV\n",
        encoding="utf-8",
    )
    (dir_b / "relax_b.cell").write_text("FIX_ALL_CELL : FALSE\n", encoding="utf-8")
    (dir_b / "relax_b.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCONTINUATION : DEFAULT\nCUT_OFF_ENERGY : 800 eV\n"
        "BASIS_PRECISION : FINE\n",
        encoding="utf-8",
    )

    directories = {job_a.id: dir_a, job_b.id: dir_b}
    completed = [
        _job("a", relaxed_a, job_id=job_a.id, fix_all_cell=False),
        _job("b", relaxed_b, job_id=job_b.id, fix_all_cell=False),
        # job_c has no disk files and no stored parameter overrides, only fix_all_cell=False.
        _job("c", relaxed_c, job_id=job_c.id, fix_all_cell=False),
    ]

    rows = parameter_difference_rows(
        completed,
        document=document,
        job_output_directory=lambda record: directories.get(record.id),
        job_seed_name=lambda record: record.label,
    )

    # TASK and CONTINUATION are omitted (not false diffs); real diffs mark job_c Unavailable.
    assert rows == [
        {
            "name": "Basis Precision",
            "values": [UNSET_PARAMETER_TEXT, "FINE", UNAVAILABLE_PARAMETER_TEXT],
        },
        {
            "name": "Cutoff Energy (eV)",
            "values": ["600", "800", UNAVAILABLE_PARAMETER_TEXT],
        },
    ]


def test_parameter_differences_preserve_case_for_file_references_and_show_block_contents(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "case_and_blocks.mufinder", "CaseAndBlocks")
    relaxed_a = _cubic("Relaxed A", 5.1)
    relaxed_b = _cubic("Relaxed B", 5.2)
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)

    job_a = Job(
        label="relax_a",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="relax_b",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    document.jobs[job_a.id] = job_a
    document.jobs[job_b.id] = job_b

    dir_a = tmp_path / "jobs" / "a"
    dir_b = tmp_path / "jobs" / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    (dir_a / "relax_a.cell").write_text(
        "%BLOCK SPECIES_POT\nSi Si_A.recpot\n%ENDBLOCK SPECIES_POT\n"
        "%BLOCK KPOINTS_LIST\n0.0 0.0 0.0 0.5\n0.5 0.5 0.5 0.5\n%ENDBLOCK KPOINTS_LIST\n",
        encoding="utf-8",
    )
    (dir_a / "relax_a.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCONTINUATION : runA.check\n",
        encoding="utf-8",
    )

    (dir_b / "relax_b.cell").write_text(
        "%BLOCK SPECIES_POT\nSi Si_a.recpot\n%ENDBLOCK SPECIES_POT\n"
        "%BLOCK KPOINTS_LIST\n0.0 0.0 0.0 0.25\n0.25 0.25 0.25 0.75\n%ENDBLOCK KPOINTS_LIST\n",
        encoding="utf-8",
    )
    (dir_b / "relax_b.param").write_text(
        "TASK : geometryoptimization\nCONTINUATION : runa.check\n",
        encoding="utf-8",
    )

    directories = {job_a.id: dir_a, job_b.id: dir_b}
    rows = parameter_difference_rows(
        [_job("a", relaxed_a, job_id=job_a.id), _job("b", relaxed_b, job_id=job_b.id)],
        document=document,
        job_output_directory=lambda record: directories.get(record.id),
        job_seed_name=lambda record: record.label,
    )

    assert rows == [
        {"name": "Continuation", "values": ["runA.check", "runa.check"]},
        {
            "name": "K-Points List",
            "values": [
                "0.0 0.0 0.0 0.5; 0.5 0.5 0.5 0.5",
                "0.0 0.0 0.0 0.25; 0.25 0.25 0.25 0.75",
            ],
        },
        {"name": "Species Potentials", "values": ["Si Si_A.recpot", "Si Si_a.recpot"]},
    ]


def test_parameter_differences_read_surviving_param_when_cell_is_missing(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "partial_files.mufinder", "PartialFiles")
    relaxed_a = _cubic("Relaxed A", 5.1)
    relaxed_b = _cubic("Relaxed B", 5.2)
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)

    job_a = Job(
        label="relax_a",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    job_b = Job(
        label="relax_b",
        calc_type="castep_pristine_relaxation",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        status=JobStatus.COMPLETED,
    )
    document.jobs[job_a.id] = job_a
    document.jobs[job_b.id] = job_b

    dir_a = tmp_path / "jobs" / "a"
    dir_b = tmp_path / "jobs" / "b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    # job_a is missing its .cell file, but keeps its .param with a continued cutoff change.
    (dir_a / "relax_a.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 750 eV\n",
        encoding="utf-8",
    )
    # job_b has both .cell and .param on disk.
    (dir_b / "relax_b.cell").write_text(
        "FIX_ALL_CELL : FALSE\nSYMMETRY_GENERATE\n",
        encoding="utf-8",
    )
    (dir_b / "relax_b.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 600 eV\n",
        encoding="utf-8",
    )

    directories = {job_a.id: dir_a, job_b.id: dir_b}
    rows = parameter_difference_rows(
        [
            _job("a", relaxed_a, job_id=job_a.id, fix_all_cell=True, cut_off_energy=600),
            _job("b", relaxed_b, job_id=job_b.id, fix_all_cell=False, cut_off_energy=600),
        ],
        document=document,
        job_output_directory=lambda record: directories.get(record.id),
        job_seed_name=lambda record: record.label,
    )

    # Surviving .param cutoff (750 eV) wins over stale fallback (600); missing .cell
    # falls back to fix_all_cell=True without falsely flagging SYMMETRY_GENERATE.
    assert rows == [
        {"name": "Cutoff Energy (eV)", "values": ["750", "600"]},
        {"name": "Fix All Cell", "values": ["True", "False"]},
    ]


def test_parameter_differences_keep_long_blocks_distinguishable_across_three_jobs(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "three_blocks.mufinder", "ThreeBlocks")
    structures = [_cubic(f"Relaxed {i}", 5.0 + 0.1 * i) for i in range(3)]
    jobs = []
    directories: dict[object, Path] = {}
    for index, structure in enumerate(structures):
        service.add_structure(document, structure)
        record = Job(
            label=f"relax_{index}",
            calc_type="castep_pristine_relaxation",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            status=JobStatus.COMPLETED,
        )
        document.jobs[record.id] = record
        folder = tmp_path / "jobs" / f"j{index}"
        folder.mkdir(parents=True)
        directories[record.id] = folder
        jobs.append(_job(f"j{index}", structure, job_id=record.id))

    # Jobs 0 and 1 agree on rows 1-5 and differ on row 6; job 2 differs on rows 1-4.
    base_rows = [
        "0.0 0.0 0.0 0.1",
        "0.1 0.0 0.0 0.1",
        "0.2 0.0 0.0 0.1",
        "0.3 0.0 0.0 0.1",
        "0.4 0.0 0.0 0.1",
    ]
    kpoints_per_job = [
        [*base_rows, "0.5 0.0 0.0 0.5"],
        [*base_rows, "0.5 0.5 0.5 0.5"],
        [
            "0.0 0.1 0.0 0.1",
            "0.1 0.1 0.0 0.1",
            "0.2 0.1 0.0 0.1",
            "0.3 0.1 0.0 0.1",
            "0.4 0.0 0.0 0.1",
            "0.5 0.0 0.0 0.5",
        ],
    ]
    for job, kpoints in zip(jobs, kpoints_per_job, strict=True):
        record = document.jobs[job.job_id]
        folder = directories[record.id]
        body = "\n".join(kpoints)
        (folder / f"{record.label}.cell").write_text(
            f"%BLOCK KPOINTS_LIST\n{body}\n%ENDBLOCK KPOINTS_LIST\n",
            encoding="utf-8",
        )
        (folder / f"{record.label}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\n",
            encoding="utf-8",
        )

    rows = parameter_difference_rows(
        jobs,
        document=document,
        job_output_directory=lambda record: directories.get(record.id),
        job_seed_name=lambda record: record.label,
    )

    assert len(rows) == 1
    assert rows[0]["name"] == "K-Points List"
    values = rows[0]["values"]
    assert isinstance(values, list)
    assert len(set(values)) == 3
    assert "row 6: 0.5 0.0 0.0 0.5" in values[0]
    assert "row 6: 0.5 0.5 0.5 0.5" in values[1]


def test_a_new_table_reloads_without_definitions(tmp_path: Path) -> None:
    service = ProjectService()
    root = tmp_path / "values_only.mufinder"
    document = service.create_project(root, "ValuesOnly")
    host = _cubic("Host", 5.0)
    relaxed = _cubic("Relaxed", 5.1)
    service.add_structure(document, host)
    service.add_structure(document, relaxed)
    table = build_comparison_table(
        label="Comparison 1",
        host=host,
        inputs=[DftComparisonInput(label="DFT (a)", structure=relaxed, structure_id=relaxed.id)],
        jobs=[_job("a", relaxed)],
    )
    service.add_comparison_table(document, table)
    service.save_project(document)

    stored = json.loads(
        (root / "entities" / "comparison_tables" / f"{table.id}.json").read_text(encoding="utf-8")
    )
    assert "metric_definitions" not in json.dumps(stored)

    loaded = service.load_project(root).comparison_tables[table.id]
    assert isinstance(loaded, ComparisonTable)
    assert loaded.result_data["dft_columns"][0]["values"]["a"]["display"] == "5.1 (+2.00 %)"


def test_a_relaxed_cell_change_holds_what_a_table_of_the_two_stores() -> None:
    host = _cubic("Host", 5.0)
    relaxed = Structure(
        label="Relaxed",
        lattice_vectors=[[10.1, 0.0, 0.0], [0.0, 5.05, 0.0], [0.0, 0.0, 5.05]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
    )
    label = "DFT (alpha)"

    change = relaxed_cell_change(host, relaxed, label=label)
    table = build_comparison_table(
        label="Comparison 1",
        host=host,
        inputs=[DftComparisonInput(label=label, structure=relaxed, structure_id=relaxed.id)],
        jobs=[_job("alpha", relaxed)],
    )

    experimental = table.result_data["experimental_values"]
    (column,) = table.result_data["dft_columns"]
    for key in LATTICE_METRIC_KEYS:
        assert change.lattice_before[key] == experimental[key]["value"]
        assert change.lattice_after[key] == column["values"][key]["value"]
    # A supercell's lattice is read per host cell.
    assert change.lattice_after["a"] == pytest.approx(5.05)
    assert change.rmsd_A == column["values"]["rmsd"]["value"]
    assert change.max_displacement_A == column["values"]["max_displacement"]["value"]
    assert change.space_group_before == experimental["space_group"]["display"]
    assert change.space_group_after == column["values"]["space_group"]["display"]
    assert change.same_space_group is column["values"]["space_group_match"]["value"]
    assert change.notes == tuple(
        warning.removeprefix(f"{label}: ") for warning in table.result_data["warnings"]
    )
    assert "2 × 1 × 1 supercell; its lattice parameters are shown per host cell." in change.notes
