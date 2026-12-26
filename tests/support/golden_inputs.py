"""Deterministic input builders for CASTEP golden-rendering characterization.

Each ``build_*`` function returns a list of ``(job_name, JobSpec)`` pairs. The
same builders are used both to (re)generate golden ``.cell`` / ``.param`` files
and to compare against them, so the fixtures cannot drift from the code.

Inputs are fully self-contained: no network, no CASTEP binary, no
``castep_keywords.json``. All UUIDs used by adapters live only in job
``provenance`` (never rendered), so ``render_job`` output is deterministic.

Run ``python -m tests.support.golden_inputs`` to (re)write the golden files
under ``tests/data/golden_inputs/`` after eyeballing the change.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID

import mufinder.castep_io.schema as _schema_module
from mufinder.app.adapter_common import build_workflow_settings_template
from mufinder.app.convergence_adapter import expand_convergence_jobs
from mufinder.app.convergence_types import ConvergenceConfig
from mufinder.app.relaxation_adapter import (
    expand_muon_relaxation_jobs,
    expand_pristine_relaxation_jobs,
)
from mufinder.app.relaxation_types import (
    MuonRelaxationConfig,
    MuonRelaxationRow,
    PristineRelaxationConfig,
    PristineRelaxationRow,
)
from mufinder.app.uep_adapter import expand_uep_jobs
from mufinder.app.uep_types import UepConfig, UepSourceRow
from mufinder.castep_io.cell_parser import parse_cell_text
from mufinder.castep_io.types import AtomicPosition, LatticeCart, PositionBlock
from mufinder.domain.models import Structure
from mufinder.services.relaxed_structure_spins import apply_relaxed_cell_spins
from mufinder.workflow.bridge import structure_to_spec
from mufinder.workflow.energy_barriers import (
    NudgedElasticBandJobConfig,
    NudgedElasticBandSource,
    expand_nudged_elastic_band_jobs,
)
from mufinder.workflow.quantum import (
    QuantumPhononJobConfig,
    QuantumPhononSource,
    expand_quantum_phonon_jobs,
)
from mufinder.workflow.renderer import render_job
from mufinder.workflow.types import JobSpec, StructureSpec

GOLDEN_DIR = Path("tests/data/golden_inputs")

# Schema globals snapshotted/restored around the starter-catalog pin; mirrors
# the autouse isolation fixture in tests/conftest.py.
_SCHEMA_GLOBAL_NAMES = (
    "CELL_KEYWORDS",
    "PARAM_KEYWORDS",
    "SOURCE_KEYWORDS",
    "SCHEMA",
    "CELL_SERIALIZATION_ORDER",
    "PARAM_SERIALIZATION_ORDER",
    "SERIALIZATION_INDEX",
    "CATALOG_SOURCE_INFO",
    "CATALOG_ISSUE",
    "CATALOG_CASTEP_VERSION",
    "_candidate_catalog_sources",
)

# Fixed UUIDs so provenance is stable; these are never rendered into cell/param.
_SITE_A = UUID("00000000-0000-0000-0000-0000000000a1")
_SITE_B = UUID("00000000-0000-0000-0000-0000000000b2")
_RUN_A = UUID("00000000-0000-0000-0000-0000000000c3")
_RUN_B = UUID("00000000-0000-0000-0000-0000000000d4")
_JOB_A = UUID("00000000-0000-0000-0000-0000000000e5")
_JOB_B = UUID("00000000-0000-0000-0000-0000000000f6")


def _si_structure() -> Structure:
    return Structure(
        label="Si",
        lattice_vectors=[[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )


def _relaxed_muon_structure() -> Structure:
    from mufinder.domain.enums import WorkflowStage

    return Structure(
        label="relaxed site",
        origin="muon_relaxation",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
    )


def _relaxed_from_out_cell(label: str, origin: str, out_cell_text: str) -> Structure:
    """A relaxed structure as a completed relaxation derives it from its ``-out.cell``.

    Mirrors ``upsert_job_derived_structure``: geometry from the parsed cell, and
    its ``SPIN=`` values stored through ``apply_relaxed_cell_spins``.
    """

    cell = parse_cell_text(out_cell_text)
    structure = Structure(
        label=label,
        origin=origin,
        lattice_vectors=[list(vector) for vector in cell.lattice_vectors],
        species=list(cell.species),
        fractional_positions=[list(position) for position in cell.fractional_positions],
        properties={"source_workflow_stage": origin},
    )
    apply_relaxed_cell_spins(structure, cell)
    return structure


# A spin-polarised bcc Fe relaxation's -out.cell, and a muon relaxation in it.
_FE_PRISTINE_OUT_CELL = """
%BLOCK LATTICE_CART
ang
2.87 0.0 0.0
0.0 2.87 0.0
0.0 0.0 2.87
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Fe 0.0 0.0 0.0 SPIN= 2.200
Fe 0.5 0.5 0.5 SPIN= 2.200
%ENDBLOCK POSITIONS_FRAC
"""


def _fe_muon_out_cell(*, muon_spin: str) -> str:
    return f"""
%BLOCK LATTICE_CART
ang
2.87 0.0 0.0
0.0 2.87 0.0
0.0 0.0 2.87
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Fe 0.0 0.0 0.0 SPIN= 2.200
Fe 0.5 0.5 0.5 SPIN= 2.200
H:mu 0.5 0.25 0.0 SPIN= {muon_spin}
%ENDBLOCK POSITIONS_FRAC
"""


# --------------------------------------------------------------------------
# Convergence
# --------------------------------------------------------------------------
def build_convergence_cutoff() -> list[tuple[str, JobSpec]]:
    config = ConvergenceConfig(
        sweep_parameter="cut_off_energy",
        sweep_values=(300.0, 400.0),
        shared_params={
            "task": "SINGLEPOINT",
            "xc_functional": "PBE",
            "max_scf_cycles": 80,
            "kpoint_mp_grid": (4, 4, 4),
        },
        name_prefix="convergence",
    )
    jobs = expand_convergence_jobs(structure=structure_to_spec(_si_structure()), config=config).jobs
    return [(job.name, job) for job in jobs]


def build_convergence_kpoint() -> list[tuple[str, JobSpec]]:
    config = ConvergenceConfig(
        sweep_parameter="kpoint_mp_grid",
        sweep_values=((2, 2, 2), (4, 4, 4)),
        shared_params={
            "task": "SINGLEPOINT",
            "xc_functional": "PBE",
            "cut_off_energy": 400.0,
        },
        name_prefix="convergence",
    )
    jobs = expand_convergence_jobs(structure=structure_to_spec(_si_structure()), config=config).jobs
    return [(job.name, job) for job in jobs]


# --------------------------------------------------------------------------
# Relaxation
# --------------------------------------------------------------------------
def build_pristine_relaxation() -> list[tuple[str, JobSpec]]:
    config = PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=(
            PristineRelaxationRow(
                label="unit",
                fix_all_cell=True,
                supercell_matrix=None,
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
            # Supercell + rescaled k-point grid case.
            PristineRelaxationRow(
                label="super2x1x1",
                fix_all_cell=False,
                supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
                parameter_values={"task": "GEOMETRYOPTIMIZATION"},
            ),
        ),
    )
    host = _si_structure()
    expansion = expand_pristine_relaxation_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=host.lattice_vectors,
    )
    return [(job.name, job) for job in expansion.jobs]


def build_muon_relaxation() -> list[tuple[str, JobSpec]]:
    config = MuonRelaxationConfig(
        rows=(
            # Diamagnetic positive muon.
            MuonRelaxationRow(
                site_id=_SITE_A,
                label="site_a",
                initial_fractional_position=(0.2, 0.4, 0.6),
                charge_state="positive_muon",
            ),
            # Open-shell muonium (spin-seeded).
            MuonRelaxationRow(
                site_id=_SITE_B,
                label="site_b",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="muonium",
            ),
        )
    )
    host = _si_structure()
    expansion = expand_muon_relaxation_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=host.lattice_vectors,
    )
    return [(job.name, job) for job in expansion.jobs]


# --------------------------------------------------------------------------
# UEP
# --------------------------------------------------------------------------
def build_uep() -> list[tuple[str, JobSpec]]:
    config = UepConfig(
        name_prefix="uep",
        rows=(UepSourceRow(label="source_norelax", parameter_values={}),),
    )
    host = _si_structure()
    expansion = expand_uep_jobs(
        host_structure=host,
        config=config,
        project_cutoff_energy=650.0,
        project_kpoint_grid=(4, 4, 4),
        project_kpoint_reference_lattice=host.lattice_vectors,
    )
    return [(job.name, job) for job in expansion.jobs]


# --------------------------------------------------------------------------
# Quantum corrections
# --------------------------------------------------------------------------
def _quantum_source(*, muonium: bool) -> QuantumPhononSource:
    return QuantumPhononSource(
        label="mu1" if muonium else "site1",
        structure=structure_to_spec(_relaxed_muon_structure()),
        source_site_id=_SITE_A,
        source_relaxation_run_id=_RUN_A,
        source_relaxation_job_id=_JOB_A,
        charge_state="muonium" if muonium else "positive_muon",
        total_energy_eV=-10.0,
    )


def _fe_quantum_source(*, muonium: bool) -> QuantumPhononSource:
    # A relaxed muon in spin-polarised Fe: the phonon job inherits the
    # relaxation's host spins, and muonium keeps its +1 muon seed.
    relaxed = _relaxed_from_out_cell(
        "fe relaxed site",
        "muon_relaxation",
        _fe_muon_out_cell(muon_spin="1.000" if muonium else "0.000"),
    )
    return QuantumPhononSource(
        label="fe_mu1" if muonium else "fe_site1",
        structure=structure_to_spec(relaxed),
        source_site_id=_SITE_B,
        source_relaxation_run_id=_RUN_B,
        source_relaxation_job_id=_JOB_B,
        charge_state="muonium" if muonium else "positive_muon",
        total_energy_eV=-20.0,
    )


def build_quantum_phonon() -> list[tuple[str, JobSpec]]:
    # One job per site: the farmed positive-muon case pins NUM_FARMS, the
    # muonium case the neutral, spin-polarised, unfarmed inputs. The Fe cases
    # start from relaxed structures that carry their run's SPIN= values.
    jobs = expand_quantum_phonon_jobs(
        jobs=(
            QuantumPhononJobConfig(source=_quantum_source(muonium=False), num_farms=4),
            QuantumPhononJobConfig(source=_quantum_source(muonium=True)),
            # Spin-polarised as the source relaxation was; the Quantum Corrections
            # controller reads that from the relaxation's .param.
            QuantumPhononJobConfig(
                source=_fe_quantum_source(muonium=False),
                param_overrides=build_workflow_settings_template({"spin_polarized": True}).param,
            ),
            QuantumPhononJobConfig(source=_fe_quantum_source(muonium=True)),
        ),
        name_prefix="quantum_phonon",
    )
    return [(job.name, job) for job in jobs]


# --------------------------------------------------------------------------
# NEB (energy barriers)
# --------------------------------------------------------------------------
def _neb_reactant_spec(*, spin: bool) -> StructureSpec:
    return StructureSpec(
        lattice_cart=LatticeCart(
            vectors=((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
            unit="ang",
        ),
        positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.25, 0.25, 0.25)),
            )
        ),
        species=("Si", "H:mu"),
        atomic_spins=(1.0, -1.0, 0.0) if spin else None,
        label="reactant",
    )


def build_neb() -> list[tuple[str, JobSpec]]:
    # Non-spin case, with intermediate image.
    plain = NudgedElasticBandSource(
        label="siteA_to_siteB_path1_neb",
        charge_state="positive_muon",
        reactant_structure=_neb_reactant_spec(spin=False),
        product_positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.75, 0.25, 0.25)),
            )
        ),
        intermediate_positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.5, 0.25, 0.25)),
            )
        ),
        source_site_ids=(_SITE_A, _SITE_B),
        source_relaxation_run_ids=(_RUN_A, _RUN_B),
        source_relaxation_job_ids=(_JOB_A, _JOB_B),
        path_length_ang=2.0,
    )
    # Spin-polarized case, with intermediate image and seeded spins.
    spin = NudgedElasticBandSource(
        label="siteA_to_siteB_spin_neb",
        charge_state="positive_muon",
        reactant_structure=_neb_reactant_spec(spin=True),
        product_positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.75, 0.25, 0.25)),
            )
        ),
        intermediate_positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Si", (0.0, 0.0, 0.0)),
                AtomicPosition("Si", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.5, 0.25, 0.25)),
            )
        ),
        product_atomic_spins=(1.0, -1.0, 0.0),
        intermediate_atomic_spins=(1.0, -1.0, 0.0),
        source_site_ids=(_SITE_A, _SITE_B),
        source_relaxation_run_ids=(_RUN_A, _RUN_B),
        source_relaxation_job_ids=(_JOB_A, _JOB_B),
        path_length_ang=2.0,
    )
    # Task-farmed case: same band, split across CASTEP farms via NUM_FARMS.
    farmed = replace(plain, label="siteA_to_siteB_farmed_neb")
    # A band from a relaxed muon in spin-polarised Fe. As the Energy Barriers
    # controller does, every image takes the relaxed reactant's spins.
    fe_reactant = structure_to_spec(
        _relaxed_from_out_cell(
            "fe relaxed site", "muon_relaxation", _fe_muon_out_cell(muon_spin="0.000")
        )
    )
    fe_band = NudgedElasticBandSource(
        label="fe_siteA_to_siteB_neb",
        charge_state="positive_muon",
        reactant_structure=fe_reactant,
        product_positions_frac=PositionBlock(
            positions=(
                AtomicPosition("Fe", (0.0, 0.0, 0.0)),
                AtomicPosition("Fe", (0.5, 0.5, 0.5)),
                AtomicPosition("H:mu", (0.5, 0.0, 0.25)),
            )
        ),
        intermediate_positions_frac=None,
        product_atomic_spins=fe_reactant.atomic_spins,
        intermediate_atomic_spins=fe_reactant.atomic_spins,
        source_site_ids=(_SITE_A, _SITE_B),
        source_relaxation_run_ids=(_RUN_A, _RUN_B),
        source_relaxation_job_ids=(_JOB_A, _JOB_B),
        path_length_ang=1.0,
    )
    jobs = expand_nudged_elastic_band_jobs(
        jobs=[
            NudgedElasticBandJobConfig(source=plain),
            NudgedElasticBandJobConfig(source=spin),
            NudgedElasticBandJobConfig(source=farmed, num_farms=3),
            NudgedElasticBandJobConfig(source=fe_band),
        ],
        name_prefix="barrier",
    )
    return [(job.name, job) for job in jobs]


# --------------------------------------------------------------------------
# Workflows hosted on a relaxed magnetic pristine structure
# --------------------------------------------------------------------------
def build_relaxed_magnetic_host() -> list[tuple[str, JobSpec]]:
    # A relaxed pristine structure used as the host carries its run's spins
    # into the UEP and muon-relaxation jobs started from it.
    host = _relaxed_from_out_cell(
        "fe_pristine relaxed", "pristine_relaxation", _FE_PRISTINE_OUT_CELL
    )
    muon_config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=_SITE_A,
                label="fe_site_a",
                initial_fractional_position=(0.5, 0.25, 0.0),
                charge_state="positive_muon",
                parameter_values={"spin_polarized": True},
            ),
            MuonRelaxationRow(
                site_id=_SITE_B,
                label="fe_site_b",
                initial_fractional_position=(0.25, 0.25, 0.25),
                charge_state="muonium",
            ),
        )
    )
    muon_jobs = expand_muon_relaxation_jobs(
        host_structure=host,
        config=muon_config,
        project_cutoff_energy=600.0,
        project_kpoint_grid=(8, 8, 8),
        project_kpoint_reference_lattice=host.lattice_vectors,
    ).jobs
    uep_jobs = expand_uep_jobs(
        host_structure=host,
        config=UepConfig(
            name_prefix="uep",
            rows=(UepSourceRow(label="fe_relaxed", parameter_values={"spin_polarized": True}),),
        ),
        project_cutoff_energy=600.0,
        project_kpoint_grid=(8, 8, 8),
        project_kpoint_reference_lattice=host.lattice_vectors,
    ).jobs
    return [(job.name, job) for job in (*muon_jobs, *uep_jobs)]


# Workflow name -> builder. The workflow name is the golden subdirectory.
BUILDERS = {
    "convergence_cutoff": build_convergence_cutoff,
    "convergence_kpoint": build_convergence_kpoint,
    "pristine_relaxation": build_pristine_relaxation,
    "muon_relaxation": build_muon_relaxation,
    "uep": build_uep,
    "quantum_phonon": build_quantum_phonon,
    "neb": build_neb,
    "relaxed_magnetic_host": build_relaxed_magnetic_host,
}


_STARTER_SCHEMA_SNAPSHOT: dict[str, Any] | None = None


def _starter_schema_snapshot() -> dict[str, Any]:
    """Build and cache the bundled starter schema globals once per process."""

    global _STARTER_SCHEMA_SNAPSHOT
    if _STARTER_SCHEMA_SNAPSHOT is None:
        saved = {
            name: getattr(_schema_module, name)
            for name in _SCHEMA_GLOBAL_NAMES
            if hasattr(_schema_module, name)
        }
        try:
            # Suppress every catalog source so refresh falls back to the bundled
            # starter schema — the same path CI takes when no catalog is configured.
            _schema_module._candidate_catalog_sources = lambda: ()
            _schema_module.refresh_keyword_catalog(allow_fallback=True)
            _STARTER_SCHEMA_SNAPSHOT = {
                name: getattr(_schema_module, name)
                for name in _SCHEMA_GLOBAL_NAMES
                if name != "_candidate_catalog_sources" and hasattr(_schema_module, name)
            }
        finally:
            for name, value in saved.items():
                setattr(_schema_module, name, value)
            _schema_module._CATALOG_REVISION += 1
    return _STARTER_SCHEMA_SNAPSHOT


@contextmanager
def pinned_starter_catalog() -> Iterator[None]:
    """Pin the CASTEP keyword schema to the bundled starter catalog.

    Rendered keyword order follows the source order of the
    active keyword catalog, which differs between machines (an installed or
    overriding catalog vs CI's bundled starter catalog). Golden files must be generated and compared
    against the one catalog that is guaranteed identical everywhere: the
    bundled starter catalog. Prior schema state is always restored.
    """

    snapshot = _starter_schema_snapshot()
    saved_globals = {
        name: getattr(_schema_module, name)
        for name in _SCHEMA_GLOBAL_NAMES
        if hasattr(_schema_module, name)
    }
    # Copy top-level mutable mappings so an in-place mutation during one test
    # cannot corrupt the cached starter snapshot for subsequent callers.
    # The renderers read the order/schema live via schema.serialization_order()
    # and keyword_specs(), so swapping schema globals reaches them directly.
    cell_keywords = dict(snapshot["CELL_KEYWORDS"])
    param_keywords = dict(snapshot["PARAM_KEYWORDS"])
    installed: dict[str, Any] = {
        **snapshot,
        "CELL_KEYWORDS": cell_keywords,
        "PARAM_KEYWORDS": param_keywords,
        "SOURCE_KEYWORDS": dict(snapshot["SOURCE_KEYWORDS"]),
        "SCHEMA": {"cell": cell_keywords, "param": param_keywords},
        "SERIALIZATION_INDEX": {
            file: dict(index) for file, index in snapshot["SERIALIZATION_INDEX"].items()
        },
        "_candidate_catalog_sources": lambda: (),
    }
    for name, value in installed.items():
        setattr(_schema_module, name, value)
    _schema_module._CATALOG_REVISION += 1
    try:
        yield
    finally:
        for name, value in saved_globals.items():
            setattr(_schema_module, name, value)
        _schema_module._CATALOG_REVISION += 1


def iter_golden_cases():
    """Return (workflow, job_name, cell_text, param_text) for every golden job.

    Builds and renders under :func:`pinned_starter_catalog` so the output is
    machine-independent; returns a fully materialized list so the pin is
    released before the caller consumes the cases.
    """

    cases: list[tuple[str, str, str, str]] = []
    with pinned_starter_catalog():
        for workflow, builder in BUILDERS.items():
            for job_name, job in builder():
                cell_text, param_text = render_job(job)
                cases.append((workflow, job_name, cell_text, param_text))
    return cases


def write_golden_files(base_dir: Path = GOLDEN_DIR) -> list[Path]:
    """(Re)generate all golden files. Returns the list of written paths."""

    written: list[Path] = []
    for workflow, job_name, cell_text, param_text in iter_golden_cases():
        workflow_dir = base_dir / workflow
        workflow_dir.mkdir(parents=True, exist_ok=True)
        cell_path = workflow_dir / f"{job_name}.cell"
        param_path = workflow_dir / f"{job_name}.param"
        cell_path.write_text(cell_text, encoding="utf-8")
        param_path.write_text(param_text, encoding="utf-8")
        written.extend([cell_path, param_path])
    return written


if __name__ == "__main__":
    paths = write_golden_files()
    for path in paths:
        print(path)
