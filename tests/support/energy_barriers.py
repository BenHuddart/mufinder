"""Energy Barriers projects with paths, bands and transition states, for the controller tests."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import numpy as np

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition as _CalculationDefinition
from mufinder.domain.models import CalculationRun, Job
from mufinder.domain.models import MuonSite as _MuonSite
from mufinder.domain.models import Result as _Result
from mufinder.domain.models import Structure as _Structure
from mufinder.science.energy_barriers import TransitionStateCandidate
from mufinder.science.wyckoff_analysis import SymmetryLocus
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE


def seed_energy_barriers_document(
    service: ProjectService, tmp_path: Path, *, row_settings=None, paths: int = 1
):
    """Seed a document with a host, two relaxed endpoints, generated paths in the
    Energy Barriers form state, and a NEB definition holding them.

    The first path is keyed ``source-key``; with ``paths`` > 1 the others are
    keyed ``source-key-2`` and on, between the same endpoints. ``row_settings``
    is stored as the first path's configuration. Returns the document, the
    definition, the first path's source and the output folder.
    """

    document = service.create_project(tmp_path / "eb_mat.mufinder", "EBMat")
    host = _Structure(
        label="host",
        origin="imported",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    document.structures[host.id] = host
    document.project.host_structure_id = host.id

    ids: dict[str, dict[str, str]] = {}
    for side, label, muon in (("reactant", "siteA", 0.25), ("product", "siteB", 0.75)):
        relaxed = _Structure(
            label=f"{label} relaxed",
            origin="muon_relaxation",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si", "H:mu"],
            fractional_positions=[[0.98, 0.0, 0.0], [0.52, 0.5, 0.5], [muon, 0.25, 0.25]],
            parent_structure_id=host.id,
            properties={
                "atomic_spins": [1.0, -1.0, 0.0],
                "source_workflow_stage": "muon_relaxation",
            },
        )
        document.structures[relaxed.id] = relaxed
        job = service.add_job(
            document,
            label=f"mu-{label}",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
        )
        job.status = JobStatus.COMPLETED
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
        result = _Result(calculation_run_id=run.id, derived_structure_ids=[relaxed.id])
        run.result_id = result.id
        document.runs[run.id] = run
        document.results[result.id] = result
        site = _MuonSite(
            label=label, status="relaxed", relaxation_run_id=run.id, source_structure_id=host.id
        )
        document.sites[site.id] = site
        ids[side] = {
            "site": str(site.id),
            "run": str(run.id),
            "job": str(job.id),
            "structure": str(relaxed.id),
        }

    source = {
        "key": "source-key",
        "label": "siteA_to_siteB_path1",
        "path_index": 1,
        **{
            f"{side}_{field}_id": value
            for side, fields in ids.items()
            for field, value in fields.items()
        },
        "path_start_fractional": [0.25, 0.25, 0.25],
        "path_end_fractional": [0.75, 0.25, 0.25],
        "path_length_ang": 2.5,
        "charge_state": "positive_muon",
    }
    sources = [source] + [
        {
            **source,
            "key": f"source-key-{index}",
            "label": f"siteA_to_siteB_path{index}",
            "path_index": index,
        }
        for index in range(2, paths + 1)
    ]
    document.ui_state["energy_barriers_form"] = {
        "generated_sources": [dict(entry) for entry in sources]
    }
    output_root = document.project_root / "files" / "energy_barriers_neb"
    configuration: dict[str, object] = {"method": "NEB", "sources": sources}
    if row_settings is not None:
        configuration["row_settings"] = {"source-key": row_settings}
    definition = _CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type="castep_nudged_elastic_band_set",
        parameters={
            "output_directory": "files/energy_barriers_neb",
            "job_ids_by_label": {},
            "configuration": configuration,
        },
    )
    document.calculations[definition.id] = definition
    return document, definition, source, output_root


#: A finished seven-image band, as CASTEP writes it to a ``.ts`` file.
NEB_TS_FIXTURE = Path(__file__).parent.parent / "fixtures" / "neb_path.ts"


def write_neb_log(
    ts_path: Path, *, climbing_images: tuple[int, ...] = (3,), converged: bool = True
) -> Path:
    """Write the CASTEP log beside a band, saying which images climbed and whether it converged.

    :data:`NEB_TS_FIXTURE`'s highest image is number 3, counting the reactant as 0.
    """

    lines = [f" Using climbing image: {image:8d}" for image in climbing_images]
    if converged:
        lines.append(" Convergence achieved in    3 iterations")
    log = ts_path.with_suffix(".castep")
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log


def mark_converged_neb_peak(
    document: ProjectDocument, source_key: str, *, force_tolerance: float | None = None
) -> None:
    """Record an unrelaxed transition state's geometry as a converged NEB peak, as a save does."""

    from mufinder.services.source_candidates import phonon_source_candidate_by_key

    candidate = phonon_source_candidate_by_key(document, source_key)
    candidate.site.properties["transition_state"]["converged_neb_peak"] = {
        "charge_state": candidate.charge_state,
        "geometry_fingerprint": candidate.geometry_fingerprint,
        **({} if force_tolerance is None else {"force_tolerance_eV_per_A": force_tolerance}),
    }


def neb_job(service: ProjectService, document: ProjectDocument, label: str, calc_type: str) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=calc_type,
    )


def add_band(
    service: ProjectService, document: ProjectDocument, ts_path: Path | str = "/tmp/barrier.ts"
) -> tuple[Job, _Result]:
    """Add a completed NEB job whose result reads its band from ``ts_path``."""

    job = neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = _Result(
        calculation_run_id=run.id,
        result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        data={"transition_state_file": str(ts_path), "image_energies_eV": [-1.0, -0.8, -0.9]},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    return job, result


def seed_relaxed_transition_state(
    service: ProjectService,
    document,
    *,
    name: str = "TS 1",
    host_fractional: tuple[float, float, float] = (0.5, 0.25, 0.25),
    total_energy_eV: float | None = -99.95,
    charge_state: str = "positive_muon",
    phonon_zpe_eV: float | None = None,
    phonon_scope: str = "muon_only",
    phonon_file: Path | None = None,
    muon_constraint: str | None = None,
):
    """Save a transition state in the Site catalogue and relax it in ``charge_state``.

    With ``phonon_zpe_eV`` or ``phonon_file``, also bind a completed muon
    Hessian to it in Quantum Corrections. ``muon_constraint`` (``"symmetry"`` or
    ``"fixed"``) is recorded on the relaxation's result as the constraint the run
    was written with. Returns the record, its relaxation job, its relaxed
    structure and the Hessian result (or ``None``).
    """

    from mufinder.services.stopping_sites import (
        create_transition_state_site,
        reconcile_stopping_sites,
    )
    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

    host = document.structures[document.project.host_structure_id]
    record = create_transition_state_site(
        document,
        host_fractional,
        name=name,
        charge_state=charge_state,
        origin="manual",
    )
    muon_site = document.sites[record.representative_site_id]
    relaxed = _Structure(
        label=f"{name} relaxed",
        origin="muon_relaxation",
        lattice_vectors=[list(row) for row in host.lattice_vectors],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[
            [0.98, 0.0, 0.0],
            [0.52, 0.5, 0.5],
            [float(host_fractional[0]), float(host_fractional[1]), float(host_fractional[2])],
        ],
        parent_structure_id=host.id,
        properties={
            "atomic_spins": [1.0, -1.0, 0.0],
            "source_workflow_stage": "muon_relaxation",
        },
    )
    document.structures[relaxed.id] = relaxed
    calc_type = (
        "castep_muonium_relaxation"
        if charge_state == "muonium"
        else "castep_positivemuon_relaxation"
    )
    job = service.add_job(
        document,
        label=f"mu-{name.replace(' ', '_').lower()}",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=calc_type,
    )
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result_data: dict[str, object] = {}
    if total_energy_eV is not None:
        result_data["final_energy_eV"] = total_energy_eV
    if muon_constraint is not None:
        result_data["muon_constraint"] = muon_constraint
        result_data["workflow_owns_ionic_constraints"] = True
    result = _Result(
        calculation_run_id=run.id,
        derived_structure_ids=[relaxed.id],
        data=result_data,
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    muon_site.status = "relaxed"
    muon_site.relaxation_run_id = run.id
    if total_energy_eV is not None:
        muon_site.total_energy_eV = total_energy_eV
    record.representative_job_id = job.id
    reconcile_stopping_sites(document)

    phonon_result = None
    if phonon_zpe_eV is not None or phonon_file is not None:
        phonon_job = service.add_job(
            document,
            label=f"phonon-{name.replace(' ', '_').lower()}",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        phonon_job.status = JobStatus.COMPLETED
        phonon_run = CalculationRun(
            job_id=phonon_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        pdata: dict[str, object] = {
            "phonon_scope": phonon_scope,
            "source_relaxation_run_id": str(run.id),
            "muon_frequencies_cm": [-350.0, 1100.0, 1300.0],
        }
        if phonon_zpe_eV is not None:
            pdata["muon_zpe_total_eV"] = phonon_zpe_eV
        if phonon_file is not None:
            pdata["phonon_file"] = str(phonon_file)
        phonon_result = _Result(
            calculation_run_id=phonon_run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data=pdata,
        )
        phonon_run.result_id = phonon_result.id
        document.runs[phonon_run.id] = phonon_run
        document.results[phonon_result.id] = phonon_result
        qdef = next(
            (
                defn
                for defn in document.calculations.values()
                if defn.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
                and defn.calc_type == QUANTUM_PHONON_SET_CALC_TYPE
            ),
            None,
        )
        if qdef is None:
            qdef = _CalculationDefinition(
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
                parameters={"phonon_job_ids_by_label": {}},
            )
            document.calculations[qdef.id] = qdef
        qdef.parameters.setdefault("phonon_job_ids_by_label", {})[record.source_key] = str(
            phonon_job.id
        )

    return record, job, relaxed, phonon_result


def attach_endpoint_energies_and_zpe(
    service: ProjectService,
    document,
    source: dict,
    *,
    reactant_energy_eV: float = -100.0,
    product_energy_eV: float = -100.0,
    reactant_zpe_eV: float | None = None,
    product_zpe_eV: float | None = None,
    phonon_scope: str = "muon_only",
    muon_force_eV_per_A: float | None = None,
) -> None:
    """Give a path's two endpoint runs total energies and, optionally, muon Hessians.

    ``muon_force_eV_per_A`` is the unconstrained muon force both relaxations
    record, as a free relaxation does; without it their force is unknown and
    the page words their Hessians as a pre-screen.
    """

    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

    for side, energy, zpe in (
        ("reactant", reactant_energy_eV, reactant_zpe_eV),
        ("product", product_energy_eV, product_zpe_eV),
    ):
        site_obj = document.sites[UUID(source[f"{side}_site_id"])]
        site_obj.total_energy_eV = energy
        run = document.runs[UUID(source[f"{side}_run_id"])]
        result = document.results[run.result_id]
        result.data["final_energy_eV"] = energy
        if muon_force_eV_per_A is not None:
            result.data["unconstrained_muon_force_eV_per_A"] = muon_force_eV_per_A
        if zpe is not None:
            site_key = str(source[f"{side}_site_id"])
            pjob = service.add_job(
                document,
                label=f"phonon-{side}",
                workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                calc_type=QUANTUM_PHONON_CALC_TYPE,
            )
            pjob.status = JobStatus.COMPLETED
            prun = CalculationRun(
                job_id=pjob.id, status=JobStatus.COMPLETED, convergence_achieved=True
            )
            presult = _Result(
                calculation_run_id=prun.id,
                result_type=QUANTUM_PHONON_CALC_TYPE,
                data={
                    "muon_zpe_total_eV": zpe,
                    "muon_frequencies_cm": [1200.0, 1400.0, 1600.0],
                    "muon_zpe_modes": [{"frequency_cm": freq} for freq in (1200.0, 1400.0, 1600.0)],
                    "source_relaxation_run_id": str(run.id),
                    "phonon_scope": phonon_scope,
                },
            )
            prun.result_id = presult.id
            document.runs[prun.id] = prun
            document.results[presult.id] = presult
            qdef = next(
                (
                    defn
                    for defn in document.calculations.values()
                    if defn.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
                    and defn.calc_type == QUANTUM_PHONON_SET_CALC_TYPE
                ),
                None,
            )
            if qdef is None:
                qdef = _CalculationDefinition(
                    workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
                    calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
                    parameters={"phonon_job_ids_by_label": {}},
                )
                document.calculations[qdef.id] = qdef
            qdef.parameters.setdefault("phonon_job_ids_by_label", {})[site_key] = str(pjob.id)


def attach_comparable_relaxation_rows(document, jobs: list) -> None:
    """Record ``jobs`` as Muon Sites relaxation rows with the same calculation settings."""

    from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE

    rows = []
    job_ids_by_label: dict[str, str] = {}
    for job in jobs:
        rows.append(
            {
                "label": job.label,
                "charge_state": "positive_muon",
                "supercell_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "params": {
                    "cut_off_energy": "400 eV",
                    "kpoint_mp_grid": [2, 2, 2],
                    "xc_functional": "PBE",
                },
            }
        )
        job_ids_by_label[job.label] = str(job.id)
    definition = _CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        parameters={
            "job_ids_by_label": job_ids_by_label,
            "configuration": {"rows": rows},
        },
    )
    document.calculations[definition.id] = definition


def full_hop_card(key: str, heading: str = "Site 1 → Site 2"):
    """A step card for hop ``key`` with every line filled and every action shown.

    For walks over the card's controls (accessible names, Tab order).
    """

    from mufinder.app.energy_barriers_hop_card import (
        DIRECT_LINES,
        LINE_ACTIONS,
        NEB_LINES,
        HopCardAction,
        HopCardLine,
        HopCardModel,
    )

    return HopCardModel(
        key=key,
        heading=heading,
        subheading="1.0 Å  ·  positive muon",
        lines={line: HopCardLine(caption) for line, caption in (*DIRECT_LINES, *NEB_LINES)},
        actions={
            action: HopCardAction(visible=True)
            for line_actions in LINE_ACTIONS.values()
            for action, _text, _name in line_actions
        },
    )


def bind_muon_hessian(
    service: ProjectService,
    document,
    source_key: str,
    *,
    status: JobStatus = JobStatus.COMPLETED,
    zpe_eV: float | None = 0.5,
    scope: str = "muon_only",
    source_run_id: UUID | None = None,
    frequencies_cm: tuple[float, ...] = (1200.0, 1400.0, 1600.0),
    definition: _CalculationDefinition | None = None,
    mapping: str = "phonon_job_ids_by_label",
    phonon_file: str | None = None,
    muon_force_eV_per_A: float | None = None,
) -> tuple[Job, _Result | None, _CalculationDefinition]:
    """Bind a muon Hessian job for ``source_key`` in Quantum Corrections.

    A completed job gets a result with ``zpe_eV``, ``scope`` and
    ``frequencies_cm`` that names ``source_run_id`` as the relaxation it was
    computed on, ``phonon_file`` as its mode file and ``muon_force_eV_per_A`` as the
    unconstrained muon force the Hessian run recorded, if given. ``definition`` defaults to a new phonon definition; ``mapping``
    is the parameter the job is bound under (``job_ids_by_label`` for the older
    alias). Returns the job, its result (``None`` unless completed) and the
    definition.
    """

    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

    job = service.add_job(
        document,
        label=f"phonon-{len(document.jobs)}",
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type=QUANTUM_PHONON_CALC_TYPE,
    )
    job.status = status
    result = None
    if status == JobStatus.COMPLETED:
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
        data: dict[str, object] = {
            "phonon_scope": scope,
            "muon_frequencies_cm": list(frequencies_cm),
            "muon_zpe_modes": [{"frequency_cm": freq} for freq in frequencies_cm],
        }
        if zpe_eV is not None:
            data["muon_zpe_total_eV"] = zpe_eV
        if source_run_id is not None:
            data["source_relaxation_run_id"] = str(source_run_id)
        if phonon_file is not None:
            data["phonon_file"] = phonon_file
        if muon_force_eV_per_A is not None:
            data["unconstrained_muon_force_eV_per_A"] = muon_force_eV_per_A
        result = _Result(calculation_run_id=run.id, result_type=QUANTUM_PHONON_CALC_TYPE, data=data)
        run.result_id = result.id
        document.runs[run.id] = run
        document.results[result.id] = result
    if definition is None:
        definition = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={},
        )
        document.calculations[definition.id] = definition
    definition.parameters.setdefault(mapping, {})[source_key] = str(job.id)
    return job, result, definition


def seed_relaxed_stopping_site(
    service: ProjectService,
    document,
    *,
    name: str = "Site X",
    host_fractional: tuple[float, float, float] = (0.5, 0.25, 0.25),
    total_energy_eV: float | None = -99.95,
    charge_state: str = "positive_muon",
):
    """Relax a muon at ``host_fractional`` and list it as a stopping site in the Site catalogue.

    Returns the record, its relaxation job and its relaxed structure.
    """

    from mufinder.services.stopping_sites import set_stopping_site_kind

    record, job, relaxed, _hessian = seed_relaxed_transition_state(
        service,
        document,
        name=name,
        host_fractional=host_fractional,
        total_energy_eV=total_energy_eV,
        charge_state=charge_state,
    )
    set_stopping_site_kind(document, record.id, "stopping_site")
    return document.stopping_sites[record.id], job, relaxed


def add_hop_to_site(
    document,
    definition,
    *,
    key: str,
    record,
    job,
    relaxed,
    end_fractional: tuple[float, float, float],
    length_ang: float,
) -> dict:
    """Add a hop from the seeded initial site to catalogued site ``record`` as path ``key``.

    The hop is stored where Add hops stores it: the form state and the NEB definition.
    """

    first = document.ui_state["energy_barriers_form"]["generated_sources"][0]
    source = {
        **first,
        "key": key,
        "label": key,
        "path_index": len(document.ui_state["energy_barriers_form"]["generated_sources"]) + 1,
        "product_site_id": str(record.representative_site_id),
        "product_run_id": str(document.sites[record.representative_site_id].relaxation_run_id),
        "product_job_id": str(job.id),
        "product_structure_id": str(relaxed.id),
        "path_end_fractional": list(end_fractional),
        "path_length_ang": length_ang,
    }
    document.ui_state["energy_barriers_form"]["generated_sources"].append(dict(source))
    definition.parameters["configuration"]["sources"].append(dict(source))
    return source


def muonium_hops(document, definition) -> None:
    """Make the seeded endpoints muonium relaxations, and the seeded hops muonium's."""

    for side in ("reactant", "product"):
        source = document.ui_state["energy_barriers_form"]["generated_sources"][0]
        document.jobs[UUID(source[f"{side}_job_id"])].calc_type = "castep_muonium_relaxation"
    for sources in (
        document.ui_state["energy_barriers_form"]["generated_sources"],
        definition.parameters["configuration"]["sources"],
    ):
        for source in sources:
            source["charge_state"] = "muonium"


def seed_unrelaxed_transition_state(
    document,
    *,
    name: str = "TS 1",
    host_fractional: tuple[float, float, float] = (0.5, 0.25, 0.25),
    charge_state: str = "positive_muon",
):
    """Save a transition state in the Site catalogue that has not been relaxed; return its record."""

    from mufinder.services.stopping_sites import (
        create_transition_state_site,
        reconcile_stopping_sites,
    )

    record = create_transition_state_site(
        document, host_fractional, name=name, charge_state=charge_state, origin="manual"
    )
    reconcile_stopping_sites(document)
    return record


class FakeSaddleRelaxationOwner:
    """A stand-in for ``Muon Sites > Relaxations`` that records what Energy Barriers asks of it.

    Each method appends ``(name, args, kwargs)`` to ``calls`` and answers with
    ``answers[name]`` (a callable taking the same arguments, or a value);
    ``stage_transition_state_row`` answers ``"positivemuon:TS 1"``,
    ``row_site`` ``None`` and the rest ``True`` by default.
    """

    def __init__(self, **answers) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.answers = answers

    def _answer(self, name: str, default, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        answer = self.answers.get(name, default)
        return answer(*args, **kwargs) if callable(answer) else answer

    def stage_transition_state_row(self, site, **kwargs):
        return self._answer("stage_transition_state_row", "positivemuon:TS 1", site, **kwargs)

    def configure_row(self, key):
        return self._answer("configure_row", True, key)

    def run_row(self, key, *, target):
        return self._answer("run_row", True, key, target=target)

    def remove_row(self, key, *, note=""):
        return self._answer("remove_row", True, key, note=note)

    def cancel_row_job(self, key, job_id):
        return self._answer("cancel_row_job", True, key, job_id)

    def inspect_row_failure(self, key, job_id):
        return self._answer("inspect_row_failure", True, key, job_id)

    def show_row(self, key):
        return self._answer("show_row", True, key)

    def row_site(self, key):
        return self._answer("row_site", None, key)

    def row_run_settings(self, key):
        return self._answer("row_run_settings", None, key)

    def names(self) -> list[str]:
        """The methods asked, in order."""

        return [name for name, _args, _kwargs in self.calls]


class FakeMuonHessianOwner(FakeSaddleRelaxationOwner):
    """A stand-in for ``Quantum Corrections`` that records what Energy Barriers asks of it.

    As :class:`FakeSaddleRelaxationOwner`: ``answers[name]`` answers each
    method. ``run_missing_muon_hessians`` submits every source by default,
    after asking ``recheck`` about them as the real page does at acceptance;
    ``site_name`` answers the key quoted, with a charge state, as the page does.
    """

    def run_missing_muon_hessians(self, source_keys, *, target, recheck=None):
        from mufinder.services.muon_hessians import MuonHessianSubmission

        def _default(keys, *, target, recheck=None):
            reasons = recheck(keys) if recheck is not None else {}
            outcomes = []
            for key in keys:
                reason = reasons.get(key, "")
                outcomes.append(
                    MuonHessianSubmission(key, "skipped", reason)
                    if reason
                    else MuonHessianSubmission(key, "submitted")
                )
            return tuple(outcomes)

        return self._answer(
            "run_missing_muon_hessians",
            _default,
            list(source_keys),
            target=target,
            recheck=recheck,
        )

    def show_row(self, key, job_id=None):
        return self._answer("show_row", True, key, job_id)

    def shows_row(self, key, job_id):
        return self._answer("shows_row", True, key, job_id)

    def hessian_scope(self, key, job_id=None):
        # A read the card makes on every refresh, so not recorded in ``calls``; no
        # Mode by default, so a test names the scope it is about.
        answer = self.answers.get("hessian_scope", "")
        return answer(key, job_id) if callable(answer) else answer

    def configure_row(self, key, job_id=None):
        return self._answer("configure_row", True, key, job_id)

    def run_row(self, key, *, target, job_id=None):
        return self._answer("run_row", True, key, target=target, job_id=job_id)

    def site_name(self, key):
        # As the page names a site: in single quotes, with its charge state.
        return self._answer("site_name", f"'{key}' (positive muon)", key)

    def ensure_and_run_muon_hessian(self, site_key, *, target):
        return self._answer("ensure_and_run_muon_hessian", True, site_key, target=target)


def make_transition_state_candidate(
    *,
    dim: int,
    frac: tuple[float, float, float] = (0.5, 0.5, 0.25),
    start: tuple[float, float, float] = (0.5, 0.25, 0.25),
    end: tuple[float, float, float] = (0.5, 0.75, 0.25),
    a: float = 5.0,
    wyckoff: str = "4c",
    sym: str | None = "2/m",
    source: str = "symmetry_locus",
) -> TransitionStateCandidate:
    """A hop candidate of locus dimension ``dim`` on a hop along y in a cube of edge ``a``.

    The locus runs along z for a line and is the plane normal to the hop for a plane.
    """

    cart = (frac[0] * a, frac[1] * a, frac[2] * a)
    if dim == 0:
        basis = np.empty((0, 3), dtype=float)
        normals = np.eye(3, dtype=float)
    elif dim == 1:
        # 1D line along z passing through cart
        basis = np.array([[0.0, 0.0, 1.0]], dtype=float)
        normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    elif dim == 2:
        # 2D mirror plane y = frac[1] * a (transverse to hop along y)
        basis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        normals = np.array([[0.0, 1.0, 0.0]], dtype=float)
    else:
        basis = np.eye(3, dtype=float)
        normals = np.empty((0, 3), dtype=float)

    locus = SymmetryLocus(
        dimension=dim,
        fractional_position=frac,
        cartesian_position_ang=cart,
        distance_ang=0.0,
        basis_cartesian=basis,
        constraint_normals_cartesian=normals,
        operation_count=max(1, 4 - dim),
    )
    return TransitionStateCandidate(
        start_fractional=start,
        end_fractional=end,
        fractional_position=frac,
        unwrapped_fractional_position=frac,
        cartesian_position_ang=cart,
        locus=locus,
        locus_dimension=dim,
        symmetry_constraint_count=3 - dim,
        stabilizer_order=max(1, 4 - dim),
        exchanges_endpoints=dim in (0, 2),
        wyckoff_label=wyckoff,
        site_symmetry_symbol=sym,
        clearance_ang=1.25,
        path_length_ang=2.5,
        reaction_coordinate=0.5,
        lateral_offset_ang=0.0,
        source=source,
        uep_potential_ev=None,
    )


def _relaxed_stopping_site(
    service: ProjectService,
    document,
    name: str,
    fractional,
    energy,
    *,
    charge_state: str = "positive_muon",
):
    """A completed relaxation of ``name`` at ``fractional`` in the seeded host, in ``charge_state``."""

    host = document.structures[document.project.host_structure_id]
    relaxed = _Structure(
        label=f"{name} relaxed",
        origin="muon_relaxation",
        lattice_vectors=[list(row) for row in host.lattice_vectors],
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.98, 0.0, 0.0], [0.52, 0.5, 0.5], list(fractional)],
        parent_structure_id=host.id,
        properties={"atomic_spins": [1.0, -1.0, 0.0], "source_workflow_stage": "muon_relaxation"},
    )
    document.structures[relaxed.id] = relaxed
    job = service.add_job(
        document,
        label=f"mu-{name.replace(' ', '_').lower()}",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=(
            "castep_muonium_relaxation"
            if charge_state == "muonium"
            else "castep_positivemuon_relaxation"
        ),
    )
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True)
    result = _Result(
        calculation_run_id=run.id,
        derived_structure_ids=[relaxed.id],
        data={"final_energy_eV": energy},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    site = _MuonSite(
        label=name,
        status="relaxed",
        relaxation_run_id=run.id,
        source_structure_id=host.id,
        initial_fractional_position=list(fractional),
        relaxed_fractional_position=list(fractional),
    )
    site.total_energy_eV = energy
    document.sites[site.id] = site
    return job


def rich_reclassification_project(service: ProjectService, tmp_path: Path):
    """A project where reclassifying one catalogued site touches everything it can.

    Stopping site ``Mid custom`` (custom name, notes) is at the midpoint of the seeded
    hop ``source-key``. It is grouped in the pinned workspace ``Cluster set`` with
    siblings ``Sibling custom`` (custom name) and ``4e · site 3`` (notes), and is also
    in ``Other analysis``. Magnetic Fields rows ``B scan`` (on it) and ``Sib field``
    (on ``Sibling custom``) and a Hyperfine Coupling row use it; hops from the seeded
    initial site end at it: ``hop-to-x`` (no job), ``hop-band`` (a finished band) and
    ``hop-failed`` (a failed job bound only in an earlier NEB definition). An
    unrelaxed transition state ``TS 1`` stands apart. Returns a namespace of them.
    """

    from types import SimpleNamespace
    from uuid import uuid4

    from mufinder.domain.enums import EndReason
    from mufinder.domain.models import MagneticFieldRow
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE
    from tests.support.magnetic_fields import z_moment_component
    from mufinder.services.muon_sites_summary import (
        build_muon_sites_summary_snapshot,
        store_muon_sites_summary_snapshot,
    )
    from mufinder.services.stopping_sites import (
        create_transition_state_site,
        reconcile_stopping_sites,
        rename_stopping_site,
        set_site_notes,
        stopping_sites,
    )
    from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

    document, definition, _source, _output_root = seed_energy_barriers_document(service, tmp_path)
    host = document.structures[document.project.host_structure_id]
    record, job, relaxed = seed_relaxed_stopping_site(service, document, name="")
    add_hop_to_site(
        document,
        definition,
        key="hop-to-x",
        record=record,
        job=job,
        relaxed=relaxed,
        end_fractional=(0.5, 0.25, 0.25),
        length_ang=1.25,
    )
    job_two = _relaxed_stopping_site(service, document, "Sib two", (0.25, 0.75, 0.25), -99.8)
    job_three = _relaxed_stopping_site(service, document, "Sib three", (0.25, 0.25, 0.75), -99.7)
    grouped = clustered_workspace(
        host,
        [
            ClusterSpec(1, job.id, (0.5, 0.25, 0.25), 0.0, "4c"),
            ClusterSpec(2, job_two.id, (0.25, 0.75, 0.25), 0.1, "4d"),
            ClusterSpec(3, job_three.id, (0.25, 0.25, 0.75), 0.2, "4e"),
        ],
        name="Cluster set",
    )
    other = {
        "id": str(uuid4()),
        "name": "Other analysis",
        "charge_state": "positive_muon",
        "host_structure_id": str(host.id),
        "job_ids": [str(job.id)],
        "clustering": {},
    }
    store_workspaces(document, grouped, other)
    snapshot = build_muon_sites_summary_snapshot(grouped)
    store_muon_sites_summary_snapshot(document, str(snapshot["charge_state"]), snapshot)
    create_transition_state_site(document, (0.75, 0.75, 0.75), name="")
    reconcile_stopping_sites(document)

    def by_job(target: Job):
        return next(r for r in stopping_sites(document) if r.representative_job_id == target.id)

    site, sibling_two, sibling_three = by_job(job), by_job(job_two), by_job(job_three)
    rename_stopping_site(document, site.id, "Mid custom")
    set_site_notes(document, site.id, "notes on X")
    rename_stopping_site(document, sibling_two.id, "Sibling custom")
    set_site_notes(document, sibling_three.id, "notes on sib three")
    magnetic = create_magnetic_structure(
        document,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Si1", 0),)),
    )
    for label, target in (("B scan", site), ("Sib field", sibling_two)):
        row = MagneticFieldRow(
            label=label,
            host_structure_id=host.id,
            stopping_site_id=target.id,
            magnetic_structure_id=magnetic.id,
        )
        document.magnetic_field_rows[row.id] = row
    hyperfine = _CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_SET_CALC_TYPE,
        parameters={
            "configuration": {
                "sources": [{"key": site.source_key, "label": "HF X"}],
                "selected_sources": [site.source_key],
            }
        },
    )
    document.calculations[hyperfine.id] = hyperfine
    add_hop_to_site(
        document,
        definition,
        key="hop-band",
        record=site,
        job=job,
        relaxed=relaxed,
        end_fractional=(0.5, 0.25, 0.25),
        length_ang=1.25,
    )
    band_job, _result = add_band(service, document)
    definition.parameters["job_ids_by_label"]["hop-band"] = str(band_job.id)
    failed_source = add_hop_to_site(
        document,
        definition,
        key="hop-failed",
        record=site,
        job=job,
        relaxed=relaxed,
        end_fractional=(0.5, 0.25, 0.25),
        length_ang=1.25,
    )
    failed = service.add_job(
        document,
        label="old_neb_failed",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    failed.status = JobStatus.ENDED
    failed.end_reason = EndReason.UNKNOWN
    earlier = _CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=definition.calc_type,
        parameters={
            "output_directory": "files/energy_barriers_neb_old",
            "job_ids_by_label": {"hop-failed": str(failed.id)},
            "configuration": {"method": "NEB", "sources": [dict(failed_source)]},
        },
    )
    if hasattr(earlier, "created_at") and hasattr(definition, "created_at"):
        from datetime import timedelta

        earlier.created_at = definition.created_at - timedelta(days=1)
    calculations = dict(document.calculations)
    document.calculations.clear()
    document.calculations[earlier.id] = earlier
    document.calculations.update(calculations)
    reconcile_stopping_sites(document)
    return SimpleNamespace(
        document=document,
        definition=definition,
        site=document.stopping_sites[site.id],
        sibling_two=document.stopping_sites[sibling_two.id],
        sibling_three=document.stopping_sites[sibling_three.id],
        workspace=grouped,
    )


def group_site_with_siblings(
    service: ProjectService, document, definition, job: Job, *, charge_state: str = "positive_muon"
):
    """Group the catalogued site relaxed by ``job`` with two sibling sites that rows use.

    The pinned workspace ``Cluster set`` groups ``job``'s site with sibling
    ``Sibling custom`` (custom name, a Magnetic Fields row ``Sib field`` and the
    Energy Barriers hop ``hop-to-sib`` ending at it) and sibling ``4e · site 3``
    (default name, notes and a Hyperfine Coupling row), all in ``charge_state``.
    Returns a namespace of the three records, the rows and the workspace.
    """

    from types import SimpleNamespace

    from mufinder.domain.models import MagneticFieldRow
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from mufinder.services.stopping_sites import (
        rename_stopping_site,
        set_site_notes,
        stopping_sites,
    )
    from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE
    from tests.support.magnetic_fields import z_moment_component
    from tests.support.muon_sites import ClusterSpec, clustered_workspace, pin_workspace

    host = document.structures[document.project.host_structure_id]
    job_two = _relaxed_stopping_site(
        service, document, "Sib two", (0.25, 0.75, 0.25), -99.8, charge_state=charge_state
    )
    job_three = _relaxed_stopping_site(
        service, document, "Sib three", (0.25, 0.25, 0.75), -99.7, charge_state=charge_state
    )
    workspace = clustered_workspace(
        host,
        [
            ClusterSpec(1, job.id, (0.5, 0.25, 0.25), 0.0, "4c"),
            ClusterSpec(2, job_two.id, (0.25, 0.75, 0.25), 0.1, "4d"),
            ClusterSpec(3, job_three.id, (0.25, 0.25, 0.75), 0.2, "4e"),
        ],
        charge_state=charge_state,
        name="Cluster set",
    )
    pin_workspace(document, workspace)

    def by_job(target: Job):
        return next(r for r in stopping_sites(document) if r.representative_job_id == target.id)

    site, custom, noted = by_job(job), by_job(job_two), by_job(job_three)
    rename_stopping_site(document, custom.id, "Sibling custom")
    set_site_notes(document, noted.id, "notes on sib three")
    magnetic = create_magnetic_structure(
        document,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Si1", 0),)),
    )
    field_row = MagneticFieldRow(
        label="Sib field",
        host_structure_id=host.id,
        stopping_site_id=custom.id,
        magnetic_structure_id=magnetic.id,
    )
    document.magnetic_field_rows[field_row.id] = field_row
    hyperfine = _CalculationDefinition(
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_SET_CALC_TYPE,
        parameters={
            "configuration": {
                "sources": [{"key": noted.source_key, "label": "HF sib"}],
                "selected_sources": [noted.source_key],
            }
        },
    )
    document.calculations[hyperfine.id] = hyperfine
    run = next(run for run in document.runs.values() if run.job_id == job_two.id)
    relaxed_two = document.structures[document.results[run.result_id].derived_structure_ids[0]]
    add_hop_to_site(
        document,
        definition,
        key="hop-to-sib",
        record=custom,
        job=job_two,
        relaxed=relaxed_two,
        end_fractional=(0.25, 0.75, 0.25),
        length_ang=1.5,
    )
    return SimpleNamespace(
        site=document.stopping_sites[site.id],
        custom=document.stopping_sites[custom.id],
        noted=document.stopping_sites[noted.id],
        field_row=field_row,
        hyperfine=hyperfine,
        workspace=workspace,
    )


def grouped_siblings_project(
    service: ProjectService, tmp_path: Path, *, charge_state: str = "positive_muon"
):
    """A seeded Energy Barriers project whose catalogued site ``Site X`` is grouped with
    siblings that rows use (:func:`group_site_with_siblings`), in ``charge_state``.

    Returns the namespace of :func:`group_site_with_siblings` with the document and the
    NEB definition added.
    """

    document, definition, _source, _output_root = seed_energy_barriers_document(service, tmp_path)
    if charge_state == "muonium":
        muonium_hops(document, definition)
    _record, job, _relaxed = seed_relaxed_stopping_site(
        service, document, name="", charge_state=charge_state
    )
    grouped = group_site_with_siblings(
        service, document, definition, job, charge_state=charge_state
    )
    grouped.document = document
    grouped.definition = definition
    return grouped


def sibling_state(document, project) -> dict:
    """The siblings of :func:`grouped_siblings_project`: each one's name, custom flag and
    notes, and the rows that use them, as their pages read them."""

    from mufinder.services.energy_barrier_hops import (
        energy_barrier_hop_stale_reason,
        energy_barrier_neb_definitions,
    )
    from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
    from mufinder.services.project_document import active_definition
    from mufinder.services.source_candidates import energy_barrier_generated_sources
    from mufinder.services.stopping_sites import relaxed_site_rows
    from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE

    records = document.stopping_sites
    field_row = document.magnetic_field_rows[project.field_row.id]
    hyperfine = active_definition(
        document, WorkflowStage.HYPERFINE_COUPLING, calc_type=HYPERFINE_SET_CALC_TYPE
    )
    neb, definitions = energy_barrier_neb_definitions(document)
    (hop,) = [
        source
        for source in energy_barrier_generated_sources(document)
        if source["key"] == "hop-to-sib"
    ]
    return {
        "custom": (
            records[project.custom.id].name,
            records[project.custom.id].name_is_custom,
            records[project.custom.id].notes,
        ),
        "noted": (
            records[project.noted.id].name,
            records[project.noted.id].name_is_custom,
            records[project.noted.id].notes,
        ),
        "field row": (
            field_row.stopping_site_id,
            str(magnetic_field_row_status_detail(document, field_row).status),
        ),
        "hyperfine": [
            (row.key, row.name, row.stale_reason) for row in relaxed_site_rows(document, hyperfine)
        ],
        "hop": bool(
            energy_barrier_hop_stale_reason(document, hop, definition=neb, definitions=definitions)
        ),
    }
