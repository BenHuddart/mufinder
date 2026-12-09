"""Shared polarisation test fixtures for dialogs and baseline checks."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from mufinder.domain.models import SavedMagneticStructure, Structure
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)
from mufinder.science.polarisation_simulation import PolarisationSettings
from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.polarisation_simulations import (
    PolarisationSimulationRecord,
    SimulationSource,
    field_sources,
    run_polarisation_simulation,
    store_polarisation_simulation,
)
from mufinder.services.project_document import ProjectDocument
from mufinder.services.project_service import ProjectService
from tests.support.field_results import field_result
from tests.support.magnetic_field_sites import feo_host_structure


def polarisation_host_project(
    tmp_path: Path,
    name: str = "PolResults",
) -> tuple[ProjectService, ProjectDocument, Structure, SavedMagneticStructure]:
    """Create a project with the shared FeO host and a collinear Fe FM magnetic structure."""

    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    model = MagneticStructureModel(
        components=(
            build_collinear_component(
                label="Fe FM",
                selector=AtomSelector.species("Fe"),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, 2.0),
            ),
        )
    )
    mag_struct = create_magnetic_structure(doc, name="Fe FM", model=model)
    return service, doc, host, mag_struct


def source_by_title(document: ProjectDocument, title: str) -> SimulationSource:
    """Return a :class:`SimulationSource` matching ``title`` in ``field_sources(document)``."""

    match = next(source for source in field_sources(document) if source.title == title)
    return SimulationSource(match.owner, match.record_id, match.title)


def store_sample_polarisation_simulation(
    document: ProjectDocument,
    magnetic_structure_id: UUID,
    *,
    oscillatory: bool = True,
    dynamic: bool = False,
    site_count: int = 1,
    row_label: str = "Site 1",
    position: tuple[float, float, float] = (0.25, 0.25, 0.25),
    title: str | None = None,
    end_time_us: float = 10.0,
) -> PolarisationSimulationRecord:
    """Add a completed magnetic-field row and store an oscillatory or Kubo–Toyabe simulation."""

    row = add_manual_row(
        document,
        position,
        label=row_label,
        magnetic_structure_id=magnetic_structure_id,
    )
    if oscillatory:
        results = [
            field_result((0.0, 0.0, 0.10 + 0.02 * index), label=f"site {index + 1}")
            for index in range(max(1, site_count))
        ]
    else:
        results = [field_result((0.0, 0.0, 0.0), label="site 1")]
    store_row_field_result(document, row.id, kind="commensurate", results=results)
    source = source_by_title(document, row_label)
    settings = PolarisationSettings(
        geometry="zero_field",
        polycrystalline=True,
        include_nuclear_fields=not oscillatory,
        dynamics_model="strong_collision" if dynamic else "none",
        collision_rate_per_us=0.5 if dynamic else 0.0,
        end_time_us=end_time_us,
    )
    sim_title = title or ("Oscillatory ZF" if oscillatory else "Static KT")
    record = run_polarisation_simulation(
        document,
        title=sim_title,
        settings=settings,
        sources=[source],
    )
    store_polarisation_simulation(document, record)
    return record
