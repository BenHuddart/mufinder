"""Tests for durable host-scoped saved magnetic structures."""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.domain.models import Structure
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    magnetic_field_row_status,
    store_row_field_result,
)
from mufinder.services.magnetic_structures import (
    build_magnetic_structure_from_host_spins,
    create_magnetic_structure,
    delete_magnetic_structure,
    duplicate_magnetic_structure,
    list_magnetic_structures,
    magnetic_structure_model,
    magnetic_structure_usage_count,
    rename_magnetic_structure,
    rows_using_magnetic_structure,
    unique_magnetic_structure_name,
    update_magnetic_structure,
)
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_fields import (
    collinear_waves_model,
    coo_structure,
    host_with_spin_record,
    z_moment_component,
)


def _model(mz: float = 2.0) -> MagneticStructureModel:
    comp = z_moment_component(f"c-{mz}", f"Co ({mz})", 0)
    return MagneticStructureModel(
        components=(
            type(comp)(
                component_id=comp.component_id,
                label=comp.label,
                kind=comp.kind,
                selector=comp.selector,
                terms=(
                    type(comp.terms[0])(
                        q_coeff=(0.0, 0.0, 0.0),
                        coefficient=type(comp.terms[0].coefficient)(
                            real=(0.0, 0.0, mz), imaginary=(0.0, 0.0, 0.0)
                        ),
                    ),
                ),
            ),
        )
    )


def test_magnetic_structures_host_scoped_crud_and_persistence(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "mag.mufinder", "Mag")
    host_a = coo_structure()
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host_a)
    service.add_structure(doc, host_b)

    created = create_magnetic_structure(doc, name="AFM", model=_model(2.0))
    other = create_magnetic_structure(
        doc, name="AFM", model=_model(3.0), host_structure_id=host_b.id
    )
    assert created.host_structure_id == host_a.id
    assert other.host_structure_id == host_b.id
    assert [item.id for item in list_magnetic_structures(doc)] == [created.id]
    assert [item.id for item in list_magnetic_structures(doc, host_structure_id=host_b.id)] == [
        other.id
    ]
    assert len(list_magnetic_structures(doc, all_hosts=True)) == 2

    # Case-insensitive uniqueness within host.
    with pytest.raises(ValueError, match="already exists"):
        create_magnetic_structure(doc, name="afm", model=_model(1.0))

    assert unique_magnetic_structure_name(doc, host_structure_id=host_a.id, base_name="AFM") == (
        "AFM 2"
    )

    dup = duplicate_magnetic_structure(doc, created.id)
    assert dup.name == "AFM copy"
    assert dup.model == created.model
    dup2 = duplicate_magnetic_structure(doc, dup.id)
    assert dup2.name == "AFM copy 2"

    rename_magnetic_structure(doc, dup.id, name="Helical")
    assert dup.name == "Helical"

    update_magnetic_structure(doc, created.id, model=collinear_waves_model((0.0, 0.0, 0.5)))
    assert len(magnetic_structure_model(created).components) == 1

    service.save_project(doc)
    reloaded = ProjectService().load_project(doc.project_root)
    assert {item.name for item in list_magnetic_structures(reloaded)} == {
        "AFM",
        "AFM copy 2",
        "Helical",
    }


def test_build_magnetic_structure_from_host_spins(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "spins.mufinder", "Spins")
    host = host_with_spin_record(atom_index=True)
    service.add_structure(doc, host)

    saved = build_magnetic_structure_from_host_spins(doc)
    assert saved.id in doc.magnetic_structures
    assert saved.host_structure_id == host.id
    assert len(magnetic_structure_model(saved).components) == 1

    preview = build_magnetic_structure_from_host_spins(doc, name="Preview", save=False)
    assert preview.id not in doc.magnetic_structures

    no_spin_host = coo_structure()
    service.add_structure(doc, no_spin_host)
    with pytest.raises(ValueError, match="no non-zero magnetic moments"):
        build_magnetic_structure_from_host_spins(doc, host_structure_id=no_spin_host.id)


def test_editing_or_deleting_in_use_magnetic_structure_tracks_rows_and_status(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "usage.mufinder", "Usage")
    service.add_structure(doc, coo_structure())

    mag = create_magnetic_structure(doc, name="FM", model=_model(2.0))
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Interstitial",
        magnetic_structure_id=mag.id,
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Interstitial", "total_T": [0.0, 0.0, 0.2]}],
    )
    assert magnetic_structure_usage_count(doc, mag.id) == 1
    assert [r.id for r in rows_using_magnetic_structure(doc, mag.id)] == [row.id]
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    # Renaming does not invalidate completed calculations.
    rename_magnetic_structure(doc, mag.id, name="Ferromagnetic")
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    # Editing the model transitions the dependent completed row to edited.
    update_magnetic_structure(doc, mag.id, model=_model(4.0))
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED

    # Guarded delete refuses while in use; clear_in_use=True unassigns dependent rows.
    with pytest.raises(ValueError, match="used by 1 calculation row"):
        delete_magnetic_structure(doc, mag.id)
    delete_magnetic_structure(doc, mag.id, clear_in_use=True)
    assert mag.id not in doc.magnetic_structures
    assert row.magnetic_structure_id is None
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.INCOMPLETE
    assert service.validate_document(doc) == []


def test_update_magnetic_structure_does_not_rename_when_model_is_invalid(tmp_path: Path) -> None:
    from mufinder.science.magnetic_structure import MagneticStructureError

    service = ProjectService()
    doc = service.create_project(tmp_path / "atomic_update.mufinder", "AtomicUpdate")
    service.add_structure(doc, coo_structure())

    mag = create_magnetic_structure(doc, name="Original FM", model=_model(2.0))
    original_model = dict(mag.model)

    with pytest.raises((MagneticStructureError, ValueError)):
        update_magnetic_structure(
            doc,
            mag.id,
            name="Should not be applied",
            model={"schema_version": 2, "components": [{"bad": "component"}]},
        )
    assert mag.name == "Original FM"
    assert mag.model == original_model
