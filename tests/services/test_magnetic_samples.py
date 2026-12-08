"""Tests for durable host-scoped saved demagnetizing samples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mufinder.science.demagnetization import DemagnetizingSample
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    magnetic_field_row_status,
    store_row_field_result,
)
from mufinder.services.magnetic_samples import (
    create_sample,
    delete_sample,
    demagnetizing_sample,
    duplicate_sample,
    list_samples,
    rename_sample,
    rows_using_sample,
    sample_usage_count,
    unique_sample_name,
    update_sample,
)
from mufinder.services.magnetic_structures import create_magnetic_structure
from mufinder.services.project_service import ProjectService
from tests.support.magnetic_fields import (
    coo_structure,
    photo_plate_sample,
    z_moment_component,
)


def _all_six_samples(lattice: list[list[float]]) -> list[tuple[str, DemagnetizingSample]]:
    voxels = np.ones((4, 4, 4), dtype=bool)
    return [
        ("Sphere", DemagnetizingSample(shape="sphere")),
        (
            "Infinite plate",
            DemagnetizingSample.oriented(
                lattice, (0, 0, 1), (1, 0, 0), shape="infinite_plate", plate_normal_axis="c"
            ),
        ),
        (
            "Ellipsoid",
            DemagnetizingSample.oriented(
                lattice, (1, 1, 0), (0, 0, 1), shape="ellipsoid", semi_axes=(2.0, 1.0, 0.5)
            ),
        ),
        (
            "Rectangular prism",
            DemagnetizingSample(shape="rectangular_prism", prism_lengths=(3.0, 2.0, 1.0)),
        ),
        ("Plate from photo", photo_plate_sample()),
        ("Voxel grid", DemagnetizingSample.voxel_grid(voxels, spacing=(1.0, 1.0, 0.5))),
    ]


def test_samples_crud_all_six_shapes_orientation_and_persistence(tmp_path: Path) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "samples.mufinder", "Samples")
    host = coo_structure()
    service.add_structure(doc, host)

    created = [
        create_sample(doc, name=name, sample=sample)
        for name, sample in _all_six_samples(host.lattice_vectors)
    ]
    assert len(list_samples(doc)) == 6

    ellipsoid_entry = next(item for item in created if item.name == "Ellipsoid")
    decoded = demagnetizing_sample(ellipsoid_entry, host_structure=host)
    assert decoded.shape == "ellipsoid"
    assert decoded.normal_hkl == (1.0, 1.0, 0.0)
    assert decoded.in_plane_uvw == (0.0, 0.0, 1.0)
    assert decoded.rotation is not None

    with pytest.raises(ValueError, match="Saved sample shape"):
        create_sample(doc, name="No demag", sample=DemagnetizingSample(shape="none"))
    with pytest.raises(ValueError, match="already exists"):
        create_sample(doc, name="sphere", sample=DemagnetizingSample(shape="sphere"))

    assert unique_sample_name(doc, host_structure_id=host.id, base_name="Sphere") == "Sphere 2"
    dup = duplicate_sample(doc, ellipsoid_entry.id)
    assert dup.name == "Ellipsoid copy"
    rename_sample(doc, dup.id, name="Oriented ellipsoid")
    assert dup.name == "Oriented ellipsoid"

    service.save_project(doc)
    reloaded = ProjectService().load_project(doc.project_root)
    assert len(list_samples(reloaded)) == 7
    assert service.validate_document(reloaded) == []


def test_editing_or_deleting_in_use_sample_transitions_completed_row_to_edited(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "sample_usage.mufinder", "SampleUsage")
    service.add_structure(doc, coo_structure())

    mag = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Co1", 0),)),
    )
    sample = create_sample(
        doc,
        name="Crystal plate",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 2.0, 0.5)),
    )
    row = add_manual_row(
        doc,
        (0.5, 0.0, 0.0),
        label="Manual A",
        magnetic_structure_id=mag.id,
        sample_id=sample.id,
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Manual A", "total_T": [0.0, 0.0, 0.2]}],
    )
    assert sample_usage_count(doc, sample.id) == 1
    assert [r.id for r in rows_using_sample(doc, sample.id)] == [row.id]
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    # Renaming the sample does not invalidate the completed result.
    rename_sample(doc, sample.id, name="Thin plate")
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    # Editing the sample geometry transitions the row from completed -> edited.
    update_sample(
        doc,
        sample.id,
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(4.0, 2.0, 0.5)),
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED

    # Re-stamp by storing a refreshed result, then delete with clear_in_use=True.
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Manual A", "total_T": [0.0, 0.0, 0.25]}],
    )
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.COMPLETED

    with pytest.raises(ValueError, match="used by 1 calculation row"):
        delete_sample(doc, sample.id)
    delete_sample(doc, sample.id, clear_in_use=True)
    assert sample.id not in doc.magnetic_samples
    assert row.sample_id is None
    assert magnetic_field_row_status(doc, row) == MagneticFieldRowStatus.EDITED
    assert service.validate_document(doc) == []


def test_sample_shape_is_canonicalized_lowercase_and_failed_update_does_not_rename(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "canonical_sample.mufinder", "CanonicalSample")
    service.add_structure(doc, coo_structure())

    from_obj = create_sample(
        doc,
        name="Mixed case obj",
        sample=DemagnetizingSample(shape="Ellipsoid", semi_axes=(2.0, 1.0, 0.5)),
    )
    assert from_obj.sample["shape"] == "ellipsoid"

    from_map = create_sample(
        doc,
        name="Mixed case map",
        sample={"shape": "Rectangular_Prism", "prism_lengths": [1.0, 2.0, 3.0]},
    )
    assert from_map.sample["shape"] == "rectangular_prism"

    original_sample = dict(from_obj.sample)
    with pytest.raises(ValueError, match="Ellipsoid semi-axes"):
        update_sample(
            doc,
            from_obj.id,
            name="Should not be applied",
            sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(0.0, 1.0, 1.0)),
        )
    assert from_obj.name == "Mixed case obj"
    assert from_obj.sample == original_sample


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"shape": "ellipsoid", "semi_axes": [2.0, 1.0]},
        {"shape": "rectangular_prism", "prism_lengths": [1.0, "bad", 2.0]},
        {
            "shape": "ellipsoid",
            "semi_axes": [2.0, 1.0, 0.5],
            "rotation": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        {
            "shape": "ellipsoid",
            "semi_axes": [2.0, 1.0, 0.5],
            "rotation": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        {"shape": "ellipsoid", "semi_axes": [2.0, 1.0, 0.5], "normal_hkl": [0.0, 0.0, 0.0]},
        {"shape": "ellipsoid", "semi_axes": [2.0, 1.0, 0.5], "in_plane_uvw": [1.0, 0.0]},
        {"shape": "infinite_plate", "plate_normal_axis": "invalid"},
        {"shape": "image_plate", "plate_size": [1.0]},
        {"shape": "image_plate", "plate_thickness": -0.5},
    ],
)
def test_create_sample_rejects_malformed_dimensions_and_orientations_strictly(
    tmp_path: Path, bad_payload: dict
) -> None:
    service = ProjectService()
    doc = service.create_project(tmp_path / "strict_sample.mufinder", "StrictSample")
    service.add_structure(doc, coo_structure())

    with pytest.raises(ValueError):
        create_sample(doc, name="Bad sample", sample=bad_payload)
