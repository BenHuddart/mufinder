"""Field-result factories shared by the polarisation tests."""

from __future__ import annotations

from collections.abc import Sequence

from mufinder.science.magnetic_fields import MagneticFieldResult

ZERO = (0.0, 0.0, 0.0)


def field_result(
    total: Sequence[float],
    applied: Sequence[float] = ZERO,
    label: str = "site 1",
    position: Sequence[float] = ZERO,
) -> MagneticFieldResult:
    """A commensurate result whose total is ``total`` (T), carrying ``applied`` within it.

    Everything that is not applied is put in the dipolar term.
    """

    internal = tuple(float(t) - float(a) for t, a in zip(total, applied, strict=True))
    return MagneticFieldResult(
        label, tuple(position), internal, ZERO, ZERO, ZERO, tuple(float(a) for a in applied)
    )


def feo_field_sources_project(
    tmp_path,
    name: str = "PolarisationCfg",
    *,
    count: int = 2,
):
    """Create a project with the shared FeO host and ``count`` completed field calculation rows."""

    from mufinder.science.magnetic_structure import MagneticStructureModel
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import feo_host_project, z_moment_component

    _service, doc, host = feo_host_project(tmp_path, name)
    mag_struct = create_magnetic_structure(
        doc,
        name="FM z",
        model=MagneticStructureModel(components=(z_moment_component("c1", "FM z", 0),)),
    )
    specs = (
        ("Site A", (0.25, 0.25, 0.25), (0.0, 0.0, 0.12), "site A"),
        ("Site B", (0.25, 0.5, 0.25), (0.0, 0.0, 0.08), "site B"),
    )
    rows = []
    for index in range(count):
        if index < len(specs):
            label, pos, field_vec, site_label = specs[index]
        else:
            label = f"Site {index + 1}"
            pos = (0.25, 0.25, (0.1 + 0.05 * index) % 1.0)
            field_vec = (0.0, 0.0, 0.05 + 0.01 * index)
            site_label = f"site {index + 1}"
        row = add_manual_row(doc, pos, label=label, magnetic_structure_id=mag_struct.id)
        store_row_field_result(
            doc,
            row.id,
            kind="commensurate",
            results=[field_result(field_vec, label=site_label, position=pos)],
        )
        rows.append(row)
    return doc, host, rows
