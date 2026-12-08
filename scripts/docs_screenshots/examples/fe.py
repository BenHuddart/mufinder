"""Body-centred cubic iron: the Magnetic Fields worked example.

bcc Fe (Im-3m, a = 2.868 Å) is a ferromagnet with 2.2 μB per atom, here along
c. The positive muon stops in an interstitial site of the bcc lattice, either
the octahedral site (1/2, 0, 0) (Wyckoff 6b) or the tetrahedral site
(1/2, 1/4, 0) (12d). The scenes calculate the field at each with the real
``muesr`` calculation, with every equivalent site listed: the contact field is
set to the −1.11 T measured at low temperature (Nishida et al. 1977). Those
projects are a host structure and a Magnetic Fields form: no CASTEP job is
involved. :func:`fe_hyperfine_project` instead runs the muon relaxations and
the tetrahedral site's hyperfine job through the window with synthetic
outputs (see :func:`~docs_screenshots.render.synthetic_runs`), the hyperfine
job's being the CASTEP run on the Hyperfine Coupling theory page.
``docs/user_guide/examples/fe.rst`` tells the story these scenes illustrate.
"""

from __future__ import annotations

# The render module configures Qt and VTK, so it is imported before them.
from ..render import (
    add_sites,
    PROJECT_ROOT,
    Dialog,
    Floating,
    Page,
    ProjectBuilder,
    Scene,
    Window,
    calculate_magnetic_rows,
    cluster_and_pin,
    focus_default_button,
    frame_viewers,
    magnetic_project,
    new_project,
    open_magnetic_results,
    open_sample_editor,
    opened,
    refuse_message_boxes,
    settle,
    synthetic_runs,
    view_along_a,
    when_modal,
)
from ..synthetic import castep_text, cell_text

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import image as mpl_image
from matplotlib.path import Path as PolygonPath
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from mufinder.app.sample_photo_dialog import PREVIEW_DEBOUNCE_MS
from mufinder.domain.models import Structure
from mufinder.science.demagnetization import DemagnetizingSample, PlatePhoto
from mufinder.science.sample_image import segment_plate_image
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    build_collinear_component,
)

from typing import Any

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage

if TYPE_CHECKING:
    from mufinder.app.main_window import MainWindow

# --- The host -------------------------------------------------------------------

FE_A = 2.868  # Å
FE_MOMENT_MU_B = 2.2  # per Fe, along c
FE_SPIN = 2.2  # ħ/2 per Fe: one unpaired electron per μB
OCTAHEDRAL_SITE = (0.5, 0.0, 0.0)  # 6b
TETRAHEDRAL_SITE = (0.5, 0.25, 0.0)  # 12d
# The contact field measured at low temperature is -1.11 T (Nishida et al.
# 1977). The two nearest Fe each carry 2.2 μB, so the contact term is the
# coupling times 2.2 μB: -1.11 T / 2.2 μB.
CONTACT_COUPLING_T_PER_MU_B = "-0.5045455"
MEASURED_MAGNETISATION_MU_B = 2.0  # μB per Fe: a sample short of saturation, illustrative
# A hexagonal platelet photographed along its normal, c: illustrative, not a real crystal.
PLATE_PHOTO_SIZE = (480, 640)  # pixels, rows x columns
PLATE_WIDTH = 5.0  # along a, the width of the outline's bounding box
PLATE_THICKNESS = 0.1


def fe_host() -> Structure:
    """The conventional bcc cell with a ferromagnetic spin on each Fe."""

    return Structure(
        label="Fe",
        lattice_vectors=[[FE_A, 0.0, 0.0], [0.0, FE_A, 0.0], [0.0, 0.0, FE_A]],
        species=["Fe", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        properties={"atomic_spins": [FE_SPIN, FE_SPIN]},
    )


def fe_magnetic_model() -> MagneticStructureModel:
    """The ferromagnet: 2.2 μB along c on every Fe."""

    return MagneticStructureModel(
        components=(
            build_collinear_component(
                label="Fe moment",
                selector=AtomSelector.all(),
                q_coeff=(0.0, 0.0, 0.0),
                moment=(0.0, 0.0, FE_MOMENT_MU_B),
            ),
        ),
    )


def _fe_row_settings(**overrides: object) -> dict[str, object]:
    return {
        "include_equivalent_sites": True,
        "hyperfine_coupling": CONTACT_COUPLING_T_PER_MU_B,
        "hyperfine_coupling_unit": "T_per_muB",
        **overrides,
    }


def fe_project(
    name: str,
    *,
    rows: tuple[dict[str, object], ...],
    sample: DemagnetizingSample | None = DemagnetizingSample(shape="sphere"),
    sample_name: str = "Sphere",
) -> ProjectBuilder:
    """A builder for the Fe host, its ferromagnetic model, saved sample and rows."""

    return magnetic_project(
        name,
        fe_host(),
        fe_magnetic_model(),
        structure_name="Fe FM",
        sample=sample,
        sample_name=sample_name,
        rows=rows,
    )


def plate_photo(path: Path) -> np.ndarray:
    """Write a synthetic photo of a dark hexagonal platelet on a light, unevenly lit card.

    The platelet has a bright glare spot, which ``Fill holes`` keeps in the
    outline. Returns the grey levels written.
    """

    rows, columns = PLATE_PHOTO_SIZE
    y, x = np.mgrid[0:rows, 0:columns].astype(float)
    grey = 205.0 + 30.0 * (x / columns) - 20.0 * (y / rows)
    angles = np.radians(np.arange(6) * 60.0 + 8.0)
    radii = np.array([210.0, 190.0, 215.0, 200.0, 185.0, 205.0])
    vertices = np.column_stack(
        [320.0 + 1.15 * radii * np.cos(angles), 240.0 + 0.95 * radii * np.sin(angles)]
    )
    inside = PolygonPath(vertices).contains_points(np.column_stack([x.ravel(), y.ravel()]))
    inside = inside.reshape(rows, columns)
    grey = np.where(inside, 55.0 + 15.0 * (y / rows), grey)
    glare = (x - 260.0) ** 2 / 40.0**2 + (y - 190.0) ** 2 / 18.0**2 <= 1.0
    grey = np.where(glare & inside, 235.0, grey)
    grey += np.random.default_rng(258).normal(0.0, 6.0, grey.shape)
    levels = np.clip(np.round(grey), 0, 255).astype(np.uint8)
    mpl_image.imsave(path, levels, cmap="gray", vmin=0, vmax=255)
    return levels


def fe_plate_project(name: str) -> ProjectBuilder:
    """The Fe project whose sample is a platelet outlined in a photo beside the project."""

    def build(directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        photo_path = directory / "fe_platelet.png"
        segmentation = segment_plate_image(plate_photo(photo_path))
        plate = DemagnetizingSample.image_plate(
            segmentation.in_plane_mask(),
            (PLATE_WIDTH, PLATE_WIDTH * segmentation.aspect_ratio),
            PLATE_THICKNESS,
            photo=PlatePhoto(path=str(photo_path)),
        )
        return fe_project(
            name,
            rows=(
                {
                    "label": "Octahedral site",
                    "fractional_position": OCTAHEDRAL_SITE,
                    "settings": _fe_row_settings(),
                },
            ),
            sample=plate,
            sample_name="Fe platelet",
        )(directory)

    return build


# --- Scene steps --------------------------------------------------------------


def select_parallel_group(dialog: QWidget) -> None:
    """Select the commensurate group whose dipolar field points along the moment."""

    for index, payload in enumerate(dialog._payloads):
        members = payload.get("members") or [payload]
        first = members[0] if isinstance(members, list) and members else payload
        dipolar = first.get("dipolar_T", (0.0, 0.0, 0.0))
        if isinstance(dipolar, (list, tuple)) and len(dipolar) == 3 and float(dipolar[2]) > 0:
            dialog._comm_group_table.selectRow(index)
            return
    raise RuntimeError("No result group has a dipolar field along the moment")


def open_plate_photo(window: MainWindow) -> None:
    """Open Plate from Photo from the Sample editor."""

    when_modal("SampleEditorDialog", lambda dialog: dialog._photo_button.click())
    open_sample_editor(window)


def orient_disc_normal_to_110(dialog: QWidget) -> None:
    """Make the sample an oblate disc cut with its face on (1 1 0) and its a axis along [0 0 1]."""

    dialog._shape.setCurrentIndex(dialog._shape.findData("ellipsoid"))
    dialog._ellipsoid_a.setValue(4.0)
    dialog._ellipsoid_b.setValue(4.0)
    dialog._ellipsoid_c.setValue(0.5)
    dialog._orientation_mode.setCurrentIndex(dialog._orientation_mode.findData("directions"))
    for edit, value in zip(dialog._normal_inputs, ("1", "1", "0"), strict=True):
        edit.setText(value)
    for edit, value in zip(dialog._in_plane_inputs, ("0", "0", "1"), strict=True):
        edit.setText(value)
    # The 3D preview redraws once the edits pause.
    QTest.qWait(2 * PREVIEW_DEBOUNCE_MS)
    settle(QApplication.instance())
    frame_viewers(dialog)
    focus_default_button(dialog)


def fill_octahedral_manual_site(dialog: QWidget) -> None:
    """Fill the Add manual muon site dialog with the bcc Fe octahedral site (0.5, 0, 0)."""

    dialog._label_edit.setText("Octahedral site")
    for edit, value in zip(
        (dialog._fx_edit, dialog._fy_edit, dialog._fz_edit), OCTAHEDRAL_SITE, strict=True
    ):
        edit.setText(f"{value:g}")
    focus_default_button(dialog)


# --- Scenes -------------------------------------------------------------------

_OCTAHEDRAL_ROW: dict[str, object] = {
    "label": "Octahedral site",
    "fractional_position": OCTAHEDRAL_SITE,
    "settings": _fe_row_settings(),
}
_TETRAHEDRAL_ROW: dict[str, object] = {
    "label": "Tetrahedral site",
    "fractional_position": TETRAHEDRAL_SITE,
    "settings": _fe_row_settings(),
}
octahedral_project = fe_project("Iron", rows=(_OCTAHEDRAL_ROW,))
both_sites_project = fe_project("Iron", rows=(_OCTAHEDRAL_ROW, _TETRAHEDRAL_ROW))
tetrahedral_project = fe_project("Iron tetrahedral", rows=(_TETRAHEDRAL_ROW,))
no_demag_project = fe_project(
    "Iron without demagnetizing field",
    rows=({**_OCTAHEDRAL_ROW, "use_sample": False},),
    sample=None,
)
infinite_plate_project = fe_project(
    "Iron infinite plate",
    rows=(_OCTAHEDRAL_ROW,),
    sample=DemagnetizingSample(shape="infinite_plate"),
    sample_name="Infinite plate (c)",
)
measured_mag_project = fe_project(
    "Iron measured magnetisation",
    rows=(
        {
            "label": "Octahedral site",
            "fractional_position": OCTAHEDRAL_SITE,
            "settings": _fe_row_settings(
                use_measured_magnetization=True,
                measured_magnetization=(0.0, 0.0, MEASURED_MAGNETISATION_MU_B),
            ),
        },
    ),
)

# --- Hyperfine Coupling ---------------------------------------------------------
# The run on the Hyperfine Coupling theory page: the muon at the unrelaxed
# tetrahedral and octahedral sites of a 2 x 2 x 2 supercell, PBE. The
# relaxations return their starts; the tetrahedral site's magres job gives
# that run's tensor (its CASTEP output, kept under tests/fixtures/hyperfine)
# and its 2.20 μB Fe moments.
HYPERFINE_SUPERCELL = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
HYPERFINE_CUTOFF_EV = 700.0
HYPERFINE_KPOINTS = (8, 8, 8)
HYPERFINE_MAGRES = PROJECT_ROOT / "tests" / "fixtures" / "hyperfine" / "fe_tetrahedral_muon.magres"
FE_MULLIKEN_SPIN = 2.20  # μB per Fe
MUON_MULLIKEN_SPIN = -0.02  # μB
# Final energies of the two relaxations in eV: DFT puts the muon at the tetrahedral site.
SITE_ENERGIES_EV = {TETRAHEDRAL_SITE: -13827.336, OCTAHEDRAL_SITE: -13827.169}


def _job_cell(job_dir: Path, seed: str) -> Any:
    from mufinder.castep_io.cell_parser import parse_cell_file

    return parse_cell_file(job_dir / f"{seed}.cell").cell_file


def _cell_atoms(cell: Any) -> tuple[list[str], list[list[float]]]:
    positions = cell.positions_frac.positions
    return (
        [position.species for position in positions],
        [list(position.coordinates) for position in positions],
    )


def _relaxation_outputs(window: MainWindow):
    """An unmoved ``-out.cell`` and a CASTEP output with Mulliken spins for each start."""

    def write(job: Any, job_dir: Path, seed: str) -> bool:
        _definition, row = window._muon_relaxation_controller.definition_and_row_for_job(job)
        start = tuple(float(value) for value in row.initial_fractional_position)
        cell = _job_cell(job_dir, seed)
        species, fractional = _cell_atoms(cell)
        (job_dir / f"{seed}-out.cell").write_text(
            cell_text(cell.lattice_cart.vectors, species, fractional), encoding="utf-8"
        )
        spins = [MUON_MULLIKEN_SPIN if symbol == "H:mu" else FE_MULLIKEN_SPIN for symbol in species]
        energy = min(
            SITE_ENERGIES_EV.items(), key=lambda item: np.linalg.norm(np.subtract(item[0], start))
        )[1]
        text = castep_text(
            energy=energy, species=species, geometry=True, wall_time=659.4, mulliken_spins=spins
        )
        (job_dir / f"{seed}.castep").write_text(text, encoding="utf-8")
        return True

    return write


def _hyperfine_outputs(_job: Any, job_dir: Path, seed: str) -> bool:
    """The tetrahedral run's ``.magres`` and CASTEP output."""

    cell = _job_cell(job_dir, seed)
    species, _fractional = _cell_atoms(cell)
    (job_dir / f"{seed}.magres").write_text(
        HYPERFINE_MAGRES.read_text(encoding="utf-8"), encoding="utf-8"
    )
    text = castep_text(energy=-13827.2, species=species, geometry=False, wall_time=220.0)
    (job_dir / f"{seed}.castep").write_text(text, encoding="utf-8")
    return True


def fe_hyperfine_project(directory: Path) -> Path:
    """Both sites relaxed, clustered and pinned; the tetrahedral site's hyperfine job run."""

    from mufinder.services.magnetic_structures import create_magnetic_structure

    app = QApplication.instance()
    host = fe_host()
    service, document = new_project(directory, "Iron hyperfine", host)
    create_magnetic_structure(
        document,
        name="Fe FM",
        model=fe_magnetic_model(),
        host_structure_id=host.id,
    )
    service.set_recommended_xc_functional(document, "PBE")
    service.create_workflow_supercell_asset(
        document,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        host_structure_id=host.id,
        matrix=HYPERFINE_SUPERCELL,
        label="2x2x2",
    )
    lattice = (np.asarray(HYPERFINE_SUPERCELL, float) @ np.asarray(host.lattice_vectors)).tolist()
    service.set_recommended_cutoff(
        document, HYPERFINE_CUTOFF_EV, method="manual", xc_functional="PBE"
    )
    service.set_recommended_kpoint_grid(
        document, HYPERFINE_KPOINTS, lattice_vectors=lattice, method="manual", xc_functional="PBE"
    )
    for x, y, z in (TETRAHEDRAL_SITE, OCTAHEDRAL_SITE):
        service.generate_candidate_sites(
            document,
            method="manual",
            parameters={"coord_system": "fractional", "x": x, "y": y, "z": z},
        )
    service.save_project(document)

    with opened(app, document.project_root) as window, refuse_message_boxes(app):
        document = window._document
        when_modal("MuonChargeStateDialog", lambda dialog: dialog.accept())
        window._muon_relaxation_controller.stage_sites(
            [str(site.id) for site in document.sites.values()]
        )
        relaxations = window._muon_relaxation_view
        for entry in list(relaxations._row_entries()):
            relaxations.set_row_supercell(entry.row_id, HYPERFINE_SUPERCELL)
        relaxations._active_table().clearSelection()
        with synthetic_runs(window, _relaxation_outputs(window)):
            relaxations._run_local_selected_rows()
        cluster_and_pin(window, POSITIVE_MUON_CHARGE_STATE, "Iron sites")

        window._set_active_route("hyperfine_coupling")
        hyperfine = window._hyperfine_coupling_controller
        add_sites(window, hyperfine)
        tetrahedral = min(hyperfine.candidates(), key=lambda candidate: candidate.total_energy_eV)
        with synthetic_runs(window, _hyperfine_outputs):
            hyperfine.submit([tetrahedral.key], target="local")
        window._save_project()
        return document.project_root


def select_first_result(page: QWidget) -> None:
    """Select the first completed result, so Use in Magnetic Fields is enabled."""

    page._sources_table.selectRow(0)


SCENES: dict[str, Scene] = {
    "fe_host_structure": Scene(
        octahedral_project,
        "host_structure",
        Page("_host_structure_view", (1100, 760), prepare=view_along_a),
    ),
    "fe_magnetic_fields_page": Scene(
        both_sites_project,
        "magnetic_fields",
        Page("_magnetic_field_view", (1160, 580)),
        setup=calculate_magnetic_rows,
    ),
    "fe_tetrahedral_sites": Scene(
        tetrahedral_project,
        "magnetic_fields",
        Floating(lambda window: open_magnetic_results(window, 0), size=(1120, 740)),
        setup=calculate_magnetic_rows,
    ),
    "fe_equivalent_sites": Scene(
        no_demag_project,
        "magnetic_fields",
        Floating(
            lambda window: open_magnetic_results(window, 0),
            size=(1120, 740),
            prepare=select_parallel_group,
        ),
        setup=calculate_magnetic_rows,
    ),
    "fe_demagnetizing_shapes": Scene(
        infinite_plate_project,
        "magnetic_fields",
        Dialog(
            open_sample_editor,
            kind="SampleEditorDialog",
            size=(1200, 760),
            prepare=lambda dialog: (frame_viewers(dialog), focus_default_button(dialog)),
        ),
    ),
    "fe_oriented_demagnetizing_sample": Scene(
        octahedral_project,
        "magnetic_fields",
        Dialog(
            open_sample_editor,
            kind="SampleEditorDialog",
            size=(1200, 760),
            prepare=orient_disc_normal_to_110,
        ),
    ),
    "fe_plate_photo_outline": Scene(
        fe_plate_project("Iron platelet outline"),
        "magnetic_fields",
        Dialog(
            open_plate_photo,
            kind="SamplePhotoDialog",
            size=(1000, 600),
            prepare=focus_default_button,
        ),
    ),
    "fe_photographed_plate": Scene(
        fe_plate_project("Iron platelet"),
        "magnetic_fields",
        Dialog(
            open_sample_editor,
            kind="SampleEditorDialog",
            size=(1200, 760),
            prepare=lambda dialog: (frame_viewers(dialog), focus_default_button(dialog)),
        ),
    ),
    "fe_measured_magnetisation": Scene(
        measured_mag_project,
        "magnetic_fields",
        Dialog(
            lambda window: window._magnetic_fields_controller.configure_rows(
                [window._magnetic_field_view.row_id_at(0)]
            ),
            kind="MagneticFieldConfigureDialog",
            size=(760, 720),
            prepare=focus_default_button,
        ),
    ),
    "fe_select_muon_site": Scene(
        octahedral_project,
        "magnetic_fields",
        Dialog(
            lambda window: window._magnetic_field_view._add_manual_site_button.click(),
            kind="ManualMuonSiteDialog",
            size=(640, 320),
            prepare=fill_octahedral_manual_site,
        ),
    ),
    "fe_hyperfine_coupling_page": Scene(
        fe_hyperfine_project,
        "hyperfine_coupling",
        Page("_hyperfine_coupling_view", (1100, 420), prepare=select_first_result),
    ),
    "fe_magnetic_workspaces": Scene(
        both_sites_project,
        "magnetic_fields",
        Window((1280, 860)),
        setup=calculate_magnetic_rows,
    ),
}
