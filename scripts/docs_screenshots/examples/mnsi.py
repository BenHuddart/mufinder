"""Manganese silicide: the Magnetic Fields worked example for an incommensurate helix.

B20 MnSi (space group P2₁3, a = 4.558 Å) is a helimagnet below about 29 K: the
Mn moments rotate in the plane perpendicular to a propagation vector q along
[111], left-handed, with a period of about 18 nm. The positive muon stops at
the 4a site with x = 0.532 (Amato et al. 2014). The scenes build that helix
with the structure builder's preset helper, sample the field distribution at
the four 4a positions of one k domain with the real ``muesr`` calculation, and
break site II's distribution into its field terms. The project is a host
structure and a Magnetic Fields form: no CASTEP job is involved.
``docs/user_guide/examples/mnsi.rst`` tells the story these scenes illustrate.

The helix and the contact coupling are the plain model of the literature, not
a fit: Dalmas de Réotier et al. (2016) refine a second Mn orbit that this
example leaves out. Every field is computed on a grid of phases, so the
screenshots are identical from one run to the next.
"""

from __future__ import annotations

# The render module configures Qt and VTK, so it is imported before them.
from ..render import (
    Dialog,
    Floating,
    Page,
    ProjectBuilder,
    Scene,
    calculate_magnetic_rows,
    focus_default_button,
    frame_viewers,
    magnetic_project,
    open_magnetic_results,
    open_magnetic_structure_manager,
    settle,
    when_modal,
)

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QApplication, QDialog

from mufinder.domain.models import Structure
from mufinder.science.magnetic_structure import (
    AtomSelector,
    MagneticStructureModel,
    allocate_q_basis_row,
)

if TYPE_CHECKING:
    from mufinder.app.main_window import MainWindow

# --- The host and the helix ------------------------------------------------------

MNSI_A = 4.558  # Å
MN_X = 0.138  # 4a
SI_X = 0.845  # 4a
MUON_X = 0.532  # 4a, the site Amato et al. (2014) find
# The helix: |k| = 0.035 Å⁻¹ along [111], which is 0.0147 r.l.u. along each axis.
Q_RLU = (0.0147, 0.0147, 0.0147)
MN_MOMENT_MU_B = 0.385  # per Mn at 5 K (Dalmas de Réotier et al. 2016)
# The contact coupling that makes the dipolar and contact fields reproduce the
# edges Amato et al. (2014) predict. Their transverse-field coupling,
# -0.9276 mol/emu, is -0.518 T/μB for a moment of 1 μB per Mn; -0.505 T/μB is
# 2.5 % smaller.
CONTACT_COUPLING_T_PER_MU_B = "-0.505"
# The three nearest Mn tie 1.760 Å from every 4a muon position, so the contact
# shell takes all three; the default of two would split them.
MNSI_CONTACT_NEIGHBOURS = 3
# Site II of the four 4a positions, which are equivalent to III and IV and
# stand apart from site I on the k axis.
SITE_II = (0.968, 0.468, 0.032)


def _4a(x: float) -> list[list[float]]:
    """The four 4a positions (x, x, x), (-x+1/2, -x, x+1/2), (-x, x+1/2, -x+1/2), (x+1/2, -x+1/2, -x)."""

    return [
        [value % 1.0 for value in position]
        for position in (
            (x, x, x),
            (-x + 0.5, -x, x + 0.5),
            (-x, x + 0.5, -x + 0.5),
            (x + 0.5, -x + 0.5, -x),
        )
    ]


def mnsi_host() -> Structure:
    """The cubic B20 cell: four Mn and four Si on the 4a positions."""

    return Structure(
        label="MnSi",
        lattice_vectors=[[MNSI_A, 0.0, 0.0], [0.0, MNSI_A, 0.0], [0.0, 0.0, MNSI_A]],
        species=["Mn"] * 4 + ["Si"] * 4,
        fractional_positions=_4a(MN_X) + _4a(SI_X),
    )


def choose_helix(dialog: QDialog) -> None:
    """Fill the ``Add magnetic component`` dialog: a left-handed helix of Mn moments along the typed q."""

    dialog._kind_combo.setCurrentIndex(dialog._kind_combo.findData("helix"))
    dialog._target_combo.set_selector(AtomSelector.species("Mn"))
    dialog._amplitude.setText(str(MN_MOMENT_MU_B))
    dialog._q_source_combo.setCurrentIndex(dialog._q_source_combo.findData("vector"))
    for edit, value in zip(dialog._typed_q, Q_RLU, strict=True):
        edit.setText(str(value))
    dialog._handedness_combo.setCurrentIndex(dialog._handedness_combo.findData(-1))
    focus_default_button(dialog)


def mnsi_magnetic_model() -> MagneticStructureModel:
    """The helix, built by the component dialog with the choices of :func:`choose_helix`."""

    from mufinder.app.magnetic_component_dialogs import MagneticComponentDialog

    model = MagneticStructureModel()
    dialog = MagneticComponentDialog(mnsi_host(), model=model)
    choose_helix(dialog)
    q_basis, q_coeff = allocate_q_basis_row(model, dialog.q_vector())
    helix = dialog.component(q_coeff)
    dialog.deleteLater()
    return MagneticStructureModel(q_basis_rlu=q_basis, components=(helix,))


def mnsi_project(
    name: str,
    *,
    site: tuple[float, float, float] = (MUON_X, MUON_X, MUON_X),
    site_label: str = "4a site",
    include_equivalent_sites: bool = True,
    model: MagneticStructureModel | None = None,
) -> ProjectBuilder:
    """A builder for the MnSi host, its helix (or ``model``) and one Magnetic Fields row."""

    host = mnsi_host()
    settings: dict[str, object] = {
        "include_equivalent_sites": include_equivalent_sites,
        "hyperfine_coupling": CONTACT_COUPLING_T_PER_MU_B,
        "hyperfine_coupling_unit": "T_per_muB",
        # The contact shell: the three Mn that tie 1.760 Å from the muon.
        "contact_nnn": MNSI_CONTACT_NEIGHBOURS,
    }
    row_spec: dict[str, object] = {
        "label": site_label,
        "fractional_position": site,
        "settings": settings,
    }

    def build(directory: Path) -> Path:
        # The helix is built when the project is, not when the module is imported:
        # the preset helper is a Qt dialog.
        return magnetic_project(
            name,
            host,
            model or mnsi_magnetic_model(),
            structure_name="MnSi helix",
            rows=(row_spec,),
        )(directory)

    return build


# --- Scene steps --------------------------------------------------------------


def _manager_step(step) -> None:
    """Run ``step`` on the ``MagneticStructureManagerDialog`` once it is open."""

    when_modal("MagneticStructureManagerDialog", step)


def open_preset_helper(window: MainWindow) -> None:
    """Open the empty structure manager and click ``Add component…``."""

    _manager_step(lambda manager: manager._builder._add_component_button.click())
    open_magnetic_structure_manager(window)


def open_component_editor(window: MainWindow) -> None:
    """Open the structure manager, select the helix and click ``Edit…``."""

    def edit(manager: QDialog) -> None:
        manager._builder._component_table.selectRow(0)
        manager._builder._edit_button.click()

    _manager_step(edit)
    open_magnetic_structure_manager(window)


def preview_two_cells(manager: QDialog) -> None:
    """Repeat the preview twice along a, b and c: the helix turns slowly, so the arrows show its start."""

    builder = manager._builder
    for repeat in (builder._repeat_a, builder._repeat_b, builder._repeat_c):
        repeat.setValue(2)
    settle(QApplication.instance())
    frame_viewers(manager)


def open_q_basis_dialog(window: MainWindow) -> None:
    """Open the structure manager and click ``Edit q basis…``."""

    _manager_step(lambda manager: manager._builder._edit_q_basis_button.click())
    open_magnetic_structure_manager(window)


def simulate_polarisation(title: str, *, collision_rate: float = 0.0):
    """A scene step: calculate the four sites' fields, click ``Simulate polarisation…`` and run.

    The settings are those of the worked example: a polycrystal in zero field
    over 16 μs with automatic time-grid and spectrum settings.
    """

    def configure(dialog: QDialog) -> None:
        dialog._polycrystal_radio.setChecked(True)
        dialog._end_time_spin.setValue(16.0)
        dialog._label_edit.setText(title)
        if collision_rate > 0.0:
            dialog._dynamics_strong_radio.setChecked(True)
            dialog._collision_rate_spin.setValue(collision_rate)
        dialog._primary_button.click()

    def step(window: MainWindow) -> None:
        calculate_magnetic_rows(window)
        when_modal("PolarisationConfigureDialog", configure)
        window._magnetic_field_view._polarisation_button.click()
        settle(QApplication.instance())
        if window._magnetic_field_view.polarisation_tab.row_count() == 0:
            raise RuntimeError("The polarisation simulation did not produce a stored simulation")

    return step


def open_polarisation_results(window: MainWindow) -> QDialog:
    """Return the open ``PolarisationResultsDialog`` (opening the first simulation if needed)."""

    controller = window._polarisation_controller
    dialogs = controller.open_results_dialogs()
    if dialogs:
        return next(iter(dialogs.values()))
    sim_id = window._magnetic_field_view.polarisation_tab.simulation_id_at(0)
    if sim_id is None:
        raise RuntimeError("No polarisation simulation exists to open")
    controller.open_results_dialog(sim_id)
    dialog = controller.open_results_dialogs().get(sim_id)
    if dialog is None:
        raise RuntimeError(f"Could not open results dialog for simulation {sim_id}")
    return dialog


# --- Scenes -------------------------------------------------------------------

helix_project = mnsi_project("MnSi")

SCENES: dict[str, Scene] = {
    "mnsi_host_structure": Scene(
        helix_project,
        "host_structure",
        Page("_host_structure_view", (1100, 760), prepare=frame_viewers),
    ),
    "mnsi_magnetic_structure_builder": Scene(
        helix_project,
        "magnetic_fields",
        Dialog(
            open_magnetic_structure_manager,
            kind="MagneticStructureManagerDialog",
            size=(1220, 860),
            prepare=preview_two_cells,
        ),
    ),
    "mnsi_q_basis": Scene(
        helix_project,
        "magnetic_fields",
        Dialog(
            open_q_basis_dialog,
            kind="QBasisDialog",
            size=(620, 280),
            prepare=focus_default_button,
        ),
    ),
    "mnsi_q_picker": Scene(
        helix_project,
        "magnetic_fields",
        Dialog(
            open_component_editor,
            kind="MagneticComponentDialog",
            size=(620, 500),
            prepare=focus_default_button,
        ),
    ),
    "mnsi_preset_helper": Scene(
        mnsi_project("MnSi empty", model=MagneticStructureModel()),
        "magnetic_fields",
        Dialog(
            open_preset_helper,
            kind="MagneticComponentDialog",
            size=(620, 540),
            prepare=choose_helix,
        ),
    ),
    "mnsi_magnetic_fields_page": Scene(
        helix_project,
        "magnetic_fields",
        Page("_magnetic_field_view", (1160, 560)),
        setup=calculate_magnetic_rows,
    ),
    "mnsi_field_distribution": Scene(
        helix_project,
        "magnetic_fields",
        Floating(
            lambda window: open_magnetic_results(window, 0),
            size=(1240, 780),
            region=lambda dialog: dialog._dist_plot_frame,
        ),
        setup=calculate_magnetic_rows,
    ),
    "mnsi_distribution_breakdown": Scene(
        mnsi_project(
            "MnSi site II",
            site=SITE_II,
            site_label="Site II",
            include_equivalent_sites=False,
        ),
        "magnetic_fields",
        Floating(lambda window: open_magnetic_results(window, 0), size=(1200, 760)),
        setup=calculate_magnetic_rows,
    ),
    "mnsi_polarisation": Scene(
        helix_project,
        "magnetic_fields",
        Floating(open_polarisation_results, size=(1160, 780)),
        setup=simulate_polarisation("ZF powder"),
    ),
    "mnsi_polarisation_dynamics": Scene(
        helix_project,
        "magnetic_fields",
        Floating(open_polarisation_results, size=(1160, 780)),
        setup=simulate_polarisation("ZF powder, ν = 2 μs⁻¹", collision_rate=2.0),
    ),
}
