"""Every dialog and workflow page meets the keyboard baseline.

The baseline (``docs/architecture.rst``, Keyboard baseline):

1. Tab and Shift+Tab reach every enabled, shown control.
2. Tab follows the screen panel by panel, as ``screen_tab_order`` reads it: a panel
   is finished before the next, and inside one, top to bottom and then left to right.
3. Enter presses the default button, where a dialog has one, and Escape cancels.

Each dialog is built with test content, shown and walked with real Tab and
Shift+Tab presses; Enter and Escape are pressed from where it opens and from every
stop, with the dialog's accept and reject recorded instead of run. Each page is
walked inside the main window of a project with a row on every page that lists rows.
``DIALOGS`` must hold every ``QDialog`` subclass in ``mufinder.app``, and
``KNOWN_EXCEPTIONS`` the places that keep a deliberate difference, each with its
reason. An exception that starts passing fails, so the list cannot go stale.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
from pathlib import Path
import pkgutil
from uuid import uuid4

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QPushButton,
    QWidget,
)
import shiboken6

import mufinder.app
from mufinder.app.table_keyboard import KEEP_OWN_TAB_ORDER
from tests.support.qt import open_and_take_focus, press_key
from tests.support.keyboard import (
    WALK_LIMIT,
    DialogKeys,
    address,
    cell_table,
    controls_to_reach,
    describe,
    option_group_faults,
    reverse_faults,
    screen_order_faults,
    tab_walk,
    unreached,
)

# (target, rule): (the dialog attribute holding the control it is excused on, or None
# for every control, and why it keeps its difference). The rules are "reach", "order",
# "group" (Tab takes an exclusive group at its chosen option), "enter", "escape" and,
# for a main-window page, "exit": where Tab goes after the page.
KNOWN_EXCEPTIONS: dict[tuple[str, str], tuple[str | None, str]] = {
    **{
        (target, "enter"): (
            "_queue_combo",
            "Enter in the editable queue box keeps the typed queue name instead of pressing OK.",
        )
        for target in ("ClusterSubmissionDialog", "ClusterSubmissionDialog (k-points)")
    },
    ("MuonSitesDialog", "enter"): (
        "notes_edit",
        "Enter in the site's notes starts a new line, as in any multi-line text box.",
    ),
    ("TemplateEditorDialog", "enter"): (
        "_columns",
        "Enter in the template starts a new line, as in any multi-line text box, and in "
        "the variable list inserts the selected variable.",
    ),
    ("GeometryProgressDialog", "reach"): (
        "_table",
        "The criteria table is display-only and is not a Tab stop.",
    ),
    **{
        (f"page:{case}", "exit"): (
            None,
            "Built when first opened, after the job dashboard, so Qt puts it last in the "
            "window's Tab chain and Tab leaves it for the navigator first.",
        )
        for case in (
            "energy_barriers",
            "energy_barriers (no hop selected)",
            "energy_barriers (viewer popped out and restored)",
        )
    },
    ("page:muon_analysis (with an analysis)", "order"): (
        "_workspace_tabs",
        "An analysis's tab is built after the job dashboard, so Qt puts it last in the "
        "window's Tab chain: Tab leaves the tab bar for the dashboard and comes back.",
    ),
    ("page:muon_analysis (with an analysis)", "exit"): (
        None,
        "An analysis's tab is built after the job dashboard, so Tab leaves the tab bar "
        "for the dashboard and Shift+Tab leaves it for the navigator.",
    ),
}

# The path Tab, then Shift+Tab, takes out of a page with an "exit" exception, which
# excuses that path alone.
LATE_EXITS: dict[str, tuple[list[str], list[str]]] = {
    **{
        f"page:{case}": (
            ["navigator", "dashboard", "status bar"],
            ["status bar", "dashboard", "navigator"],
        )
        for case in (
            "energy_barriers",
            "energy_barriers (no hop selected)",
            "energy_barriers (viewer popped out and restored)",
        )
    },
    "page:muon_analysis (with an analysis)": (["dashboard", "status bar"], ["navigator"]),
}

# Dialog classes in ``mufinder.app`` that the registry does not build, with the reason.
NOT_BUILT: dict[str, str] = {}


@pytest.fixture(autouse=True)
def _no_blocking_dialogs(monkeypatch):
    """No message box, file dialog, input dialog or nested ``exec`` may block a walk."""

    def _answer(answer):
        return staticmethod(lambda *args, **kwargs: answer)

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, _answer(QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "question", _answer(QMessageBox.StandardButton.No))
    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, _answer(("", "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", _answer(([], "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _answer(""))
    monkeypatch.setattr(QInputDialog, "getText", _answer(("", False)))
    monkeypatch.setattr(QInputDialog, "getItem", _answer(("", False)))
    monkeypatch.setattr(QDialog, "exec", lambda self, *args: 0)
    monkeypatch.setattr(QMessageBox, "exec", lambda self, *args: 0)


class _Context:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        # Parents a dialog is opened from, closed with it.
        self.keep: list[QWidget] = []


# ------------------------------------------------------------------- dialog builders


def _hubbard_u(ctx):
    from tests.app.test_table_keyboard import _hubbard_u_dialog

    return _hubbard_u_dialog()


def _text_prompt(ctx):
    from mufinder.app.workflow_table_utils import _TextPromptDialog

    return _TextPromptDialog(
        None,
        "Rename site",
        "Name (leave empty for the default name):",
        accept_label="Rename",
        text="8c · site 1",
    )


def _new_project(ctx):
    from mufinder.app.new_project_dialog import NewProjectDialog

    dialog = NewProjectDialog(str(ctx.tmp))
    dialog._name_edit.setText("Keyboard")
    return dialog


def _parameter_help(ctx):
    from mufinder.app.help_dialog import ParameterHelpDialog
    from mufinder.castep_io.schema import get_keyword_spec

    return ParameterHelpDialog(get_keyword_spec("param", "cut_off_energy"))


def _supercell_editor(ctx):
    from tests.app.test_supercell_dialog import _make_editor

    return _make_editor(ctx.tmp)


def _kpoint_spacing(ctx):
    from mufinder.app.kpoint_convergence_widget import KPointSpacingDialog

    return KPointSpacingDialog(
        {"spacing": 0.25},
        lattice=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        listed=[(1, 1, 1)],
    )


def _kpoint_grid(ctx):
    from mufinder.app.kpoint_convergence_widget import KPointGridDialog

    return KPointGridDialog((2, 3, 4))


def _advanced_selection(ctx):
    from mufinder.app.param_dialog import _AdvancedSelectionDialog
    from tests.app.test_param_dialog import _picker_dialog

    parent = _picker_dialog()
    ctx.keep.append(parent)
    return _AdvancedSelectionDialog(parent._available_advanced_specs(), parent)


def _parameter(ctx):
    from mufinder.app.param_dialog import ParameterDialog
    from tests.app.test_param_dialog import _dialog_specs

    return ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_cutoff")


def _parameter_tall(ctx):
    from tests.app.test_param_dialog import _tall_parameter_dialog

    return _tall_parameter_dialog(read_only=False)


def _cluster_setup(ctx):
    from mufinder.app.cluster_setup_dialog import ClusterSetupDialog
    from tests.support.cluster_profiles import old_scarf_settings

    # An old saved SCARF profile, so the notice of its differences shows.
    return ClusterSetupDialog(settings=old_scarf_settings())


def _template_editor(ctx):
    from PySide6.QtCore import QSettings

    from mufinder.app.template_editor_dialog import TemplateEditorDialog
    from mufinder.domain.cluster import ClusterConfig
    from mufinder.services.script_template import builtin_template_text

    # The SCARF built-in has a warning and a left-out line, so message rows show.
    return TemplateEditorDialog(
        text="",
        starting_text=builtin_template_text("", cluster_name="SCARF"),
        config=ClusterConfig(name="SCARF", hostname="login.example.org"),
        settings=QSettings(str(ctx.tmp / "settings.ini"), QSettings.Format.IniFormat),
    )


def _detect_variables(ctx):
    from mufinder.app.detect_variables_dialog import DetectVariablesDialog
    from mufinder.services.script_template_detect import detect_template_variables

    return DetectVariablesDialog(
        detect_template_variables(
            "#!/bin/bash\n#SBATCH -n 8 -t 1:00:00\nsrun -n 8 castep.mpi quartz\n"
            "cp quartz.castep /tmp/\n"
        )
    )


def _magnetic_texture(ctx):
    from tests.app.test_table_keyboard import _magnetic_texture_dialog

    return _magnetic_texture_dialog()


def _magnetic_texture_skyrmion(ctx):
    from mufinder.app.magnetic_texture_dialog import MagneticTextureDialog
    from tests.support.magnetic_fields import coo_structure

    return MagneticTextureDialog(coo_structure())


def _continue_relaxation(ctx):
    from tests.app.test_continue_relaxation_dialog import _make_dialog

    return _make_dialog()


def _relaxation_import(ctx):
    from mufinder.app.relaxation_import_dialog import RelaxationImportDialog
    from mufinder.services.relaxation_import import scan_relaxation_folder
    from tests.services.test_relaxation_import_scan import HOST_LATTICE, build_folder

    folder = build_folder(ctx.tmp, sites=(1, 2))
    return RelaxationImportDialog(scan_relaxation_folder(folder, host_lattice=HOST_LATTICE))


def _import_batch_chooser(ctx):
    from mufinder.app.relaxation_import_dialog import ImportBatchChooser

    return ImportBatchChooser(["Batch 1 (2 relaxations)", "Batch 2 (3 relaxations)"])


def _cluster_positions(ctx):
    from mufinder.app.muon_generation_widget import _ClusterPositionsDialog

    return _ClusterPositionsDialog([{"label": "Site A", "fractional": [0.1, 0.2, 0.3]}])


def _quantum_corrections_config(ctx):
    from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
    from tests.app.test_workflow_dialogs import _quantum_specs

    return QuantumCorrectionsConfigDialog(specs=_quantum_specs(), num_farms=6)


def _hyperfine_config(ctx):
    from mufinder.app.workflow_dialogs import HyperfineCouplingConfigDialog
    from tests.app.test_workflow_dialogs import _quantum_specs

    return HyperfineCouplingConfigDialog(
        specs=_quantum_specs(), intro_text="One magres job per site."
    )


def _neb_config(ctx):
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
    from tests.app.test_param_dialog import _neb_dialog_specs

    return NudgedElasticBandConfigDialog(specs=_neb_dialog_specs(), num_farms=3)


def _quantum_analysis(ctx):
    from tests.support.quantum_corrections import open_quantum_analysis_dialog

    return open_quantum_analysis_dialog(ctx.tmp)


def _coupling_pair(ctx):
    from mufinder.app.quantum_analysis_dialog import MuonCouplingPairDialog
    from tests.support.quantum_corrections import open_quantum_analysis_dialog

    parent = open_quantum_analysis_dialog(ctx.tmp)
    ctx.keep.append(parent)
    return MuonCouplingPairDialog(parent._calculation)


def _quantum_help(ctx):
    from mufinder.app.quantum_analysis_dialog import QuantumAnalysisHelpDialog

    return QuantumAnalysisHelpDialog(
        {
            "title": "Equation help",
            "paragraphs": ("Plain-language context.",),
            "equations": (r"E_0=\frac{1}{2}\hbar\omega",),
            "symbols": ((r"E_0", "Ground-state energy."),),
        }
    )


def _geometry_progress(ctx):
    from mufinder.app.geometry_progress_dialog import GeometryProgressDialog
    from mufinder.castep_io.geometry_progress import parse_geometry_progress

    fixture = Path(__file__).parents[1] / "fixtures" / "geometry" / "Si2_bfgs.castep"
    return GeometryProgressDialog("Si2", parse_geometry_progress(fixture))


def _charge_state(ctx):
    from mufinder.app.muon_generation_support import MuonChargeStateDialog

    return MuonChargeStateDialog(site_count=2)


def _cutoff_range(ctx):
    from mufinder.app.convergence_widget import CutoffRangeDialog

    return CutoffRangeDialog({"start": 300.0, "stop": 360.0, "step": 30.0}, listed=[300.0])


def _new_sweep(ctx):
    from mufinder.app.sweep_convergence_widget import SweepNameDialog

    return SweepNameDialog(
        title="New Sweep",
        name="Sweep 2",
        taken=["Sweep 1"],
        accept_text="Add sweep",
        copy_from="Sweep 1",
        cells=[("Single unit cell", None), ("2x1x1 supercell", "1")],
    )


def _rename_sweep(ctx):
    from mufinder.app.sweep_convergence_widget import SweepNameDialog

    return SweepNameDialog(
        title="Rename Sweep", name="Sweep 2", taken=["Sweep 1"], accept_text="Rename"
    )


def _failed_job(ctx):
    from tests.app.test_failed_job_dialog import _dialog, _report

    reports = [
        _report(details=(("Log excerpt", "line 1\nline 2"),), output_directory=ctx.tmp),
        _report("Muon_relax_0009", facts=(("Output folder", "Not found"),)),
    ]
    return _dialog(reports, can_resubmit=True, can_continue=True)


def _site_catalogue(ctx):
    from mufinder.app.muon_sites_dialog import MuonSitesDialog
    from tests.support.muon_sites import host_project, two_site_project

    _service, doc, host = host_project(ctx.tmp, "Catalogue")
    two_site_project(doc, host)
    return MuonSitesDialog(doc)


def _structure_viewer(ctx):
    from mufinder.app.viewer_dialog import StructureViewerDialog

    return StructureViewerDialog()


def _magnetic_structure_manager(ctx):
    from mufinder.app.magnetic_structure_manager_dialog import MagneticStructureManagerDialog
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.magnetic_fields import feo_host_project, two_row_helix_model

    _service, doc, host = feo_host_project(ctx.tmp, "MagManagerKB")
    create_magnetic_structure(doc, name="Helix", model=two_row_helix_model())
    return MagneticStructureManagerDialog(document=doc, source_structure=host, select_mode=True)


def _sample_editor(ctx):
    import mufinder.app.demagnetizing_dialogs as demag_mod
    from mufinder.app.sample_editor_dialog import SampleEditorDialog
    from mufinder.science.demagnetization import DemagnetizingSample
    from mufinder.services.magnetic_samples import create_sample
    from tests.support.magnetic_fields import fake_sample_preview_canvas_class, feo_host_project

    ctx.monkeypatch.setattr(
        demag_mod, "_DemagnetizingPyVistaCanvas", fake_sample_preview_canvas_class()
    )
    _service, doc, host = feo_host_project(ctx.tmp, "SampleEditorKB")
    create_sample(
        doc,
        name="Ellipsoid",
        sample=DemagnetizingSample(shape="ellipsoid", semi_axes=(2.0, 1.0, 1.0)),
    )
    return SampleEditorDialog(document=doc, source_structure=host, select_mode=True)


def _sample_photo(ctx):
    from mufinder.app.sample_photo_dialog import SamplePhotoDialog
    from tests.app.test_sample_photo_dialog import _plate_photo

    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(ctx.tmp))
    return dialog


_LATTICE = ((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0))


def _add_slice_plane(ctx):
    from mufinder.app.uep_wizard import _AddSlicePlaneDialog

    return _AddSlicePlaneDialog(
        selected_positions_ang=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        selected_positions_fractional=[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.2, 0.0)],
        lattice_vectors=_LATTICE,
    )


def _edit_slice_plane(ctx):
    from mufinder.app.uep_wizard import _EditSlicePlaneDialog
    from mufinder.science.uep import plane_from_fractional_anchor_and_miller

    plane = plane_from_fractional_anchor_and_miller(
        anchor_fractional=(0.25, 0.5, 0.75),
        miller_indices=(1.0, 0.0, 1.0),
        lattice_vectors=_LATTICE,
        points_u=21,
        points_v=21,
    )
    return _EditSlicePlaneDialog(plane_number=1, plane=plane, lattice_vectors=_LATTICE)


def _manage_viewer_muons(ctx):
    from tests.app.test_uep_wizard import _si2_dialog

    parent = _si2_dialog()
    ctx.keep.append(parent)
    parent._open_viewer_muon_dialog()
    return parent._viewer_muon_dialog


def _uep_analysis(ctx):
    from tests.app.test_uep_wizard import _si2_dialog

    return _si2_dialog()


def _nuclear_relaxation(ctx):
    from tests.app.test_table_keyboard import _nuclear_relaxation_dialog

    return _nuclear_relaxation_dialog()


def _dipolar_tensor(ctx):
    from tests.app.test_table_keyboard import _dipolar_tensor_dialog

    return _dipolar_tensor_dialog()


def _local_submission(ctx):
    from mufinder.app.submission_dialog import LocalSubmissionDialog

    return LocalSubmissionDialog(
        job_labels=["conv_ecut_300", "conv_ecut_330"], mpirun_configured=True
    )


def _castep_setup(ctx):
    from mufinder.app.castep_setup_dialog import CastepSetupDialog
    from tests.app.test_castep_setup_dialog import _FakeSettings

    return CastepSetupDialog(settings=_FakeSettings())


def _relaxation_analysis_job(ctx):
    from mufinder.app.relaxation_analysis_widget import RelaxationAnalysisJobDialog
    from mufinder.services.source_candidates import CompletedRelaxationAnalysisSource

    ids = [uuid4(), uuid4()]
    sources = [
        CompletedRelaxationAnalysisSource(
            job_id=job_id,
            job_label=label,
            charge_state="positive_muon",
            structure_id=uuid4(),
            site_id=None,
            folded_fractional_position=position,
            total_energy_ev=energy,
        )
        for job_id, label, position, energy in (
            (ids[0], "Included", (0.1, 0.2, 0.3), -10.0),
            (ids[1], "Lower candidate", (0.4, 0.5, 0.6), -10.25),
        )
    ]
    return RelaxationAnalysisJobDialog(
        title="Add Structure to Analysis",
        sources=sources,
        excluded_job_ids={ids[0]},
        reference_job_ids={ids[0]},
    )


def _relaxation_clustering(ctx):
    from tests.app.test_plot_canvas_layout import _relaxation_clustering

    return _relaxation_clustering(1)


def _displacement_analysis(ctx):
    from tests.app.test_plot_canvas_layout import _displacements

    return _displacements()


def _photo_mode(ctx):
    from mufinder.app import photo_mode_dialog
    from mufinder.domain.photos import PhotoScene
    from mufinder.science.photo_scene import looking_from
    from tests.support.photo_fakes import FakePhotoRenderer, photo_atom

    ctx.monkeypatch.setattr(photo_mode_dialog, "PhotoRenderer", FakePhotoRenderer)
    scene = PhotoScene(
        (photo_atom("Fe", (0.0, 0.0, 0.0)), photo_atom("O", (1.9, 0.0, 0.0))),
        ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
    )
    return photo_mode_dialog.PhotoModeDialog(scene, looking_from((1, 0, 0), (0, 0, 1)))


def _photo_export(ctx):
    from mufinder.app.photo_export import FigureExport, PhotoExportDialog

    return PhotoExportDialog((86.0, 70.0), FigureExport())


def _supercell_suggestion(ctx):
    from mufinder.app.supercell_suggestion_dialog import SupercellSuggestionDialog
    from tests.app.test_supercell_suggestion_dialog import _three_candidate_suggestion

    return SupercellSuggestionDialog(suggestion=_three_candidate_suggestion())


def _comparison_job(ctx):
    from mufinder.app.comparison_job_dialog import ComparisonJobDialog
    from tests.app.test_comparison_job_dialog import _job

    return ComparisonJobDialog(jobs=[_job("job-a"), _job("job-b")], default_label="Comparison 1")


def _contact_shell(ctx):
    from mufinder.app.magnetic_field_configure_dialog import ContactShellDialog
    from mufinder.services.magnetic_field_settings import MagneticFieldCalculationSettings

    return ContactShellDialog(MagneticFieldCalculationSettings(contact_nnn=3, contact_rcont=4.0))


def _block_parameter(ctx):
    from tests.app.test_table_keyboard import _block_dialog

    return _block_dialog()


def _convergence_examiner(ctx):
    from tests.app.test_plot_canvas_layout import _convergence_examiner

    return _convergence_examiner()


def _convergence_examiner_narrow(ctx):
    dialog = _convergence_examiner(ctx)
    dialog.resize(dialog.minimumSizeHint().width(), dialog.sizeHint().height())
    return dialog


def _cluster_submission(ctx):
    from mufinder.app.cluster_submission_dialog import ClusterSubmissionDialog
    from tests.app.test_cluster_submission_dialog import _configs

    return ClusterSubmissionDialog(job_labels=["job_a"], cluster_configs=_configs())


def _cluster_submission_kpoints(ctx):
    from mufinder.app.cluster_submission_dialog import ClusterSubmissionDialog
    from mufinder.services.kpoint_parallelism import InitialKpoints
    from tests.app.test_cluster_submission_dialog import _configs

    dialog = ClusterSubmissionDialog(
        job_labels=["job_a"],
        cluster_configs=_configs(),
        kpoint_counts={"job_a": InitialKpoints(12)},
    )
    dialog._num_processes_spin.setValue(8)
    return dialog


def _magnetic_component(ctx):
    from mufinder.app.magnetic_component_dialogs import MagneticComponentDialog
    from tests.support.magnetic_fields import coo_structure

    return MagneticComponentDialog(coo_structure())


def _magnetic_component_conical(ctx):
    from mufinder.app.magnetic_component_dialogs import MagneticComponentDialog
    from tests.support.magnetic_field_sites import feo_host_structure
    from tests.support.magnetic_fields import select_combo_data, two_row_helix_model

    dialog = MagneticComponentDialog(feo_host_structure(), model=two_row_helix_model())
    select_combo_data(dialog._kind_combo, "conical")
    select_combo_data(dialog._direction_combo, MagneticComponentDialog._DIRECTION_CUSTOM)
    select_combo_data(dialog._q_source_combo, MagneticComponentDialog._Q_SOURCE_COMBINATION)
    dialog._q_coeff_inputs[0].setText("1")
    return dialog


def _atom_phase(ctx):
    from tests.app.test_table_keyboard import _atom_phase_dialog

    return _atom_phase_dialog()


def _q_basis(ctx):
    from tests.app.test_table_keyboard import _q_basis_dialog

    return _q_basis_dialog()


def _field_distribution(ctx):
    from tests.app.test_plot_canvas_layout import _field_distribution

    return _field_distribution()


def _manual_muon_site(ctx):
    from mufinder.app.magnetic_field_configure_dialog import ManualMuonSiteDialog
    from tests.support.magnetic_field_sites import feo_host_structure

    return ManualMuonSiteDialog(feo_host_structure(), initial_position=(0.25, 0.25, 0.25))


def _hyperfine_result_picker(ctx):
    from mufinder.app.magnetic_field_configure_dialog import HyperfineResultPickerDialog
    from mufinder.services.hyperfine_results import HyperfinePrefillCandidate

    return HyperfineResultPickerDialog(
        [
            HyperfinePrefillCandidate(
                result_id=uuid4(),
                label="hf_site_1 (0.125 Å⁻³)",
                coupling_angstrom3=0.125,
            ),
            HyperfinePrefillCandidate(
                result_id=uuid4(),
                label="hf_site_1_alt (0.130 Å⁻³)",
                coupling_angstrom3=0.13,
            ),
        ]
    )


def _magnetic_field_configure(ctx, *, multi: bool = False):
    from mufinder.app.magnetic_field_configure_dialog import MagneticFieldConfigureDialog
    from mufinder.science.demagnetization import DemagnetizingSample
    from mufinder.services.magnetic_field_rows import add_manual_row
    from mufinder.services.magnetic_samples import create_sample
    from mufinder.services.project_service import ProjectService
    from tests.support.magnetic_field_sites import feo_host_structure

    service = ProjectService()
    doc = service.create_project(ctx.tmp / f"mf_cfg_{multi}.mufinder", "MF Configure")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    sample = create_sample(doc, name="Sphere", sample=DemagnetizingSample(shape="sphere"))
    row1 = add_manual_row(
        doc,
        (0.25, 0.25, 0.25),
        label="Site 1",
        sample_id=sample.id,
        contact_coupling=0.1,
    )
    rows = [row1]
    if multi:
        row2 = add_manual_row(
            doc,
            (0.25, 0.5, 0.25),
            label="Site 2",
            sample_id=sample.id,
            include_equivalent_sites=False,
            contact_coupling=0.2,
            contact_coupling_unit="T_per_muB",
        )
        rows.append(row2)
    return MagneticFieldConfigureDialog(doc, rows)


def _magnetic_field_results(ctx, *, distribution: bool = False):
    import numpy as np
    from mufinder.app.magnetic_field_results_dialog import MagneticFieldResultsDialog
    from mufinder.science.magnetic_fields import MagneticFieldDistributionResult
    from mufinder.services.magnetic_field_rows import add_manual_row, store_row_field_result
    from mufinder.services.project_service import ProjectService
    from tests.support.field_results import field_result
    from tests.support.magnetic_field_sites import feo_host_structure

    service = ProjectService()
    doc = service.create_project(ctx.tmp / f"mf_res_{distribution}.mufinder", "MF Results")
    host = feo_host_structure()
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    row = add_manual_row(doc, (0.25, 0.25, 0.25), label="Site 1")
    if distribution:
        centres = np.linspace(0.05, 0.25, 25)
        counts = 100.0 * np.exp(-(((centres - 0.15) / 0.04) ** 2))
        fields = np.column_stack((np.zeros_like(centres), np.zeros_like(centres), centres))
        dist = MagneticFieldDistributionResult(
            site_label="site 1",
            muon_position=(0.25, 0.25, 0.25),
            fields_T=fields,
            histogram_centres_T=centres,
            histogram_counts=counts,
            calculation_parameters={
                "radius_ang": 100.0,
                "cells": [21, 21, 21],
                "resolved_phase_sampling": "sobol",
                "phase_sample_count": 25,
                "histogram_bins": 25,
            },
        )
        store_row_field_result(doc, row.id, kind="distribution", results=[dist])
    else:
        res = field_result((0.01, 0.02, 0.15), label="site 1")
        store_row_field_result(doc, row.id, kind="commensurate", results=[res])
    return MagneticFieldResultsDialog(doc, row.id)


def _polarisation_configure(ctx, *, stage: int = 0, edit_mode: bool = False):
    from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
    from mufinder.science.nuclear_relaxation import clear_nuclear_width_tensors_cache
    from mufinder.science.polarisation_simulation import PolarisationSettings
    from tests.support.field_results import feo_field_sources_project

    clear_nuclear_width_tensors_cache()
    doc, _host, _rows = feo_field_sources_project(ctx.tmp, f"pol_cfg_{stage}_{edit_mode}", count=2)
    if stage == 1:
        initial_settings = PolarisationSettings(
            geometry="transverse",
            applied_field_mT=100.0,
            polycrystalline=False,
            crystal_along_beam_uvw=(0.0, 0.0, 1.0),
            crystal_along_spin_uvw=(1.0, 0.0, 0.0),
        )
    elif stage == 2:
        initial_settings = PolarisationSettings(
            geometry="longitudinal",
            applied_field_mT=50.0,
            polycrystalline=True,
            dynamics_model="strong_collision",
            collision_rate_per_us=1.5,
        )
    else:
        initial_settings = PolarisationSettings()
    dialog = PolarisationConfigureDialog(
        doc,
        settings=initial_settings,
        title="FeO test" if edit_mode else "",
        edit_mode=edit_mode,
    )
    dialog.set_current_stage(stage)
    return dialog


def _polarisation_results(ctx, *, oscillatory: bool = True):
    from mufinder.app.polarisation_results_dialog import PolarisationResultsDialog
    from tests.support.polarisation import (
        polarisation_host_project,
        store_sample_polarisation_simulation,
    )

    _service, doc, _host, mag_struct = polarisation_host_project(ctx.tmp, f"PolRes_{oscillatory}")
    record = store_sample_polarisation_simulation(doc, mag_struct.id, oscillatory=oscillatory)
    return PolarisationResultsDialog(doc, record.simulation_id)


def _project_defaults(ctx):
    from mufinder.app.project_defaults_widget import ProjectDefaultsDialog
    from tests.app.test_project_defaults_widget import _summary

    return ProjectDefaultsDialog(_summary())


def _add_hops(ctx):
    from mufinder.app.energy_barriers_dialogs import (
        AddHopsDialog,
        AddHopsEndpoints,
        CounterpartNote,
    )

    endpoints = AddHopsEndpoints(
        reactant_key="site-1",
        reactant_label="Site 1",
        product_key="site-2",
        product_label="Site 2",
        has_project=True,
        has_eligible_endpoints=True,
        symmetry_note="Hops related by the host's symmetry are listed once.",
        counterpart_notes=(
            CounterpartNote(
                "Site 1 has 1 magnetic counterpart at (0, 0.5, 0.5) that is not in the site catalogue.",
                "Host-cell fractional position (0, 0.5, 0.5), 1.59 Å from the site.",
            ),
        ),
    )
    return AddHopsDialog(endpoints, lambda _reactant, _product, _length: True)


def _choose_transition_state(ctx, *, details: bool = False):
    from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog
    from mufinder.app.transition_state_explorer_widget import ExplorerHopOption
    from mufinder.science.energy_barriers import HopSymmetry
    from tests.app.test_transition_state_explorer_widget import (
        _all_dimension_candidates,
        _cubic_host,
        _evidence_candidates,
        _sample_saved_rows,
    )

    dialog = ChooseTransitionStateDialog()
    explorer = dialog.explorer
    explorer.set_hops(
        [
            ExplorerHopOption(
                key="hop-1",
                label="Site 1 → Site 2",
                start_fractional=(0.5, 0.5, 0.0),
                end_fractional=(0.5, 0.5, 0.5),
                structure=_cubic_host(),
                # With geometric extras the Details toggle and the hop's line are shown.
                candidates=_evidence_candidates() if details else _all_dimension_candidates(),
                hop_symmetry=HopSymmetry.MIXED if details else None,
            )
        ]
    )
    explorer.set_saved_transition_states(_sample_saved_rows())
    dialog.finished.connect(lambda _result: explorer.shutdown())
    return dialog


# Target name -> builder. A name is its dialog's class name, with a variant in brackets.
DIALOGS: dict[str, Callable[[_Context], QDialog]] = {
    "AddHopsDialog": _add_hops,
    "AtomPhaseDialog": _atom_phase,
    "BlockParameterDialog": _block_parameter,
    "CastepSetupDialog": _castep_setup,
    "ChooseTransitionStateDialog": _choose_transition_state,
    "ChooseTransitionStateDialog (details)": lambda ctx: _choose_transition_state(
        ctx, details=True
    ),
    "ClusterSetupDialog": _cluster_setup,
    "ClusterSubmissionDialog": _cluster_submission,
    "ClusterSubmissionDialog (k-points)": _cluster_submission_kpoints,
    "ComparisonJobDialog": _comparison_job,
    "ContactShellDialog": _contact_shell,
    "ContinueRelaxationDialog": _continue_relaxation,
    "ConvergenceExaminerDialog": _convergence_examiner,
    "ConvergenceExaminerDialog (narrow)": _convergence_examiner_narrow,
    "CutoffRangeDialog": _cutoff_range,
    "DetectVariablesDialog": _detect_variables,
    "DipolarTensorDialog": _dipolar_tensor,
    "DisplacementAnalysisDialog": _displacement_analysis,
    "FailedJobDialog": _failed_job,
    "GeometryProgressDialog": _geometry_progress,
    "HubbardUDialog": _hubbard_u,
    "HyperfineCouplingConfigDialog": _hyperfine_config,
    "HyperfineResultPickerDialog": _hyperfine_result_picker,
    "ImportBatchChooser": _import_batch_chooser,
    "KPointGridDialog": _kpoint_grid,
    "KPointSpacingDialog": _kpoint_spacing,
    "LocalSubmissionDialog": _local_submission,
    "MagneticComponentDialog": _magnetic_component,
    "MagneticComponentDialog (conical)": _magnetic_component_conical,
    "MagneticFieldConfigureDialog": _magnetic_field_configure,
    "MagneticFieldConfigureDialog (multi-row)": lambda ctx: _magnetic_field_configure(
        ctx, multi=True
    ),
    "MagneticFieldDistributionDialog": _field_distribution,
    "MagneticFieldResultsDialog": _magnetic_field_results,
    "MagneticFieldResultsDialog (distribution)": lambda ctx: _magnetic_field_results(
        ctx, distribution=True
    ),
    "MagneticStructureManagerDialog": _magnetic_structure_manager,
    "MagneticTextureDialog": _magnetic_texture,
    "MagneticTextureDialog (skyrmion)": _magnetic_texture_skyrmion,
    "ManualMuonSiteDialog": _manual_muon_site,
    "MuonChargeStateDialog": _charge_state,
    "MuonCouplingPairDialog": _coupling_pair,
    "MuonSitesDialog": _site_catalogue,
    "NewProjectDialog": _new_project,
    "NuclearRelaxationDialog": _nuclear_relaxation,
    "NudgedElasticBandConfigDialog": _neb_config,
    "ParameterDialog": _parameter,
    "ParameterDialog (tall)": _parameter_tall,
    "ParameterHelpDialog": _parameter_help,
    "PhotoExportDialog": _photo_export,
    "PhotoModeDialog": _photo_mode,
    "PolarisationConfigureDialog": _polarisation_configure,
    "PolarisationConfigureDialog (experiment)": lambda ctx: _polarisation_configure(
        ctx, stage=1, edit_mode=True
    ),
    "PolarisationConfigureDialog (relaxation)": lambda ctx: _polarisation_configure(
        ctx, stage=2, edit_mode=False
    ),
    "PolarisationResultsDialog": _polarisation_results,
    "PolarisationResultsDialog (full window)": lambda ctx: _polarisation_results(
        ctx, oscillatory=False
    ),
    "ProjectDefaultsDialog": _project_defaults,
    "QBasisDialog": _q_basis,
    "QuantumAnalysisHelpDialog": _quantum_help,
    "QuantumCorrectionsConfigDialog": _quantum_corrections_config,
    "QuantumPhononAnalysisDialog": _quantum_analysis,
    "RelaxationAnalysisJobDialog": _relaxation_analysis_job,
    "RelaxationClusteringDialog": _relaxation_clustering,
    "RelaxationImportDialog": _relaxation_import,
    "SampleEditorDialog": _sample_editor,
    "SamplePhotoDialog": _sample_photo,
    "StructureViewerDialog": _structure_viewer,
    "SupercellEditorDialog": _supercell_editor,
    "SupercellSuggestionDialog": _supercell_suggestion,
    "SweepNameDialog": _new_sweep,
    "SweepNameDialog (rename)": _rename_sweep,
    "TemplateEditorDialog": _template_editor,
    "UepAnalysisDialog": _uep_analysis,
    "_AddSlicePlaneDialog": _add_slice_plane,
    "_AdvancedSelectionDialog": _advanced_selection,
    "_ClusterPositionsDialog": _cluster_positions,
    "_EditSlicePlaneDialog": _edit_slice_plane,
    "_ManageViewerMuonsDialog": _manage_viewer_muons,
    "_TextPromptDialog": _text_prompt,
}


# ------------------------------------------------------------------- checks


# A fault: the control it is on, when there is one, and what went wrong.
Fault = tuple[QWidget | None, str]


def _check(target: str, faults: dict[str, list[Fault]], owner: QWidget | None = None) -> None:
    """Fail on a fault that no known exception excuses, and on an exception that excuses none."""

    def excused(rule: str, widget: QWidget | None) -> bool:
        if (target, rule) not in KNOWN_EXCEPTIONS:
            return False
        attribute = KNOWN_EXCEPTIONS[(target, rule)][0]
        if attribute is None:
            return True
        control = getattr(owner, attribute)
        return widget is not None and (widget is control or control.isAncestorOf(widget))

    unexpected = {
        rule: [text for widget, text in found if not excused(rule, widget)]
        for rule, found in faults.items()
    }
    unexpected = {rule: texts for rule, texts in unexpected.items() if texts}
    stale = [
        rule
        for (name, rule) in KNOWN_EXCEPTIONS
        # A page's walk and where Tab goes after the page are checked apart; the
        # registry test keeps each rule to the targets that are checked for it.
        if name == target
        and rule in faults
        and not any(excused(rule, widget) for widget, _ in faults[rule])
    ]
    assert not unexpected, f"{target} breaks the keyboard baseline: {unexpected}"
    assert not stale, f"{target} now meets {stale}: take it out of KNOWN_EXCEPTIONS"


def _walk_faults(root: QWidget, window: QWidget) -> tuple[dict[str, list[Fault]], list[QWidget]]:
    """Rules 1 and 2 for ``root``, walked round ``window`` from the control that has focus.

    A part of a window (``root`` is not ``window``) must be walked from its first
    control on screen; its stops must then come first, in one run.
    """

    start = QApplication.focusWidget()
    forward = tab_walk(window)
    backward = tab_walk(window, backward=True)
    faults: dict[str, list[Fault]] = {"reach": [], "order": [], "group": []}
    for walk in (forward, backward):
        if walk.fault:
            faults["reach"].append((None, walk.fault))
    whole = root is window
    stops = forward.stops
    if not whole and stops and start is not None:
        # The walk ends back on the control it started from: put that first.
        stops = [stops[-1], *stops[:-1]]
        inside = [root.isAncestorOf(stop) for stop in stops]
        leaves = inside.index(False) if False in inside else len(inside)
        if any(inside[leaves:]):
            back_at = stops[leaves + inside[leaves:].index(True)]
            faults["order"].append(
                (
                    back_at,
                    f"Tab leaves it for {describe(stops[leaves])} and comes back at "
                    f"{describe(back_at)}",
                )
            )
    ahead = [stop for stop in stops if whole or root.isAncestorOf(stop)]
    back = [stop for stop in backward.stops if whole or root.isAncestorOf(stop)]
    required = controls_to_reach(root)
    faults["reach"] += [(w, f"Tab misses {describe(w)}") for w in unreached(required, ahead)]
    faults["reach"] += [
        (w, f"Shift+Tab misses {describe(w)}")
        for w in unreached([e for e in required if cell_table(e[0]) is None], back)
    ]
    faults["order"] += [(None, text) for text in screen_order_faults(ahead, root, cycle=whole)]
    faults["group"] += option_group_faults(ahead)
    faults["group"] += [(w, f"Shift+Tab: {text}") for w, text in option_group_faults(back)]
    reverse = reverse_faults(ahead, back)
    if reverse:
        faults["order"].append((None, reverse))
    if root.property(KEEP_OWN_TAB_ORDER):
        faults["order"] = []  # its own order, kept with a reason by ``keep_own_tab_order``
    return faults, ahead


def _key_faults(dialog: QDialog, opening: QWidget | None, stops: list[QWidget]) -> dict:
    """Rule 3: Enter presses the default button and Escape cancels, from every stop."""

    keys = DialogKeys(dialog)
    defaults = keys.default_buttons()
    faults: dict[str, list[Fault]] = {"enter": [], "escape": []}
    starts = [opening] if opening is not None else []
    starts += [stop for stop in stops if stop is not opening]
    for start in starts:
        if not shiboken6.isValid(start) or not start.isVisible():
            continue
        # Enter on a focused push button presses that button; it is checked where the
        # dialog opens, and every other stop must press the default button.
        if defaults and (start is opening or not isinstance(start, QPushButton)):
            result = keys.press(Qt.Key.Key_Return, start)
            wanted = [describe(start)] if isinstance(start, QPushButton) else defaults[:1]
            if result.pressed[:1] != wanted:
                faults["enter"].append((start, f"{describe(start)}: {result.pressed or 'nothing'}"))
        result = keys.press(Qt.Key.Key_Escape, start)
        if result.closed not in ("reject", "done(0)"):
            faults["escape"].append((start, f"{describe(start)}: {result.closed or 'nothing'}"))
    return faults


@pytest.mark.parametrize("target", sorted(DIALOGS))
def test_dialog_meets_the_keyboard_baseline(target, qapp, tmp_path, monkeypatch) -> None:
    ctx = _Context(tmp_path, monkeypatch)
    dialog = DIALOGS[target](ctx)
    try:
        assert type(dialog).__name__ == target.split(" (")[0]
        opening = open_and_take_focus(dialog)
        faults, stops = _walk_faults(dialog, dialog)
        faults.update(_key_faults(dialog, opening, stops))
        _check(target, faults, dialog)
    finally:
        if target.startswith("PolarisationConfigureDialog"):
            from mufinder.science.nuclear_relaxation import clear_nuclear_width_tensors_cache

            clear_nuclear_width_tensors_cache()
        for widget in (dialog, *ctx.keep):
            if shiboken6.isValid(widget):
                widget.hide()
                widget.deleteLater()
        QApplication.processEvents()


def _dialog_classes() -> set[str]:
    for module in pkgutil.walk_packages(mufinder.app.__path__, "mufinder.app."):
        importlib.import_module(module.name)
    found: set[str] = set()
    pending = list(QDialog.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith("mufinder.app."):
            found.add(cls.__name__)
    return found


def test_every_dialog_class_is_walked() -> None:
    registered = {target.split(" (")[0] for target in DIALOGS}
    classes = _dialog_classes()

    assert classes - registered - set(NOT_BUILT) == set(), (
        "Add each new dialog to DIALOGS in this file"
    )
    assert (registered | set(NOT_BUILT)) - classes == set(), "Remove dialogs that are gone"


def test_every_known_exception_names_a_target_and_a_rule() -> None:
    # The rules each kind of target is checked against.
    checked = {name: {"reach", "order", "group", "enter", "escape"} for name in DIALOGS}
    checked |= {f"page:{case}": {"reach", "order", "group", "exit"} for case in _page_cases()}

    for target, rule in KNOWN_EXCEPTIONS:
        assert target in checked, target
        assert rule in checked[target], (target, rule)
    assert set(LATE_EXITS) == {target for target, rule in KNOWN_EXCEPTIONS if rule == "exit"}


# ------------------------------------------------------------------- pages


def _page_routes() -> tuple[str, ...]:
    from tests.app.test_accessible_names import PAGE_ROUTES

    return PAGE_ROUTES


# Pages walked in a second state too, named after their route.
WITH_AN_ANALYSIS = "muon_analysis (with an analysis)"
# Energy Barriers with no hop selected: the step card shows the first selected hop's
# lines, or none, and its controls come and go with the selection.
NO_HOP_SELECTED = "energy_barriers (no hop selected)"
# Energy Barriers after its viewer has been popped out and docked back.
VIEWER_RESTORED = "energy_barriers (viewer popped out and restored)"


def _page_cases() -> tuple[str, ...]:
    return (*_page_routes(), WITH_AN_ANALYSIS, NO_HOP_SELECTED, VIEWER_RESTORED)


@pytest.fixture
def staged_window(project_with_host, qapp):
    """The main window of a project with a row on every page that lists rows, and jobs."""

    from tests.app.test_accessible_names import _stage_rows
    from tests.app.test_job_dashboard_tray import WINDOW_SIZE
    from mufinder.services.photos import new_photo
    from tests.support.dashboard import add_dashboard_job
    from tests.support.photo_fakes import photo_figure

    window, service, document = project_with_host
    _stage_rows(window, document)
    photo = new_photo("Sites", photo_figure())
    document.photos[photo.id] = photo
    for index, status in enumerate(("failed", "running", "completed")):
        add_dashboard_job(service, document, f"keyboard_{index}", status)
    window._refresh_jobs_table()
    window.resize(*WINDOW_SIZE)
    try:
        open_and_take_focus(window)
        QApplication.processEvents()
        yield window
    finally:
        window.hide()


def _focus_first_stop(root: QWidget) -> bool:
    """Focus the first control on screen in ``root`` that takes Tab; false when none does."""

    from mufinder.app.table_keyboard import screen_tab_order

    for stop in screen_tab_order(root):
        if stop.isVisible() and stop.isEnabled() and stop.focusPolicy() & Qt.FocusPolicy.TabFocus:
            stop.setFocus(Qt.FocusReason.OtherFocusReason)
            QApplication.processEvents()
            return True
    return False


def _show_page(window, case: str) -> QWidget:
    """Open a page case in ``window`` with its rows put in, and return the page.

    ``WITH_AN_ANALYSIS`` is Muon Site Analysis given an analysis, which it shows as a
    tab; ``NO_HOP_SELECTED`` and ``VIEWER_RESTORED`` are Energy Barriers in those states.
    """

    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.services.analysis_workspaces import (
        default_workspace_state,
        set_analysis_workspaces,
    )
    from tests.app.test_accessible_names import _SHOW_ROWS

    route = case.split(" (")[0]
    if case == WITH_AN_ANALYSIS:
        document = window._document
        set_analysis_workspaces(
            document,
            [
                default_workspace_state(
                    name="Keyboard",
                    charge_state=POSITIVE_MUON_CHARGE_STATE,
                    host_structure_id=document.project.host_structure_id,
                    job_ids=[uuid4()],
                )
            ],
        )
    assert window.show_page(route)
    if route in _SHOW_ROWS:
        _SHOW_ROWS[route](window)
    QApplication.processEvents()
    page = window._main_stack.currentWidget()
    if case == NO_HOP_SELECTED:
        page._sources_table.clearSelection()
    elif case == VIEWER_RESTORED:
        page._toggle_viewer_popout()
        QApplication.processEvents()
        assert page._viewer_popout_window is not None
        page._viewer_popout_window.close()
    QApplication.processEvents()
    return page


def _window_tab_path(window, page: QWidget, *, backward: bool = False) -> list[str]:
    """The window's parts Tab, or Shift+Tab, passes through from ``page`` until it is back."""

    modifiers = Qt.KeyboardModifier.ShiftModifier if backward else Qt.KeyboardModifier.NoModifier
    parts = {
        "dashboard": window._job_tray.dock,
        "status bar": window.statusBar(),
        "navigator": window._project_navigator,
    }
    path: list[str] = []
    for _ in range(WALK_LIMIT):
        widget = press_key(Qt.Key.Key_Tab, modifiers)
        if widget is None:
            return [*path, "nothing"]
        if widget is page or page.isAncestorOf(widget):
            if path:
                return path
            continue
        part = next((name for name, root in parts.items() if root.isAncestorOf(widget)), None)
        part = part or describe(widget)
        if not path or path[-1] != part:
            path.append(part)
    return [*path, f"not back within {WALK_LIMIT} presses"]


# Where Tab, then Shift+Tab, goes after a main-window page.
WINDOW_EXIT = (["dashboard", "status bar", "navigator"], ["navigator", "status bar", "dashboard"])


def _exit_faults(target: str, window, page: QWidget) -> dict[str, list[Fault]]:
    """Whether Tab leaves ``page`` for the dashboard, the status bar and the navigator, in turn.

    Shift+Tab must pass them the other way round. A page in ``LATE_EXITS`` may take
    the path given there instead, and no other.
    """

    # The dashboard shows as it was left last time; the path runs through it shown.
    window._job_tray.dock.show()
    QApplication.processEvents()
    assert _focus_first_stop(page)
    forward = _window_tab_path(window, page)
    _focus_first_stop(page)
    backward = _window_tab_path(window, page, backward=True)
    assert (forward, backward) in (WINDOW_EXIT, LATE_EXITS.get(target)), (forward, backward)
    faults: list[Fault] = []
    if forward != WINDOW_EXIT[0]:
        faults.append((None, f"Tab leaves it through {forward}"))
    if backward != WINDOW_EXIT[1]:
        faults.append((None, f"Shift+Tab leaves it through {backward}"))
    return {"exit": faults}


def _reset_page_focus(window) -> None:
    """Clear focus and restore the dashboard dock between shared-window page checks."""

    window._job_tray.dock.show()
    window.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()


def _check_page_walk_and_exit(subtests, window, case: str) -> None:
    """Check both the page's Tab walk and its window exit path as labelled subtests."""

    page = _show_page(window, case)
    with subtests.test(f"{case}:walk"):
        _reset_page_focus(window)
        _focus_first_stop(page)
        faults, _stops = _walk_faults(page, window)
        _check(f"page:{case}", faults, page)
    with subtests.test(f"{case}:exit"):
        _reset_page_focus(window)
        if case == "muon_analysis":
            # With no analysis, nothing on the page takes Tab.
            assert not _focus_first_stop(page)
        else:
            _check(f"page:{case}", _exit_faults(f"page:{case}", window, page))


@pytest.mark.slow
def test_pages_and_job_dashboard_meet_the_keyboard_baseline(staged_window, subtests) -> None:
    """Share one staged window across the job dashboard and all non-mutating page checks."""

    window = staged_window
    with subtests.test("job_dashboard:walk"):
        window._set_active_route("host_structure")
        _reset_page_focus(window)
        dock = window._job_tray.dock
        _focus_first_stop(dock)
        faults, stops = _walk_faults(dock, window)
        _check("job dashboard", faults)
        assert address(stops[0]) == address(window._job_tray.header.toggle_button)

    for case in (*_page_routes(), NO_HOP_SELECTED, VIEWER_RESTORED):
        _check_page_walk_and_exit(subtests, window, case)


def test_muon_analysis_with_workspace_meets_the_keyboard_baseline(staged_window, subtests) -> None:
    """Mutating page case (adds an analysis workspace) runs in its own staged window."""

    _check_page_walk_and_exit(subtests, staged_window, WITH_AN_ANALYSIS)
