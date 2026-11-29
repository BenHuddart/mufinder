"""Values a sweep does not accept, on the cutoff and k-point convergence pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QLineEdit

import mufinder.app.sweep_convergence_widget as sweep_widget_module
from mufinder.app.convergence_types import CUTOFF_RANGE_EV, KPOINT_GRID_AXIS_RANGE
from mufinder.app.convergence_widget import CutoffRangeDialog
from mufinder.app.kpoint_convergence_widget import KPointGridDialog
from mufinder.app.main_window import MainWindow
from mufinder.app.sweep_convergence_widget import SweepConvergenceWidget
from mufinder.domain.enums import JobStatus, WorkflowStage
from tests.support.main_window import open_project_with_host
from tests.support.row_menu import install_fake_menu, open_row_menu, trigger

_CUTOFF_PAGE = "_convergence_view"
_KPOINT_PAGE = "_kpoint_convergence_view"
_VALID = {_CUTOFF_PAGE: ("300", "360"), _KPOINT_PAGE: ("2 x 2 x 2", "3 x 3 x 3")}
_CORRECTED = {_CUTOFF_PAGE: "500", _KPOINT_PAGE: "4 x 4 x 4"}
_INVALID_CUTOFFS = ("-50", "0", "0.5", "10001", "20000", "abc", "nan")
_INVALID_GRIDS = ("10000 1 1", "2 2 0", "abc")
_INVALID = [(_CUTOFF_PAGE, text) for text in _INVALID_CUTOFFS] + [
    (_KPOINT_PAGE, text) for text in _INVALID_GRIDS
]


def _keys(view: SweepConvergenceWidget) -> list[str]:
    return [view._table.item(row, view._KEY_COLUMN).text() for row in range(view._table.rowCount())]


def _statuses(view: SweepConvergenceWidget) -> list[str]:
    column = view._STATUS_COLUMN
    return [view._table.item(row, column).text() for row in range(view._table.rowCount())]


def _page_with_rows(window: MainWindow, tmp_path: Path, page: str, invalid: str):
    """The page with two valid rows and a third typed as ``invalid``."""

    open_project_with_host(window, tmp_path)
    view: SweepConvergenceWidget = getattr(window, page)
    for text in _VALID[page]:
        view._add_row(view._CODEC.parse(text))
    view._add_row()
    view._table.item(2, view._KEY_COLUMN).setText(invalid)
    return view


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every information and warning box the sweep pages show, as (title, text)."""

    shown: list[tuple[str, str]] = []
    for name in ("information", "warning"):
        monkeypatch.setattr(
            sweep_widget_module.QMessageBox,
            name,
            lambda _parent, title, text, *_a: shown.append((title, text)),
        )
    return shown


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[set]:
    """The rows of every parameter dialog the sweep pages open."""

    rows: list[set] = []
    monkeypatch.setattr(
        sweep_widget_module,
        "run_row_parameter_dialog",
        lambda request, parent=None: rows.append(set(request.row_values)),
    )
    return rows


def test_the_cutoff_range_is_the_generator_dialogs_range(qapp) -> None:
    dialog = CutoffRangeDialog()
    assert (dialog._start.minimum(), dialog._start.maximum()) == CUTOFF_RANGE_EV
    assert (dialog._stop.minimum(), dialog._stop.maximum()) == CUTOFF_RANGE_EV
    dialog.deleteLater()


def test_the_grid_range_is_the_generator_dialogs_range(qapp) -> None:
    dialog = KPointGridDialog()
    validator = dialog.findChildren(QLineEdit)[0].validator()
    assert (validator.bottom(), validator.top()) == KPOINT_GRID_AXIS_RANGE
    dialog.deleteLater()


@pytest.mark.parametrize(("page", "invalid"), _INVALID)
def test_an_invalid_value_is_not_generated_sorts_last_and_is_not_run(
    main_window, tmp_path: Path, told, page: str, invalid: str
) -> None:
    window = main_window
    view = _page_with_rows(window, tmp_path, page, invalid)

    assert _statuses(view) == ["ready", "ready", "not generated"]
    view._add_row(view._CODEC.parse(_CORRECTED[page]))

    assert _keys(view) == [*_VALID[page], _CORRECTED[page], invalid]
    assert _statuses(view) == ["ready", "ready", "ready", "not generated"]
    view._run_local_selected()
    assert told == [view._INVALID_KEYS_MESSAGE]
    assert window._document.jobs == {}


@pytest.mark.parametrize(("page", "invalid"), _INVALID)
def test_configure_on_an_invalid_value_says_why_from_every_entry_point(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, told, opened, page, invalid
) -> None:
    view = _page_with_rows(main_window, tmp_path, page, invalid)
    install_fake_menu(monkeypatch)
    view.show()

    view._table.clearSelection()
    view._table.cellWidget(2, view._CONFIGURE_COLUMN).click()
    view._table.selectRow(2)
    assert view._batch_configure_button.isEnabled()
    view._batch_configure_button.click()
    trigger(open_row_menu(view._table, row=2), "Configure…")

    assert told == [view._INVALID_VALUE_MESSAGE] * 3
    assert opened == []
    view.close()


@pytest.mark.parametrize("page", [_CUTOFF_PAGE, _KPOINT_PAGE])
def test_configure_selected_on_valid_and_invalid_rows_opens_the_valid_ones(
    main_window, tmp_path: Path, told, opened, page: str
) -> None:
    invalid = _INVALID_CUTOFFS[0] if page == _CUTOFF_PAGE else _INVALID_GRIDS[0]
    view = _page_with_rows(main_window, tmp_path, page, invalid)

    view._table.selectAll()
    view._batch_configure_button.click()

    assert told == []
    assert opened == [{view._CODEC.parse(text) for text in _VALID[page]}]


@pytest.mark.parametrize(("page", "invalid"), _INVALID)
def test_a_corrected_value_becomes_an_ordinary_ready_row(
    main_window, tmp_path: Path, told, opened, page: str, invalid: str
) -> None:
    view = _page_with_rows(main_window, tmp_path, page, invalid)

    view._table.item(2, view._KEY_COLUMN).setText(_CORRECTED[page])
    view._table.cellWidget(2, view._CONFIGURE_COLUMN).click()

    assert _statuses(view) == ["ready", "ready", "ready"]
    assert opened == [{view._CODEC.parse(_CORRECTED[page])}]
    assert told == []


def test_a_saved_out_of_range_cutoff_row_reopens_as_invalid_and_is_kept(
    main_window, tmp_path: Path
) -> None:
    service, document, _host = open_project_with_host(main_window, tmp_path)
    configured = {"task": "SINGLEPOINT", "max_scf_cycles": 77}
    document.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0, -50.0, 20000.0],
        "cutoff_parameter_rows": [
            {"cutoff": -50.0, "params": configured, "added_advanced": ["max_scf_cycles"]}
        ],
    }
    service.save_project(document)

    reopened = MainWindow()
    assert reopened.open_project(document.project_root)
    view = reopened._convergence_view

    assert _keys(view) == ["300", "-50", "20000"]
    assert _statuses(view) == ["ready", "not generated", "not generated"]
    form = reopened._document.ui_state["convergence_form"]
    assert form["cutoff_energies"] == [300.0, -50.0, 20000.0]
    assert [row["cutoff"] for row in form["cutoff_parameter_rows"]] == [-50.0]
    # Correcting the other row keeps the out-of-range row's parameters.
    view._table.item(2, view._KEY_COLUMN).setText("600")
    assert view.collect_state()["cutoff_parameter_rows"][0]["params"]["max_scf_cycles"] == 77
    reopened.close()


def test_a_finished_row_whose_cutoff_is_out_of_range_keeps_its_job(
    main_window, tmp_path: Path, told, opened
) -> None:
    window = main_window
    service, document, host = open_project_with_host(window, tmp_path)
    document.ui_state["convergence_form"] = {
        "name_prefix": "conv",
        "cutoff_energies": [300.0, 20000.0],
    }
    job = service.add_job(
        document,
        label="conv_ecut_20000",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    job.status = JobStatus.COMPLETED
    service.register_convergence_cutoff_definition(
        document,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0, 20000.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=document.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={MainWindow._cutoff_key(20000.0): str(job.id)},
    )
    window._refresh_ui_after_project_change()
    view = window._convergence_view

    assert _keys(view) == ["300", "20000"]
    assert _statuses(view) == ["ready", "completed"]
    view._table.cellWidget(1, view._CONFIGURE_COLUMN).click()
    assert opened == [{20000.0}]
    assert told == []
    assert job.id in document.jobs
