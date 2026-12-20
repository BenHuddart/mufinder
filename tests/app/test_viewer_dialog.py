"""The shared dialog base that shuts its structure viewers down once."""

from __future__ import annotations

import gc

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget

from mufinder.app.displacement_analysis_dialog import DisplacementAnalysisDialog
from mufinder.app.magnetic_structure_manager_dialog import MagneticStructureManagerDialog
from mufinder.app.quantum_analysis_dialog import QuantumPhononAnalysisDialog
from mufinder.app.relaxation_clustering_dialog import RelaxationClusteringDialog
from mufinder.app.supercell_dialog import SupercellEditorDialog
from mufinder.app.viewer_dialog import (
    StructureViewerDialog,
    consume_viewer_dialog,
    release_viewer_dialog,
)


class _Viewer:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self._error = error

    def shutdown(self) -> None:
        self.calls += 1
        if self._error is not None:
            raise self._error


@pytest.mark.parametrize("finish", ["accept", "reject", "close"])
def test_every_held_viewer_is_shut_down_once_however_the_dialog_ends(qapp, finish) -> None:
    dialog = StructureViewerDialog()
    first, second = _Viewer(), _Viewer()
    assert dialog.hold_viewer(first) is first
    dialog.hold_viewer(second)
    dialog.show()

    getattr(dialog, finish)()
    dialog.done(0)
    dialog.close()

    assert (first.calls, second.calls) == (1, 1)
    assert dialog.viewers_shut_down() is True


def test_a_viewer_already_destroyed_by_qt_does_not_stop_the_others(qapp) -> None:
    dialog = StructureViewerDialog()
    gone = dialog.hold_viewer(_Viewer(RuntimeError("Internal C++ object already deleted.")))
    alive = dialog.hold_viewer(_Viewer())

    dialog.done(0)

    assert (gone.calls, alive.calls) == (1, 1)


def test_other_errors_are_raised_after_every_viewer_is_shut_down(qapp) -> None:
    dialog = StructureViewerDialog()
    broken = dialog.hold_viewer(_Viewer(ValueError("broken")))
    after = dialog.hold_viewer(_Viewer())

    with pytest.raises(ValueError, match="broken"):
        dialog.shutdown_viewers()

    assert (broken.calls, after.calls) == (1, 1)
    dialog.shutdown_viewers()
    assert (broken.calls, after.calls) == (1, 1)


def test_nothing_is_shut_down_before_the_dialog_ends(qapp) -> None:
    dialog = StructureViewerDialog()
    viewer = dialog.hold_viewer(_Viewer())

    assert viewer.calls == 0
    assert dialog.viewers_shut_down() is False
    dialog.done(0)


@pytest.mark.parametrize(
    "dialog_class",
    [
        SupercellEditorDialog,
        RelaxationClusteringDialog,
        DisplacementAnalysisDialog,
        QuantumPhononAnalysisDialog,
    ],
)
def test_the_viewer_dialogs_share_the_shutdown(dialog_class) -> None:
    assert issubclass(dialog_class, StructureViewerDialog)
    for name in ("done", "closeEvent", "_shutdown_viewer"):
        assert name not in vars(dialog_class)


def test_magnetic_structure_manager_inherits_structure_viewer_dialog() -> None:
    assert issubclass(MagneticStructureManagerDialog, StructureViewerDialog)


def _drain_deferred_deletes(qapp) -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


def test_release_viewer_dialog_shuts_down_viewers_and_removes_parented_child(qapp) -> None:
    parent = QWidget()
    dialog = StructureViewerDialog(parent)
    viewer = dialog.hold_viewer(_Viewer())

    release_viewer_dialog(dialog)
    assert viewer.calls == 1
    _drain_deferred_deletes(qapp)

    assert not shiboken6.isValid(dialog)
    assert parent.findChildren(StructureViewerDialog) == []
    # Releasing an already-destroyed Qt dialog is a safe no-op.
    release_viewer_dialog(dialog)
    parent.close()


def test_release_viewer_dialog_handles_test_doubles_and_shutdown_errors(qapp) -> None:
    release_viewer_dialog(None)

    class _PlainDouble:
        pass

    release_viewer_dialog(_PlainDouble())

    deleted: list[str] = []

    class _DeleteDouble:
        def deleteLater(self) -> None:
            deleted.append("deleted")

    release_viewer_dialog(_DeleteDouble())
    assert deleted == ["deleted"]

    parent = QWidget()
    dialog = StructureViewerDialog(parent)
    dialog.hold_viewer(_Viewer(ValueError("broken viewer")))

    with pytest.raises(ValueError, match="broken viewer"):
        release_viewer_dialog(dialog)
    _drain_deferred_deletes(qapp)

    assert parent.findChildren(StructureViewerDialog) == []
    parent.close()


def test_consume_viewer_dialog_releases_after_consumption_and_on_error(qapp) -> None:
    assert consume_viewer_dialog(None, lambda _d: "never") is None

    parent = QWidget()
    accepted = StructureViewerDialog(parent)
    viewer = accepted.hold_viewer(_Viewer())
    seen: list[bool] = []

    result = consume_viewer_dialog(accepted, lambda d: (seen.append(shiboken6.isValid(d)), "ok")[1])
    assert result == "ok"
    assert seen == [True]
    assert viewer.calls == 1
    _drain_deferred_deletes(qapp)
    assert parent.findChildren(StructureViewerDialog) == []

    failing = StructureViewerDialog(parent)
    failing_viewer = failing.hold_viewer(_Viewer())
    with pytest.raises(RuntimeError, match="boom"):
        consume_viewer_dialog(failing, lambda _d: (_ for _ in ()).throw(RuntimeError("boom")))
    assert failing_viewer.calls == 1
    _drain_deferred_deletes(qapp)
    assert parent.findChildren(StructureViewerDialog) == []
    parent.close()
