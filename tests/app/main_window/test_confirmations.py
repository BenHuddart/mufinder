"""MainWindow confirmations go through the shared helpers with action-named buttons.

``confirm_destructive`` guarantees the safe choice is the default and the
Escape answer (tested in ``tests/app/test_workflow_table_utils.py``); these
tests pin that each prompt uses it, with the label its action button shows,
and that every ``confirm_choice`` question defaults to and escapes with the
safe answer.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.app import workflow_table_utils
from mufinder.services.project_service import (
    ProjectService,
    SiteHostMismatch,
    StructureHostMismatch,
)
from tests.support.main_window import open_project_with_host
from tests.support.structures import host_structure


def test_close_prompt_offers_save_dont_save_and_cancel(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answered_choices
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "close.mufinder", "Close")
    monkeypatch.setattr(window._project_service, "save_project", lambda _doc: None)

    window.show()
    window.close()

    (prompt,) = answered_choices
    assert prompt["title"] == "Save project?"
    assert prompt["choices"] == [("save", "Save"), ("discard", "Don't save"), ("cancel", "Cancel")]
    assert (prompt["default"], prompt["escape"]) == ("save", "cancel")
    assert prompt["destructive"] == ("discard",)


def test_close_without_saving_skips_the_save(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    window._document = ProjectService().create_project(tmp_path / "close.mufinder", "Close")
    saves: list[bool] = []
    monkeypatch.setattr(window._project_service, "save_project", lambda _doc: saves.append(True))
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "discard")

    window.show()
    window.close()

    assert saves == []
    assert window.isVisible() is False


def test_magnetic_field_workspace_delete_names_its_action(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    document.ui_state["magnetic_field_workspaces"] = [{"id": "ws-1", "title": "Helix"}]
    answers = [False, True]
    prompts: list[tuple[str, str, str]] = []

    def _confirm(_parent, title, text, detail="", accept_label="Remove", *_args, **_kwargs):
        prompts.append((title, text, accept_label))
        return answers.pop(0)

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    window._delete_magnetic_field_workspace("ws-1")
    assert document.ui_state["magnetic_field_workspaces"] != []

    window._delete_magnetic_field_workspace("ws-1")

    assert document.ui_state["magnetic_field_workspaces"] == []
    assert (
        prompts
        == [
            (
                "Delete magnetic field workspace",
                "Delete magnetic field workspace 'Helix'?",
                "Delete workspace",
            )
        ]
        * 2
    )


@pytest.mark.parametrize("mismatch_type", [SiteHostMismatch, StructureHostMismatch])
def test_host_mismatch_prompt_defaults_to_cancel(
    main_window, tmp_path: Path, answered_choices, mismatch_type
) -> None:
    window = main_window
    _service, document, host = open_project_with_host(window, tmp_path)
    other = host_structure()
    other.label = "Other host"
    mismatch = mismatch_type(
        active_host_id=host.id,
        active_host_label=host.label,
        offenders=[(uuid4(), "item", other.id, other.label)],
    )
    handler = (
        window._handle_site_host_mismatch
        if mismatch_type is SiteHostMismatch
        else window._handle_structure_host_mismatch
    )

    # The stub answers with the default, Cancel, so the host does not change.
    assert handler(mismatch) is False
    assert document.project.host_structure_id == host.id
    (prompt,) = answered_choices
    assert prompt["choices"] == [("switch", "Switch host"), ("cancel", "Cancel")]
    assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")


@pytest.mark.parametrize("mismatch_type", [SiteHostMismatch, StructureHostMismatch])
def test_host_mismatch_switch_refreshes_muon_sites_summary_and_saves_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch_type
) -> None:
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.services.muon_sites_summary import MUON_SITES_SUMMARY_SNAPSHOTS_KEY

    window = main_window
    service, document, host = open_project_with_host(window, tmp_path)
    other = host_structure()
    other.label = "Other host"
    service.add_structure(document, other)
    document.ui_state[MUON_SITES_SUMMARY_SNAPSHOTS_KEY] = {
        POSITIVE_MUON_CHARGE_STATE: {
            "host_structure_id": str(host.id),
            "workspace_id": "ws-1",
            "workspace_title": "Positive muon analysis",
            "sites": [
                {
                    "cluster_index": 1,
                    "label": "Site 1",
                    "fractional_position": [0.25, 0.25, 0.25],
                }
            ],
        }
    }
    service.save_project(document)
    window._refresh_muon_sites_summary()
    panel = window._muon_sites_summary_view._panels[POSITIVE_MUON_CHARGE_STATE]
    assert panel._table.rowCount() == 1

    mismatch = mismatch_type(
        active_host_id=host.id,
        active_host_label=host.label,
        offenders=[(uuid4(), "item", other.id, other.label)],
    )
    handler = (
        window._handle_site_host_mismatch
        if mismatch_type is SiteHostMismatch
        else window._handle_structure_host_mismatch
    )
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "switch")

    assert handler(mismatch) is True
    assert document.project.host_structure_id == other.id
    # Switching hosts drops the pinned summary keyed to the old host.
    assert panel._table.rowCount() == 0
    # And the active host switch is persisted to disk.
    reloaded = ProjectService().load_project(document.project_root)
    assert reloaded.project.host_structure_id == other.id
    window.close()
