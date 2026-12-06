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


@pytest.mark.parametrize("mismatch_kind", ["site", "structure"])
def test_host_mismatch_switch_refreshes_muon_sites_summary_and_saves_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch_kind: str
) -> None:
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.services.muon_sites_summary import store_muon_sites_summary_snapshot

    from tests.support.main_window import fake_local_submission, stage_quantum_row

    window = main_window
    service, document, host = open_project_with_host(window, tmp_path)
    other = host_structure()
    other.label = "Other host"
    service.add_structure(document, other)
    _definition, candidate, _singlepoint = stage_quantum_row(window, service, document)
    window._hyperfine_coupling_controller.set_show_every_site(True)
    window._hyperfine_coupling_controller.ensure_definition([candidate.key])
    if mismatch_kind == "structure":
        candidate.structure.parent_structure_id = other.id
    else:
        candidate.structure.parent_structure_id = host.id
        candidate.site.source_structure_id = other.id
    store_muon_sites_summary_snapshot(
        document,
        POSITIVE_MUON_CHARGE_STATE,
        {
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
        },
    )
    service.save_project(document)
    window._refresh_muon_sites_summary()
    window._hyperfine_coupling_controller.refresh_view()
    panel = window._muon_sites_summary_view._panels[POSITIVE_MUON_CHARGE_STATE]
    assert panel._table.rowCount() == 1

    prompts: list[tuple[str, str]] = []

    def _switch(_parent, title, text, *_args, **_kwargs) -> str:
        prompts.append((title, text))
        return "switch"

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _switch)
    # Cancel the submission dialog after the host switch so persistence comes only from the switch.
    submitted = fake_local_submission(window, monkeypatch, accept=False)

    window._hyperfine_coupling_view.submit_local_requested.emit([candidate.key])

    assert submitted == []
    assert len(prompts) == 1
    assert prompts[0][0] == "Host structure mismatch"
    if mismatch_kind == "structure":
        assert "derived from a different host" in prompts[0][1]
    else:
        assert "generated for a different host structure" in prompts[0][1]
    assert document.project.host_structure_id == other.id
    # Switching hosts drops the pinned summary keyed to the old host.
    assert panel._table.rowCount() == 0
    # And the active host switch is persisted to disk.
    reloaded = ProjectService().load_project(document.project_root)
    assert reloaded.project.host_structure_id == other.id
    window.close()


def test_analysis_removal_pin_replacement_and_unpin_use_action_named_confirmations(
    main_window, tmp_path: Path, confirmed_destructive_actions, answered_choices
) -> None:
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.services.analysis_workspaces import set_analysis_workspaces
    from tests.support.muon_sites import ClusterSpec, clustered_workspace

    window = main_window
    _service, document, host = open_project_with_host(window, tmp_path)
    job_a, job_b = uuid4(), uuid4()
    first = clustered_workspace(
        host,
        [ClusterSpec(1, job_a, (0.25, 0.25, 0.25), 0.0, "8c")],
        name="First",
    )
    second = clustered_workspace(
        host,
        [ClusterSpec(1, job_b, (0.5, 0.0, 0.0), 0.0, "6b")],
        name="Second",
    )
    set_analysis_workspaces(document, [first, second])

    # Pin first, then attempt to overwrite with second -> confirm_choice defaults to Cancel.
    window._analysis_workspaces_controller.pin_to_summary(str(first["id"]))
    window._analysis_workspaces_controller.pin_to_summary(str(second["id"]))
    assert answered_choices[-1]["title"] == "Replace pinned sites"
    assert answered_choices[-1]["choices"] == [
        ("replace", "Replace pinned sites"),
        ("cancel", "Cancel"),
    ]
    assert (answered_choices[-1]["default"], answered_choices[-1]["escape"]) == (
        "cancel",
        "cancel",
    )

    # Remove relaxation from first -> confirm_destructive with "Remove from analysis" / "Cancel".
    window._analysis_workspaces_controller.remove_relaxations(str(first["id"]), [job_a])
    assert confirmed_destructive_actions[-1]["accept_label"] == "Remove from analysis"
    assert confirmed_destructive_actions[-1]["reject_label"] == "Cancel"

    # Pin second then unpin -> confirm_destructive with "Unpin" / "Cancel".
    window._analysis_workspaces_controller.pin_to_summary(str(second["id"]))
    window._analysis_workspaces_controller.unpin(POSITIVE_MUON_CHARGE_STATE)
    assert confirmed_destructive_actions[-1]["accept_label"] == "Unpin"
    assert confirmed_destructive_actions[-1]["reject_label"] == "Cancel"
    window.close()
