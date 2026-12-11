"""Tests for the saved-project schema migrations."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from mufinder.domain.models import PROJECT_SCHEMA_VERSION, Project
from mufinder.persistence.migrations import (
    ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY,
    LEGACY_ANALYSIS_WORKSPACES_KEY,
    LEGACY_MUON_SITES_SUMMARY_KEY,
    RELAXATION_ANALYSIS_VIEW_STATES_KEY,
    RETIRED_UI_STATE_KEYS,
    UI_STATE_KEY,
    drop_retired_ui_state_keys,
    legacy_job_state,
    migrate_project_payloads,
    move_analysis_workspaces_and_summary,
    move_uep_searches_to_results,
    stored_schema_version,
    workspace_uuid_from_raw,
)
from mufinder.science.magnetic_fields import DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3


def _definition(
    stage: str, configuration: object, definition_id: str = "def-1"
) -> dict[str, object]:
    return {
        "id": definition_id,
        "workflow_stage": stage,
        "parameters": {"configuration": configuration, "output_directory": "files/out"},
    }


def test_new_projects_are_written_at_the_current_schema_version() -> None:
    assert PROJECT_SCHEMA_VERSION == 11
    assert Project().schema_version == PROJECT_SCHEMA_VERSION


def test_schema_1_cutoff_definition_keeps_its_sweep_in_sweep_values_only() -> None:
    manifest = {"schema_version": 1}
    cutoff = _definition(
        "convergence_cutoff",
        {
            "sweep_parameter": "cut_off_energy",
            "sweep_values": [300.0, 400.0],
            "cutoff_energies": [300.0, 400.0],
            "overrides": [{"cutoffs": [400.0], "params": {"max_scf_cycles": 120}}],
        },
    )
    entities = {"calculations": [cutoff]}

    changed = migrate_project_payloads(manifest, entities)

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert changed == {("calculations", "def-1")}
    assert cutoff["parameters"]["configuration"] == {
        "sweep_parameter": "cut_off_energy",
        "sweep_values": [300.0, 400.0],
        "overrides": [{"cutoffs": [400.0], "params": {"max_scf_cycles": 120}}],
    }


def test_schema_1_cutoff_values_win_over_a_disagreeing_sweep_values_list() -> None:
    # Schema 1 read a cutoff sweep from ``cutoff_energies`` first, so those are
    # the values the project was running with.
    legacy_only = _definition("convergence_cutoff", {"cutoff_energies": [300.0, 360.0]}, "legacy")
    disagreeing = _definition(
        "convergence_cutoff",
        {"sweep_values": [999.0], "cutoff_energies": [500.0]},
        "disagreeing",
    )
    entities = {"calculations": [legacy_only, disagreeing]}

    changed = migrate_project_payloads({"schema_version": 1}, entities)

    assert changed == {("calculations", "legacy"), ("calculations", "disagreeing")}
    assert legacy_only["parameters"]["configuration"] == {"sweep_values": [300.0, 360.0]}
    assert disagreeing["parameters"]["configuration"] == {"sweep_values": [500.0]}


def test_schema_1_kpoint_definition_drops_the_empty_cutoff_energies_key() -> None:
    kpoint = _definition(
        "convergence_kpoint",
        {
            "sweep_parameter": "kpoint_mp_grid",
            "sweep_values": [[2, 2, 2], [4, 4, 4]],
            "cutoff_energies": [],
        },
    )

    changed = migrate_project_payloads({"schema_version": 1}, {"calculations": [kpoint]})

    assert changed == {("calculations", "def-1")}
    assert kpoint["parameters"]["configuration"] == {
        "sweep_parameter": "kpoint_mp_grid",
        "sweep_values": [[2, 2, 2], [4, 4, 4]],
    }


def test_migration_leaves_other_payloads_alone() -> None:
    other_stage = _definition("pristine_relaxation", {"cutoff_energies": [300.0]}, "relax")
    already_current = _definition("convergence_cutoff", {"sweep_values": [300.0]}, "current")
    malformed = {
        "id": "bad",
        "workflow_stage": "convergence_cutoff",
        "parameters": {"configuration": []},
    }
    entities = {"calculations": [other_stage, already_current, malformed], "jobs": [{"id": "job"}]}

    changed = migrate_project_payloads({"schema_version": 1}, entities)

    assert changed == set()
    assert other_stage["parameters"]["configuration"] == {"cutoff_energies": [300.0]}
    assert already_current["parameters"]["configuration"] == {"sweep_values": [300.0]}


def _relaxed_site_payloads() -> dict[str, list[dict[str, object]]]:
    """A schema 2 relaxed site, its run and result, and an unrelaxed site."""

    return {
        "sites": [
            {
                "id": "relaxed",
                "status": "relaxed",
                "fractional_position": [0.1, 0.2, 0.3],
                "cartesian_position": [0.4, 0.8, 1.2],
                "relaxation_run_id": "run-1",
            },
            {
                "id": "staged",
                "status": "staged",
                "fractional_position": [0.5, 0.5, 0.5],
                "cartesian_position": [2.0, 2.0, 2.0],
                "relaxation_run_id": None,
            },
        ],
        "runs": [{"id": "run-1", "result_id": "result-1"}],
        "results": [
            {
                "id": "result-1",
                "calculation_run_id": "run-1",
                "data": {
                    "muon_final_fractional_position_host": [0.15, 0.25, 0.35],
                    "muon_final_fractional_position_supercell": [0.075, 0.125, 0.175],
                },
            }
        ],
    }


def test_schema_2_site_positions_become_initial_positions() -> None:
    entities = _relaxed_site_payloads()

    changed = migrate_project_payloads({"schema_version": 2}, entities)

    assert changed == {("sites", "relaxed"), ("sites", "staged")}
    staged = entities["sites"][1]
    assert staged["initial_fractional_position"] == [0.5, 0.5, 0.5]
    assert staged["initial_cartesian_position"] == [2.0, 2.0, 2.0]
    assert "fractional_position" not in staged
    assert "cartesian_position" not in staged
    assert "relaxed_fractional_position" not in staged


def test_schema_2_relaxed_site_is_backfilled_from_its_run_result() -> None:
    entities = _relaxed_site_payloads()

    migrate_project_payloads({"schema_version": 2}, entities)

    relaxed = entities["sites"][0]
    assert relaxed["initial_fractional_position"] == [0.1, 0.2, 0.3]
    assert relaxed["relaxed_fractional_position"] == [0.15, 0.25, 0.35]


def test_schema_2_backfill_finds_a_result_by_its_run_when_the_run_has_no_result_id() -> None:
    entities = _relaxed_site_payloads()
    entities["runs"][0]["result_id"] = None

    migrate_project_payloads({"schema_version": 2}, entities)

    assert entities["sites"][0]["relaxed_fractional_position"] == [0.15, 0.25, 0.35]


@pytest.mark.parametrize(
    "breakage",
    [
        lambda entities: entities["runs"].clear(),
        lambda entities: entities["results"].clear(),
        lambda entities: entities["results"][0]["data"].pop("muon_final_fractional_position_host"),
        lambda entities: entities["results"][0]["data"].update(
            muon_final_fractional_position_host=[0.1, 0.2]
        ),
        lambda entities: entities["results"][0]["data"].update(
            muon_final_fractional_position_host=["a", 0.2, 0.3]
        ),
    ],
    ids=[
        "missing-run",
        "missing-result",
        "no-final-position",
        "short-position",
        "non-numeric-position",
    ],
)
def test_schema_2_relaxed_site_without_a_usable_result_position_is_not_backfilled(breakage) -> None:
    entities = _relaxed_site_payloads()
    breakage(entities)

    changed = migrate_project_payloads({"schema_version": 2}, entities)

    relaxed = entities["sites"][0]
    assert ("sites", "relaxed") in changed
    assert relaxed["initial_fractional_position"] == [0.1, 0.2, 0.3]
    assert "relaxed_fractional_position" not in relaxed


def test_schema_2_site_already_using_the_new_keys_is_left_alone() -> None:
    site = {
        "id": "current",
        "initial_fractional_position": [0.1, 0.2, 0.3],
        "relaxation_run_id": None,
    }

    changed = migrate_project_payloads({"schema_version": 2}, {"sites": [site]})

    assert changed == set()
    assert site == {
        "id": "current",
        "initial_fractional_position": [0.1, 0.2, 0.3],
        "relaxation_run_id": None,
    }


def test_current_and_newer_projects_are_not_migrated() -> None:
    configuration = {"sweep_values": [300.0], "cutoff_energies": [300.0]}
    for version in (PROJECT_SCHEMA_VERSION, PROJECT_SCHEMA_VERSION + 1):
        manifest = {"schema_version": version}
        definition = _definition("convergence_cutoff", dict(configuration))

        assert migrate_project_payloads(manifest, {"calculations": [definition]}) == set()
        assert manifest["schema_version"] == version
        assert definition["parameters"]["configuration"] == configuration


def test_manifest_without_a_schema_version_is_read_as_schema_1() -> None:
    manifest: dict[str, object] = {}
    definition = _definition("convergence_cutoff", {"cutoff_energies": [300.0]})

    assert stored_schema_version(manifest) == 1
    migrate_project_payloads(manifest, {"calculations": [definition]})

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert definition["parameters"]["configuration"] == {"sweep_values": [300.0]}


def _schema_3_magnetic_ui_state() -> dict[str, object]:
    """Schema 3 Magnetic Fields form state with results kept inline."""

    return {
        "magnetic_field_form": {
            "histogram_bins": 512,
            "magnetic_field_results": {
                "kind": "commensurate",
                "results": [{"site_label": "a", "total_T": [0, 0, 1]}],
            },
            "dipolar_tensor_results": [],
            "nuclear_relaxation_results": {"mode": "zero_field_powder", "sigma_us_inv": 0.4},
        },
        "magnetic_field_workspaces": [
            {
                "id": "ws-1",
                "title": "Helix",
                "form": {
                    "magnetic_field_results": {
                        "kind": "distribution",
                        "results": [{"site_label": "b"}],
                    },
                    "dipolar_tensor_results": [
                        {"site_label": "b", "tensor": [[1, 0, 0], [0, 1, 0], [0, 0, -2]]}
                    ],
                },
            },
            {"id": "ws-2", "title": "Empty", "form": {"magnetic_field_results": None}},
            {
                "title": "No id",
                "form": {"magnetic_field_results": {"kind": "commensurate", "results": [{}]}},
            },
        ],
    }


def test_schema_3_magnetic_field_results_become_result_entities() -> None:
    ui_state = _schema_3_magnetic_ui_state()
    entities: dict[str, list[dict[str, object]]] = {}

    changed = migrate_project_payloads({"schema_version": 3}, entities, ui_state)

    results = entities["results"]
    rows = entities["magnetic_field_rows"]
    row_by_legacy = {str(row["legacy_owner"]): str(row["id"]) for row in rows}
    assert set(row_by_legacy) == {"magnetic_fields", "ws-1", "ws-2"}
    assert changed == (
        {UI_STATE_KEY}
        | {("results", str(result["id"])) for result in results}
        | {("magnetic_field_rows", str(row["id"])) for row in rows}
    )
    by_owner_and_type = {
        (result["data"]["owner"], result["result_type"]): result for result in results
    }
    page_owner = f"magnetic_field_row:{row_by_legacy['magnetic_fields']}"
    ws1_owner = f"magnetic_field_row:{row_by_legacy['ws-1']}"
    assert set(by_owner_and_type) == {
        (page_owner, "magnetic_field"),
        (page_owner, "nuclear_relaxation"),
        (ws1_owner, "magnetic_field"),
        (ws1_owner, "magnetic_dipolar_tensor"),
    }
    page_field = by_owner_and_type[(page_owner, "magnetic_field")]
    assert page_field["calculation_run_id"] is None
    assert page_field["output_files"] == []
    assert page_field["data"] == {
        "owner": page_owner,
        "kind": "commensurate",
        "results": [{"site_label": "a", "total_T": [0, 0, 1]}],
    }
    assert by_owner_and_type[(page_owner, "nuclear_relaxation")]["data"]["result"] == {
        "mode": "zero_field_powder",
        "sigma_us_inv": 0.4,
    }
    assert (
        by_owner_and_type[(ws1_owner, "magnetic_dipolar_tensor")]["data"]["results"][0][
            "site_label"
        ]
        == "b"
    )
    assert ui_state["magnetic_field_form"] == {"histogram_bins": 512}
    assert ui_state["magnetic_field_workspaces"][0]["form"] == {}
    assert ui_state["magnetic_field_workspaces"][1]["form"] == {}
    # A workspace without an id has no owner, so its form is left alone.
    assert "magnetic_field_results" in ui_state["magnetic_field_workspaces"][2]["form"]


def test_schema_3_project_without_magnetic_results_changes_nothing() -> None:
    ui_state: dict[str, object] = {
        "magnetic_field_form": {"histogram_bins": 512},
        "other": {"x": 1},
    }
    entities: dict[str, list[dict[str, object]]] = {"results": []}

    assert migrate_project_payloads({"schema_version": 3}, entities, ui_state) == set()
    assert ui_state == {"magnetic_field_form": {"histogram_bins": 512}, "other": {"x": 1}}
    assert entities == {"results": []}


def _tensor_record(
    record_id: str, entries: list[object], result_type: str = "magnetic_dipolar_tensor"
) -> dict[str, object]:
    return {
        "id": record_id,
        "calculation_run_id": None,
        "result_type": result_type,
        "data": {"owner": "magnetic_fields", "results": entries},
    }


def test_schema_4_dipolar_tensors_are_converted_from_inverse_cubic_angstrom_to_tesla_per_mu_b() -> (
    None
):
    raw = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]]
    tensor = _tensor_record(
        "tensor", [{"site_label": "a", "dipolar_tensor_T_per_muB": raw}, {"site_label": "b"}]
    )
    field = _tensor_record(
        "field", [{"dipolar_tensor_T_per_muB": raw}], result_type="magnetic_field"
    )
    entities = {"results": [tensor, field]}

    changed = migrate_project_payloads({"schema_version": 4}, entities)

    (page_row,) = entities["magnetic_field_rows"]
    assert changed == {
        ("results", "tensor"),
        ("results", "field"),
        ("magnetic_field_rows", page_row["id"]),
    }
    np.testing.assert_allclose(
        tensor["data"]["results"][0]["dipolar_tensor_T_per_muB"],
        DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3 * np.asarray(raw),
    )
    assert tensor["data"]["results"][1] == {"site_label": "b"}
    assert field["data"]["results"][0]["dipolar_tensor_T_per_muB"] == raw


@pytest.mark.parametrize(
    "tensor",
    [
        None,
        "1 0 0",
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, "x"]],
        [[True] * 3] * 3,
    ],
    ids=["missing", "string", "two-by-two", "non-numeric", "boolean"],
)
def test_schema_4_migration_leaves_malformed_tensors_alone(tensor) -> None:
    record = _tensor_record("tensor", [{"dipolar_tensor_T_per_muB": tensor}, "not a mapping"])
    entities = {"results": [record]}

    changed = migrate_project_payloads({"schema_version": 4}, entities)
    (page_row,) = entities["magnetic_field_rows"]
    assert changed == {("results", "tensor"), ("magnetic_field_rows", page_row["id"])}
    assert record["data"]["results"] == [{"dipolar_tensor_T_per_muB": tensor}, "not a mapping"]


def test_schema_3_inline_dipolar_tensor_is_converted_after_becoming_a_record() -> None:
    ui_state = {
        "magnetic_field_form": {
            "dipolar_tensor_results": [
                {"site_label": "a", "dipolar_tensor_T_per_muB": [[0, 0, 0], [0, 0, 0], [0, 0, 2]]}
            ]
        }
    }
    entities: dict[str, list[dict[str, object]]] = {}

    migrate_project_payloads({"schema_version": 3}, entities, ui_state)

    (record,) = entities["results"]
    assert record["data"]["results"][0]["dipolar_tensor_T_per_muB"][2][2] == pytest.approx(
        2.0 * DIPOLAR_TENSOR_T_PER_MUB_PER_ANGSTROM_MINUS3
    )


def test_retired_ui_state_keys_are_dropped_and_reported() -> None:
    assert "polarisation_form" in RETIRED_UI_STATE_KEYS
    assert "downstream_show_every_relaxed_site" in RETIRED_UI_STATE_KEYS
    ui_state: dict[str, object] = {key: 1.0 for key in RETIRED_UI_STATE_KEYS}
    ui_state["convergence_form"] = {"kept": True}

    assert drop_retired_ui_state_keys(ui_state) == {UI_STATE_KEY}
    assert ui_state == {"convergence_form": {"kept": True}}
    # Nothing left to drop: ui_state is not reported as changed.
    assert drop_retired_ui_state_keys(ui_state) == set()


def test_dropping_retired_keys_leaves_a_malformed_ui_state_alone() -> None:
    # state.json can hold any JSON value; only a mapping has keys to drop.
    assert drop_retired_ui_state_keys(None) == set()  # type: ignore[arg-type]
    assert drop_retired_ui_state_keys(["default_cut_off_energy"]) == set()  # type: ignore[arg-type]


_FAILURE_REASONS = (
    "walltime",
    "out_of_memory",
    "node_failure",
    "castep_error",
    "output_unavailable",
    "interrupted",
    "submission",
)


@pytest.mark.parametrize(
    ("status", "failure_reason", "expected"),
    [
        ("defined", None, ("defined", None, None)),
        ("defined", "walltime", ("defined", None, None)),
        ("submitting", None, ("active", "submitting", None)),
        ("queued", None, ("active", "queued", None)),
        ("running", None, ("active", "running", None)),
        ("retrieving", None, ("active", "retrieving", None)),
        ("completed", None, ("completed", None, None)),
        ("completed", "castep_error", ("completed", None, None)),
        *[("stopped", reason, ("ended", None, reason)) for reason in _FAILURE_REASONS],
        ("stopped", None, ("ended", None, "unknown")),
        ("stopped", "solar_flare", ("ended", None, "unknown")),
        *[("failed", reason, ("ended", None, reason)) for reason in _FAILURE_REASONS],
        ("failed", None, ("ended", None, "unknown")),
        ("failed", "solar_flare", ("ended", None, "unknown")),
        ("cancelled", None, ("ended", None, "cancelled")),
        ("cancelled", "walltime", ("ended", None, "cancelled")),
    ],
)
def test_each_schema_6_job_status_and_reason_has_one_schema_7_state(
    status, failure_reason, expected
) -> None:
    new_status, activity, end_reason = expected

    assert legacy_job_state(status, failure_reason) == {
        "status": new_status,
        "activity": activity,
        "end_reason": end_reason,
    }


@pytest.mark.parametrize("status", ["active", "ended", "paused", None])
def test_a_status_schema_6_did_not_store_has_no_legacy_state(status) -> None:
    assert legacy_job_state(status) is None


def test_schema_6_job_payloads_store_four_states_and_drop_failure_reason() -> None:
    stopped = {
        "id": "job-1",
        "status": "stopped",
        "failure_reason": "walltime",
        "error_message": "Walltime reached.",
        "dismissed_at": "2026-11-01T00:00:00+00:00",
    }
    running = {"id": "job-2", "status": "running", "failure_reason": None}
    entities = {"jobs": [stopped, running]}

    manifest = {"schema_version": 6}

    changed = migrate_project_payloads(manifest, entities)

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert changed == {("jobs", "job-1"), ("jobs", "job-2")}
    assert stopped == {
        "id": "job-1",
        "status": "ended",
        "activity": None,
        "end_reason": "walltime",
        "error_message": "Walltime reached.",
        "dismissed_at": "2026-11-01T00:00:00+00:00",
    }
    assert running == {"id": "job-2", "status": "active", "activity": "running", "end_reason": None}


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("defined", "defined"),
        ("submitting", "active"),
        ("queued", "active"),
        ("running", "active"),
        ("retrieving", "active"),
        ("completed", "completed"),
        ("stopped", "ended"),
        ("failed", "ended"),
        ("cancelled", "ended"),
    ],
)
def test_schema_6_run_payloads_store_only_the_new_status(status, expected) -> None:
    run = {"id": "run-1", "job_id": "job-1", "status": status, "result_id": None}
    entities = {"runs": [run]}

    changed = migrate_project_payloads({"schema_version": 6}, entities)

    assert changed == {("runs", "run-1")}
    assert run == {"id": "run-1", "job_id": "job-1", "status": expected, "result_id": None}


def test_schema_6_run_without_a_status_is_left_alone() -> None:
    # It loads as defined at any schema.
    run = {"id": "run-1"}

    assert migrate_project_payloads({"schema_version": 6}, {"runs": [run]}) == set()
    assert run == {"id": "run-1"}


def test_job_and_run_payloads_with_an_unknown_status_are_left_alone() -> None:
    job = {"id": "job-1", "status": "paused", "failure_reason": "walltime"}
    run = {"id": "run-1", "status": "paused"}

    changed = migrate_project_payloads({"schema_version": 6}, {"jobs": [job], "runs": [run]})

    assert changed == set()
    assert job == {"id": "job-1", "status": "paused", "failure_reason": "walltime"}
    assert run == {"id": "run-1", "status": "paused"}


def test_schema_6_jobs_reach_the_same_state_from_an_older_schema() -> None:
    job = {"id": "job-1", "status": "failed", "failure_reason": "out_of_memory"}
    manifest = {"schema_version": 1}

    changed = migrate_project_payloads(manifest, {"jobs": [job]})

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert ("jobs", "job-1") in changed
    assert job == {
        "id": "job-1",
        "status": "ended",
        "activity": None,
        "end_reason": "out_of_memory",
    }


def test_schema_7_jobs_are_not_migrated_again() -> None:
    job = {"id": "job-1", "status": "ended", "activity": None, "end_reason": "walltime"}

    assert migrate_project_payloads({"schema_version": 7}, {"jobs": [job]}) == set()
    assert job == {"id": "job-1", "status": "ended", "activity": None, "end_reason": "walltime"}


# --- Schema 7 to 8: UEP batch searches -------------------------------------------


def _uep_state(**extra: object) -> dict[str, object]:
    return {
        "gw_factor": 5.0,
        "current_tab": 1,
        "batch_count": 12,
        "batch_max_steps": 300,
        "batch_results": [{"classical_energy_ev": -1.0}, {"classical_energy_ev": -0.5}],
        "batch_summary_data": {"clustering_method": "symmetry_distance", "clusters": []},
        "batch_summary_text": "Requested random starts: 12",
        "batch_selected_keys": ["cluster:1"],
        **extra,
    }


def _uep_runs() -> list[dict[str, object]]:
    return [
        {"id": "run-1", "job_id": "job-1", "run_index": 1},
        {"id": "run-2", "job_id": "job-1", "run_index": 2},
    ]


def _searches(entities: dict) -> list[dict]:
    return [r for r in entities["results"] if r["result_type"] == "uep_batch_search"]


def test_schema_7_uep_searches_become_results_and_the_state_keeps_the_view() -> None:
    state = _uep_state(
        isosurface_layers=[{"label": "Isosurface 1", "level_ev": 0.5, "mesh": {"faces": []}}],
        slice_planes=[{"label": "Plane 1", "plane": {"anchor_ang": [0, 0, 0]}, "sample": {}}],
        isosurface_mesh={"level_ev": 0.7, "vertices_ang": [[0, 0, 0]]},
        probe_point=[0, 0, 0],
        potential_grid={"grid": [1, 1, 1]},
        clustering_window_state={},
        isosurface_status_text="Ready",
    )
    grid = {"id": "grid-1", "result_type": "uep_potential_grid", "data": {"grid": [9, 9, 9]}}
    other = {"id": "other-1", "result_type": "castep_uep_source", "data": {}}
    ui_state = {"uep_analysis_states": {"job-1": state}, "uep_form": {"rows": []}}
    entities = {"runs": _uep_runs(), "results": [grid, other]}
    manifest = {"schema_version": 7}

    changed = migrate_project_payloads(manifest, entities, ui_state)

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    (search,) = _searches(entities)
    assert search["calculation_run_id"] == "run-2"
    assert search["data"] == {
        "source_job_id": "job-1",
        "settings": {"gw_factor": 5.0, "batch_count": 12, "batch_max_steps": 300},
        "results": state["batch_results"],
        "grouping": state["batch_summary_data"],
        "log": "Requested random starts: 12",
    }
    assert [r["id"] for r in entities["results"]] == ["other-1", search["id"]]
    assert ui_state["uep_analysis_states"]["job-1"] == {
        "gw_factor": 5.0,
        "current_tab": 1,
        "batch_count": 12,
        "batch_max_steps": 300,
        "batch_selected_keys": ["cluster:1"],
        "isosurface_layers": [{"label": "Isosurface 1", "level_ev": 0.5}],
        "slice_planes": [{"label": "Plane 1", "plane": {"anchor_ang": [0, 0, 0]}}],
        "isosurface_mesh": {"level_ev": 0.7},
    }
    assert ui_state["uep_form"] == {"rows": []}
    assert changed == {UI_STATE_KEY, ("results", search["id"])}


def test_a_state_without_a_search_keeps_its_view_and_makes_no_result() -> None:
    ui_state = {"uep_analysis_states": {"job-1": {"gw_factor": 4.0, "batch_results": []}}}
    entities: dict = {"results": []}

    migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    assert entities["results"] == []
    assert ui_state["uep_analysis_states"]["job-1"] == {"gw_factor": 4.0}


def test_a_search_of_a_job_with_no_run_has_no_run_and_searches_keep_their_order() -> None:
    ui_state = {"uep_analysis_states": {"job-b": _uep_state(), "job-a": _uep_state()}}
    entities: dict = {"results": []}

    migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    searches = _searches(entities)
    assert [s["data"]["source_job_id"] for s in searches] == ["job-b", "job-a"]
    assert [s["calculation_run_id"] for s in searches] == [None, None]
    assert searches[0]["created_at"] < searches[1]["created_at"]


@pytest.mark.parametrize(
    "state",
    [
        "not a state",
        {"batch_results": "not a list"},
        {"batch_results": ["not a result"]},
        {"batch_results": [{}], "batch_summary_data": "not a grouping"},
        {"batch_results": [{}], "batch_summary_text": 3},
        {"batch_results": [{}], "isosurface_layers": "not a list"},
        {"batch_results": [{}], "slice_planes": {}},
        {"batch_results": [{}], "isosurface_mesh": []},
    ],
)
def test_a_uep_state_the_step_does_not_understand_is_left_as_it_is(state: object) -> None:
    ui_state = {"uep_analysis_states": {"job-1": state, "job-2": _uep_state()}}
    entities: dict = {"results": []}

    migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    assert ui_state["uep_analysis_states"]["job-1"] == state
    assert [s["data"]["source_job_id"] for s in _searches(entities)] == ["job-2"]


def test_the_uep_step_run_again_on_its_own_output_changes_nothing() -> None:
    ui_state = {"uep_analysis_states": {"job-1": _uep_state()}}
    entities: dict = {"runs": _uep_runs(), "results": []}
    migrate_project_payloads({"schema_version": 7}, entities, ui_state)
    before = (copy.deepcopy(entities), copy.deepcopy(ui_state))

    assert migrate_project_payloads({"schema_version": 7}, entities, ui_state) == set()
    assert (entities, ui_state) == before


def test_a_later_search_saved_by_an_older_build_replaces_the_moved_one_under_its_id() -> None:
    ui_state = {"uep_analysis_states": {"job-1": _uep_state()}}
    entities: dict = {"runs": _uep_runs(), "results": []}
    migrate_project_payloads({"schema_version": 7}, entities, ui_state)
    (moved,) = _searches(entities)
    ui_state["uep_analysis_states"]["job-1"] = _uep_state(
        batch_summary_text="Requested random starts: 20"
    )

    migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    (search,) = _searches(entities)
    assert search["id"] == moved["id"]
    assert search["data"]["log"] == "Requested random starts: 20"


def test_an_empty_search_an_older_build_wrote_never_removes_the_moved_record() -> None:
    # Both origin/main and v0.8.0 write batch_results: [] whenever their window closes.
    ui_state = {"uep_analysis_states": {"job-1": _uep_state()}}
    entities: dict = {"runs": _uep_runs(), "results": []}
    migrate_project_payloads({"schema_version": 7}, entities, ui_state)
    (moved,) = _searches(entities)
    ui_state["uep_analysis_states"]["job-1"] = {"gw_factor": 4.0, "batch_results": []}

    move_uep_searches_to_results(entities, ui_state)

    assert _searches(entities) == [moved]
    assert ui_state["uep_analysis_states"]["job-1"] == {"gw_factor": 4.0}


def test_a_run_payload_that_is_not_a_mapping_does_not_stop_the_move() -> None:
    ui_state = {"uep_analysis_states": {"job-1": _uep_state()}}
    entities: dict = {"runs": [None, ["not", "a", "run"], *_uep_runs()], "results": []}

    migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    (search,) = _searches(entities)
    assert search["calculation_run_id"] == "run-2"


def test_a_project_without_uep_states_only_loses_its_stored_grids() -> None:
    grid = {"id": "grid-1", "result_type": "uep_potential_grid", "data": {}}
    entities = {"results": [grid]}
    ui_state = {"uep_analysis_states": "not a mapping"}

    changed = migrate_project_payloads({"schema_version": 7}, entities, ui_state)

    assert entities["results"] == []
    assert ui_state == {"uep_analysis_states": "not a mapping"}
    assert changed == set()


# --- Schema 8 to 9: durable analysis workspaces and Muon Sites summary --------


def test_schema_8_analysis_workspaces_and_summary_move_to_durable_storage() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    host_id = "22222222-2222-4222-8222-222222222222"
    job_id = "33333333-3333-4333-8333-333333333333"
    manifest: dict[str, object] = {"schema_version": 8}
    entities: dict[str, list[dict[str, object]]] = {}
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [
            {
                "id": ws_id,
                "name": "Positive muon",
                "charge_state": "positive_muon",
                "host_structure_id": host_id,
                "job_ids": [job_id, "not-a-uuid"],
                "clustering": {"method": "connected", "result": {"clusters": []}},
                "show_shifted_positions": True,
                "viewer_state": {"zoom": 1.5},
                "displacement_state": {"mode": "abs"},
            },
            {
                "id": "ws-legacy-muonium",
                "name": "Muonium",
                "charge_state": "muonium",
                "host_structure_id": host_id,
                "job_ids": [],
                "clustering": {},
                "show_shifted_positions": False,
                "viewer_state": {},
                "displacement_state": {},
            },
            "junk",
        ],
        LEGACY_MUON_SITES_SUMMARY_KEY: {
            "positive_muon": {"workspace_id": ws_id, "host_structure_id": host_id, "sites": []},
            "muonium": {
                "workspace_id": "ws-legacy-muonium",
                "host_structure_id": host_id,
                "sites": [],
            },
        },
        ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY: "ws-legacy-muonium",
        "downstream_show_every_relaxed_site": {"quantum_corrections": True},
    }

    changed = migrate_project_payloads(manifest, entities, ui_state)

    expected_remapped = str(workspace_uuid_from_raw("ws-legacy-muonium"))
    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert LEGACY_ANALYSIS_WORKSPACES_KEY not in ui_state
    assert LEGACY_MUON_SITES_SUMMARY_KEY not in ui_state
    assert ui_state["downstream_show_every_relaxed_site"] == {"quantum_corrections": True}
    assert ui_state[ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY] == expected_remapped
    assert ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] == {
        ws_id: {
            "show_shifted_positions": True,
            "viewer_state": {"zoom": 1.5},
            "displacement_state": {"mode": "abs"},
        }
    }
    moved = entities["analysis_workspaces"]
    assert [(item["id"], item["position"], item["name"]) for item in moved] == [
        (ws_id, 0, "Positive muon"),
        (expected_remapped, 1, "Muonium"),
    ]
    assert moved[0]["job_ids"] == [job_id]
    assert moved[0]["clustering"] == {"method": "connected", "result": {"clusters": []}}
    # Step 9 keeps only each pin's header: the sites become stopping-site records on load.
    assert manifest["muon_sites_summary"] == {
        "positive_muon": {"workspace_id": ws_id, "host_structure_id": host_id},
        "muonium": {"workspace_id": expected_remapped, "host_structure_id": host_id},
    }
    assert changed == {
        UI_STATE_KEY,
        ("analysis_workspaces", ws_id),
        ("analysis_workspaces", expected_remapped),
    }


def test_schema_8_migration_is_idempotent_and_preserves_existing_durable_data() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    existing_ws = {
        "id": ws_id,
        "name": "Durable",
        "charge_state": "positive_muon",
        "host_structure_id": None,
        "job_ids": [],
        "clustering": {},
        "position": 0,
        "created_at": "2026-12-01T00:00:00+00:00",
    }
    manifest: dict[str, object] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "muon_sites_summary": {
            "positive_muon": {"workspace_id": ws_id, "sites": [{"cluster_index": 1}]}
        },
    }
    entities: dict[str, list[dict[str, object]]] = {
        "analysis_workspaces": [copy.deepcopy(existing_ws)]
    }
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [],
        LEGACY_MUON_SITES_SUMMARY_KEY: {
            "positive_muon": {"workspace_id": "stale", "sites": []},
            "muonium": {"workspace_id": "ws-mu", "sites": [{"cluster_index": 2}]},
        },
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    assert changed == {UI_STATE_KEY}
    # Empty legacy list never deletes existing durable workspaces.
    assert entities["analysis_workspaces"] == [existing_ws]
    # Existing charge-state key in manifest is never overwritten; missing ones merge in.
    assert manifest["muon_sites_summary"]["positive_muon"] == {
        "workspace_id": ws_id,
        "sites": [{"cluster_index": 1}],
    }
    assert manifest["muon_sites_summary"]["muonium"] == {
        "workspace_id": "ws-mu",
        "sites": [{"cluster_index": 2}],
    }

    before = (copy.deepcopy(manifest), copy.deepcopy(entities), copy.deepcopy(ui_state))
    assert move_analysis_workspaces_and_summary(manifest, entities, ui_state) == set()
    assert (manifest, entities, ui_state) == before


def test_schema_8_migration_leaves_malformed_legacy_containers_untouched() -> None:
    manifest: dict[str, object] = {"schema_version": 8}
    entities: dict[str, list[dict[str, object]]] = {}
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: "not a list",
        LEGACY_MUON_SITES_SUMMARY_KEY: ["not a dict"],
    }

    changed = migrate_project_payloads(manifest, entities, ui_state)

    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert changed == set()
    assert entities == {}
    assert ui_state == {
        LEGACY_ANALYSIS_WORKSPACES_KEY: "not a list",
        LEGACY_MUON_SITES_SUMMARY_KEY: ["not a dict"],
    }


def test_partial_legacy_workspace_preserves_existing_durable_fields_and_view_state() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    host_id = "22222222-2222-4222-8222-222222222222"
    job_id = "33333333-3333-4333-8333-333333333333"
    existing_ws = {
        "id": ws_id,
        "name": "Original",
        "charge_state": "muonium",
        "host_structure_id": host_id,
        "job_ids": [job_id],
        "clustering": {"method": "connected", "result": {"clusters": [{"cluster_index": 1}]}},
        "position": 3,
        "created_at": "2026-12-01T00:00:00+00:00",
    }
    existing_view = {
        "show_shifted_positions": True,
        "viewer_state": {"zoom": 1.5},
        "displacement_state": {"mode": "radial"},
    }
    manifest: dict[str, object] = {"schema_version": PROJECT_SCHEMA_VERSION}
    entities: dict[str, list[dict[str, object]]] = {
        "analysis_workspaces": [copy.deepcopy(existing_ws)]
    }
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [
            {
                "id": ws_id,
                "name": "Renamed",
                "host_structure_id": "not-a-uuid",
                "job_ids": "not-a-list",
                "clustering": "not-a-dict",
                "show_shifted_positions": "not-a-bool",
                "viewer_state": "not-a-dict",
            }
        ],
        RELAXATION_ANALYSIS_VIEW_STATES_KEY: {ws_id: copy.deepcopy(existing_view)},
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    assert changed == {UI_STATE_KEY, ("analysis_workspaces", ws_id)}
    (merged,) = entities["analysis_workspaces"]
    assert merged == {**existing_ws, "name": "Renamed"}
    assert ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] == {ws_id: existing_view}


def test_malformed_manifest_summary_entry_is_recovered_from_legacy_pin() -> None:
    manifest: dict[str, object] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "muon_sites_summary": {
            "positive_muon": None,
            "muonium": "corrupt",
        },
    }
    entities: dict[str, list[dict[str, object]]] = {}
    recovered_pos = {
        "workspace_id": "11111111-1111-4111-8111-111111111111",
        "sites": [{"cluster_index": 1}],
    }
    recovered_mu = {
        "workspace_id": "22222222-2222-4222-8222-222222222222",
        "sites": [{"cluster_index": 2}],
    }
    ui_state: dict[str, object] = {
        LEGACY_MUON_SITES_SUMMARY_KEY: {
            "positive_muon": recovered_pos,
            "muonium": recovered_mu,
        }
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    assert changed == {UI_STATE_KEY}
    assert LEGACY_MUON_SITES_SUMMARY_KEY not in ui_state
    assert manifest["muon_sites_summary"] == {
        "positive_muon": recovered_pos,
        "muonium": recovered_mu,
    }


def test_partially_migrated_project_rewrites_legacy_refs_against_existing_uuid5_workspace() -> None:
    canonical_id = str(workspace_uuid_from_raw("ws-mu"))
    manifest: dict[str, object] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "muon_sites_summary": {
            "muonium": {"workspace_id": "ws-mu", "sites": [{"cluster_index": 1}]}
        },
    }
    entities: dict[str, list[dict[str, object]]] = {
        "analysis_workspaces": [
            {
                "id": canonical_id,
                "name": "Muonium",
                "charge_state": "muonium",
                "host_structure_id": None,
                "job_ids": [],
                "clustering": {},
                "position": 0,
                "created_at": "2026-12-01T00:00:00+00:00",
            }
        ]
    }
    ui_state: dict[str, object] = {
        RELAXATION_ANALYSIS_VIEW_STATES_KEY: {
            "ws-mu": {"show_shifted_positions": True, "viewer_state": {}, "displacement_state": {}}
        },
        ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY: "ws-mu",
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    assert changed == {UI_STATE_KEY}
    assert manifest["muon_sites_summary"]["muonium"]["workspace_id"] == canonical_id
    assert ui_state[RELAXATION_ANALYSIS_VIEW_STATES_KEY] == {
        canonical_id: {"show_shifted_positions": True, "viewer_state": {}, "displacement_state": {}}
    }
    assert ui_state[ACTIVE_RELAXATION_ANALYSIS_WORKSPACE_KEY] == canonical_id
    # Running again on the resolved state is a no-op.
    assert move_analysis_workspaces_and_summary(manifest, entities, ui_state) == set()


def test_legacy_workspace_without_charge_state_defaults_to_positive_muon() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    manifest: dict[str, object] = {"schema_version": 8}
    entities: dict[str, list[dict[str, object]]] = {}
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [{"id": ws_id, "name": "Legacy"}]
    }

    migrate_project_payloads(manifest, entities, ui_state)

    (moved,) = entities["analysis_workspaces"]
    assert moved["charge_state"] == "positive_muon"


def test_unusable_manifest_summary_mapping_is_recovered_from_usable_legacy_pin() -> None:
    manifest: dict[str, object] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "muon_sites_summary": {
            "positive_muon": {"sites": "broken"},
            "muonium": {"sites": [{"cluster_index": 9}]},
        },
    }
    entities: dict[str, list[dict[str, object]]] = {}
    recovered = {
        "workspace_id": "11111111-1111-4111-8111-111111111111",
        "sites": [{"cluster_index": 1}],
    }
    ui_state: dict[str, object] = {
        LEGACY_MUON_SITES_SUMMARY_KEY: {
            "positive_muon": recovered,
            "muonium": {"workspace_id": "stale", "sites": []},
        }
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    assert changed == {UI_STATE_KEY}
    assert manifest["muon_sites_summary"]["positive_muon"] == recovered
    # Structurally usable manifest entry still takes precedence.
    assert manifest["muon_sites_summary"]["muonium"] == {"sites": [{"cluster_index": 9}]}


def test_unparseable_legacy_job_ids_preserve_existing_durable_job_ids_while_empty_clears() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    job_id = "33333333-3333-4333-8333-333333333333"
    existing_ws = {
        "id": ws_id,
        "name": "Existing",
        "charge_state": "positive_muon",
        "host_structure_id": None,
        "job_ids": [job_id],
        "clustering": {},
        "position": 0,
        "created_at": "2026-12-01T00:00:00+00:00",
    }
    entities: dict[str, list[dict[str, object]]] = {
        "analysis_workspaces": [copy.deepcopy(existing_ws)]
    }
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [{"id": ws_id, "job_ids": ["not-a-uuid"]}]
    }

    move_analysis_workspaces_and_summary(
        {"schema_version": PROJECT_SCHEMA_VERSION}, entities, ui_state
    )
    assert entities["analysis_workspaces"][0]["job_ids"] == [job_id]

    # An explicitly empty list clears membership.
    ui_state = {LEGACY_ANALYSIS_WORKSPACES_KEY: [{"id": ws_id, "job_ids": []}]}
    move_analysis_workspaces_and_summary(
        {"schema_version": PROJECT_SCHEMA_VERSION}, entities, ui_state
    )
    assert entities["analysis_workspaces"][0]["job_ids"] == []


def test_resetting_view_state_on_aliased_legacy_id_consumes_stale_alias_key() -> None:
    manifest: dict[str, object] = {"schema_version": PROJECT_SCHEMA_VERSION}
    entities: dict[str, list[dict[str, object]]] = {}
    ui_state: dict[str, object] = {
        LEGACY_ANALYSIS_WORKSPACES_KEY: [
            {
                "id": "ws-mu",
                "name": "Muonium",
                "show_shifted_positions": False,
                "viewer_state": {},
                "displacement_state": {},
            }
        ],
        RELAXATION_ANALYSIS_VIEW_STATES_KEY: {
            "ws-mu": {
                "show_shifted_positions": True,
                "viewer_state": {},
                "displacement_state": {},
            }
        },
    }

    changed = move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    canonical_id = str(workspace_uuid_from_raw("ws-mu"))
    assert changed == {UI_STATE_KEY, ("analysis_workspaces", canonical_id)}
    assert RELAXATION_ANALYSIS_VIEW_STATES_KEY not in ui_state


def test_schema_9_summary_pins_keep_their_header_and_drop_the_frozen_sites() -> None:
    header = {
        "charge_state": "positive_muon",
        "workspace_id": "11111111-1111-4111-8111-111111111111",
        "workspace_name": "Positive muon",
        "host_structure_id": "22222222-2222-4222-8222-222222222222",
        "grouping": {"method": "connected"},
    }
    manifest: dict[str, object] = {
        "schema_version": 9,
        "muon_sites_summary": {
            "positive_muon": {**header, "sites": [{"cluster_index": 1}]},
            "muonium": "junk",
        },
    }
    entities: dict[str, list[dict[str, object]]] = {}

    changed = migrate_project_payloads(manifest, entities, {})

    assert changed == set()
    assert manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert manifest["muon_sites_summary"] == {"positive_muon": header, "muonium": "junk"}
    assert entities == {}


def test_a_legacy_pin_replaces_a_manifest_pin_naming_no_grouped_analysis() -> None:
    ws_id = "11111111-1111-4111-8111-111111111111"
    ungrouped_id = "44444444-4444-4444-8444-444444444444"
    manifest: dict[str, object] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "muon_sites_summary": {
            "positive_muon": {"workspace_id": "33333333-3333-4333-8333-333333333333"},
            "muonium": {"workspace_id": ws_id},
            "other": {"workspace_id": ungrouped_id},
        },
    }
    grouped = {"id": ws_id, "clustering": {"result": {"clusters": [{"cluster_index": 1}]}}}
    entities: dict[str, list[dict[str, object]]] = {
        "analysis_workspaces": [grouped, {"id": ungrouped_id, "clustering": {}}]
    }
    legacy = {"workspace_id": ws_id, "sites": [{"cluster_index": 1}]}
    ui_state: dict[str, object] = {
        LEGACY_MUON_SITES_SUMMARY_KEY: {"positive_muon": legacy, "muonium": legacy, "other": legacy}
    }

    move_analysis_workspaces_and_summary(manifest, entities, ui_state)

    # A pin naming a missing or ungrouped analysis gives way; one naming a grouped one stays.
    assert manifest["muon_sites_summary"] == {
        "positive_muon": legacy,
        "muonium": {"workspace_id": ws_id},
        "other": legacy,
    }


def test_schema_9_project_without_a_summary_changes_nothing() -> None:
    manifest: dict[str, object] = {"schema_version": 9}

    assert migrate_project_payloads(manifest, {}, {}) == set()
    assert manifest == {"schema_version": PROJECT_SCHEMA_VERSION}


def _built_model_payload(mz: float = 2.0) -> dict[str, object]:
    return {
        "schema_version": 2,
        "q_basis_rlu": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "components": [
            {
                "component_id": f"c-{mz}",
                "label": f"Fe ({mz})",
                "kind": "collinear",
                "selector": {"kind": "indices", "values": [0]},
                "terms": [
                    {
                        "q_coeff": [0.0, 0.0, 0.0],
                        "coefficient": {"real": [0.0, 0.0, mz], "imaginary": [0.0, 0.0, 0.0]},
                    }
                ],
                "phase_turns": 0.0,
                "enabled": True,
                "metadata": {},
                "atom_phase_turns": {},
            }
        ],
        "global_phase_turns": 0.0,
        "metadata": {},
    }


def test_schema_10_to_11_deduplicates_structures_samples_reassociates_results_and_is_idempotent() -> (
    None
):
    host_id = "11111111-1111-4111-8111-111111111111"
    relaxed_struct_id = "22222222-2222-4222-8222-222222222222"
    relaxed_job_id = "33333333-3333-4333-8333-333333333333"
    ws_analysis_id = "44444444-4444-4444-8444-444444444444"
    relaxed_stop_id = "55555555-5555-4555-8555-555555555555"
    uep_stop_id = "66666666-6666-4666-8666-666666666666"
    uep_job_id = "77777777-7777-4777-8777-777777777777"
    page_field_id = "88888888-8888-4888-8888-888888888881"
    page_tensor_id = "88888888-8888-4888-8888-888888888882"
    ws_field_id = "88888888-8888-4888-8888-888888888883"
    sim_id = "88888888-8888-4888-8888-888888888884"

    shared_model = _built_model_payload(2.0)
    distinct_model = _built_model_payload(3.5)
    ellipsoid_sample = {
        "shape": "ellipsoid",
        "semi_axes": [2.0, 1.0, 0.5],
        "prism_lengths": [1.0, 1.0, 1.0],
        "plate_normal_axis": "c",
        "rotation": None,
        "normal_hkl": None,
        "in_plane_uvw": None,
        "voxels": None,
        "voxel_spacing": [1.0, 1.0, 1.0],
        "plate_mask": None,
        "plate_size": [1.0, 1.0],
        "plate_thickness": 0.1,
        "photo": None,
    }

    manifest: dict[str, object] = {
        "schema_version": 10,
        "host_structure_id": host_id,
        "magnetic_structure": copy.deepcopy(shared_model),
    }
    entities: dict[str, list[dict[str, object]]] = {
        "structures": [
            {
                "id": host_id,
                "label": "FeO",
                "properties": {"magnetic_structure": copy.deepcopy(shared_model)},
            },
            {"id": relaxed_struct_id, "label": "FeO_mu_relaxed", "properties": {}},
        ],
        "stopping_sites": [
            {
                "id": relaxed_stop_id,
                "name": "4a · site 1",
                "host_structure_id": host_id,
                "origin_kind": "cluster",
                "workspace_id": ws_analysis_id,
                "representative_job_id": relaxed_job_id,
                "fractional_position": [0.25, 0.25, 0.25],
                "pinned": True,
            },
            {
                "id": uep_stop_id,
                "name": "UEP site 1",
                "host_structure_id": host_id,
                "origin_kind": "uep",
                "representative_job_id": uep_job_id,
                "source_key": f"uep:{uep_job_id}:0",
                "fractional_position": [0.5, 0.5, 0.5],
            },
        ],
        "results": [
            {
                "id": page_field_id,
                "result_type": "magnetic_field",
                "data": {
                    "owner": "magnetic_fields",
                    "kind": "commensurate",
                    "results": [{"site_label": "4a", "total_T": [0.0, 0.0, 0.3]}],
                },
            },
            {
                "id": page_tensor_id,
                "result_type": "magnetic_dipolar_tensor",
                "data": {"owner": "magnetic_fields", "results": [{"site_label": "4a"}]},
            },
            {
                "id": ws_field_id,
                "result_type": "magnetic_field",
                "data": {
                    "owner": "ws-uep",
                    "kind": "commensurate",
                    "results": [{"site_label": "UEP", "total_T": [0.0, 0.0, 0.1]}],
                },
            },
            {
                "id": sim_id,
                "result_type": "muon_polarisation",
                "data": {
                    "owner": "polarisation:sim-1",
                    "simulation_id": "sim-1",
                    "title": "Sim 1",
                    "sources": [
                        {"owner": "magnetic_fields", "record_id": page_field_id, "weight": 0.6},
                        {"owner": "ws-uep", "record_id": ws_field_id, "weight": 0.4},
                    ],
                },
            },
        ],
    }
    ui_state: dict[str, object] = {
        "magnetic_field_form": {
            "demag_shape": "ellipsoid",
            "demag_sample": copy.deepcopy(ellipsoid_sample),
            "include_equivalent_sites": True,
            "hyperfine_coupling": "1.25",
            "hyperfine_coupling_unit": "T_per_muB",
            "contact_nnn": 4,
            "contact_rcont": 6.5,
            "use_measured_magnetization": True,
            "measured_magnetization": [0.0, 0.0, 1.2],
            "selected_muon_site": {
                "source": "relaxation_clustering",
                "label": "Relaxed cluster 1",
                "fractional_position": [0.25, 0.25, 0.25],
                "distortion_structure_id": relaxed_struct_id,
                "include_distortion": True,
                "properties": {
                    "workspace": {"id": ws_analysis_id},
                    "cluster": {"representative_job_id": relaxed_job_id},
                },
            },
        },
        "magnetic_field_workspaces": [
            {
                "id": "ws-uep",
                "title": "UEP Helix",
                "magnetic_structure": copy.deepcopy(shared_model),
                "form": {
                    "demag_shape": "ellipsoid",
                    "demag_sample": copy.deepcopy(ellipsoid_sample),
                    "selected_muon_site": {
                        "source": "uep_clustering",
                        "label": "UEP site 1",
                        "fractional_position": [0.5, 0.5, 0.5],
                        "distortion_structure_id": relaxed_struct_id,
                        "include_distortion": True,
                        "properties": {
                            "source_job_id": uep_job_id,
                            "cluster": {"representative_index": 0},
                        },
                    },
                },
            },
            {
                "id": "ws-custom",
                "title": "Manual check",
                "magnetic_structure": copy.deepcopy(distinct_model),
                "form": {
                    "demag_shape": "none",
                    "selected_muon_site": {
                        "source": "custom",
                        "label": "Manual A",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "include_distortion": True,
                    },
                },
            },
        ],
    }

    ui_before = copy.deepcopy(ui_state)
    changed = migrate_project_payloads(manifest, entities, ui_state)

    assert manifest["schema_version"] == 11
    # Legacy UI state remains untouched for the Wave 3-4 bridge.
    assert ui_state == ui_before

    # Identical models (manifest + host + ws-uep) deduplicate to 1, plus ws-custom -> 2 total.
    assert len(entities["magnetic_structures"]) == 2
    # Identical ellipsoid samples (page + ws-uep) deduplicate to 1; ws-custom has shape="none".
    assert len(entities["magnetic_samples"]) == 1
    assert entities["magnetic_samples"][0]["sample"]["shape"] == "ellipsoid"
    assert len(entities["magnetic_field_rows"]) == 3

    rows_by_legacy = {row["legacy_owner"]: row for row in entities["magnetic_field_rows"]}
    page_row = rows_by_legacy["magnetic_fields"]
    uep_row = rows_by_legacy["ws-uep"]
    custom_row = rows_by_legacy["ws-custom"]

    assert page_row["stopping_site_id"] == relaxed_stop_id
    assert page_row["manual_fractional_position"] is None
    assert page_row["include_distortion"] is True
    assert page_row["contact_coupling"] == pytest.approx(1.25)
    assert page_row["contact_coupling_unit"] == "T_per_muB"
    assert page_row["contact_nnn"] == 4
    assert page_row["contact_rcont"] == pytest.approx(6.5)
    assert page_row["use_measured_magnetization"] is True
    assert page_row["measured_magnetization"] == [0.0, 0.0, 1.2]

    # Raw payload migration defers UEP StoppingSite binding to post-reconciliation
    # finalization so position-aware ranking resolves reused UEP indices cleanly;
    # include_distortion is still strictly clamped False for UEP and manual rows.
    assert uep_row["stopping_site_id"] is None
    assert uep_row["manual_fractional_position"] == [0.5, 0.5, 0.5]
    assert uep_row["include_distortion"] is False
    assert uep_row["magnetic_structure_id"] == page_row["magnetic_structure_id"]
    assert uep_row["sample_id"] == page_row["sample_id"]

    assert custom_row["stopping_site_id"] is None
    assert custom_row["manual_fractional_position"] == [0.1, 0.2, 0.3]
    assert custom_row["include_distortion"] is False
    assert custom_row["sample_id"] is None
    assert custom_row["magnetic_structure_id"] != page_row["magnetic_structure_id"]

    # Results and Polarisation simulation sources are re-associated with unchanged record_ids.
    results_by_id = {result["id"]: result for result in entities["results"]}
    assert results_by_id[page_field_id]["data"]["owner"] == f"magnetic_field_row:{page_row['id']}"
    assert results_by_id[page_tensor_id]["data"]["owner"] == f"magnetic_field_row:{page_row['id']}"
    assert results_by_id[ws_field_id]["data"]["owner"] == f"magnetic_field_row:{uep_row['id']}"
    sim_sources = results_by_id[sim_id]["data"]["sources"]
    assert sim_sources[0]["owner"] == f"magnetic_field_row:{page_row['id']}"
    assert sim_sources[0]["record_id"] == page_field_id
    assert sim_sources[1]["owner"] == f"magnetic_field_row:{uep_row['id']}"
    assert sim_sources[1]["record_id"] == ws_field_id
    assert changed

    # Re-running schema 10 -> 11 through the public migrate_project_payloads entry point is idempotent.
    snapshot = copy.deepcopy(entities)
    rerun_manifest = {**copy.deepcopy(manifest), "schema_version": 10}
    assert migrate_project_payloads(rerun_manifest, entities, ui_state) == set()
    assert rerun_manifest["schema_version"] == PROJECT_SCHEMA_VERSION
    assert entities == snapshot


def test_schema_10_to_11_handles_missing_and_corrupt_legacy_ui_state_gracefully() -> None:
    manifest: dict[str, object] = {"schema_version": 10}
    entities: dict[str, list[dict[str, object]]] = {}
    ui_state: dict[str, object] = {
        "magnetic_field_form": "not-a-dict",
        "magnetic_field_workspaces": ["not-a-dict", {"title": "no-id"}, {"id": "   "}],
    }

    changed = migrate_project_payloads(manifest, entities, ui_state)

    assert manifest["schema_version"] == 11
    assert changed == set()
    assert entities == {}


def test_schema_10_to_11_preserves_empty_workspace_model_simple_plate_page_sample_and_polarisation_form() -> (
    None
):
    host_id = "11111111-1111-4111-8111-111111111111"
    page_model = _built_model_payload(2.0)
    manifest: dict[str, object] = {
        "schema_version": 10,
        "host_structure_id": host_id,
        "magnetic_structure": copy.deepcopy(page_model),
    }
    entities: dict[str, list[dict[str, object]]] = {
        "structures": [{"id": host_id, "label": "FeO", "properties": {}}],
        "results": [],
    }
    ui_state: dict[str, object] = {
        "magnetic_field_form": {
            "demag_shape": "plate",
            # Leftover advanced plate sample must be ignored when simple-plate radio is selected.
            "demag_sample": {
                "shape": "infinite_plate",
                "plate_normal_axis": "a",
                "rotation": [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "normal_hkl": [1, 0, 0],
                "in_plane_uvw": [0, 1, 0],
            },
            "selected_muon_site": {
                "source": "custom",
                "label": "Page site",
                "fractional_position": [0.5, 0.0, 0.0],
            },
        },
        "magnetic_field_workspaces": [
            {
                "id": "ws-cleared",
                "title": "Cleared model",
                # Explicit empty built model must NOT inherit page_model.
                "magnetic_structure": {"schema_version": 2, "components": []},
                "form": {
                    # Simple plate radio emits "infinite_plate" too and must ignore stale demag_sample.
                    "demag_shape": "infinite_plate",
                    "demag_sample": {
                        "shape": "infinite_plate",
                        "plate_normal_axis": "a",
                        "normal_hkl": [1, 0, 0],
                    },
                    "selected_muon_site": {
                        "source": "custom",
                        "label": "WS site",
                        "fractional_position": [0.25, 0.25, 0.25],
                    },
                },
            },
            {
                "id": "ws-inherit",
                "title": "Inherited model",
                "form": {
                    # Only demag_shape == "advanced" preserves oriented infinite_plate settings.
                    "demag_shape": "advanced",
                    "demag_sample": {
                        "shape": "infinite_plate",
                        "plate_normal_axis": "a",
                        "normal_hkl": [1, 0, 0],
                    },
                    "selected_muon_site": {
                        "source": "custom",
                        "label": "Inherit site",
                        "fractional_position": [0.5, 0.5, 0.0],
                    },
                },
            },
        ],
        "polarisation_form": {
            "title": "Saved pol form",
            "sources": [
                {"owner": "magnetic_fields", "record_id": "r1", "title": "Page", "weight": 0.5},
                {"owner": "ws-cleared", "record_id": "r2", "title": "WS", "weight": 0.5},
            ],
        },
    }

    changed = migrate_project_payloads(manifest, entities, ui_state)

    assert UI_STATE_KEY in changed
    rows_by_legacy = {row["legacy_owner"]: row for row in entities["magnetic_field_rows"]}
    samples_by_id = {sample["id"]: sample for sample in entities["magnetic_samples"]}

    # Both "plate" and "infinite_plate" simple radios become default c-normal infinite_plate;
    # "advanced" preserves custom axis "a" and normal_hkl.
    page_sample = samples_by_id[rows_by_legacy["magnetic_fields"]["sample_id"]]["sample"]
    ws_simple_sample = samples_by_id[rows_by_legacy["ws-cleared"]["sample_id"]]["sample"]
    ws_adv_sample = samples_by_id[rows_by_legacy["ws-inherit"]["sample_id"]]["sample"]
    assert page_sample["shape"] == "infinite_plate"
    assert page_sample["plate_normal_axis"] == "c"
    assert page_sample["rotation"] is None
    assert page_sample["normal_hkl"] is None
    assert ws_simple_sample == page_sample
    assert (
        rows_by_legacy["ws-cleared"]["sample_id"] == rows_by_legacy["magnetic_fields"]["sample_id"]
    )
    assert ws_adv_sample["shape"] == "infinite_plate"
    assert ws_adv_sample["plate_normal_axis"] == "a"
    assert ws_adv_sample["normal_hkl"] == [1, 0, 0]

    # Cleared workspace model stays unassigned (None); absent workspace model inherits page model.
    assert rows_by_legacy["ws-cleared"]["magnetic_structure_id"] is None
    assert (
        rows_by_legacy["ws-inherit"]["magnetic_structure_id"]
        == rows_by_legacy["magnetic_fields"]["magnetic_structure_id"]
    )

    # Polarisation form sources remapped to canonical row owners.
    pol_owners = [src["owner"] for src in ui_state["polarisation_form"]["sources"]]
    assert pol_owners == [
        f"magnetic_field_row:{rows_by_legacy['magnetic_fields']['id']}",
        f"magnetic_field_row:{rows_by_legacy['ws-cleared']['id']}",
    ]


def test_schema_10_to_11_migrates_page_sample_without_row_and_page_results_without_form() -> None:
    host_id = "11111111-1111-4111-8111-111111111111"

    # Case A: page form has a configured sample but no site, no magnetic structure, no results.
    manifest_a: dict[str, object] = {"schema_version": 10, "host_structure_id": host_id}
    entities_a: dict[str, list[dict[str, object]]] = {
        "structures": [{"id": host_id, "label": "FeO", "properties": {}}],
    }
    ui_state_a: dict[str, object] = {
        "magnetic_field_form": {
            "demag_shape": "sphere",
        }
    }
    changed_a = migrate_project_payloads(manifest_a, entities_a, ui_state_a)
    assert len(entities_a["magnetic_samples"]) == 1
    assert entities_a["magnetic_samples"][0]["sample"]["shape"] == "sphere"
    assert entities_a.get("magnetic_field_rows", []) == []
    assert ("magnetic_samples", entities_a["magnetic_samples"][0]["id"]) in changed_a

    # Case B: no magnetic_field_form in ui_state, but page-owned standalone polarisation & field results exist.
    field_id = "99999999-9999-4999-8999-999999999991"
    pol_id = "99999999-9999-4999-8999-999999999992"
    manifest_b: dict[str, object] = {"schema_version": 10, "host_structure_id": host_id}
    entities_b: dict[str, list[dict[str, object]]] = {
        "structures": [{"id": host_id, "label": "FeO", "properties": {}}],
        "results": [
            {
                "id": field_id,
                "result_type": "magnetic_field",
                "data": {"owner": "magnetic_fields", "kind": "commensurate", "results": []},
            },
            {
                "id": pol_id,
                "result_type": "muon_polarisation",
                "data": {"owner": "magnetic_fields", "result": {"times_us": [0.0]}},
            },
        ],
    }
    changed_b = migrate_project_payloads(manifest_b, entities_b, {})
    assert len(entities_b["magnetic_field_rows"]) == 1
    row_id = entities_b["magnetic_field_rows"][0]["id"]
    expected_owner = f"magnetic_field_row:{row_id}"
    assert entities_b["results"][0]["data"]["owner"] == expected_owner
    assert entities_b["results"][1]["data"]["owner"] == expected_owner
    assert ("results", field_id) in changed_b
    assert ("results", pol_id) in changed_b


def test_schema_10_to_11_preserves_page_effective_spin_model_precedence_and_handles_overflow() -> (
    None
):
    host_id = "11111111-1111-4111-8111-111111111111"

    # Case A: explicit empty manifest spin record beside a built host.properties["magnetic_structure"]
    # means zero spins for the page row (do NOT assign the built model!), while still keeping the
    # built model in SavedMagneticStructure.
    manifest_a: dict[str, object] = {
        "schema_version": 10,
        "host_structure_id": host_id,
        "magnetic_structure": {"moments": []},
    }
    entities_a: dict[str, list[dict[str, object]]] = {
        "structures": [
            {
                "id": host_id,
                "label": "FeO",
                "properties": {"magnetic_structure": _built_model_payload(2.0)},
            }
        ],
    }
    ui_state_a: dict[str, object] = {
        "magnetic_field_form": {
            "contact_nnn": 1e400,
            "selected_muon_site": {
                "source": "custom",
                "label": "Zero-spin page",
                "fractional_position": [0.5, 0.0, 0.0],
            },
        }
    }
    migrate_project_payloads(manifest_a, entities_a, ui_state_a)
    assert len(entities_a["magnetic_structures"]) == 1
    (page_row_a,) = entities_a["magnetic_field_rows"]
    assert page_row_a["magnetic_structure_id"] is None
    assert page_row_a["contact_nnn"] is None

    # Case B: host has only atomic_spins (no magnetic_structure on manifest or host) ->
    # page row receives a host-spins model record.
    manifest_b: dict[str, object] = {"schema_version": 10, "host_structure_id": host_id}
    entities_b: dict[str, list[dict[str, object]]] = {
        "structures": [
            {
                "id": host_id,
                "label": "CoO",
                "properties": {"atomic_spins": [2.0, 0.0]},
            }
        ],
    }
    ui_state_b: dict[str, object] = {
        "magnetic_field_form": {
            "selected_muon_site": {
                "source": "custom",
                "label": "Host-spins page",
                "fractional_position": [0.5, 0.0, 0.0],
            },
        }
    }
    migrate_project_payloads(manifest_b, entities_b, ui_state_b)
    assert len(entities_b["magnetic_structures"]) == 1
    assert entities_b["magnetic_structures"][0]["model"]["source"] == "host_spins"
    (page_row_b,) = entities_b["magnetic_field_rows"]
    assert page_row_b["magnetic_structure_id"] == entities_b["magnetic_structures"][0]["id"]
