"""The window records findings where results are stored, and the Journal shows them."""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Job
from mufinder.services.journal import build_journal
from tests.support.main_window import window_with_host


@pytest.fixture
def window_document(qapp, tmp_path: Path):
    window, _service, document, _host = window_with_host(tmp_path)
    try:
        yield window, document
    finally:
        window.close()


def _findings(document, action: str) -> list:
    return [record for record in document.provenance if record.action == action]


def _field_form(tesla: float) -> dict:
    return {
        "selected_muon_site": {"label": "Mu 1"},
        "magnetic_field_results": {
            "kind": "commensurate",
            "results": [
                {
                    "site_label": "Mu 1",
                    "muon_position": [0.0, 0.5, 0.0],
                    "dipolar_T": [0.0, 0.0, tesla],
                    "total_T": [0.0, 0.0, tesla],
                    "magnitude_T": tesla,
                }
            ],
        },
    }


def test_a_grouped_uep_search_reaches_the_journal_when_it_is_stored(window_document) -> None:
    window, document = window_document
    job = Job(label="uep_source", workflow_stage=WorkflowStage.UEP, calc_type="uep")
    document.jobs[job.id] = job
    search = {
        "results": [{"start_position_ang": [0.0, 0.0, 0.0], "total_energy_ev": None}],
        "grouping": {
            "clustering_method": "symmetry_distance",
            "threshold_ang": 0.25,
            "clusters": [
                {
                    "cluster_index": 1,
                    "size": 1,
                    "member_indexes": [0],
                    "representative_fractional_position": [0.0, 0.5, 0.0],
                    "minimum_energy_ev": -1.0,
                }
            ],
        },
    }

    window._uep_controller.search_changed(job.id, search)
    window._uep_controller.analysis_state_changed(job.id, {"current_tab": 1})
    window._uep_controller.search_changed(job.id, search)

    assert len(_findings(document, "uep_minima_found")) == 1
    entries = build_journal("Study", document.provenance).days[-1].entries
    assert entries[-1].body == "UEP: 1 distinct site; lowest at (0.000, 0.500, 0.000)"


def test_a_field_on_a_row_is_recorded_under_its_label_and_duplicating_adds_no_finding(
    window_document,
) -> None:
    from mufinder.services.magnetic_field_rows import (
        add_manual_row,
        duplicate_row,
        store_row_field_result,
    )

    _window, document = window_document
    row_a = add_manual_row(document, (0.25, 0.25, 0.25), label="Row A")
    row_b = add_manual_row(document, (0.5, 0.0, 0.0), label="Saved")

    entry_a = _field_form(0.42)["magnetic_field_results"]["results"]
    entry_b = _field_form(0.5)["magnetic_field_results"]["results"]
    store_row_field_result(
        document, row_a.id, kind="commensurate", results=entry_a, record_journal=True
    )
    # Re-storing identical result does not duplicate the Journal finding.
    store_row_field_result(
        document, row_a.id, kind="commensurate", results=entry_a, record_journal=True
    )
    # Duplicating a row is not a new calculation.
    duplicate_row(document, row_a.id)
    store_row_field_result(
        document, row_b.id, kind="commensurate", results=entry_b, record_journal=True
    )

    records = _findings(document, "field_calculated")
    assert [record.parameters["owner_title"] for record in records] == ["Row A", "Saved"]
