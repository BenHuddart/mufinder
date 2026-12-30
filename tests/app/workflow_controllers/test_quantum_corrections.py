"""Tests for :class:`QuantumCorrectionsController`.

Covers the one-phonon-job-per-row submission and row lifecycle, ``build_result``
on a real ``.phonon`` file, the Configure dialog's editable and read-only
states, the phonon-method checks, ``validate_artifacts`` and how rows of a
project that ran the legacy singlepoint job first are read.
"""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
import math
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, Result, Structure
from mufinder.app import workflow_table_utils
from mufinder.app.quantum_corrections_widget import QuantumCorrectionsWidget
from mufinder.domain.constants import MUON_MASS_AMU
from mufinder.science.quantum_phonons import (
    NO_REAL_FREQUENCY_ALONG_AXIS,
    mode_width_angstrom,
    parse_phonon_path,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.job_findings import record_job_finding
from mufinder.services.job_paths import job_output_directory
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.services.source_candidates import quantum_seed_name_for_key
from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_SINGLEPOINT_CALC_TYPE

from mufinder.app.workflow_config_codecs import (
    row_settings_payload,
    store_workflow_row_configuration,
    workflow_row_configuration,
)
from mufinder.app.workflow_controllers.quantum_corrections import (
    QuantumCorrectionsController,
    QuantumCorrectionsDeps,
)

from tests.support.energy_barriers import mark_converged_neb_peak
from tests.support.muon_sites import add_relaxed_muon_site, choose_page_sites
from tests.support.jobs import set_job_state
from tests.support.parameter_dialogs import record_parameter_dialog_intros
from tests.support.quantum_corrections import (
    QUANTUM_PHONON_TEXT as _QUANTUM_PHONON_TEXT,
    bind_phonon as _bind_phonon,
    quantum_job as _quantum_job,
    seed_quantum_document as _seed_quantum_document,
    store_phonon_result as _store_phonon_result,
)
from tests.support.phonon_fixtures import (
    phonon_calculation_from_dynamical_matrix,
    phonon_calculation_text,
    uncoupled_muon_dynamical_matrix,
)
from tests.support.controllers import (
    accept_submission,
    start_again_by_reset,
    configure_result,
    RecordingBackend,
    completed_castep_result,
    make_context,
    no_artifacts,
)


# --------------------------------------------------------------------------- #
# QuantumCorrectionsController
# --------------------------------------------------------------------------- #
#
# Each row runs one CASTEP phonon job. ``build_result`` carries the richest
# result logic — parsing a real ``.phonon`` file into the muon ZPE, eigenvalues,
# mode participations, and the ``w1`` entanglement witness — while a legacy
# quantum-*singlepoint* job an older project still holds contributes an empty
# result. Driven below with narrow fakes (no MainWindow) and a REAL ``.phonon``
# fixture containing an ``H:mu`` muon.


class _FakeQuantumView:
    """Minimal QuantumCorrectionsWidget stand-in for controller tests."""

    def __init__(self) -> None:
        self.sources: list[list] = []

    def set_sources(self, rows) -> None:
        self.sources.append(list(rows))

    def window(self) -> None:
        return None


def _stub_quantum_deps(**overrides) -> QuantumCorrectionsDeps:
    base = dict(
        handle_structure_host_mismatch=lambda _mismatch: True,
        handle_site_host_mismatch=lambda _mismatch: True,
        show_page=lambda _route: None,
        get_open_file_name=lambda *_args: ("", ""),
    )
    base.update(overrides)
    return QuantumCorrectionsDeps(**base)


def _displayed_result_row(tmp_path: Path, data: dict):
    """Return the row ``refresh_view`` shows for one site with this stored phonon payload."""

    service = ProjectService()
    document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
    key = next(iter(candidates))
    job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
    _store_phonon_result(document, job, data)
    controller = _quantum_document_controller(service, document, output_root)
    controller.refresh_view()
    return next(row for row in controller._view.sources[-1] if row.key == key)


def _displayed_witness(tmp_path: Path, data: dict) -> str:
    """Return the witness text ``refresh_view`` shows for one stored phonon payload."""

    return _displayed_result_row(tmp_path, data).witness


def _two_sites_with_results(service, tmp_path, *, data_b=None, recorded_b=True):
    """Sites A and B at dE 0 and +0.257, with ZPEs 0.558 and 0.654 unless ``data_b`` replaces B's."""

    document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
    key_a, key_b = list(candidates)
    document.sites[candidates[key_a].site.id].total_energy_eV = -100.0
    document.sites[candidates[key_b].site.id].total_energy_eV = -99.743
    job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
    job_b = _bind_phonon(
        service,
        document,
        definition,
        key_b,
        status=JobStatus.COMPLETED,
        recorded_source=recorded_b,
    )
    _store_phonon_result(document, job_a, {"muon_zpe_total_eV": 0.558})
    _store_phonon_result(document, job_b, data_b or {"muon_zpe_total_eV": 0.654})
    controller = _quantum_document_controller(service, document, output_root)
    return document, definition, controller, key_a, key_b, job_b


def _rows_by_key(controller) -> dict:
    controller.refresh_view()
    return {row.key: row for row in controller._view.sources[-1]}


def _ranked_in_each_view(document, controller, job) -> tuple[dict, dict]:
    """Each site's ``Δ(E + ZPE)`` as the table and the Journal state it."""

    table = {
        row.label: float(row.corrected_energy)
        for row in _rows_by_key(controller).values()
        if row.corrected_energy != "–"
    }
    result = next(
        result
        for result in document.results.values()
        if result.result_type == QUANTUM_PHONON_CALC_TYPE
        and document.runs[result.calculation_run_id].job_id == job.id
    )
    assert record_job_finding(document, job, result)
    record = next(r for r in reversed(document.provenance) if r.action == "quantum_corrected")
    journal = {
        row["site_label"]: round(row["corrected_energy_eV"], 3)
        for row in record.parameters["comparison"]
    }
    return table, journal


_STORED_MODES = [
    {"mode_index": 4, "frequency_cm": 1600.0, "participation": 0.9, "zpe_eV": 0.099},
    {"mode_index": 5, "frequency_cm": 2500.0, "participation": 0.8, "zpe_eV": 0.155},
    {"mode_index": 6, "frequency_cm": 3600.0, "participation": 0.7, "zpe_eV": 0.223},
]


def _quantum_document_controller(
    service: ProjectService, document, output_root, *, deps=None, **context_kwargs
):
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _definition: output_root,
        **context_kwargs,
    )
    return QuantumCorrectionsController(context, deps or _stub_quantum_deps(), _FakeQuantumView())


def _bind_legacy_singlepoint(
    service: ProjectService,
    document: ProjectDocument,
    definition,
    key: str,
    *,
    status: JobStatus = JobStatus.COMPLETED,
) -> Job:
    """Bind the singlepoint an older MuFinder version ran first (``singlepoint_job_ids_by_label``)."""

    singlepoint = _quantum_job(
        service, document, f"quantum_singlepoint_{key}", QUANTUM_SINGLEPOINT_CALC_TYPE
    )
    set_job_state(singlepoint, status)
    definition.parameters.setdefault("singlepoint_job_ids_by_label", {})[key] = str(singlepoint.id)
    return singlepoint


def _write_legacy_seed_directory(output_root: Path, seed_name: str) -> Path:
    """Leave the files a legacy singlepoint wrote in the row's seed directory."""

    job_dir = output_root / seed_name
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{seed_name}.param").write_text("TASK : SINGLEPOINT\n", encoding="utf-8")
    (job_dir / f"{seed_name}.check").write_bytes(b"legacy checkpoint")
    return job_dir


def _resolve_quantum_directory(document: ProjectDocument):
    """Resolve a job's folder the way the main window does, through the row's seed."""

    def resolve(job: Job) -> Path | None:
        return job_output_directory(
            document,
            job,
            quantum_seed_name=lambda definition, row: quantum_seed_name_for_key(
                document, definition, row
            ),
        )

    return resolve


def _complete_phonon_job(document: ProjectDocument, job: Job, *, zpe: float = 0.25) -> Result:
    """Complete ``job`` with a phonon result whose ``.phonon`` sits in its folder."""

    job.status = JobStatus.COMPLETED
    job.completed_at = datetime.now(timezone.utc)
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    output_root = document.project_root / "files" / "quantum_corrections"
    seed = "quantum_siteA" if job.label.endswith("siteA") else "quantum_siteB"
    phonon_path = output_root / seed / f"{seed}.phonon"
    phonon_path.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
    (output_root / seed / f"{seed}.castep").write_text("castep output\n", encoding="utf-8")
    result = Result(
        calculation_run_id=run.id,
        result_type=QUANTUM_PHONON_CALC_TYPE,
        data={"phonon_file": str(phonon_path), "muon_zpe_total_eV": zpe},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    return result


def _completed_rows(tmp_path: Path, *, completed: int = 1, **context_kwargs):
    """Seed two rows and run the first ``completed`` of them to a phonon result.

    The inputs are written by ``materialize`` as a real run writes them, so the
    row's parameters can be compared with what the job ran. Returns ``(service,
    document, definition, keys, controller, jobs, results, output_root)``.
    """

    service = ProjectService()
    document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
    keys = list(candidates)
    controller = _quantum_document_controller(
        service,
        document,
        output_root,
        job_output_directory=_resolve_quantum_directory(document),
        job_seed_name=lambda job: _resolve_quantum_directory(document)(job).name,
        **context_kwargs,
    )
    jobs = controller.materialize(keys[:completed])
    results = [
        _complete_phonon_job(document, job, zpe=0.25 + index) for index, job in enumerate(jobs)
    ]
    return service, document, definition, keys, controller, jobs, results, output_root


class TestQuantumCorrectionsRankingDisplayAndParsing:
    def test_quantum_controller_handles_phonon_and_legacy_singlepoint_calc_types(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        controller = QuantumCorrectionsController(
            make_context(document=document), _stub_quantum_deps(), _FakeQuantumView()
        )
        singlepoint = _quantum_job(
            service, document, "quantum_singlepoint_s", QUANTUM_SINGLEPOINT_CALC_TYPE
        )
        phonon = _quantum_job(service, document, "quantum_phonon_s", QUANTUM_PHONON_CALC_TYPE)
        other = service.add_job(
            document,
            label="u",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_uep_source",
        )
        # The legacy singlepoint type stays owned so an older project's job still collects.
        assert controller.handles_job(singlepoint) is True
        assert controller.handles_job(phonon) is True
        assert controller.handles_job(other) is False

    def test_quantum_controller_refresh_view_without_document_clears_tables(self) -> None:
        view = _FakeQuantumView()
        controller = QuantumCorrectionsController(
            make_context(document=None), _stub_quantum_deps(), view
        )
        controller.refresh_view()
        assert view.sources == [[]]

    def test_quantum_controller_shows_the_corrected_energy_of_sites_with_a_result(
        self,
        tmp_path: Path,
    ) -> None:
        """Hand-checked on the GdRu2Si2 numbers: site B is ΔE +0.257 with ZPE 0.654 against
        site A's 0.558, so Δ(E + ZPE) is 0.257 + 0.654 - 0.558 = +0.353 eV once both sites
        have results, and a dash while fewer than two comparable sites have results."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        document.sites[candidates[key_a].site.id].total_energy_eV = -100.0
        document.sites[candidates[key_b].site.id].total_energy_eV = -99.743
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, list(candidates))
        rows = {row.key: row for row in controller._view.sources[-1]}
        assert rows[key_a].relative_energy == "0.000"
        assert rows[key_b].relative_energy == "+0.257"
        assert rows[key_b].corrected_energy == "–"
        assert rows[key_b].result_id == ""

        # Higher-energy site B completing alone must not show a moving-zero 0.000.
        job_b = _bind_phonon(service, document, definition, key_b, status=JobStatus.COMPLETED)
        result_b = _store_phonon_result(document, job_b, {"muon_zpe_total_eV": 0.654})
        controller.refresh_view()
        rows = {row.key: row for row in controller._view.sources[-1]}
        assert (rows[key_a].zpe, rows[key_a].corrected_energy) == ("–", "–")
        assert (rows[key_b].relative_energy, rows[key_b].zpe, rows[key_b].corrected_energy) == (
            "+0.257",
            "0.654",
            "–",
        )

        job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
        _store_phonon_result(document, job_a, {"muon_zpe_total_eV": 0.558})
        controller.refresh_view()
        rows = {row.key: row for row in controller._view.sources[-1]}
        assert (rows[key_a].zpe, rows[key_a].corrected_energy) == ("0.558", "0.000")
        assert (rows[key_b].zpe, rows[key_b].corrected_energy) == ("0.654", "+0.353")
        assert rows[key_b].result_id == str(result_b.id)
        assert rows[key_b].status == "completed"

    def test_a_single_site_project_shows_a_dash_for_corrected_energy(self, tmp_path: Path) -> None:
        """A 1-site study (such as α-N₂ or CoF₂) shows its ZPE and ``–`` for Δ(E + ZPE)."""

        service = ProjectService()
        document = service.create_project(tmp_path / "one_site.mufinder", "OneSite")
        site = add_relaxed_muon_site(document, label="siteA", total_energy=-100.0)
        output_root = document.project_root / "files" / "quantum_corrections"
        controller = _quantum_document_controller(service, document, output_root)
        key = str(site.id)
        definition = controller.ensure_definition([key])
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        _store_phonon_result(document, job, {"muon_zpe_total_eV": 0.576})

        rows = _rows_by_key(controller)

        assert len(rows) == 1
        assert rows[key].relative_energy == "0.000"
        assert rows[key].zpe == "0.576"
        assert rows[key].corrected_energy == "–"

    def test_quantum_controller_flags_a_stored_warning_without_changing_the_numbers(
        self,
        tmp_path: Path,
    ) -> None:
        """A saddle's non-positive muon mode is left out of the ZPE and warned about when stored.

        Hand-checked: 0.257 + 0.654 - 0.558 = +0.353 still reads +0.353, with the warning beside it.
        """

        warning = "Selected muon-dominated modes include non-positive frequencies."
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        document.sites[candidates[key_a].site.id].total_energy_eV = -100.0
        document.sites[candidates[key_b].site.id].total_energy_eV = -99.743
        job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
        job_b = _bind_phonon(service, document, definition, key_b, status=JobStatus.COMPLETED)
        _store_phonon_result(document, job_a, {"muon_zpe_total_eV": 0.558})
        _store_phonon_result(
            document, job_b, {"muon_zpe_total_eV": 0.654, "phonon_warnings": [warning, 7, ""]}
        )
        controller = _quantum_document_controller(service, document, output_root)
        controller.refresh_view()

        rows = {row.key: row for row in controller._view.sources[-1]}
        assert rows[key_a].warnings == ()
        assert rows[key_b].warnings == (warning,)
        assert (rows[key_b].zpe, rows[key_b].corrected_energy) == ("0.654", "+0.353")
        assert rows[key_a].corrected_energy == "0.000"

    def test_a_zpe_from_an_earlier_relaxation_run_is_marked_and_cannot_set_the_zero(
        self,
        tmp_path: Path,
    ) -> None:
        """A's run moves on, so A leaves the ranking; B alone drops to ``–`` without a second site."""

        service = ProjectService()
        document, definition, controller, key_a, key_b, _job = _two_sites_with_results(
            service, tmp_path
        )
        assert _rows_by_key(controller)[key_b].corrected_energy == "+0.353"

        definition.parameters["phonon_source_run_ids_by_label"][key_a] = str(uuid4())
        rows = _rows_by_key(controller)

        assert (rows[key_a].zpe, rows[key_a].zpe_mark) == ("0.558", "earlier")
        assert rows[key_a].corrected_energy == "–"
        assert rows[key_a].result_id != ""
        assert any("earlier geometry" in note for note in rows[key_a].notes)
        assert rows[key_b].corrected_energy == "–"
        assert rows[key_b].zpe_mark == ""

    def test_a_zpe_whose_source_run_cannot_be_told_stays_out_of_the_ranking(
        self, tmp_path: Path
    ) -> None:
        """An old record with no stamps: the sum might mix geometries, so it states no ranking."""

        service = ProjectService()
        _document, _definition, controller, key_a, key_b, _job = _two_sites_with_results(
            service, tmp_path, recorded_b=False
        )

        rows = _rows_by_key(controller)

        assert (rows[key_b].zpe, rows[key_b].zpe_mark) == ("0.654", "unconfirmed")
        assert rows[key_b].corrected_energy == "–"
        assert any("does not record" in note for note in rows[key_b].notes)
        assert rows[key_a].corrected_energy == "–"

    def test_an_old_record_is_read_from_its_timestamps(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, controller, _key_a, key_b, job_b = _two_sites_with_results(
            service, tmp_path, recorded_b=False
        )
        candidate = next(item for item in controller.candidates() if item.key == key_b)
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        document.runs[candidate.run.id].completed_at = start
        job_b.created_at = start + timedelta(hours=1)
        job_b.submitted_at = start + timedelta(hours=2)

        row = _rows_by_key(controller)[key_b]
        assert (row.zpe_mark, row.corrected_energy) == ("", "+0.353")

        document.runs[candidate.run.id].completed_at = start + timedelta(hours=3)
        row = _rows_by_key(controller)[key_b]
        assert (row.zpe_mark, row.corrected_energy) == ("earlier", "–")

    def test_materialize_records_the_run_it_read_and_keeps_it_across_a_later_run(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        run_id = candidates[key].run.id
        controller = _quantum_document_controller(service, document, output_root)

        (job,) = controller.materialize([key])

        assert definition.parameters["phonon_source_run_ids_by_label"] == {key: str(run_id)}
        job.status = JobStatus.COMPLETED
        _store_phonon_result(document, job, {"muon_zpe_total_eV": 0.5})
        # Another row's Configure must not move this row's record.
        controller.ensure_definition(list(candidates))
        assert definition.parameters["phonon_source_run_ids_by_label"] == {key: str(run_id)}
        assert _rows_by_key(controller)[key].zpe_mark == ""

    def test_a_saddle_reads_from_the_zero_of_the_unflagged_sites(self, tmp_path: Path) -> None:
        """Hand-checked: A's sum -99.442 is the zero, so saddle B at -99.743 + 0.100 reads -0.201.

        Before the rule B would have been the zero, and A would have read +0.201.
        """

        service = ProjectService()
        _document, _definition, controller, key_a, key_b, _job = _two_sites_with_results(
            service,
            tmp_path,
            data_b={"muon_zpe_total_eV": 0.1, "muon_zpe_modes": [{"frequency_cm": -300.0}]},
        )

        rows = _rows_by_key(controller)

        assert rows[key_a].corrected_energy == "0.000"
        assert rows[key_b].corrected_energy == "-0.201"
        assert rows[key_b].zpe == "0.100"
        assert not any("zero is the lowest of them" in note for note in rows[key_b].notes)

    def test_a_group_of_only_saddles_falls_back_to_them_and_says_so(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        document.sites[candidates[key_a].site.id].total_energy_eV = -100.0
        document.sites[candidates[key_b].site.id].total_energy_eV = -99.743
        for key, zpe in ((key_a, 0.558), (key_b, 0.654)):
            job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
            _store_phonon_result(
                document,
                job,
                {"muon_zpe_total_eV": zpe, "muon_zpe_modes": [{"frequency_cm": -300.0}]},
            )
        controller = _quantum_document_controller(service, document, output_root)

        rows = _rows_by_key(controller)

        assert rows[key_a].corrected_energy == "0.000"
        assert rows[key_b].corrected_energy == "+0.353"
        for key in (key_a, key_b):
            assert any("zero is the lowest of them" in note for note in rows[key].notes)

    def test_a_stale_zpe_gives_the_same_ranking_in_the_table_and_the_journal(
        self,
        tmp_path: Path,
    ) -> None:
        """Hand-checked: A's run moves on, leaving only B current, so neither view ranks B alone."""

        service = ProjectService()
        document, definition, controller, key_a, _key_b, job_b = _two_sites_with_results(
            service, tmp_path
        )
        definition.parameters["phonon_source_run_ids_by_label"][key_a] = str(uuid4())

        table, journal = _ranked_in_each_view(document, controller, job_b)

        assert table == journal == {}

    def test_a_stale_zpe_leaves_two_remaining_sites_ranked_the_same_in_table_and_journal(
        self,
        tmp_path: Path,
    ) -> None:
        """With three sites A, B, C and A stale, B becomes the zero and C reads +0.100 in both views."""

        service = ProjectService()
        document, definition, controller, key_a, key_b, job_b = _two_sites_with_results(
            service, tmp_path
        )
        # Match siteA/siteB's cell composition (Si, H:mu) so siteC sits in the same energy group.
        site_c = add_relaxed_muon_site(
            document, label="siteC", total_energy=-99.643, species=("Si", "H:mu")
        )
        key_c = str(site_c.id)
        job_c = _bind_phonon(service, document, definition, key_c, status=JobStatus.COMPLETED)
        _store_phonon_result(document, job_c, {"muon_zpe_total_eV": 0.654})
        definition.parameters["phonon_source_run_ids_by_label"][key_a] = str(uuid4())

        table, journal = _ranked_in_each_view(document, controller, job_b)

        assert table == journal == {"siteB": 0.0, "siteC": 0.1}
        rows = _rows_by_key(controller)
        assert rows[key_a].corrected_energy == "–"
        assert rows[key_b].corrected_energy == "0.000"
        assert rows[key_c].corrected_energy == "+0.100"

    def test_a_flagged_saddle_gives_the_same_ranking_in_the_table_and_the_journal(
        self,
        tmp_path: Path,
    ) -> None:
        """Hand-checked: A's sum -99.442 is the zero, so saddle B at -99.743 + 0.100 reads -0.201."""

        service = ProjectService()
        document, _definition, controller, _key_a, _key_b, job_b = _two_sites_with_results(
            service,
            tmp_path,
            data_b={"muon_zpe_total_eV": 0.1, "muon_zpe_modes": [{"frequency_cm": -300.0}]},
        )

        table, journal = _ranked_in_each_view(document, controller, job_b)

        assert table == journal == {"siteA": 0.0, "siteB": -0.201}

    def test_quantum_controller_keeps_a_row_for_a_result_whose_site_is_gone(
        self, tmp_path: Path
    ) -> None:
        """Hand-checked: the sites rank 0.000 and +0.353 as if the 0.100 eV orphan were not there."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        document.sites[candidates[key_a].site.id].total_energy_eV = -100.0
        document.sites[candidates[key_b].site.id].total_energy_eV = -99.743
        job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
        job_b = _bind_phonon(service, document, definition, key_b, status=JobStatus.COMPLETED)
        _store_phonon_result(document, job_a, {"muon_zpe_total_eV": 0.558})
        _store_phonon_result(document, job_b, {"muon_zpe_total_eV": 0.654})
        orphan_job = _quantum_job(service, document, "quantum_phonon_old", QUANTUM_PHONON_CALC_TYPE)
        orphan_job.status = JobStatus.COMPLETED
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        _store_phonon_result(document, orphan_job, {"muon_zpe_total_eV": 0.9}, start)
        orphan = _store_phonon_result(
            document,
            orphan_job,
            {"muon_zpe_total_eV": 0.1, "w1_entanglement_witness": -0.25, "w1_definition": "p"},
            start + timedelta(minutes=1),
        )
        jobless_run = CalculationRun(status=JobStatus.COMPLETED)
        document.runs[jobless_run.id] = jobless_run
        jobless = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            calculation_run_id=jobless_run.id,
            data={"muon_zpe_total_eV": 0.2},
        )
        document.results[jobless.id] = jobless
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, list(candidates))

        rows = controller._view.sources[-1]
        assert [row.corrected_energy for row in rows[:2]] == ["0.000", "+0.353"]
        first, second = rows[2:]
        assert first.label == "quantum_phonon_old"
        assert (first.key, first.result_id) == (f"result:{orphan.id}", str(orphan.id))
        assert (first.read_only, first.removable, first.has_job) == (True, True, True)
        assert (first.zpe, first.witness) == ("0.100", "-0.250")
        assert (first.relative_energy, first.corrected_energy) == ("–", "–")
        assert first.status == "completed"
        assert second.label == "Quantum phonon"
        assert (second.key, second.result_id) == (f"result:{jobless.id}", str(jobless.id))
        assert (second.read_only, second.removable, second.has_job) == (True, True, False)
        assert controller.phonon_result(first.result_id) is orphan

    def test_quantum_controller_leaves_an_earlier_run_of_a_listed_job_out_of_the_table(
        self,
        tmp_path: Path,
    ) -> None:
        """A row's own job running again shows on that row; its old result gets no second row."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status="running")
        _store_phonon_result(document, job, {"muon_zpe_total_eV": 0.5})
        controller = _quantum_document_controller(service, document, output_root)
        controller.refresh_view()

        assert all(not row.read_only for row in controller._view.sources[-1])

    def test_quantum_controller_gives_a_row_only_to_a_completed_job_with_no_site(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, _candidates, output_root = _seed_quantum_document(service, tmp_path)
        job = _quantum_job(service, document, "quantum_phonon_old", QUANTUM_PHONON_CALC_TYPE)
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        _store_phonon_result(document, job, {"muon_zpe_total_eV": 0.5})
        controller = _quantum_document_controller(service, document, output_root)
        controller.refresh_view()
        assert all(not row.read_only for row in controller._view.sources[-1])

        job.status = JobStatus.COMPLETED
        controller.refresh_view()
        assert [row.zpe for row in controller._view.sources[-1] if row.read_only] == ["0.500"]

    def test_quantum_controller_ignores_a_phonon_result_with_no_payload(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        result = _store_phonon_result(document, job, {})
        result.data = None
        controller = _quantum_document_controller(service, document, output_root)
        controller.refresh_view()

        row = next(row for row in controller._view.sources[-1] if row.key == key)
        assert row.result_id == ""

    def test_quantum_controller_shows_no_result_while_the_job_is_not_completed(
        self,
        tmp_path: Path,
    ) -> None:
        """A job running again no longer stands behind an earlier run's numbers."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status="running")
        _store_phonon_result(document, job, {"muon_zpe_total_eV": 0.5})
        controller = _quantum_document_controller(service, document, output_root)
        controller.refresh_view()

        row = next(row for row in controller._view.sources[-1] if row.key == key)
        assert (row.zpe, row.corrected_energy, row.result_id) == ("–", "–", "")

    def test_quantum_controller_reads_the_newest_result_with_a_naive_stamp_as_utc(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rerun result stamped without a time zone, as an older project may hold, is read
        as UTC whatever the machine's time zone, so the newest result of the job shows."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        later = _store_phonon_result(document, job, {}, datetime(2026, 1, 1, 12, 0))
        _store_phonon_result(document, job, {}, datetime(2026, 1, 1, 11, 30, tzinfo=timezone.utc))
        controller = _quantum_document_controller(service, document, output_root)
        if hasattr(time, "tzset"):
            # Read as local time at UTC+05:30, the naive 12:00 would be 06:30 UTC.
            try:
                with monkeypatch.context() as patch:
                    patch.setenv("TZ", "IST-5:30")
                    time.tzset()
                    controller.refresh_view()
            finally:
                time.tzset()
        else:
            controller.refresh_view()

        row = next(row for row in controller._view.sources[-1] if row.key == key)
        assert row.result_id == str(later.id)

    def test_quantum_controller_refresh_view_shows_a_current_witness_as_stored(
        self, tmp_path: Path
    ) -> None:
        data = {
            "muon_zpe_modes": _STORED_MODES,
            "w1_entanglement_witness": -0.25,
            "w1_definition": "participation_minus_3",
        }

        assert _displayed_witness(tmp_path, data) == "-0.250"

    def test_quantum_controller_refresh_view_recomputes_a_witness_stored_before_its_definition(
        self,
        tmp_path: Path,
    ) -> None:
        """A payload without ``w1_definition`` holds the earlier ``-sqrt(3 - P)``
        form; the row shows ``P - 3`` recomputed from the stored participations."""

        old_form = -math.sqrt(3.0 - 2.4)
        data = {"muon_zpe_modes": _STORED_MODES, "w1_entanglement_witness": old_form}

        assert _displayed_witness(tmp_path, data) == "-0.600"

    def test_quantum_controller_refresh_view_shows_an_old_witness_without_modes_as_stored(
        self,
        tmp_path: Path,
    ) -> None:
        assert _displayed_witness(tmp_path, {"w1_entanglement_witness": -0.5}) == "-0.500"
        assert _displayed_witness(tmp_path, {"muon_zpe_total_eV": 0.1}) == "–"

    def test_quantum_controller_refresh_view_shows_muon_modes_and_stored_widths(
        self,
        tmp_path: Path,
    ) -> None:
        """The row lists the three muon modes and their stored ``width_A`` in
        frequency order, and the ZPE as a bare number (the header carries eV)."""

        data = {
            "muon_zpe_total_eV": 0.5786,
            "muon_zpe_modes": [
                {"mode_index": 9, "frequency_cm": 3226.0, "participation": 0.9, "width_A": 0.2149},
                {"mode_index": 7, "frequency_cm": 2742.0, "participation": 0.95, "width_A": 0.2331},
                {"mode_index": 8, "frequency_cm": 3226.0, "participation": 0.9, "width_A": 0.2149},
            ],
            "w1_entanglement_witness": -0.14,
            "w1_definition": "participation_minus_3",
            "phonon_mode_eigenvalues_cm": [100.0, 400.0, 900.0, 2742.0, 3226.0, 3226.0],
        }

        row = _displayed_result_row(tmp_path, data)

        assert row.zpe == "0.579"
        assert row.muon_modes == "2742.0, 3226.0, 3226.0"
        assert row.widths == "0.23 0.21 0.21"
        assert row.witness == "-0.140"

    def test_quantum_controller_refresh_view_computes_widths_for_a_payload_without_width(
        self,
        tmp_path: Path,
    ) -> None:
        """A payload stored without ``width_A`` shows widths computed from each
        mode's frequency with the muon mass."""

        row = _displayed_result_row(tmp_path, {"muon_zpe_modes": _STORED_MODES})

        assert row.muon_modes == "1600.0, 2500.0, 3600.0"
        assert row.widths == " ".join(
            f"{mode_width_angstrom(mode['frequency_cm']):.2f}" for mode in _STORED_MODES
        )

    def test_quantum_controller_refresh_view_leaves_mode_cells_blank_without_modes(
        self,
        tmp_path: Path,
    ) -> None:
        row = _displayed_result_row(tmp_path, {"muon_zpe_total_eV": "not a number"})

        assert (row.zpe, row.muon_modes, row.widths) == ("–", "", "–")

    def test_quantum_controller_pre_submit_check_blocks_submission(self, tmp_path: Path) -> None:
        """An unresolved host mismatch silently refuses the submission: the host guard
        returns False, so no submission plan is built and nothing is dispatched."""

        service = ProjectService()
        document, _definition, candidates, _output_root = _seed_quantum_document(service, tmp_path)
        other_host = Structure(
            label="other host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[other_host.id] = other_host
        document.project.host_structure_id = other_host.id
        mismatches: list[object] = []
        deps = _stub_quantum_deps(
            handle_structure_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False,
        )
        local = RecordingBackend()
        infos: list[tuple[str, str]] = []
        context = make_context(
            document=document, project_service=service, local_backend=local, infos=infos
        )
        controller = QuantumCorrectionsController(context, deps, _FakeQuantumView())
        materialize_calls: list[list] = []
        # Prove materialize is never reached by making it record if called.
        controller.materialize = lambda keys: materialize_calls.append(list(keys)) or []  # type: ignore[assignment]

        controller.submit(list(candidates), target="local")

        assert len(mismatches) == 1  # the relaxed structures descend from the other host
        assert local.calls == []  # nothing dispatched
        assert infos == []  # the refusal is silent (no "no ready jobs" dialog)
        assert materialize_calls == []  # no submission plan was even built

    def test_quantum_controller_pre_submit_check_passes_when_host_matches(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, _output_root = _seed_quantum_document(service, tmp_path)
        mismatches: list[object] = []
        deps = _stub_quantum_deps(
            handle_structure_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False,
            handle_site_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False,
        )
        controller = QuantumCorrectionsController(
            make_context(document=document, project_service=service), deps, _FakeQuantumView()
        )
        assert controller.pre_submit_check(list(candidates)) is True
        assert mismatches == []

    def test_quantum_controller_pre_submit_check_reads_only_the_sites_going(
        self, tmp_path: Path
    ) -> None:
        """A site chosen for the page from another host does not block a Run that leaves it out."""

        service = ProjectService()
        document, definition, candidates, _output_root = _seed_quantum_document(service, tmp_path)
        other_host = Structure(
            label="other host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[other_host.id] = other_host
        definition.input_structure_ids.append(other_host.id)
        mismatches: list[object] = []
        deps = _stub_quantum_deps(
            handle_structure_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False,
            handle_site_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False,
        )
        controller = QuantumCorrectionsController(
            make_context(document=document, project_service=service), deps, _FakeQuantumView()
        )

        assert controller.pre_submit_check(list(candidates)) is True
        assert mismatches == []

    def test_quantum_controller_build_result_singlepoint_is_empty_but_handled(
        self, tmp_path: Path
    ) -> None:
        """A legacy quantum-singlepoint job contributes an empty ControllerResult (base
        payload only), yet is still owned by the controller so it collects cleanly."""

        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        job = _quantum_job(
            service, document, "quantum_singlepoint_s", QUANTUM_SINGLEPOINT_CALC_TYPE
        )
        run = CalculationRun(job_id=job.id)
        controller = QuantumCorrectionsController(
            make_context(document=document, project_service=service),
            _stub_quantum_deps(),
            _FakeQuantumView(),
        )

        assert controller.handles_job(job) is True
        result = controller.build_result(job, completed_castep_result(), run, no_artifacts())
        assert result.payload == {}
        assert result.output_files == []
        assert result.derived_structure_ids == []
        assert result.warnings == []

    def test_quantum_controller_build_result_phonon_parses_zpe_and_witness(
        self, tmp_path: Path
    ) -> None:
        """A quantum-phonon job's build_result parses the real ``.phonon`` file and
        contributes the ZPE / eigenvalue / mode / witness payload — matching the
        fields the former inline result block assigned."""

        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        job = _quantum_job(service, document, "quantum_phonon_s", QUANTUM_PHONON_CALC_TYPE)
        run = CalculationRun(job_id=job.id)

        output_dir = document.project_root / "files" / "quantum_corrections" / "quantum_s"
        output_dir.mkdir(parents=True)
        phonon_path = output_dir / "quantum_s.phonon"
        phonon_path.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")

        deps = _stub_quantum_deps()
        controller = QuantumCorrectionsController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: output_dir,
                job_seed_name=lambda _job: "quantum_s",
            ),
            deps,
            _FakeQuantumView(),
        )

        artifacts = collect_job_artifacts(output_dir, "quantum_s", want_phonon=True)
        result = controller.build_result(job, completed_castep_result(), run, artifacts)

        payload = result.payload
        assert payload["phonon_file"] == "files/quantum_corrections/quantum_s/quantum_s.phonon"
        assert payload["gamma_only"] is True
        assert payload["phonon_mode_eigenvalues_cm"] == [
            100.0,
            400.0,
            900.0,
            1600.0,
            2500.0,
            3600.0,
        ]
        assert isinstance(payload["muon_zpe_total_eV"], float)
        assert payload["muon_zpe_total_eV"] > 0.0
        assert len(payload["muon_zpe_modes"]) == 3
        assert all(
            "mode_index" in mode and "frequency_cm" in mode for mode in payload["muon_zpe_modes"]
        )
        # Each selected mode carries its muon zero-point width, from its frequency.
        for mode in payload["muon_zpe_modes"]:
            assert mode["width_A"] == pytest.approx(mode_width_angstrom(mode["frequency_cm"]))
            assert mode["width_A"] > 0.0
        # The witness is the paper's ``P - 3`` and the payload names that definition.
        assert payload["w1_definition"] == "participation_minus_3"
        assert payload["w1_entanglement_witness"] == pytest.approx(
            sum(mode["participation"] for mode in payload["muon_zpe_modes"]) - 3.0
        )
        # No output_files or derived structures contributed by build_result.
        assert result.output_files == []
        assert result.derived_structure_ids == []
        # The muon mass CASTEP reported is the muon mass, so no warning is raised.
        assert result.warnings == []

    def test_quantum_controller_build_result_warns_on_a_hydrogen_mass_muon(
        self, tmp_path: Path
    ) -> None:
        """A phonon run CASTEP performed with the default hydrogen mass for H:mu is
        reported as a run warning (dashboard-visible), not only in the payload."""

        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        job = _quantum_job(service, document, "quantum_phonon_s", QUANTUM_PHONON_CALC_TYPE)
        run = CalculationRun(job_id=job.id)

        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        (output_dir / "quantum_s.phonon").write_text(
            _QUANTUM_PHONON_TEXT.replace("H:mu      0.113429", "H:mu      1.007940"),
            encoding="utf-8",
        )

        controller = QuantumCorrectionsController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: output_dir,
                job_seed_name=lambda _job: "quantum_s",
            ),
            _stub_quantum_deps(),
            _FakeQuantumView(),
        )

        artifacts = collect_job_artifacts(output_dir, "quantum_s", want_phonon=True)
        result = controller.build_result(job, completed_castep_result(), run, artifacts)

        assert len(result.warnings) == 1
        assert "not the muon mass" in result.warnings[0]
        assert any("not the muon mass" in warning for warning in result.payload["phonon_warnings"])

    def test_quantum_controller_build_result_phonon_missing_dir_is_empty(
        self, tmp_path: Path
    ) -> None:
        """If the job's output directory can't be resolved, build_result yields an
        empty result rather than crashing (validate_artifacts fails such jobs first)."""

        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        job = _quantum_job(service, document, "quantum_phonon_s", QUANTUM_PHONON_CALC_TYPE)
        run = CalculationRun(job_id=job.id)
        deps = _stub_quantum_deps()
        controller = QuantumCorrectionsController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: None,
            ),
            deps,
            _FakeQuantumView(),
        )
        assert (
            controller.build_result(
                job, completed_castep_result(), run, ParsedJobArtifacts()
            ).payload
            == {}
        )

    def test_quantum_controller_materialize_writes_one_phonon_job_per_row(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        store_workflow_row_configuration(definition, second, {"num_farms": 3})
        controller = _quantum_document_controller(service, document, output_root)

        jobs = controller.materialize([first, second])

        assert [job.calc_type for job in jobs] == [
            QUANTUM_PHONON_CALC_TYPE,
            QUANTUM_PHONON_CALC_TYPE,
        ]
        assert [job.label for job in jobs] == ["quantum_phonon_siteA", "quantum_phonon_siteB"]
        assert all(job.status == JobStatus.DEFINED for job in jobs)
        phonon_mapping = definition.parameters["phonon_job_ids_by_label"]
        assert phonon_mapping == {first: str(jobs[0].id), second: str(jobs[1].id)}
        # The phonon mapping stays aliased into job_ids_by_label (load-bearing fallback).
        assert definition.parameters["job_ids_by_label"] is phonon_mapping
        assert "singlepoint_job_ids_by_label" not in definition.parameters
        assert definition.parameters["job_seed_names_by_label"] == {
            first: "quantum_siteA",
            second: "quantum_siteB",
        }

        param_text = (output_root / "quantum_siteA" / "quantum_siteA.param").read_text(
            encoding="utf-8"
        )
        cell_text = (output_root / "quantum_siteA" / "quantum_siteA.cell").read_text(
            encoding="utf-8"
        )
        assert "TASK : PHONON" in param_text
        assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
        assert "CONTINUATION : DEFAULT" in param_text
        assert "CHARGE : 1" in param_text
        assert "NUM_FARMS" not in param_text
        assert "SINGLEPOINT" not in param_text
        assert "%BLOCK SPECIES_MASS" in cell_text
        assert "%BLOCK SPECIES_GAMMA" in cell_text
        assert "PHONON_KPOINT_MP_GRID 1 1 1" in cell_text
        farmed = (output_root / "quantum_siteB" / "quantum_siteB.param").read_text(encoding="utf-8")
        assert "NUM_FARMS : 3" in farmed

    def test_quantum_controller_materialize_runs_one_site_in_both_charge_states(
        self, tmp_path: Path
    ) -> None:
        from mufinder.services.source_candidates import eligible_quantum_source_candidates

        from tests.support.muon_sites import (
            MUONIUM_RELAXATION_CALC_TYPE,
            add_relaxed_muon_site,
            bind_muon_relaxation_row,
            relaxation_job_id,
        )

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        site_a = next(
            candidate.site for candidate in candidates.values() if candidate.site.label == "siteA"
        )
        scratch = add_relaxed_muon_site(
            document,
            label="siteA",
            charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE,
            total_energy=-2.0,
        )
        muonium_job = document.jobs[relaxation_job_id(document, scratch)]
        del document.sites[scratch.id]
        bind_muon_relaxation_row(document, site_a, muonium_job, "muonium")
        keys = [str(site_a.id), f"{site_a.id}:muonium"]
        assert set(keys) <= {
            candidate.key for candidate in eligible_quantum_source_candidates(document)
        }
        controller = _quantum_document_controller(service, document, output_root)

        jobs = controller.materialize(keys)

        assert [job.label for job in jobs] == [
            "quantum_phonon_siteA",
            "quantum_phonon_siteA_muonium",
        ]
        assert definition.parameters["phonon_job_ids_by_label"] == {
            keys[0]: str(jobs[0].id),
            keys[1]: str(jobs[1].id),
        }
        assert definition.parameters["job_seed_names_by_label"] == {
            keys[0]: "quantum_siteA",
            keys[1]: "quantum_siteA_muonium",
        }
        muonium_param = (
            output_root / "quantum_siteA_muonium" / "quantum_siteA_muonium.param"
        ).read_text(encoding="utf-8")
        assert "CHARGE : 0" in muonium_param
        stored = definition.parameters["configuration"]["sources"]
        assert [
            (entry["key"], entry["charge_state"])
            for entry in stored
            if entry["site_id"] == str(site_a.id)
        ] == [
            (keys[0], "positive_muon"),
            (keys[1], "muonium"),
        ]

    def test_quantum_controller_keeps_an_unselected_charge_state_out_of_the_sources(
        self,
        tmp_path: Path,
    ) -> None:
        from tests.support.muon_sites import (
            MUONIUM_RELAXATION_CALC_TYPE,
            add_relaxed_muon_site,
            bind_muon_relaxation_row,
            relaxation_job_id,
        )

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        site_a = next(
            candidate.site for candidate in candidates.values() if candidate.site.label == "siteA"
        )
        scratch = add_relaxed_muon_site(
            document,
            label="siteA",
            charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE,
            total_energy=-2.0,
        )
        muonium_job = document.jobs[relaxation_job_id(document, scratch)]
        del document.sites[scratch.id]
        bind_muon_relaxation_row(document, site_a, muonium_job, "muonium")
        # The definition so far holds only siteB; select siteA's muonium relaxation alone.
        site_b = next(
            candidate.site for candidate in candidates.values() if candidate.site.label == "siteB"
        )
        definition.input_site_ids = [site_b.id]
        definition.parameters["configuration"] = {"sources": [{"site_id": str(site_b.id)}]}
        controller = _quantum_document_controller(service, document, output_root)
        muonium_key = f"{site_a.id}:muonium"

        controller.ensure_definition([muonium_key])
        controller.ensure_definition([muonium_key])

        stored = definition.parameters["configuration"]["sources"]
        assert [entry["key"] for entry in stored] == [str(site_b.id), muonium_key]

    def test_quantum_controller_materialize_reuses_a_rows_job(self, tmp_path: Path) -> None:
        """A defined job is rewritten from the row's configuration; an ended one waits for its reset.

        Both rows are ready, but a controller writes a job directory only for a
        defined job: the submit cycle resets an ended job, then materializes again.
        """

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        defined = _bind_phonon(service, document, definition, first)
        failed = _bind_phonon(service, document, definition, second, status="failed")
        store_workflow_row_configuration(definition, first, {"num_farms": 2})
        controller = _quantum_document_controller(service, document, output_root)

        jobs = controller.materialize([first, second])

        # Both rows keep their own job; only the defined one is written now.
        assert jobs == [defined, failed]
        assert len(document.jobs) == 2 + 2  # two source relaxations, two phonon jobs
        assert "NUM_FARMS : 2" in (output_root / "quantum_siteA" / "quantum_siteA.param").read_text(
            encoding="utf-8"
        )
        assert not (output_root / "quantum_siteB").exists()
        assert job_status_word(failed) == "failed"

    def test_quantum_controller_row_lifecycle_from_ready_to_a_completed_result(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        local = RecordingBackend()
        view = _FakeQuantumView()
        context = make_context(
            document=document,
            project_service=service,
            local_backend=local,
            definition_output_directory=lambda _definition: output_root,
        )
        controller = QuantumCorrectionsController(context, _stub_quantum_deps(), view)

        assert controller.build_states()[key].status == "ready"
        assert controller.jobs_for_keys([key]) == []

        controller.submit([key], target="local")

        ((submitted, extras),) = local.calls
        assert list(extras) == ["on_accepted"]
        (job,) = submitted
        assert job.calc_type == QUANTUM_PHONON_CALC_TYPE
        assert controller.build_states()[key].status == "ready"
        assert controller.jobs_for_keys([key]) == [job]

        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        assert controller.build_states()[key].status == "running"
        # Submitting again leaves a running row alone: nothing new is created.
        controller.submit([key], target="local")
        assert controller.jobs_for_keys([key]) == [job]
        assert (
            sum(
                1 for other in document.jobs.values() if other.calc_type == QUANTUM_PHONON_CALC_TYPE
            )
            == 1
        )

        job.status = JobStatus.COMPLETED
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        result = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            calculation_run_id=run.id,
            data={"muon_zpe_total_eV": 0.2},
        )
        document.results[result.id] = result
        controller.refresh_view()

        source_row = next(row for row in view.sources[-1] if row.key == key)
        assert source_row.status == "completed"
        assert source_row.result_id == str(result.id)
        assert source_row.zpe == "0.200"

    def test_quantum_controller_refresh_view_always_shows_the_farm_count(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        store_workflow_row_configuration(definition, second, {"num_farms": 4})
        view = _FakeQuantumView()
        controller = QuantumCorrectionsController(
            make_context(document=document, project_service=service), _stub_quantum_deps(), view
        )
        choose_page_sites(controller, list(candidates))

        rows = {row.key: row for row in view.sources[-1]}
        assert (rows[first].num_farms_display, rows[first].status) == ("1", "ready")
        assert rows[second].num_farms_display == "4"

    def test_a_saved_farm_count_above_the_most_castep_accepts_reads_as_that_most(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        store_workflow_row_configuration(definition, second, {"num_farms": 5000})
        service.save_project(document)

        reopened = service.load_project(document.project_root)
        view = _FakeQuantumView()
        controller = QuantumCorrectionsController(
            make_context(
                document=reopened,
                project_service=service,
                definition_output_directory=lambda _definition: output_root,
            ),
            _stub_quantum_deps(),
            view,
        )
        choose_page_sites(controller, list(candidates))

        rows = {row.key: row for row in view.sources[-1]}
        assert rows[second].num_farms_display == "999"
        request = controller.configure_request([second])
        assert request is not None and request.num_farms == 999
        controller.materialize([second])
        farmed = (output_root / "quantum_siteB" / "quantum_siteB.param").read_text(encoding="utf-8")
        assert "NUM_FARMS : 999" in farmed
        # Reading the count changes nothing saved: the stored value stays as it was.
        reopened_definition = reopened.calculations[definition.id]
        assert workflow_row_configuration(reopened_definition, second)[2] == {"num_farms": 5000}

    @pytest.mark.parametrize(
        ("row_settings", "expected_line"),
        [
            ({"parameter_values": {"num_farms": 7}, "num_farms": 3}, "NUM_FARMS : 3"),
            ({"parameter_values": {"num_farms": 7}}, None),
            ({"parameter_values": {"NUM_FARMS": 7}, "num_farms": 3}, "NUM_FARMS : 3"),
            ({"parameter_values": {"NUM_FARMS": 7}}, None),
        ],
        ids=["extras-farmed", "extras-off", "uppercase-extras-farmed", "uppercase-extras-off"],
    )
    def test_quantum_controller_materialize_ignores_stray_num_farms_parameter_row(
        self, tmp_path: Path, row_settings: dict[str, object], expected_line: str | None
    ) -> None:
        """A persisted ``num_farms`` keyword row must not override the row's extras.

        The extras value drives the table's ``Farms`` column, output filenames and
        submission rank checks; a stray keyword copy in a hand-edited project is
        dropped before rendering.
        """

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        store_workflow_row_configuration(definition, key, row_settings)
        controller = _quantum_document_controller(service, document, output_root)

        preview = controller.row_inputs(definition, key)
        assert preview is not None
        jobs = controller.materialize([key])
        assert len(jobs) == 1
        param_text = (output_root / "quantum_siteA" / "quantum_siteA.param").read_text(
            encoding="utf-8"
        )

        for rendered in (preview.param, param_text):
            assert "NUM_FARMS : 7" not in rendered
            if expected_line is None:
                assert "NUM_FARMS" not in rendered
            else:
                assert rendered.count("NUM_FARMS") == 1
                assert expected_line in rendered

    def test_quantum_controller_configure_drops_stray_num_farms_parameter_row(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        store_workflow_row_configuration(
            definition,
            key,
            {
                "parameter_values": {"num_farms": 7, "NUM_FARMS": 9, "max_scf_cycles": 80},
                "added_advanced": ["num_farms", "NUM_FARMS", "max_scf_cycles"],
                "num_farms": 3,
            },
        )
        controller = _quantum_document_controller(service, document, output_root)

        request = controller.configure_request([key])

        assert request is not None
        assert request.num_farms == 3
        assert "num_farms" not in request.row_values[0]
        assert "NUM_FARMS" not in request.row_values[0]
        assert request.row_values[0]["max_scf_cycles"] == 80
        assert "num_farms" not in request.advanced_names
        assert "NUM_FARMS" not in request.advanced_names
        assert "max_scf_cycles" in request.advanced_names

    def test_quantum_controller_completed_row_with_stray_num_farms_stays_completed(
        self,
        tmp_path: Path,
    ) -> None:
        """Dropping a stray ``num_farms`` keyword row does not mark a completed row edited."""

        _service, _document, definition, keys, controller, jobs, _results, root = _completed_rows(
            tmp_path
        )
        key = keys[0]
        # Simulate a completed run written before the stray keyword row was dropped.
        param_path = root / "quantum_siteA" / "quantum_siteA.param"
        param_path.write_text(
            param_path.read_text(encoding="utf-8") + "NUM_FARMS : 7\n",
            encoding="utf-8",
        )
        store_workflow_row_configuration(
            definition, key, {"parameter_values": {"num_farms": 7}, "num_farms": 3}
        )

        preview = controller.row_inputs(definition, key)
        assert preview is not None
        assert "NUM_FARMS : 3" in preview.param
        assert "NUM_FARMS : 7" not in preview.param
        assert controller.parameters_changed_since_run(definition, key, jobs[0]) is False
        assert controller.build_states()[key].status == "completed"

    def test_quantum_controller_unchanged_configure_on_completed_row_with_stray_num_farms_is_noop(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Accepting Configure without edits leaves a completed row with stray ``num_farms`` alone."""

        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog

        persisted: list[str] = []
        _service, _document, definition, keys, controller, _jobs, _results, root = _completed_rows(
            tmp_path, persisted=persisted
        )
        persisted.clear()
        key = keys[0]
        param_path = root / "quantum_siteA" / "quantum_siteA.param"
        param_path.write_text(
            param_path.read_text(encoding="utf-8") + "NUM_FARMS : 3\n",
            encoding="utf-8",
        )
        store_workflow_row_configuration(
            definition,
            key,
            {
                "parameter_values": {"num_farms": 7},
                "added_advanced": ["num_farms"],
                "num_farms": 3,
            },
        )
        monkeypatch.setattr(
            QuantumCorrectionsConfigDialog,
            "exec",
            lambda self: QDialog.DialogCode.Accepted,
        )
        before = workflow_row_configuration(definition, key)

        controller.configure_sources([key])

        assert workflow_row_configuration(definition, key) == before
        assert persisted == []
        assert controller.build_states()[key].status == "completed"

    def test_quantum_controller_submit_cluster_reaches_cluster_backend(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        local = RecordingBackend()
        cluster = RecordingBackend()
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=local, cluster_backend=cluster
        )

        controller.submit([key], target="cluster")

        assert local.calls == []
        ((submitted, extras),) = cluster.calls
        extras.pop("on_accepted")
        # No preselected cluster: a phonon job can run on any target.
        assert extras == {}
        assert [job.calc_type for job in submitted] == [QUANTUM_PHONON_CALC_TYPE]

    def test_quantum_controller_dismissed_failed_job_resubmits_without_a_new_job(
        self,
        tmp_path: Path,
    ) -> None:
        """A dismissed failed row reads failed; the shared submit cycle resets and rewrites its job."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        phonon = _bind_phonon(service, document, definition, key, status="failed")
        phonon.dismissed_at = datetime.now(timezone.utc)
        reset: list[list[Job]] = []

        start_again = start_again_by_reset(service)

        def _reset(jobs, **_where):
            reset.append(list(jobs))
            return start_again(jobs)

        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
            prepare_jobs_for_resubmission=_reset,
        )

        assert controller.build_states()[key].status == "failed"
        controller.submit([key], target="local")

        assert reset == [[phonon]]
        assert local.calls[0][0] == [phonon]
        assert phonon.status == JobStatus.DEFINED
        assert (output_root / "quantum_siteA" / "quantum_siteA.param").is_file()

    def test_quantum_controller_configure_request_opens_editable_ready_rows(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        controller = _quantum_document_controller(service, document, output_root)

        request = controller.configure_request([*candidates, "not-a-source"])

        assert request is not None
        assert request.keys == tuple(candidates)
        assert request.title == "Configure quantum corrections parameters"
        assert request.read_only is False
        assert request.locked_reason == ""
        assert request.num_farms == 1
        assert request.species_options == ("Si", "H:mu")
        assert (
            "Included sources: 'siteA' (positive muon), 'siteB' (positive muon)"
            in request.intro_text
        )
        assert "Displacements required for the phonon run: 6" in request.intro_text
        assert "stage" not in request.intro_text.lower()
        # No row carries a phonon method: every row runs finite displacement.
        assert all("phonon_method" not in values for values in request.row_values)
        assert controller.configure_request(["not-a-source"]) is None
        assert (
            QuantumCorrectionsController(
                make_context(document=None), _stub_quantum_deps(), _FakeQuantumView()
            ).configure_request(list(candidates))
            is None
        )

    def test_quantum_controller_configure_request_edits_a_defined_job(self, tmp_path: Path) -> None:
        """A job still defined is rewritten on submit, so its row stays editable."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        _bind_phonon(service, document, definition, key)
        controller = _quantum_document_controller(service, document, output_root)

        request = controller.configure_request([key])

        assert request is not None
        assert request.read_only is False
        assert request.title == "Configure quantum corrections parameters"
        assert request.locked_reason == ""

    @pytest.mark.parametrize("status", ["failed", "stopped", "cancelled"])
    @pytest.mark.parametrize("dismissed", [False, True])
    def test_quantum_controller_farm_count_edit_on_an_ended_row_takes_effect_on_the_rerun(
        self, tmp_path: Path, status: str, dismissed: bool
    ) -> None:
        """An ended row is editable, and the next run rebuilds its inputs from the edit.

        Every run of an ended row, from the row or from the dashboard's Resubmit,
        goes through the shared submit cycle, which rewrites the job's ``.param``
        from the row. So a changed farm count reaches ``NUM_FARMS`` and the farm
        count the runners read the output under, and the two never disagree.
        """

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        phonon = _bind_phonon(service, document, definition, key, status=status)
        if dismissed:
            phonon.dismissed_at = datetime.now(timezone.utc)

        _reset = start_again_by_reset(service)

        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
            prepare_jobs_for_resubmission=_reset,
        )

        request = controller.configure_request([key])

        assert request is not None
        assert request.read_only is False
        assert request.locked_reason == ""
        assert request.title == "Configure quantum corrections parameters"

        controller.apply_configuration(request.keys, configure_result(), {"num_farms": 3})
        controller.submit([key], target="local")

        assert local.calls[0][0] == [phonon]
        assert workflow_row_configuration(definition, key)[2] == {"num_farms": 3}
        param = (output_root / "quantum_siteA" / "quantum_siteA.param").read_text(encoding="utf-8")
        assert "NUM_FARMS : 3" in param

    def test_quantum_controller_configure_opens_editable_on_a_completed_row(
        self, tmp_path: Path
    ) -> None:
        """A completed row can be configured again, from its current parameters."""

        _service, _document, _definition, keys, controller, _jobs, _results, _root = (
            _completed_rows(tmp_path)
        )

        request = controller.configure_request([keys[0]])

        assert request is not None
        assert request.read_only is False
        assert request.locked_reason == ""
        assert request.title == "Configure quantum corrections parameters"
        assert controller.build_states()[keys[0]].status == "completed"


class _AcceptingConfigDialog:
    """A Configure dialog accepted with its seed values, ``changes`` applied on top."""

    def __init__(self, changes: dict[str, object], advanced: tuple[str, ...] | None, **kwargs):
        self._values = {**kwargs["values"], **changes}
        self._advanced = kwargs["advanced_names"] if advanced is None else advanced
        self._num_farms = kwargs["num_farms"]

    def setWindowTitle(self, _title: str) -> None:  # noqa: N802 - Qt API naming.
        pass

    def exec(self):
        from PySide6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted

    def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
        pass

    def collect_values(self) -> dict[str, object]:
        return dict(self._values)

    def advanced_names(self) -> tuple[str, ...]:
        return tuple(self._advanced)

    def untouched_mixed_names(self) -> set[str]:
        return set()

    def num_farms(self) -> int:
        return self._num_farms

    def num_farms_edited(self) -> bool:
        return False


_LOOSER_TOLERANCE = {"elec_energy_tol": ValueWithUnit(1e-8, "eV")}


@pytest.fixture
def configure_with(monkeypatch: pytest.MonkeyPatch):
    """Make ``configure_sources`` accept its dialog with the given changes."""

    import mufinder.app.workflow_controllers.quantum_corrections as module

    def accept(changes: dict[str, object], *, advanced: tuple[str, ...] | None = None) -> None:
        monkeypatch.setattr(
            module,
            "QuantumCorrectionsConfigDialog",
            lambda **kwargs: _AcceptingConfigDialog(changes, advanced, **kwargs),
        )

    return accept


@pytest.fixture
def replace_questions(monkeypatch: pytest.MonkeyPatch):
    """Record each replace-result question and answer it with ``answer[0]``."""

    from mufinder.app import workflow_table_utils

    asked: list[dict[str, object]] = []
    answer = [True]

    def _confirm(_parent, title, text, detail="", accept_label="Remove", reject_label="Cancel"):
        asked.append(
            {
                "title": title,
                "text": text,
                "detail": detail,
                "accept": accept_label,
                "reject": reject_label,
            }
        )
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    return asked, answer


def _job_files(job_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(job_dir.iterdir())}


def _store_old_phonon_methods(definition, by_label: dict[str, str]) -> list[str]:
    """Store the DFPT / linear-response rows an older MuFinder version configured.

    ``siteA`` keeps the dialog's ``phonon_method`` row value and ``siteB`` the
    lower-case name older row extras held; both carry the retired
    ``pseudopotential_family`` extra.
    """

    store_workflow_row_configuration(
        definition,
        by_label["siteA"],
        {"parameter_values": {"phonon_method": "DFPT"}, "pseudopotential_family": "ultrasoft"},
    )
    store_workflow_row_configuration(
        definition,
        by_label["siteB"],
        {"phonon_method": "linear_response", "pseudopotential_family": "norm_conserving"},
    )
    return [by_label["siteA"], by_label["siteB"]]


# --- The principal ZPEs in the analysis window --------------------------------------


def _site_a_with_toy_phonons(
    service: ProjectService, tmp_path: Path, muon_block_cm2, *, recorded_run: str | None = None
):
    """siteA with a completed phonon job whose muon block is ``muon_block_cm2``, on its own cell."""

    document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
    key, candidate = next(iter(candidates.items()))
    job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
    if recorded_run is not None:
        definition.parameters["phonon_source_run_ids_by_label"][key] = recorded_run
    structure = candidate.structure
    calculation = phonon_calculation_from_dynamical_matrix(
        uncoupled_muon_dynamical_matrix(np.asarray(muon_block_cm2), (300.0,), muon_atom=1),
        lattice_vectors=structure.lattice_vectors,
        species=structure.species,
        fractional_positions=structure.fractional_positions,
        masses_amu=(28.0855, MUON_MASS_AMU),
    )
    phonon_path = output_root / "siteA.phonon"
    phonon_path.parent.mkdir(parents=True, exist_ok=True)
    phonon_path.write_text(phonon_calculation_text(calculation), encoding="utf-8")
    result = _store_phonon_result(
        document, job, {"phonon_file": str(phonon_path), "muon_zpe_total_eV": 0.5}
    )
    return document, output_root, result


def _open_analysis_by_clicking(qapp, service, document, output_root):
    """Select the row with a result on the real page and click ``Open Analysis``."""

    view = QuantumCorrectionsWidget()
    controller = QuantumCorrectionsController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _definition: output_root,
        ),
        _stub_quantum_deps(),
        view,
    )
    view.analysis_requested.connect(controller.open_analysis)
    view.resize(1100, 500)
    view.show()
    controller.refresh_view()
    qapp.processEvents()
    table = view._sources_table
    row = next(index for index, source in enumerate(view._source_rows) if source.result_id)
    QTest.mouseClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=table.visualItemRect(table.item(row, 0)).center(),
    )
    QTest.mouseClick(view._open_analysis_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    dialog = next(iter(controller._analysis_dialogs.values()))
    return view, dialog


class TestQuantumCorrectionsEditingLegacyAndAnalysis:
    def test_accepting_a_completed_row_unchanged_asks_nothing_and_changes_nothing(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, _document, definition, keys, controller, _jobs, results, root = _completed_rows(
            tmp_path
        )
        asked, _answer = replace_questions
        files = _job_files(root / "quantum_siteA")
        configure_with({})

        controller.configure_sources([keys[0]])

        assert asked == []
        assert workflow_row_configuration(definition, keys[0]) == ({}, (), {})
        assert controller.build_states()[keys[0]].status == "completed"
        assert results[0].id in _document.results
        assert _job_files(root / "quantum_siteA") == files

    def test_changing_a_completed_row_asks_first_and_cancel_keeps_everything(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, document, definition, keys, controller, _jobs, results, root = _completed_rows(
            tmp_path
        )
        asked, answer = replace_questions
        answer[0] = False
        files = _job_files(root / "quantum_siteA")
        configure_with(_LOOSER_TOLERANCE)

        controller.configure_sources([keys[0]])

        assert asked == [
            {
                "title": "Change parameters",
                "text": "Change the parameters of 'siteA, positive muon'? Running the row again "
                "replaces its phonon result.",
                "detail": "Running again deletes the phonon result, its ZPE and what the page "
                "derives from it (Δ(E + ZPE) and the ranking), and clears the job's folder. Until "
                "that run's submission is accepted, the row keeps its current result, and setting "
                "the parameters back keeps it for good.",
                "accept": "Change parameters",
                "reject": "Cancel",
            }
        ]
        assert workflow_row_configuration(definition, keys[0]) == ({}, (), {})
        assert controller.build_states()[keys[0]].status == "completed"
        assert results[0].id in document.results
        assert _job_files(root / "quantum_siteA") == files

    def test_a_confirmed_change_keeps_the_result_until_the_row_runs_again(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, document, definition, keys, controller, _jobs, results, root = _completed_rows(
            tmp_path
        )
        asked, _answer = replace_questions
        files = _job_files(root / "quantum_siteA")
        configure_with(_LOOSER_TOLERANCE)

        controller.configure_sources([keys[0]])

        assert len(asked) == 1
        assert controller.build_states()[keys[0]].status == "edited"
        row = next(row for row in controller._view.sources[-1] if row.key == keys[0])
        assert (row.status, row.result_id, row.zpe) == ("edited", str(results[0].id), "0.250")
        assert row.notes[-1] == (
            "Parameters changed since this result; running the row again replaces it."
        )
        # The Configure dialog shows the new parameters, editable.
        request = controller.configure_request([keys[0]])
        assert request.read_only is False
        assert request.row_values[0]["elec_energy_tol"] == ValueWithUnit(1e-8, "eV")
        assert results[0].id in document.results
        assert _job_files(root / "quantum_siteA") == files

        # Changing an edited row again asks nothing more.
        configure_with({"elec_energy_tol": ValueWithUnit(1e-7, "eV")})
        controller.configure_sources([keys[0]])
        assert len(asked) == 1
        assert controller.build_states()[keys[0]].status == "edited"

    def test_setting_the_parameters_back_makes_the_row_completed_again(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, _document, _definition, keys, controller, _jobs, _results, _root = (
            _completed_rows(tmp_path)
        )
        asked, _answer = replace_questions
        configure_with(_LOOSER_TOLERANCE)
        controller.configure_sources([keys[0]])
        assert controller.build_states()[keys[0]].status == "edited"

        configure_with({"elec_energy_tol": ValueWithUnit(1e-9, "eV")})
        controller.configure_sources([keys[0]])

        assert len(asked) == 1
        assert controller.build_states()[keys[0]].status == "completed"

    def test_a_selection_of_completed_and_ready_rows_asks_once_naming_the_count(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, _document, definition, keys, controller, _jobs, _results, _root = _completed_rows(
            tmp_path, completed=2
        )
        asked, _answer = replace_questions
        configure_with(_LOOSER_TOLERANCE)

        controller.configure_sources(keys)

        assert [question["text"] for question in asked] == [
            "Change the parameters of 2 completed sites? Running the rows again replaces their "
            "phonon results."
        ]
        assert {controller.build_states()[key].status for key in keys} == {"edited"}

        # One completed row beside one never run: the question names the completed one only.
        _s, _d, _def, keys, controller, _j, _r, _root = _completed_rows(tmp_path / "mixed")
        asked.clear()
        controller.configure_sources(keys)
        assert [question["text"] for question in asked] == [
            "Change the parameters of 'siteA, positive muon'? Running the row again replaces "
            "its phonon result."
        ]
        states = controller.build_states()
        assert (states[keys[0]].status, states[keys[1]].status) == ("edited", "ready")

    def test_a_farm_count_alone_does_not_replace_a_result(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        """MuFinder stores a farm-count edit without asking to replace the saved result."""

        _service, _document, definition, keys, controller, _jobs, _results, _root = _completed_rows(
            tmp_path
        )
        asked, _answer = replace_questions
        configure_with({})

        controller.apply_configuration([keys[0]], configure_result(), {"num_farms": 3})

        assert (
            controller.rows_whose_result_a_change_replaces(
                [keys[0]], configure_result(), {"num_farms": 4}
            )
            == []
        )
        assert asked == []
        assert workflow_row_configuration(definition, keys[0])[2] == {"num_farms": 3}
        assert controller.build_states()[keys[0]].status == "completed"

    def test_adding_or_removing_an_advanced_parameter_edits_a_completed_row(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        _service, _document, definition, keys, controller, jobs, _results, root = _completed_rows(
            tmp_path
        )
        asked, _answer = replace_questions
        configure_with({"max_scf_cycles": 200}, advanced=("max_scf_cycles",))
        controller.configure_sources([keys[0]])
        assert len(asked) == 1
        assert controller.build_states()[keys[0]].status == "edited"

        # A run that had the parameter, which the row then drops, is edited too.
        (job,) = jobs
        param = root / "quantum_siteA" / "quantum_siteA.param"
        param.write_text(
            param.read_text(encoding="utf-8") + "MAX_SCF_CYCLES : 200\n", encoding="utf-8"
        )
        store_workflow_row_configuration(
            definition,
            keys[0],
            {"parameter_values": {"max_scf_cycles": 200}, "added_advanced": ["max_scf_cycles"]},
        )
        assert controller.build_states()[keys[0]].status == "completed"
        configure_with({}, advanced=())
        removed = controller.rows_whose_result_a_change_replaces(
            [keys[0]], configure_result({"elec_energy_tol": ValueWithUnit(1e-9, "eV")}), {}
        )
        assert removed == [keys[0]]
        assert job.status == JobStatus.COMPLETED

    def test_a_changed_default_or_missing_source_files_never_edit_a_row(
        self, tmp_path: Path
    ) -> None:
        """Only what the row stores counts: what it inherits or defaults to is left out."""

        _service, _document, definition, keys, controller, _jobs, _results, root = _completed_rows(
            tmp_path
        )
        param = root / "quantum_siteA" / "quantum_siteA.param"
        # The run was written with an older default and a setting inherited from a
        # source relaxation whose files have gone since.
        text = param.read_text(encoding="utf-8")
        param.write_text(text.replace("1e-09", "1e-08") + "XC_FUNCTIONAL : PBE\n", encoding="utf-8")

        assert controller.build_states()[keys[0]].status == "completed"
        # The row stores only a farm count, which is not a parameter.
        store_workflow_row_configuration(definition, keys[0], {"num_farms": 2})
        assert controller.build_states()[keys[0]].status == "completed"
        # A row an older version configured for DFPT, whose job ran it, is not edited either:
        # the workflow fixes the method.
        param.write_text(
            param.read_text(encoding="utf-8").replace("FINITEDISPLACEMENT", "DFPT"),
            encoding="utf-8",
        )
        store_workflow_row_configuration(
            definition, keys[0], {"parameter_values": {"phonon_method": "DFPT"}}
        )
        assert controller.build_states()[keys[0]].status == "completed"

    def test_a_keyword_an_older_version_wrote_by_itself_does_not_edit_a_row(
        self, tmp_path: Path
    ) -> None:
        """A keyword the run had that the Configure dialog does not offer was not the user's."""

        _service, _document, definition, keys, controller, _jobs, _results, root = _completed_rows(
            tmp_path
        )
        param = root / "quantum_siteA" / "quantum_siteA.param"
        param.write_text(param.read_text(encoding="utf-8") + "TASK_LEGACY_MARKER : 1\n")
        store_workflow_row_configuration(
            definition, keys[0], {"parameter_values": {"elec_energy_tol": "1e-09 eV"}}
        )

        assert controller.build_states()[keys[0]].status == "completed"

    def test_a_completed_row_whose_settings_do_not_build_stays_editable(
        self, tmp_path: Path
    ) -> None:
        """Settings that cannot be written are left for the user to correct."""

        _service, _document, definition, keys, controller, _jobs, _results, _root = _completed_rows(
            tmp_path
        )
        store_workflow_row_configuration(
            definition, keys[0], {"parameter_values": {"kpoint_mp_grid": "not a grid"}}
        )

        assert controller.row_inputs(definition, keys[0]) is None
        assert controller.build_states()[keys[0]].status == "completed"
        request = controller.configure_request([keys[0]])
        assert (request.read_only, request.locked_reason) == (False, "")

    def test_a_completed_row_whose_inputs_are_missing_opens_read_only(self, tmp_path: Path) -> None:
        _service, _document, _definition, keys, controller, _jobs, _results, root = _completed_rows(
            tmp_path
        )
        (root / "quantum_siteA" / "quantum_siteA.param").unlink()

        request = controller.configure_request([keys[0]])

        assert request.read_only is True
        assert request.locked_reason == (
            "The input files of a selected row's completed phonon job are missing, so its "
            "parameters cannot be compared with its result and stay as they are."
        )
        assert controller.build_states()[keys[0]].status == "completed"

    def test_an_edited_row_survives_a_save_and_reopen(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        service, document, _definition, keys, controller, _jobs, results, root = _completed_rows(
            tmp_path
        )
        configure_with(_LOOSER_TOLERANCE)
        controller.configure_sources([keys[0]])
        service.save_project(document)

        loaded = service.load_project(document.project_root)
        reopened = _quantum_document_controller(
            service,
            loaded,
            root,
            job_output_directory=_resolve_quantum_directory(loaded),
            job_seed_name=lambda job: _resolve_quantum_directory(loaded)(job).name,
        )

        assert reopened.build_states()[keys[0]].status == "edited"
        assert results[0].id in loaded.results
        reopened.refresh_view()
        row = next(row for row in reopened._view.sources[-1] if row.key == keys[0])
        assert (row.status, row.zpe) == ("edited", "0.250")

    def test_running_an_edited_row_starts_its_completed_job_again(
        self, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        """The edited row's completed job goes to the run-again plan; a cancel changes nothing."""

        asked_plans: list[list[Job]] = []
        local = RecordingBackend()

        def _cancel(jobs, **_where):
            asked_plans.append(list(jobs))
            return None

        _service, document, _definition, keys, controller, jobs, results, root = _completed_rows(
            tmp_path, completed=2, local_backend=local, prepare_jobs_for_resubmission=_cancel
        )
        configure_with(_LOOSER_TOLERANCE)
        controller.configure_sources([keys[0]])

        # Run All: only the edited row's job runs again; the other completed row is left out.
        controller.submit(keys, target="local")

        assert asked_plans == [[jobs[0]]]
        assert local.calls == []
        assert jobs[0].status == JobStatus.COMPLETED
        assert results[0].id in document.results

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            ("running", "phonon job is running; cancel it to edit them."),
            ("queued", "phonon job is queued; cancel it to edit them."),
        ],
    )
    def test_quantum_controller_read_only_configure_gives_one_reason(
        self, tmp_path: Path, status: JobStatus, expected: str
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        _bind_phonon(service, document, definition, first, status=status)
        controller = _quantum_document_controller(service, document, output_root)

        # One locked row makes the whole selection read-only.
        request = controller.configure_request([second, first])

        assert request is not None
        assert request.read_only is True
        assert request.title == "Inspect quantum corrections parameters"
        assert expected in request.locked_reason
        assert "\n" not in request.locked_reason
        assert request.intro_text.endswith(request.locked_reason)

    def test_quantum_controller_parameter_surface_offers_no_phonon_method(self) -> None:
        """``PHONON_METHOD`` and ``NUM_FARMS`` are neither rows nor under ``Add Parameter``."""

        names = [spec.name for spec in QuantumCorrectionsController.parameter_specs()]

        assert "phonon_method" not in names
        assert "num_farms" not in names
        assert "task" not in names

    def test_quantum_controller_resubmits_an_old_dfpt_row_as_finite_displacement_with_a_notice(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        by_label = {candidate.site.label: key for key, candidate in candidates.items()}
        keys = _store_old_phonon_methods(definition, by_label)
        infos: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=local, infos=infos
        )

        # The old rows load: their Configure dialog shows no phonon method.
        request = controller.configure_request(keys)
        assert request is not None
        assert all("phonon_method" not in values for values in request.row_values)

        controller.submit(keys, target="local")

        ((title, message),) = infos
        assert title == "Phonon method changed"
        assert "\n" not in message
        assert "siteA (DFPT)" in message
        assert "siteB (LINEARRESPONSE)" in message
        assert "FINITEDISPLACEMENT" in message
        assert len(local.calls) == 1
        for seed in ("quantum_siteA", "quantum_siteB"):
            param_text = (output_root / seed / f"{seed}.param").read_text(encoding="utf-8")
            assert "PHONON_METHOD : FINITEDISPLACEMENT" in param_text
            assert "DFPT" not in param_text
            assert "LINEARRESPONSE" not in param_text

    @pytest.mark.parametrize(
        ("written_method", "notice"),
        [("FINITEDISPLACEMENT", False), ("DFPT", True), (None, True)],
        ids=["written-finite-displacement", "written-dfpt", "no-param-file"],
    )
    def test_quantum_controller_announces_an_existing_job_unless_it_is_finite_displacement(
        self, long_tmp_path: Path, written_method: str | None, notice: bool
    ) -> None:
        """A defined job an older version wrote as DFPT is announced before it is rewritten;
        one already written as finite displacement (a reset row) is not announced again."""

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(
            service, long_tmp_path
        )
        by_label = {candidate.site.label: key for key, candidate in candidates.items()}
        keys = _store_old_phonon_methods(definition, by_label)
        phonon = _bind_phonon(service, document, definition, keys[0], status=JobStatus.DEFINED)
        job_dir = output_root / phonon.label
        if written_method is not None:
            job_dir.mkdir(parents=True)
            (job_dir / f"{phonon.label}.param").write_text(
                f"TASK : PHONON\nPHONON_METHOD : {written_method}\n", encoding="utf-8"
            )
        infos: list[tuple[str, str]] = []
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            infos=infos,
            job_output_directory=lambda job: job_dir if job.id == phonon.id else None,
        )

        assert controller.pre_submit_check(keys) is True

        ((_title, message),) = infos
        assert "siteB (LINEARRESPONSE)" in message
        assert ("siteA (DFPT)" in message) is notice

    def test_quantum_controller_reads_an_old_definition_level_method(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        definition.parameters["configuration"] = {
            "method": "dfpt",
            "pseudopotential_family": "unknown",
        }
        store_workflow_row_configuration(
            definition, second, {"parameter_values": {"phonon_method": "FINITEDISPLACEMENT"}}
        )
        controller = _quantum_document_controller(service, document, output_root)

        # The row's own value wins over the definition's.
        assert controller.legacy_phonon_method(definition, first) == "DFPT"
        assert controller.legacy_phonon_method(definition, second) is None
        assert controller.legacy_phonon_method(None, first) is None

    def test_quantum_controller_submits_without_a_notice_when_no_old_method_is_stored(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        infos: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=local, infos=infos
        )

        controller.submit(list(candidates), target="local")

        assert infos == []
        assert len(local.calls) == 1

    def test_quantum_controller_keeps_a_completed_dfpt_rows_result(self, tmp_path: Path) -> None:
        """A row an older version ran with DFPT keeps its job and result, and no notice."""

        from mufinder.domain.models import Result

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        by_label = {candidate.site.label: key for key, candidate in candidates.items()}
        keys = _store_old_phonon_methods(definition, by_label)
        phonon = _bind_phonon(service, document, definition, keys[0], status=JobStatus.COMPLETED)
        run = CalculationRun(job_id=phonon.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        result = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            calculation_run_id=run.id,
            data={"phonon_method": "dfpt", "muon_zpe_total_eV": 0.42},
        )
        document.results[result.id] = result
        infos: list[tuple[str, str]] = []
        controller = _quantum_document_controller(service, document, output_root, infos=infos)
        view = controller._view

        controller.refresh_view()

        result_row = next(row for row in view.sources[-1] if row.key == keys[0])
        assert result_row.result_id == str(result.id)
        assert result_row.status == "completed"
        assert controller.build_states()[keys[0]].status == "completed"
        assert controller.phonon_result(str(result.id)) is result
        # Only the not-yet-run row is submittable, and only it gets the notice.
        assert controller.pre_submit_check(keys) is True
        ((_title, message),) = infos
        assert "siteB (LINEARRESPONSE)" in message
        assert "siteA" not in message

    # --- projects that ran the legacy singlepoint job first ----------------------

    def test_quantum_controller_keeps_a_completed_legacy_pairs_phonon_result(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        _bind_legacy_singlepoint(service, document, definition, key)
        phonon = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        run = CalculationRun(job_id=phonon.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        result = Result(
            result_type=QUANTUM_PHONON_CALC_TYPE,
            calculation_run_id=run.id,
            data={"muon_zpe_total_eV": 0.3},
        )
        document.results[result.id] = result
        view = _FakeQuantumView()
        context = make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _d: output_root,
        )
        controller = QuantumCorrectionsController(context, _stub_quantum_deps(), view)

        assert controller.build_states()[key].status == "completed"
        assert controller.jobs_for_keys([key]) == [phonon]
        assert controller.materialize([key]) == []
        controller.refresh_view()
        assert [row.result_id for row in view.sources[-1] if row.key == key] == [str(result.id)]
        assert controller.phonon_result(str(result.id)) is result

    @pytest.mark.parametrize("legacy_status", [JobStatus.COMPLETED, "failed"])
    def test_quantum_controller_singlepoint_only_row_is_ready_with_a_fresh_directory(
        self, tmp_path: Path, legacy_status: JobStatus
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        singlepoint = _bind_legacy_singlepoint(
            service, document, definition, key, status=legacy_status
        )
        definition.parameters["job_seed_names_by_label"][key] = "quantum_siteA"
        legacy_dir = _write_legacy_seed_directory(output_root, "quantum_siteA")
        controller = _quantum_document_controller(service, document, output_root)

        assert controller.build_states()[key].status == "ready"
        assert controller.jobs_for_keys([key]) == []

        (job,) = controller.materialize([key])

        assert job.calc_type == QUANTUM_PHONON_CALC_TYPE
        assert definition.parameters["job_seed_names_by_label"][key] == "quantum_siteA_phonon"
        assert definition.parameters["singlepoint_seed_names_by_label"] == {key: "quantum_siteA"}
        assert (output_root / "quantum_siteA_phonon" / "quantum_siteA_phonon.param").is_file()
        assert not (output_root / "quantum_siteA_phonon" / "quantum_siteA_phonon.check").exists()
        # The legacy singlepoint keeps its directory and its record.
        assert (legacy_dir / "quantum_siteA.check").read_bytes() == b"legacy checkpoint"
        assert document.jobs[singlepoint.id] is singlepoint
        assert (
            job_output_directory(
                document,
                singlepoint,
                quantum_seed_name=lambda definition, row: quantum_seed_name_for_key(
                    document, definition, row
                ),
            )
            == output_root / "quantum_siteA"
        )
        assert (
            job_output_directory(
                document,
                job,
                quantum_seed_name=lambda definition, row: quantum_seed_name_for_key(
                    document, definition, row
                ),
            )
            == output_root / "quantum_siteA_phonon"
        )

    def test_quantum_controller_fresh_seed_skips_names_already_taken(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        definition.parameters["job_seed_names_by_label"].update(
            {first: "quantum_siteA", second: "quantum_siteA_phonon"}
        )
        _write_legacy_seed_directory(output_root, "quantum_siteA")
        (output_root / "quantum_siteA_phonon_2").mkdir()
        controller = _quantum_document_controller(service, document, output_root)

        controller.materialize([first])

        assert definition.parameters["job_seed_names_by_label"][first] == "quantum_siteA_phonon_3"
        # No legacy singlepoint is bound, so none is recorded.
        assert "singlepoint_seed_names_by_label" not in definition.parameters

    @pytest.mark.parametrize("status", ["submitting", "queued", "running", "retrieving"])
    def test_quantum_controller_refuses_a_row_whose_legacy_singlepoint_is_active(
        self, tmp_path: Path, status: JobStatus
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        singlepoint = _bind_legacy_singlepoint(service, document, definition, key, status=status)
        infos: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=local, infos=infos
        )

        # The row shows the singlepoint, so it can be cancelled from the table.
        assert controller.build_states()[key].status == status
        assert controller.jobs_for_keys([key]) == [singlepoint]
        request = controller.configure_request([key])
        assert request is not None and request.read_only is True
        assert "older MuFinder version" in request.locked_reason

        controller.submit([key], target="local")

        assert local.calls == []
        ((title, message),) = infos
        assert title == "Singlepoint still in progress"
        assert f"siteA ({status})" in message
        assert "phonon_job_ids_by_label" in definition.parameters
        assert definition.parameters["phonon_job_ids_by_label"] == {}

    def test_quantum_controller_directory_companions_name_the_legacy_singlepoint(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        definition.parameters["job_seed_names_by_label"].update(
            {first: "quantum_siteA", second: "quantum_siteB"}
        )
        singlepoint = _bind_legacy_singlepoint(service, document, definition, first)
        phonon = _bind_phonon(service, document, definition, first, status="failed")
        lone_phonon = _bind_phonon(service, document, definition, second, status="failed")

        def resolve(job: Job) -> Path | None:
            return job_output_directory(
                document,
                job,
                quantum_seed_name=lambda definition, row: quantum_seed_name_for_key(
                    document, definition, row
                ),
            )

        controller = _quantum_document_controller(
            service, document, output_root, job_output_directory=resolve
        )

        assert controller.definition_and_key_for_job(phonon) == (definition, first)
        assert controller.directory_companions(phonon) == [singlepoint]
        assert controller.directory_companions(singlepoint) == []
        assert controller.directory_companions(lone_phonon) == []
        singlepoint.status = JobStatus.ACTIVE
        singlepoint.activity = JobActivity.RUNNING
        assert controller.directory_companions(phonon) == []
        singlepoint.status = JobStatus.COMPLETED
        # Once the singlepoint records its own seed, it no longer shares the directory.
        definition.parameters["singlepoint_seed_names_by_label"] = {first: "quantum_siteA_legacy"}
        assert controller.directory_companions(phonon) == []

    def test_quantum_controller_apply_configuration_stores_every_row(self, tmp_path: Path) -> None:
        import dataclasses

        from mufinder.app.workflow_config_codecs import workflow_row_configuration

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        first, second = list(candidates)
        store_workflow_row_configuration(
            definition, first, {"parameter_values": {"max_scf_cycles": 80}}
        )
        persisted: list[str] = []
        view = _FakeQuantumView()
        context = make_context(document=document, project_service=service)
        controller = QuantumCorrectionsController(
            dataclasses.replace(
                context,
                persist_ui_state=lambda **kwargs: persisted.append(kwargs["failure_message"]),
            ),
            _stub_quantum_deps(),
            view,
        )

        controller.apply_configuration(
            [first, second],
            configure_result(
                {"task": "PHONON", "xc_functional": "PBE"}, untouched={"max_scf_cycles"}
            ),
            {"num_farms": 2},
        )

        first_params, _advanced, first_extras = workflow_row_configuration(definition, first)
        second_params, _advanced, second_extras = workflow_row_configuration(definition, second)
        assert first_params == {"xc_functional": "PBE", "max_scf_cycles": 80}
        assert second_params == {"xc_functional": "PBE"}
        assert first_extras == second_extras == {"num_farms": 2}
        assert definition.parameters["configuration"][
            "sources"
        ]  # the definition now records its sources
        assert persisted == ["Quantum Corrections configuration was updated, but autosave failed."]
        assert view.sources  # refreshed

    def test_quantum_controller_resolves_the_phonon_analysis_input(self, tmp_path: Path) -> None:
        from mufinder.domain.models import Result

        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        job = _quantum_job(service, document, "quantum_phonon_siteA", QUANTUM_PHONON_CALC_TYPE)
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        result = Result(calculation_run_id=run.id, result_type=QUANTUM_PHONON_CALC_TYPE, data={})
        document.results[result.id] = result
        controller = QuantumCorrectionsController(
            make_context(document=document, project_service=service),
            _stub_quantum_deps(),
            _FakeQuantumView(),
        )

        assert controller.phonon_result("not-a-uuid") is None
        assert controller.phonon_result(str(uuid4())) is None
        assert controller.phonon_result(str(result.id)) is result
        with pytest.raises(ValueError, match="does not reference a phonon file"):
            controller.phonon_analysis_input(result)
        result.data["phonon_file"] = "files/site.phonon"
        with pytest.raises(ValueError, match="Could not find phonon file"):
            controller.phonon_analysis_input(result)
        phonon_path = document.project_root / "files" / "site.phonon"
        phonon_path.parent.mkdir(parents=True, exist_ok=True)
        phonon_path.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        assert controller.phonon_analysis_input(result) == (phonon_path, "quantum_phonon_siteA")

    def test_quantum_controller_names_the_analysis_window_after_the_site_and_charge_state(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        phonon_path = output_root / "site.phonon"
        phonon_path.parent.mkdir(parents=True, exist_ok=True)
        phonon_path.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        result = _store_phonon_result(document, job, {"phonon_file": str(phonon_path)})
        controller = _quantum_document_controller(service, document, output_root)

        assert controller.phonon_analysis_input(result) == (phonon_path, "siteA, positive muon")

    @pytest.mark.parametrize(
        ("extras", "expected"),
        [
            ({}, {"a": 4, "b": 1}),
            ({"num_farms": 1}, {"a": 1, "b": 1}),
            ({"num_farms": 2}, {"a": 2, "b": 2}),
        ],
        ids=["left-alone", "set-to-one", "set-to-two"],
    )
    def test_quantum_controller_configure_keeps_differing_farm_counts_unless_changed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extras: dict,
        expected: dict[str, int],
    ) -> None:
        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_controllers import quantum_corrections as module

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        store_workflow_row_configuration(definition, key_a, {"num_farms": 4})
        store_workflow_row_configuration(definition, key_b, {"num_farms": 1})
        monkeypatch.setattr(
            module,
            "run_source_configure_dialog",
            lambda _build, _request, **_kwargs: replace(configure_result(), extras=extras),
        )
        persisted: list[str] = []
        controller = _quantum_document_controller(
            service, document, output_root, persisted=persisted
        )

        controller.configure_sources([key_a, key_b])

        assert len(persisted) == 1

        farms = {
            name: workflow_row_configuration(definition, key)[2]["num_farms"]
            for name, key in (("a", key_a), ("b", key_b))
        }
        assert farms == expected

    def test_quantum_controller_says_why_an_analysis_cannot_open(
        self, qapp, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        phonon_path = output_root / "broken.phonon"
        phonon_path.parent.mkdir(parents=True, exist_ok=True)
        phonon_path.write_text("not a phonon file", encoding="utf-8")
        missing = _store_phonon_result(document, job, {})
        broken = _store_phonon_result(document, job, {"phonon_file": str(phonon_path)})
        infos: list[tuple[str, str]] = []
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            window=SimpleNamespace(show_warning=lambda title, text: infos.append((title, text))),
        )

        controller.open_analysis("not-a-uuid")
        assert infos == []
        controller.open_analysis(str(missing.id))
        controller.open_analysis(str(broken.id))

        assert [title for title, _text in infos] == ["Phonon analysis unavailable"] * 2
        assert "does not reference a phonon file" in infos[0][1]
        assert controller.analysis_dialog(broken.id) is None

    def test_a_moved_projects_analysis_opens_and_a_lost_file_can_be_located(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        relative = "files/quantum_corrections/example/example.phonon"
        phonon_path = document.project_root / relative
        phonon_path.parent.mkdir(parents=True, exist_ok=True)
        phonon_path.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        frequencies = parse_phonon_path(phonon_path).gamma_point().frequencies_cm
        result = _store_phonon_result(
            document,
            job,
            {
                "phonon_file": "C:\\work\\Demo.mufinder\\" + relative.replace("/", "\\"),
                "phonon_mode_eigenvalues_cm": list(frequencies),
            },
        )
        result.output_files = [relative]
        other_run = tmp_path / "other.phonon"
        other_run.write_text(_QUANTUM_PHONON_TEXT.replace("400.0", "401.0"), encoding="utf-8")
        located = output_root / "renamed" / "example.phonon"
        chosen: list[str] = []
        questions: list[str] = []
        warnings: list[str] = []
        persisted: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _parent, _title, text, *_args, **_kwargs: questions.append(text) or "locate",
        )
        parent = QWidget()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            persisted=persisted,
            window=SimpleNamespace(show_warning=lambda _title, text: warnings.append(text)),
            deps=_stub_quantum_deps(get_open_file_name=lambda *_args: (chosen.pop(0), "")),
        )
        monkeypatch.setattr(controller, "dialog_parent", lambda: parent)

        controller.open_analysis(str(result.id))
        assert controller.analysis_dialog(result.id) is not None
        assert (questions, warnings, persisted) == ([], [], [])
        controller.close_dialogs()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        located.parent.mkdir()
        phonon_path.rename(located)
        # Cancelled in the file dialog, then a file of another run: nothing is recorded.
        chosen[:] = ["", str(other_run)]
        controller.open_analysis(str(result.id))
        controller.open_analysis(str(result.id))
        assert all(str(phonon_path) in question for question in questions)
        assert len(questions) == 2
        assert "from another run" in warnings.pop()
        assert result.data["phonon_file"].startswith("C:")
        assert controller.analysis_dialog(result.id) is None

        chosen[:] = [str(located)]
        controller.open_analysis(str(result.id))
        assert result.data["phonon_file"] == "files/quantum_corrections/renamed/example.phonon"
        assert persisted == ["Phonon file was located, but autosave failed."]
        assert controller.analysis_dialog(result.id) is not None
        assert warnings == []
        controller.close_dialogs()

    def test_quantum_controller_validate_artifacts_checks_phonon_jobs_only(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "q.mufinder", "Q")
        controller = QuantumCorrectionsController(
            make_context(document=document), _stub_quantum_deps(), _FakeQuantumView()
        )
        singlepoint = _quantum_job(
            service, document, "quantum_singlepoint_s", QUANTUM_SINGLEPOINT_CALC_TYPE
        )
        phonon = _quantum_job(service, document, "quantum_phonon_s", QUANTUM_PHONON_CALC_TYPE)
        run = CalculationRun(job_id=phonon.id)
        parsed = CastepResult(completed=True, total_energy=-1.0)

        assert (
            controller.validate_artifacts(
                singlepoint, parsed, run, ParsedJobArtifacts(phonon_missing=True)
            )
            is None
        )
        assert (
            controller.validate_artifacts(
                phonon, parsed, run, ParsedJobArtifacts(phonon_missing=True)
            )
            == "Expected CASTEP phonon output was not found: quantum_phonon_s.phonon"
        )
        assert (
            controller.validate_artifacts(
                phonon, parsed, run, ParsedJobArtifacts(phonon_error="no Gamma point")
            )
            == "Failed to parse CASTEP phonon output: no Gamma point"
        )
        assert controller.validate_artifacts(phonon, parsed, run, no_artifacts()) is None

    def test_quantum_controller_fresh_seed_and_legacy_binding_survive_a_reload(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        singlepoint = _bind_legacy_singlepoint(service, document, definition, key)
        definition.parameters["job_seed_names_by_label"][key] = "quantum_siteA"
        _write_legacy_seed_directory(output_root, "quantum_siteA")
        (job,) = _quantum_document_controller(service, document, output_root).materialize([key])
        service.save_project(document)

        loaded = service.load_project(document.project_root)
        controller = _quantum_document_controller(service, loaded, output_root)
        loaded_definition = controller.active_definition()

        assert loaded_definition is not None
        assert controller.phonon_job_for_key(loaded_definition, key).id == job.id
        assert (
            controller.legacy_singlepoint_job_for_key(loaded_definition, key).id == singlepoint.id
        )
        assert (
            loaded_definition.parameters["job_seed_names_by_label"][key] == "quantum_siteA_phonon"
        )
        assert loaded_definition.parameters["singlepoint_seed_names_by_label"] == {
            key: "quantum_siteA"
        }
        assert controller.build_states()[key].status == "ready"

        def seed(owner, row: str) -> str:
            return quantum_seed_name_for_key(loaded, owner, row)

        assert job_output_directory(
            loaded, loaded.jobs[singlepoint.id], quantum_seed_name=seed
        ) == (output_root / "quantum_siteA")

    def test_running_only_unchanged_completed_rows_says_how_to_run_them_again(
        self,
        tmp_path: Path,
    ) -> None:
        infos: list[tuple[str, str]] = []
        local = RecordingBackend()
        _service, _document, _definition, keys, controller, jobs, _results, _root = _completed_rows(
            tmp_path, completed=2, infos=infos, local_backend=local
        )

        controller.submit(keys, target="local")

        assert infos == [
            (
                "Nothing to run",
                "These 2 sites have completed. To run one again, change one of its parameters "
                "with 'Configure…' first; running it then replaces its phonon result.",
            )
        ]
        assert local.calls == []

        # With another reason in the selection (a running row), the shared path answers.
        infos.clear()
        set_job_state(jobs[1], "running")
        controller.submit(keys, target="local")
        assert all(title != "Nothing to run" for title, _text in infos)

    def test_a_completed_row_beside_a_ready_one_runs_the_ready_one_without_the_notice(
        self,
        tmp_path: Path,
    ) -> None:
        infos: list[tuple[str, str]] = []
        local = RecordingBackend()
        _service, _document, _definition, keys, controller, jobs, _results, _root = _completed_rows(
            tmp_path, infos=infos, local_backend=local
        )

        controller.submit(keys, target="local")

        assert infos == []
        ((submitted, _extras),) = local.calls
        # The backend runs the ready row's new job; the completed one is not run again.
        assert [job.status for job in submitted if job is not jobs[0]] == [JobStatus.DEFINED]
        assert jobs[0].status == JobStatus.COMPLETED

    def test_the_analysis_window_gives_the_principal_zpes_in_the_hosts_axes(
        self, qapp, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, _result = _site_a_with_toy_phonons(
            service, tmp_path, np.diag([2000.0, 3000.0, 4000.0]) ** 2
        )

        view, dialog = _open_analysis_by_clicking(qapp, service, document, output_root)

        assert dialog._principal_zpe_label.text() == (
            "Muon ZPE along the principal axes of its well: "
            "124 meV along a · 186 meV along b · 248 meV along c"
        )
        tooltip = dialog._principal_zpe_label.toolTip()
        assert "every other atom held fixed" in tooltip
        assert "host crystal's axes" in tooltip
        assert "barrier" not in dialog._principal_zpe_label.text() + tooltip
        assert "stable" not in dialog._principal_zpe_label.text() + tooltip
        dialog.close()
        view.close()

    def test_an_axis_of_negative_curvature_reads_a_dash_and_why(self, qapp, tmp_path: Path) -> None:
        service = ProjectService()
        document, output_root, _result = _site_a_with_toy_phonons(
            service, tmp_path, np.diag([2000.0**2, 3000.0**2, -(900.0**2)])
        )

        view, dialog = _open_analysis_by_clicking(qapp, service, document, output_root)

        assert dialog._principal_zpe_label.text() == (
            "Muon ZPE along the principal axes of its well: "
            "– along c (curvature not positive) · 124 meV along a · 186 meV along b"
        )
        assert NO_REAL_FREQUENCY_ALONG_AXIS in dialog._principal_zpe_label.toolTip()
        dialog.close()
        view.close()

    def test_equal_principal_zpes_name_a_plane_rather_than_an_axis(
        self, qapp, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, _result = _site_a_with_toy_phonons(
            service, tmp_path, np.diag([2000.0, 2000.0, 4000.0]) ** 2
        )

        view, dialog = _open_analysis_by_clicking(qapp, service, document, output_root)

        assert dialog._principal_zpe_label.text() == (
            "Muon ZPE along the principal axes of its well: "
            "124 meV twice, in the plane normal to c · 248 meV along c"
        )
        dialog.close()
        view.close()

    def test_principal_zpes_from_an_earlier_relaxation_are_marked(
        self, qapp, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, _result = _site_a_with_toy_phonons(
            service, tmp_path, np.diag([2000.0, 3000.0, 4000.0]) ** 2, recorded_run=str(uuid4())
        )

        view, dialog = _open_analysis_by_clicking(qapp, service, document, output_root)

        assert dialog._principal_zpe_label.text().startswith(
            "Muon ZPE along the principal axes of its well (earlier): 124 meV"
        )
        assert "earlier geometry" in dialog._principal_zpe_label.toolTip()
        dialog.close()
        view.close()

    def test_an_edited_rows_window_keeps_its_principal_zpes_until_the_result_goes(
        self, qapp, tmp_path: Path, configure_with, replace_questions
    ) -> None:
        """The line reads the result the window shows; replacing the result closes the window."""

        _service, document, _definition, keys, controller, _jobs, results, _root = _completed_rows(
            tmp_path
        )
        controller.open_analysis(str(results[0].id))
        dialog = controller.analysis_dialog(results[0].id)
        line = dialog.principal_zpe_text()
        assert line.startswith("Muon ZPE along the principal axes of its well: ")

        configure_with(_LOOSER_TOLERANCE)
        controller.configure_sources([keys[0]])
        controller.refresh_view()

        assert controller.build_states()[keys[0]].status == "edited"
        assert controller.analysis_dialog(results[0].id) is dialog
        assert dialog.principal_zpe_text() == line

        # Running the edited row again removes its result: the window closes, raising nothing.
        del document.results[results[0].id]
        controller.refresh_view()

        assert controller.analysis_dialog(results[0].id) is None
        controller.open_analysis(str(results[0].id))
        assert controller.analysis_dialog(results[0].id) is None

    def test_a_window_sorted_on_muon_coupling_closes_cleanly_when_its_result_goes(
        self, qapp, tmp_path: Path
    ) -> None:
        from PySide6.QtWidgets import QTabWidget

        from tests.support.qt import click_header_section

        _service, document, _definition, _keys, controller, _jobs, results, _root = _completed_rows(
            tmp_path
        )
        controller.open_analysis(str(results[0].id))
        dialog = controller.analysis_dialog(results[0].id)
        tabs = dialog.findChild(QTabWidget, "quantumAnalysisTabs")
        tabs.setCurrentIndex(tabs.count() - 1)
        table = dialog._neighbour_table
        click_header_section(table, 3)
        assert table.horizontalHeader().sortIndicatorSection() == 3

        del document.results[results[0].id]
        controller.refresh_view()

        assert controller.analysis_dialog(results[0].id) is None

    def test_quantum_controller_close_analysis_dialogs_closes_tracked_and_parented_windows(
        self, qapp, tmp_path: Path
    ) -> None:
        from PySide6.QtWidgets import QWidget

        from mufinder.app.quantum_analysis_dialog import QuantumPhononAnalysisDialog

        _service, _document, _definition, _keys, controller, _jobs, results, _root = (
            _completed_rows(tmp_path)
        )
        parent_window = QWidget()
        controller._view.window = lambda: parent_window
        controller.open_analysis(str(results[0].id))
        tracked = controller.analysis_dialog(results[0].id)
        assert tracked is not None and tracked.isVisible()

        # Also test a parented QuantumPhononAnalysisDialog not in _analysis_dialogs.
        phonon_path, title = controller.phonon_analysis_input(results[0])
        extra = QuantumPhononAnalysisDialog(
            phonon_path=str(phonon_path),
            site_label=title,
            result_data=results[0].data,
            parent=parent_window,
        )
        extra.show()
        assert extra.isVisible()

        controller.close_analysis_dialogs()

        assert controller.analysis_dialog(results[0].id) is None
        assert not tracked.isVisible()
        assert not extra.isVisible()
        parent_window.close()

    def test_quantum_configure_dialog_names_the_sources_it_opens_for(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        controller = _quantum_document_controller(service, document, output_root)
        first, second = candidates

        one = controller.configure_request([first])
        several = controller.configure_request([first, second])

        assert one is not None and several is not None
        assert one.intro_text.startswith("Included sources: 'siteA' (positive muon)\n")
        assert several.intro_text.startswith(
            "Included sources: 'siteA' (positive muon), 'siteB' (positive muon)\n"
        )
        opened = record_parameter_dialog_intros(monkeypatch)
        controller.run_configure_dialog(several)
        assert several.intro_full_text == several.intro_text
        assert opened[0].accessible_name == several.intro_full_text
        assert opened[0].tooltip == ""

    def test_quantum_configure_spin_polarized_reset_follows_charge_state_default(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, muon_relaxation_calc_type

        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        controller = _quantum_document_controller(service, document, output_root)
        positive_key, muonium_key = candidates
        muonium_candidate = controller.candidate_by_key(muonium_key)
        assert muonium_candidate is not None
        muonium_candidate.job.calc_type = muon_relaxation_calc_type(MUONIUM_CHARGE_STATE)

        pos_request = controller.configure_request([positive_key])
        mu_request = controller.configure_request([muonium_key])
        assert pos_request is not None and mu_request is not None
        assert pos_request.default_overrides == {}
        assert mu_request.default_overrides == {"spin_polarized": True}

        def _reset_and_accept(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor.set_value(False)  # type: ignore[union-attr]
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _reset_and_accept)

        pos_result = controller.run_configure_dialog(pos_request)
        mu_result = controller.run_configure_dialog(mu_request)
        assert pos_result is not None and mu_result is not None
        assert "spin_polarized" not in pos_result.values
        assert mu_result.values["spin_polarized"] is True

    def test_quantum_configure_spin_polarized_reset_prefers_source_param_over_charge_state(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, muon_relaxation_calc_type
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        quantum_resolve = _resolve_quantum_directory(document)
        source_dirs: dict[object, Path] = {}

        def resolve(job: Job) -> Path | None:
            return source_dirs.get(job.id) or quantum_resolve(job)

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=resolve,
            job_seed_name=lambda job: resolve(job).name,
        )
        positive_key, muonium_key = candidates
        positive_candidate = controller.candidate_by_key(positive_key)
        muonium_candidate = controller.candidate_by_key(muonium_key)
        assert positive_candidate is not None and muonium_candidate is not None
        muonium_candidate.job.calc_type = muon_relaxation_calc_type(MUONIUM_CHARGE_STATE)

        # Positive muon source ran spin-polarised; muonium source explicitly ran non-spin-polarised.
        for candidate, spin_text in ((positive_candidate, "TRUE"), (muonium_candidate, "FALSE")):
            source_dir = tmp_path / f"source_{candidate.job.label}"
            source_dir.mkdir(parents=True, exist_ok=True)
            source_dirs[candidate.job.id] = source_dir
            seed = job_seed_name(candidate.job, resolve)
            (source_dir / f"{seed}.param").write_text(
                f"TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : {spin_text}\n",
                encoding="utf-8",
            )

        pos_request = controller.configure_request([positive_key])
        mu_request = controller.configure_request([muonium_key])
        assert pos_request is not None and mu_request is not None
        assert pos_request.default_overrides == {"spin_polarized": True}
        assert mu_request.default_overrides == {"spin_polarized": False}

        def _reset_and_accept(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor.set_value(None)  # type: ignore[union-attr]
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _reset_and_accept)

        pos_result = controller.run_configure_dialog(pos_request)
        mu_result = controller.run_configure_dialog(mu_request)
        assert pos_result is not None and mu_result is not None
        assert pos_result.values["spin_polarized"] is True
        assert mu_result.values["spin_polarized"] is False

    def test_quantum_explicit_unspecified_overrides_source_param_and_marks_completed_row_edited(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch, replace_questions
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        quantum_resolve = _resolve_quantum_directory(document)
        source_dirs: dict[object, Path] = {}

        def resolve(job: Job) -> Path | None:
            return source_dirs.get(job.id) or quantum_resolve(job)

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=resolve,
            job_seed_name=lambda job: resolve(job).name,
        )
        key = next(iter(candidates))
        candidate = controller.candidate_by_key(key)
        assert candidate is not None
        source_dir = tmp_path / f"source_{candidate.job.label}"
        source_dir.mkdir(parents=True, exist_ok=True)
        source_dirs[candidate.job.id] = source_dir
        seed = job_seed_name(candidate.job, resolve)
        (source_dir / f"{seed}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
            encoding="utf-8",
        )

        (job,) = controller.materialize([key])
        _complete_phonon_job(document, job, zpe=0.25)
        initial_inputs = controller.row_inputs(definition, key)
        assert initial_inputs is not None
        assert "SPIN_POLARIZED : TRUE" in initial_inputs.param

        asked, _answer = replace_questions

        # Accepting the dialog unchanged keeps Spin Polarized = True and leaves the row completed.
        monkeypatch.setattr(
            QuantumCorrectionsConfigDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
        )
        controller.configure_sources([key])
        assert asked == []
        assert controller.build_states()[key].status == "completed"
        assert workflow_row_configuration(definition, key)[0] == {}

        # Explicitly choosing Unspecified prompts, stores None, omits SPIN_POLARIZED, and marks edited.
        def _choose_unspecified(dialog: QuantumCorrectionsConfigDialog) -> int:
            editor = dialog._rows["spin_polarized"].editor
            assert editor is not None
            assert editor.value() is True
            editor._combo.setCurrentIndex(0)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _choose_unspecified)
        controller.configure_sources([key])

        assert len(asked) == 1
        assert workflow_row_configuration(definition, key)[0]["spin_polarized"] is None
        reopened = controller.configure_request([key])
        assert reopened is not None
        assert "spin_polarized" not in reopened.row_values[0]

        seen_reopened: list[object] = []

        def _inspect_reopened(dialog: QuantumCorrectionsConfigDialog) -> int:
            editor = dialog._rows["spin_polarized"].editor
            assert editor is not None
            seen_reopened.append(editor.value())
            return QDialog.DialogCode.Rejected

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _inspect_reopened)
        controller.run_configure_dialog(reopened)
        assert seen_reopened == [None]

        updated_inputs = controller.row_inputs(definition, key)
        assert updated_inputs is not None
        assert "SPIN_POLARIZED" not in updated_inputs.param
        assert controller.parameters_changed_since_run(definition, key, job) is True
        assert controller.build_states()[key].status == "edited"

        # Reopening and accepting unchanged on the already-edited completed row is idempotent.
        monkeypatch.setattr(
            QuantumCorrectionsConfigDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
        )
        controller.configure_sources([key])
        assert len(asked) == 1
        assert workflow_row_configuration(definition, key)[0]["spin_polarized"] is None
        assert controller.parameters_changed_since_run(definition, key, job) is True
        assert controller.build_states()[key].status == "edited"
        idempotent_inputs = controller.row_inputs(definition, key)
        assert idempotent_inputs is not None
        assert "SPIN_POLARIZED" not in idempotent_inputs.param

    def test_quantum_ready_row_preserves_explicit_unspecified_when_source_param_is_unreadable(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        quantum_resolve = _resolve_quantum_directory(document)
        source_dirs: dict[object, Path] = {}

        def resolve(job: Job) -> Path | None:
            return source_dirs.get(job.id) or quantum_resolve(job)

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=resolve,
            job_seed_name=lambda job: resolve(job).name,
        )
        key = next(iter(candidates))
        candidate = controller.candidate_by_key(key)
        assert candidate is not None
        source_dir = tmp_path / f"source_{candidate.job.label}"
        source_dir.mkdir(parents=True, exist_ok=True)
        source_dirs[candidate.job.id] = source_dir
        seed = job_seed_name(candidate.job, resolve)
        param_path = source_dir / f"{seed}.param"
        param_path.write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
            encoding="utf-8",
        )

        def _choose_unspecified(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor._combo.setCurrentIndex(0)  # type: ignore[union-attr]
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _choose_unspecified)
        controller.configure_sources([key])
        assert workflow_row_configuration(definition, key)[0]["spin_polarized"] is None

        # Source .param temporarily disappears; reopening and clicking OK preserves explicit None.
        param_path.unlink()
        monkeypatch.setattr(
            QuantumCorrectionsConfigDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
        )
        controller.configure_sources([key])
        assert workflow_row_configuration(definition, key)[0]["spin_polarized"] is None

        # Once the source .param is readable again, the row still honours explicit Unspecified.
        param_path.write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
            encoding="utf-8",
        )
        inputs = controller.row_inputs(definition, key)
        assert inputs is not None
        assert "SPIN_POLARIZED" not in inputs.param

        # Clicking Reset while the source .param is unreadable clears the stale null override.
        param_path.unlink()

        def _reset_spin(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _reset_spin)
        controller.configure_sources([key])
        assert "spin_polarized" not in workflow_row_configuration(definition, key)[0]

        param_path.write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
            encoding="utf-8",
        )
        restored_inputs = controller.row_inputs(definition, key)
        assert restored_inputs is not None
        assert "SPIN_POLARIZED : TRUE" in restored_inputs.param

    def test_quantum_batch_reset_restores_each_sources_own_spin_default(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        quantum_resolve = _resolve_quantum_directory(document)
        source_dirs: dict[object, Path] = {}

        def resolve(job: Job) -> Path | None:
            return source_dirs.get(job.id) or quantum_resolve(job)

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=resolve,
            job_seed_name=lambda job: resolve(job).name,
        )
        key_true, key_false = list(candidates)
        for key, spin_text in ((key_true, "TRUE"), (key_false, "FALSE")):
            candidate = controller.candidate_by_key(key)
            assert candidate is not None
            source_dir = tmp_path / f"source_{candidate.job.label}"
            source_dir.mkdir(parents=True, exist_ok=True)
            source_dirs[candidate.job.id] = source_dir
            seed = job_seed_name(candidate.job, resolve)
            (source_dir / f"{seed}.param").write_text(
                f"TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : {spin_text}\n",
                encoding="utf-8",
            )

        # First set both rows to Unspecified in one batch.
        def _choose_unspecified(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor._combo.setCurrentIndex(0)  # type: ignore[union-attr]
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _choose_unspecified)
        controller.configure_sources([key_true, key_false])
        assert workflow_row_configuration(definition, key_true)[0]["spin_polarized"] is None
        assert workflow_row_configuration(definition, key_false)[0]["spin_polarized"] is None

        # Batch Reset restores each source's own spin default (True vs False).
        def _reset_spin(dialog: QuantumCorrectionsConfigDialog) -> int:
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QuantumCorrectionsConfigDialog, "exec", _reset_spin)
        controller.configure_sources([key_true, key_false])

        true_inputs = controller.row_inputs(definition, key_true)
        false_inputs = controller.row_inputs(definition, key_false)
        assert true_inputs is not None and false_inputs is not None
        assert "SPIN_POLARIZED : TRUE" in true_inputs.param
        assert "SPIN_POLARIZED : FALSE" in false_inputs.param


class TestQuantumCorrectionsSeedsProvenanceAndOrphans:
    def test_quantum_controller_submits_max_length_120_char_site_label_and_fresh_seed(
        self,
        long_tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(
            service, long_tmp_path
        )
        key = next(iter(candidates))
        warnings: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
        )
        controller._context = replace(
            controller._context,
            show_warning=lambda title, text: warnings.append((title, text)),
        )

        label_120 = "s" * 120
        document.sites[candidates[key].site.id].label = label_120
        # Seed is "quantum_" + 120 chars = 128 chars; spec.name is "quantum_phonon_" + 120 = 135 chars.
        controller.submit([key], target="local")
        assert warnings == []
        assert len(local.calls) == 1
        expected_seed = f"quantum_{label_120}"
        assert (output_root / expected_seed / f"{expected_seed}.cell").is_file()

        # When that folder already exists on disk for a fresh submission, the "_phonon" seed is
        # compacted deterministically so it still stays within the 128-character CASTEP seed limit.
        from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, compact_suffixed_job_name

        second_service = ProjectService()
        second_doc, _second_def, second_candidates, second_root = _seed_quantum_document(
            second_service, long_tmp_path / "fresh_seed"
        )
        second_key = next(iter(second_candidates))
        second_warnings: list[tuple[str, str]] = []
        second_local = RecordingBackend()
        second_controller = _quantum_document_controller(
            second_service,
            second_doc,
            second_root,
            local_backend=second_local,
        )
        second_controller._context = replace(
            second_controller._context,
            show_warning=lambda title, text: second_warnings.append((title, text)),
        )
        second_doc.sites[second_candidates[second_key].site.id].label = label_120
        (second_root / expected_seed).mkdir(parents=True)
        second_controller.submit([second_key], target="local")
        assert second_warnings == []
        assert len(second_local.calls) == 1
        fresh_seed = compact_suffixed_job_name(expected_seed, "phonon")
        assert len(fresh_seed) <= MAX_JOB_NAME_LENGTH
        assert fresh_seed.endswith("_phonon")
        assert (second_root / fresh_seed / f"{fresh_seed}.cell").is_file()

    def test_quantum_controller_planned_seed_handles_overlong_legacy_seed_without_enametoolong(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        definition.parameters["job_seed_names_by_label"] = {key: "quantum_" + "s" * 300}
        warnings: list[tuple[str, str]] = []
        errors: list[tuple[str, BaseException]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
        )
        controller._context = replace(
            controller._context,
            show_warning=lambda title, text: warnings.append((title, text)),
            report_action_error=lambda action, exc: errors.append((action, exc)),
        )

        controller.submit([key], target="local")
        assert local.calls == []
        assert errors == []
        assert len(warnings) == 1
        assert warnings[0][0] == "Job name too long"
        assert "200-character limit" in warnings[0][1]

    def test_quantum_controller_allows_suffix_headroom_for_saved_legacy_seed(
        self,
        long_tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(
            service, long_tmp_path
        )
        key = next(iter(candidates))
        saved_seed = "quantum_" + "s" * 130  # 138 chars: > 128 base limit, <= 200 suffix headroom
        definition.parameters["job_seed_names_by_label"] = {key: saved_seed}

        warnings: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
        )
        controller._context = replace(
            controller._context,
            show_warning=lambda title, text: warnings.append((title, text)),
        )

        controller.submit([key], target="local")
        assert warnings == []
        assert len(local.calls) == 1
        assert (output_root / saved_seed / f"{saved_seed}.cell").is_file()

    def test_a_chosen_site_that_goes_stale_before_it_runs_stays_greyed_with_why(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.stopping_sites import STALE_RELAXATION_REASON

        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key, other = list(candidates)
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key, other])
        # Its relaxation is reset, so the site is no longer a relaxed site to start from.
        candidates[key].job.status = JobStatus.DEFINED

        controller.refresh_view()

        rows = {row.key: row for row in controller._view.sources[-1]}
        stale = rows[key]
        assert (stale.status, stale.stale, stale.removable) == (STALE_RELAXATION_REASON, True, True)
        assert (stale.relative_energy, stale.source_job) == ("–", "")
        assert (rows[other].stale, rows[other].removable) == (False, True)
        assert controller.describe_rows([key]) is None

    def test_quantum_controller_bounds_overlong_imported_labels_muonium_and_fresh_phonon_seeds(
        self,
        long_tmp_path: Path,
    ) -> None:
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE
        from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, validate_job_folder_name
        from tests.support.muon_sites import add_second_charge_state_relaxation

        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(
            service, long_tmp_path
        )
        first_key, second_key = list(candidates)[:2]
        first_site = document.sites[candidates[first_key].site.id]
        second_site = document.sites[candidates[second_key].site.id]
        shared_prefix = "imported_" + "q" * 111  # 120 characters
        first_site.label = f"{shared_prefix}_alpha"
        second_site.label = f"{shared_prefix}_beta"

        # Also relax the first site in muonium to cover the charge-qualified key.
        _muonium_job, muonium_key = add_second_charge_state_relaxation(
            document, first_site, charge_state=MUONIUM_CHARGE_STATE
        )

        # Pre-create the first site's primary seed folder so it must take a fresh _phonon seed.
        primary_seed = quantum_seed_name_for_key(document, None, first_key)
        (output_root / primary_seed).mkdir(parents=True, exist_ok=True)

        warnings: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
        )
        controller._context = replace(
            controller._context,
            show_warning=lambda title, text: warnings.append((title, text)),
        )

        controller.submit([first_key, second_key, muonium_key], target="local")

        assert warnings == []
        assert len(local.calls) == 1
        submitted_jobs, _kwargs = local.calls[0]
        assert len(submitted_jobs) == 3
        definition = controller.active_definition()
        assert definition is not None
        seed_map = definition.parameters["job_seed_names_by_label"]
        seeds = [seed_map[key] for key in (first_key, second_key, muonium_key)]
        assert len(set(seeds)) == 3
        assert seeds[0] != primary_seed
        assert seeds[0].endswith("_phonon")
        for seed in seeds:
            assert len(seed) <= MAX_JOB_NAME_LENGTH
            assert seed.startswith("quantum_")
            validate_job_folder_name(seed)
            assert (output_root / seed / f"{seed}.cell").is_file()
            assert (output_root / seed / f"{seed}.param").is_file()

    def test_quantum_controller_preserves_overlong_legacy_singlepoint_dir_and_bounds_new_phonon_seed(
        self,
        long_tmp_path: Path,
    ) -> None:
        from mufinder.services.job_paths import (
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
            job_output_directory,
        )
        from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, validate_job_folder_name

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(
            service, long_tmp_path
        )
        key = next(iter(candidates))
        label = "s" * 121
        document.sites[candidates[key].site.id].label = label
        legacy_seed = f"quantum_{label}"
        legacy_dir = output_root / legacy_seed
        legacy_dir.mkdir(parents=True)
        (legacy_dir / f"{legacy_seed}.castep").write_text("legacy output\n", encoding="utf-8")

        # Legacy singlepoint bound with no saved job_seed_names_by_label / singlepoint_seed_names_by_label.
        singlepoint = _quantum_job(service, document, legacy_seed, QUANTUM_SINGLEPOINT_CALC_TYPE)
        set_job_state(singlepoint, JobStatus.COMPLETED)
        definition.parameters.pop("job_seed_names_by_label", None)
        definition.parameters[QUANTUM_SINGLEPOINT_JOB_MAPPING] = {key: str(singlepoint.id)}

        def resolve_dir(doc, job):
            return job_output_directory(
                doc,
                job,
                quantum_seed_name=lambda owner, row: quantum_seed_name_for_key(doc, owner, row),
            )

        assert resolve_dir(document, singlepoint) == legacy_dir
        assert (resolve_dir(document, singlepoint) / f"{legacy_seed}.castep").is_file()

        # Submitting a new phonon job allocates a bounded <= 128-char fresh _phonon seed and
        # records singlepoint_seed_names_by_label so the legacy singlepoint keeps its folder.
        warnings: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local,
        )
        controller._context = replace(
            controller._context,
            show_warning=lambda title, text: warnings.append((title, text)),
        )

        controller.submit([key], target="local")

        assert warnings == []
        assert len(local.calls) == 1
        (submitted_jobs, _kwargs) = local.calls[0]
        (phonon_job,) = submitted_jobs
        phonon_seed = definition.parameters["job_seed_names_by_label"][key]
        assert len(phonon_seed) <= MAX_JOB_NAME_LENGTH
        assert phonon_seed.endswith("_phonon")
        validate_job_folder_name(phonon_seed)
        assert (output_root / phonon_seed / f"{phonon_seed}.cell").is_file()
        assert (output_root / phonon_seed / f"{phonon_seed}.param").is_file()
        assert definition.parameters[QUANTUM_SINGLEPOINT_SEED_MAPPING][key] == legacy_seed
        assert resolve_dir(document, singlepoint) == legacy_dir
        assert resolve_dir(document, phonon_job) == output_root / phonon_seed

        # Both directory resolutions survive save and reload.
        service.save_project(document)
        reloaded = service.load_project(document.project_root)
        assert resolve_dir(reloaded, reloaded.jobs[singlepoint.id]) == legacy_dir
        assert resolve_dir(reloaded, reloaded.jobs[phonon_job.id]) == output_root / phonon_seed

    def test_quantum_controller_jobs_for_keys_and_key_for_job_route_historical_results(
        self,
        tmp_path: Path,
    ) -> None:
        from datetime import timedelta

        from mufinder.domain.models import utc_now
        from mufinder.services.zpe_ranking import PHONON_JOB_MAPPING

        service = ProjectService()
        document, old_def, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        candidate = candidates[key]
        old_def.created_at = utc_now() - timedelta(minutes=10)
        old_phonon = _quantum_job(service, document, "quantum_old", QUANTUM_PHONON_CALC_TYPE)
        set_job_state(old_phonon, "failed")
        old_def.parameters[PHONON_JOB_MAPPING] = {key: str(old_phonon.id)}

        # Newer active definition lists the same site with no job bound yet.
        controller = _quantum_document_controller(service, document, output_root)
        active_def = controller.register_definition(
            document,
            input_structure_ids=[candidate.structure.id],
            input_site_ids=[candidate.site.id],
            parameters={
                "sources": [],
                "selected_sources": [key],
                **controller.new_definition_parameters(),
            },
            output_directory=output_root,
        )
        active_def.created_at = utc_now()
        assert controller.active_definition() is active_def

        # An uncompleted older-definition job does not belong to the active row.
        assert controller.jobs_for_keys([key]) == []
        assert controller.key_for_job(old_phonon.id) is None

        # Once completed with a phonon result, it maps to its read-only ``result:<id>`` row.
        old_phonon.status = JobStatus.COMPLETED
        result = _store_phonon_result(document, old_phonon, {"muon_zpe_total_eV": 0.4})
        orphan_key = f"result:{result.id}"
        assert controller.key_for_job(old_phonon.id) == orphan_key
        assert controller.jobs_for_keys([orphan_key]) == [old_phonon]

    def test_quantum_controller_build_result_records_source_provenance(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        candidate = candidates[key]
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        run = CalculationRun(job_id=job.id)
        job_dir = output_root / "quantum_siteA"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "quantum_siteA.phonon").write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda _job: job_dir,
            job_seed_name=lambda _job: "quantum_siteA",
        )
        artifacts = collect_job_artifacts(job_dir, "quantum_siteA", want_phonon=True)
        built = controller.build_result(job, completed_castep_result(), run, artifacts)

        assert built.payload["source_site_id"] == str(candidate.site.id)
        assert built.payload["source_relaxation_job_id"] == str(candidate.job.id)
        assert built.payload["charge_state"] == "positive_muon"

    def test_quantum_controller_refresh_view_sets_configured_and_has_job_and_recovers_legacy_orphan(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.workflow_config_codecs import store_workflow_row_configuration

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        store_workflow_row_configuration(definition, key_a, {"params": {"cut_off_energy": 600.0}})
        _bind_legacy_singlepoint(service, document, definition, key_b, status=JobStatus.COMPLETED)
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key_a, key_b])

        rows_by_key = {row.key: row for row in controller._view.sources[-1]}
        assert rows_by_key[key_a].configured is True
        assert rows_by_key[key_a].has_job is False
        assert rows_by_key[key_b].configured is False
        assert rows_by_key[key_b].has_job is True

        # Older completed phonon result with no Result.data source fields recovers name & charge
        # from the owning definition's stored configuration["sources"].
        phonon_b = _bind_phonon(service, document, definition, key_b, status=JobStatus.COMPLETED)
        result_b = _store_phonon_result(document, phonon_b, {"muon_zpe_total_eV": 0.45})
        candidates[key_b].site.clear_relaxation()
        controller.refresh_view()

        orphan = next(
            row for row in controller._view.sources[-1] if row.key == f"result:{result_b.id}"
        )
        assert orphan.label == "siteB"
        assert orphan.charge_state == "positive muon"
        assert orphan.read_only is True
        assert orphan.has_job is True

    def test_quantum_controller_remove_keys_drops_phonon_and_legacy_singlepoint_and_all_mappings(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.job_paths import (
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        )
        from mufinder.services.zpe_ranking import PHONON_JOB_MAPPING, PHONON_SOURCE_RUN_MAPPING

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        singlepoint = _bind_legacy_singlepoint(
            service, document, definition, key, status=JobStatus.COMPLETED
        )
        phonon = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        result = _store_phonon_result(document, phonon, {"muon_zpe_total_eV": 0.5})
        definition.parameters["job_ids_by_label"] = {key: str(phonon.id)}
        definition.parameters["job_seed_names_by_label"] = {key: "quantum_siteA_phonon"}
        definition.parameters[PHONON_SOURCE_RUN_MAPPING] = {key: str(candidates[key].run.id)}
        definition.parameters[QUANTUM_SINGLEPOINT_SEED_MAPPING] = {key: "quantum_siteA"}
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key])

        assert controller.removal_jobs_for_key(definition, key) == [phonon, singlepoint]
        controller.remove_keys([key])

        assert phonon.id not in document.jobs
        assert singlepoint.id not in document.jobs
        assert result.id not in document.results
        for mapping_name in (
            PHONON_JOB_MAPPING,
            "job_ids_by_label",
            "job_seed_names_by_label",
            PHONON_SOURCE_RUN_MAPPING,
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        ):
            assert key not in definition.parameters.get(mapping_name, {})
        assert controller._view.sources[-1] == []

    def test_quantum_controller_shows_result_linked_only_via_run_result_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_controllers import quantum_corrections as qc_mod
        from mufinder.domain.models import Result

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        job = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        output_root.mkdir(parents=True, exist_ok=True)
        phonon_file = output_root / "quantum_reverse.phonon"
        phonon_file.write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        result = Result(
            calculation_run_id=None,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"muon_zpe_total_eV": 0.42, "phonon_file": str(phonon_file)},
        )
        run = CalculationRun(job_id=job.id, result_id=result.id, status=JobStatus.COMPLETED)
        document.runs[run.id] = run
        document.results[result.id] = result
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key])

        rows = controller._view.sources[-1]
        assert len(rows) == 1
        assert rows[0].key == key
        assert rows[0].result_id == str(result.id)
        assert rows[0].zpe == "0.420"

        host, relaxed_site, charge_state, zpe_mark, zpe_note = controller._analysis_site_context(
            result
        )
        assert host is document.structures[document.project.host_structure_id]
        assert relaxed_site is candidates[key].structure
        assert charge_state == "positive_muon"
        assert (zpe_mark, zpe_note) == ("", "")

        opened: list[dict[str, object]] = []

        class _FakeSignal:
            def connect(self, _slot) -> None:
                pass

        class _FakeAnalysisDialog:
            def __init__(self, **kwargs) -> None:
                opened.append(kwargs)
                self.destroyed = _FakeSignal()

            def setAttribute(self, *_args) -> None:
                pass

            def show(self) -> None:
                pass

            def raise_(self) -> None:
                pass

            def activateWindow(self) -> None:
                pass

        monkeypatch.setattr(qc_mod, "QuantumPhononAnalysisDialog", _FakeAnalysisDialog)
        controller.open_analysis(str(result.id))
        assert len(opened) == 1
        assert opened[0]["relaxed_site"] is candidates[key].structure
        assert opened[0]["host"] is host
        assert opened[0]["charge_state"] == charge_state
        assert opened[0]["site_label"] == controller.site_title(key)

    def test_quantum_controller_removing_orphan_row_also_removes_legacy_singlepoint(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.job_paths import (
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        )
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            site_usage,
            stopping_sites_by_key,
        )
        from mufinder.services.zpe_ranking import PHONON_JOB_MAPPING, PHONON_SOURCE_RUN_MAPPING

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        singlepoint = _bind_legacy_singlepoint(
            service, document, definition, key, status=JobStatus.COMPLETED
        )
        phonon = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        result = _store_phonon_result(document, phonon, {"muon_zpe_total_eV": 0.5})
        definition.parameters["job_ids_by_label"] = {key: str(phonon.id)}
        definition.parameters["job_seed_names_by_label"] = {key: "quantum_siteA_phonon"}
        definition.parameters[PHONON_SOURCE_RUN_MAPPING] = {key: str(candidates[key].run.id)}
        definition.parameters[QUANTUM_SINGLEPOINT_SEED_MAPPING] = {key: "quantum_siteA"}
        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key])
        reconcile_stopping_sites(document)

        # Clear the source relaxation so the site becomes an orphaned ``result:<id>`` row.
        candidates[key].site.clear_relaxation()
        reconcile_stopping_sites(document)
        controller.refresh_view()

        orphan_key = f"result:{result.id}"
        assert [row.key for row in controller._view.sources[-1]] == [orphan_key]
        assert controller.jobs_for_keys([orphan_key]) == [phonon, singlepoint]
        assert {job.id for item in controller.removal_items([orphan_key]) for job in item.jobs} == {
            phonon.id,
            singlepoint.id,
        }
        assert key in stopping_sites_by_key(document)
        assert site_usage(document, stopping_sites_by_key(document)[key])

        controller.remove_keys([orphan_key])

        assert phonon.id not in document.jobs
        assert singlepoint.id not in document.jobs
        assert result.id not in document.results
        for mapping_name in (
            PHONON_JOB_MAPPING,
            "job_ids_by_label",
            "job_seed_names_by_label",
            PHONON_SOURCE_RUN_MAPPING,
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        ):
            assert key not in definition.parameters.get(mapping_name, {})
        assert key not in stopping_sites_by_key(document)
        assert controller._view.sources[-1] == []

    def test_quantum_controller_build_result_records_input_time_provenance_after_rerelax_or_clearing(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.zpe_ranking import PHONON_SOURCE_RUN_MAPPING

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        cand_a, cand_b = candidates[key_a], candidates[key_b]

        job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
        job_b = _bind_phonon(service, document, definition, key_b, status=JobStatus.COMPLETED)
        definition.parameters[PHONON_SOURCE_RUN_MAPPING] = {
            key_a: str(cand_a.run.id),
            key_b: str(cand_b.run.id),
        }

        # Case 1: site A is re-relaxed with a brand-new relaxation job while phonon job A runs.
        new_relax_job = service.add_job(
            document,
            label="relax_siteA_v2",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
        )
        new_relax_job.status = JobStatus.COMPLETED
        new_run = CalculationRun(job_id=new_relax_job.id, status=JobStatus.COMPLETED)
        new_res = Result(
            calculation_run_id=new_run.id,
            result_type=new_relax_job.calc_type,
            derived_structure_ids=[cand_a.structure.id],
        )
        new_run.result_id = new_res.id
        document.runs[new_run.id] = new_run
        document.results[new_res.id] = new_res
        cand_a.site.relaxation_run_id = new_run.id

        # Case 2: site B's relaxation is cleared (ineligible) before phonon job B finishes.
        cand_b.site.clear_relaxation()

        job_dir = output_root / "quantum_phonon_out"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "quantum_s.phonon").write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda _job: job_dir,
            job_seed_name=lambda _job: "quantum_s",
        )
        artifacts = collect_job_artifacts(job_dir, "quantum_s", want_phonon=True)

        built_a = controller.build_result(
            job_a, completed_castep_result(), CalculationRun(job_id=job_a.id), artifacts
        )
        assert built_a.payload["source_site_id"] == str(cand_a.site.id)
        assert built_a.payload["source_relaxation_job_id"] == str(cand_a.job.id)
        assert built_a.payload["source_relaxation_job_id"] != str(new_relax_job.id)
        assert built_a.payload["charge_state"] == "positive_muon"

        built_b = controller.build_result(
            job_b, completed_castep_result(), CalculationRun(job_id=job_b.id), artifacts
        )
        assert built_b.payload["source_site_id"] == str(cand_b.site.id)
        assert built_b.payload["source_relaxation_job_id"] == str(cand_b.job.id)
        assert built_b.payload["charge_state"] == "positive_muon"

    def test_quantum_controller_removing_alias_orphan_keeps_canonical_phonon_job(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.zpe_ranking import PHONON_JOB_MAPPING

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        canonical = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        canonical_result = _store_phonon_result(document, canonical, {"muon_zpe_total_eV": 0.51})
        singlepoint = _bind_legacy_singlepoint(
            service, document, definition, key, status=JobStatus.COMPLETED
        )
        alias = _quantum_job(service, document, "quantum_phonon_alias", QUANTUM_PHONON_CALC_TYPE)
        set_job_state(alias, JobStatus.COMPLETED)
        alias_result = _store_phonon_result(document, alias, {"muon_zpe_total_eV": 0.33})
        # Distinct job bound under the legacy ``job_ids_by_label`` alias on the same row.
        definition.parameters["job_ids_by_label"] = {key: str(alias.id)}

        controller = _quantum_document_controller(service, document, output_root)
        choose_page_sites(controller, [key])
        controller.refresh_view()

        alias_key = f"result:{alias_result.id}"
        rows = {row.key: row for row in controller._view.sources[-1]}
        assert set(rows) == {key, alias_key}
        assert rows[alias_key].read_only is True
        assert rows[alias_key].leaves_catalogue is False
        assert controller.jobs_for_keys([alias_key]) == [alias]
        assert controller.keys_leaving_catalogue_for_removal([alias_key]) == set()

        controller.remove_keys([alias_key])

        assert alias.id not in document.jobs
        assert alias_result.id not in document.results
        assert canonical.id in document.jobs
        assert canonical_result.id in document.results
        assert singlepoint.id in document.jobs
        assert definition.parameters[PHONON_JOB_MAPPING][key] == str(canonical.id)
        assert [row.key for row in controller._view.sources[-1]] == [key]

    def test_quantum_controller_keeps_retryable_row_when_orphan_singlepoint_cleanup_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import shutil

        from mufinder.services.job_paths import (
            QUANTUM_SINGLEPOINT_JOB_MAPPING,
            QUANTUM_SINGLEPOINT_SEED_MAPPING,
        )
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            site_usage,
            stopping_sites_by_key,
        )
        from tests.support.controllers import RecordingSweepWindow

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key = next(iter(candidates))
        phonon = _bind_phonon(service, document, definition, key, status=JobStatus.COMPLETED)
        result = _store_phonon_result(document, phonon, {"muon_zpe_total_eV": 0.55})
        singlepoint = _bind_legacy_singlepoint(
            service, document, definition, key, status=JobStatus.COMPLETED
        )
        phonon_dir = output_root / "quantum_phonon_siteA"
        phonon_dir.mkdir(parents=True, exist_ok=True)
        (phonon_dir / "quantum_phonon_siteA.castep").write_text("ok\n", encoding="utf-8")
        sp_dir = _write_legacy_seed_directory(output_root, "quantum_sp_siteA")
        definition.parameters["job_seed_names_by_label"] = {key: "quantum_phonon_siteA"}
        definition.parameters[QUANTUM_SINGLEPOINT_SEED_MAPPING] = {key: "quantum_sp_siteA"}

        job_dirs = {phonon.id: phonon_dir, singlepoint.id: sp_dir}
        job_seeds = {phonon.id: "quantum_phonon_siteA", singlepoint.id: "quantum_sp_siteA"}
        window = RecordingSweepWindow(file_answer="delete")
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            window=window,
            job_output_directory=lambda job: job_dirs.get(job.id),
            job_seed_name=lambda job: job_seeds.get(job.id, job.label),
        )
        choose_page_sites(controller, [key])
        reconcile_stopping_sites(document)

        candidates[key].site.clear_relaxation()
        reconcile_stopping_sites(document)
        controller.refresh_view()

        orphan_key = f"result:{result.id}"
        assert [row.key for row in controller._view.sources[-1]] == [orphan_key]

        real_rmtree = shutil.rmtree
        block_singlepoint = True

        def _flaky_rmtree(path, *args, **kwargs):
            if block_singlepoint and Path(path) == sp_dir:
                raise PermissionError("busy folder")
            return real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)
        controller.remove_keys([orphan_key])

        # Phonon job and result are gone, while singlepoint survived -> retryable ``job:<id>`` row.
        assert phonon.id not in document.jobs
        assert result.id not in document.results
        assert singlepoint.id in document.jobs
        retry_key = f"job:{singlepoint.id}"
        rows = controller._view.sources[-1]
        assert [row.key for row in rows] == [retry_key]
        assert rows[0].read_only is True
        assert rows[0].removable is True
        assert rows[0].has_job is True
        assert controller.key_for_job(singlepoint.id) == retry_key
        assert site_usage(document, stopping_sites_by_key(document)[key])[0].row_key == retry_key

        # Retrying removal once the folder lock clears finishes cleanup and drops the row.
        block_singlepoint = False
        controller.remove_keys([retry_key])

        assert singlepoint.id not in document.jobs
        assert key not in definition.parameters.get(QUANTUM_SINGLEPOINT_JOB_MAPPING, {})
        assert key not in stopping_sites_by_key(document)
        assert controller._view.sources[-1] == []

    def test_quantum_controller_build_result_omits_provenance_when_recorded_source_run_was_deleted(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.zpe_ranking import PHONON_SOURCE_RUN_MAPPING

        service = ProjectService()
        document, definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        key_a, key_b = list(candidates)
        cand_a, cand_b = candidates[key_a], candidates[key_b]

        job_a = _bind_phonon(service, document, definition, key_a, status=JobStatus.COMPLETED)
        definition.parameters[PHONON_SOURCE_RUN_MAPPING] = {key_a: str(cand_a.run.id)}

        # Delete the recorded source run and replace site A with a brand-new relaxation
        # (and overwrite configuration["sources"] with the replacement).
        document.runs.pop(cand_a.run.id)
        replacement_job = service.add_job(
            document,
            label="relax_siteA_replacement",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
        )
        replacement_job.status = JobStatus.COMPLETED
        replacement_run = CalculationRun(job_id=replacement_job.id, status=JobStatus.COMPLETED)
        replacement_res = Result(
            calculation_run_id=replacement_run.id,
            result_type=replacement_job.calc_type,
            derived_structure_ids=[cand_a.structure.id],
        )
        replacement_run.result_id = replacement_res.id
        document.runs[replacement_run.id] = replacement_run
        document.results[replacement_res.id] = replacement_res
        cand_a.site.relaxation_run_id = replacement_run.id
        definition.parameters["configuration"] = {
            "sources": [
                {
                    "key": key_a,
                    "site_id": str(cand_a.site.id),
                    "source_relaxation_run_id": str(replacement_run.id),
                    "charge_state": "positive_muon",
                }
            ]
        }

        # Case B: legacy job with no recorded source run and a newer candidate relaxation
        # (phonon created before candidate completed -> not PhononZpeSource.CURRENT).
        now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        job_b = _bind_phonon(
            service, document, definition, key_b, status=JobStatus.COMPLETED, recorded_source=False
        )
        job_b.created_at = now - timedelta(hours=1)
        cand_b.job.completed_at = now

        job_dir = output_root / "quantum_phonon_out"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "quantum_s.phonon").write_text(_QUANTUM_PHONON_TEXT, encoding="utf-8")
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda _job: job_dir,
            job_seed_name=lambda _job: "quantum_s",
        )
        artifacts = collect_job_artifacts(job_dir, "quantum_s", want_phonon=True)

        built_a = controller.build_result(
            job_a, completed_castep_result(), CalculationRun(job_id=job_a.id), artifacts
        )
        assert "source_site_id" not in built_a.payload
        assert "source_relaxation_job_id" not in built_a.payload
        assert "charge_state" not in built_a.payload

        built_b = controller.build_result(
            job_b, completed_castep_result(), CalculationRun(job_id=job_b.id), artifacts
        )
        assert "source_site_id" not in built_b.payload
        assert "source_relaxation_job_id" not in built_b.payload
        assert "charge_state" not in built_b.payload


# --------------------------------------------------------------------------- #
# PR 10.7 (#298): Muon only partial Hessian, transition-state & unrelaxed rows
# --------------------------------------------------------------------------- #


def _host_with_eq_and_ts(service: ProjectService, tmp_path: Path):
    """Build a project with an equilibrium site, a relaxed TS, and an unrelaxed TS."""

    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
    from mufinder.services.stopping_sites import (
        create_transition_state_site,
        reconcile_stopping_sites,
    )

    document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    for struct in document.structures.values():
        if struct.id != host.id:
            struct.parent_structure_id = host.id
    for site in document.sites.values():
        site.source_structure_id = host.id

    eq_key, relaxed_ts_key = list(candidates)
    relaxed_ts_site = document.sites[candidates[relaxed_ts_key].site.id]
    set_site_kind_for_charge(
        relaxed_ts_site, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE
    )
    unrelaxed_ts_record = create_transition_state_site(
        document, (0.5, 0.25, 0.25), label="TS unrelaxed"
    )
    reconcile_stopping_sites(document)
    return document, output_root, eq_key, relaxed_ts_key, unrelaxed_ts_record.source_key


def _ts_saddle_phonon_file(
    job_dir: Path, seed: str, *, muon_freqs_cm: tuple[float, float, float]
) -> Path:
    signed_sq = [-(abs(f) ** 2) if f < 0.0 else f**2 for f in muon_freqs_cm]
    matrix = uncoupled_muon_dynamical_matrix(np.diag(signed_sq), (250.0,), muon_atom=1)
    calc = phonon_calculation_from_dynamical_matrix(
        matrix,
        lattice_vectors=((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
        species=("Si", "H:mu"),
        fractional_positions=((0.0, 0.0, 0.0), (0.5, 0.25, 0.25)),
        masses_amu=(28.0855, MUON_MASS_AMU),
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / f"{seed}.phonon"
    path.write_text(phonon_calculation_text(calc), encoding="utf-8")
    return path


# --- a batch of missing muon Hessians submitted from another page ---


def _phonon_scope_by_key(controller) -> dict[str, object]:
    definition = controller.active_definition()
    assert definition is not None
    return dict(definition.parameters.get("phonon_scopes_by_label", {}))


class TestQuantumCorrectionsTransitionStatesAndBatchHessians:
    def test_config_dialog_mode_defaults_locking_and_muon_only_validation(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.workflow_dialogs import (
            PHONON_SCOPE_FULL_CELL_LABEL,
            PHONON_SCOPE_MUON_ONLY_LABEL,
            UNRELAXED_FULL_CELL_TOOLTIP,
            QuantumCorrectionsConfigDialog,
        )

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)

        # Equilibrium defaults to Full cell; relaxed TS defaults to Muon only (unlocked);
        # unrelaxed TS is locked to Muon only with the required tooltip.
        eq_req = controller.configure_request([eq_key])
        assert eq_req is not None
        assert (eq_req.phonon_scope, eq_req.phonon_scope_locked) == ("full_cell", False)

        ts_req = controller.configure_request([relaxed_ts_key])
        assert ts_req is not None
        assert (ts_req.phonon_scope, ts_req.phonon_scope_locked) == ("muon_only", False)
        assert "3 (muon only)" in ts_req.intro_text

        unrelaxed_req = controller.configure_request([unrelaxed_ts_key])
        assert unrelaxed_req is not None
        assert (unrelaxed_req.phonon_scope, unrelaxed_req.phonon_scope_locked) == (
            "muon_only",
            True,
        )
        assert unrelaxed_req.phonon_scope_lock_reason == UNRELAXED_FULL_CELL_TOOLTIP

        # Build real dialog for unrelaxed TS: Mode combo is locked with exact tooltip.
        locked_dialog = QuantumCorrectionsConfigDialog(
            specs=controller.parameter_specs(),
            phonon_scope=unrelaxed_req.phonon_scope,
            phonon_scope_locked=unrelaxed_req.phonon_scope_locked,
            phonon_scope_lock_reason=unrelaxed_req.phonon_scope_lock_reason,
        )
        try:
            assert not locked_dialog._phonon_scope_combo.isEnabled()
            assert locked_dialog._phonon_scope_combo.currentText() == PHONON_SCOPE_MUON_ONLY_LABEL
            assert locked_dialog._phonon_scope_combo.toolTip() == UNRELAXED_FULL_CELL_TOOLTIP
            assert locked_dialog._phonon_scope_combo.accessibleName() == "Mode"
        finally:
            locked_dialog.close()

        # Switching Mode to Muon only validates against controlled CASTEP overrides.
        from mufinder.castep_io.types import BlockSection

        editable_dialog = QuantumCorrectionsConfigDialog(
            specs=controller.parameter_specs(),
            phonon_scope="muon_only",
            values={
                "ionic_constraints": BlockSection(
                    name="IONIC_CONSTRAINTS",
                    rows=((1, "Si", 1, 1.0, 0.0, 0.0),),
                ),
                "fix_com": True,
                "phonon_sum_rule_method": "RECIPROCAL",
            },
            advanced_names=("ionic_constraints", "fix_com", "phonon_sum_rule_method"),
        )
        try:
            errors = editable_dialog.validate()
            joined = "\n".join(errors)
            assert "IONIC_CONSTRAINTS" in joined
            assert "FIX_COM" in joined
            assert "PHONON_SUM_RULE_METHOD" in joined

            # Switching to Full cell clears those Muon-only conflict errors.
            full_idx = editable_dialog._phonon_scope_combo.findText(PHONON_SCOPE_FULL_CELL_LABEL)
            editable_dialog._phonon_scope_combo.setCurrentIndex(full_idx)
            assert editable_dialog.phonon_scope() == "full_cell"
            assert editable_dialog.phonon_scope_edited()
            assert not any("Muon only mode" in err for err in editable_dialog.validate())
        finally:
            editable_dialog.close()

    def test_quantum_add_sites_accepts_transition_states_and_unrelaxed_prescreens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import muon_sites_dialog
        from mufinder.app.muon_sites_dialog import SiteChoice

        service = ProjectService()
        document, output_root, _eq_key, _relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        captured_requests = []

        def _fake_choose(_doc, request, **_kwargs):
            captured_requests.append(request)
            return SiteChoice((unrelaxed_ts_key,))

        monkeypatch.setattr(muon_sites_dialog, "choose_sites", _fake_choose)
        controller.add_sites()

        assert len(captured_requests) == 1
        assert captured_requests[0].accepted_kinds == "all"
        assert captured_requests[0].allow_unrelaxed is True
        rows = _rows_by_key(controller)
        assert unrelaxed_ts_key in rows
        assert rows[unrelaxed_ts_key].mode == "Muon only"
        assert rows[unrelaxed_ts_key].is_transition_state is True
        assert rows[unrelaxed_ts_key].displacements == "3 (muon only)"

    def test_unrelaxed_ts_prescreen_confirms_writes_muon_only_and_records_honest_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, output_root, _eq_key, _relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        controller.ensure_definition([unrelaxed_ts_key])

        # Declining the unrelaxed pre-screen warning stops submission cleanly.
        confirm_calls: list[dict[str, object]] = []

        def _decline(_parent, title, text, choices, **kwargs):
            confirm_calls.append({"title": title, "text": text, "choices": choices, **kwargs})
            return "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _decline)
        assert controller.pre_submit_check([unrelaxed_ts_key]) is False
        assert confirm_calls[0]["default"] == "cancel"
        assert confirm_calls[0]["escape"] == "cancel"
        assert ("run", "Run pre-screen") in confirm_calls[0]["choices"]

        # Confirming allows submission and materialization writes Muon-only inputs with None run id.
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "run")
        assert controller.pre_submit_check([unrelaxed_ts_key]) is True
        (job,) = controller.materialize([unrelaxed_ts_key])
        definition = controller.active_definition()
        assert definition is not None
        seed = definition.parameters["job_seed_names_by_label"][unrelaxed_ts_key]
        cell_text = (output_root / seed / f"{seed}.cell").read_text(encoding="utf-8")
        param_text = (output_root / seed / f"{seed}.param").read_text(encoding="utf-8")
        assert "FIX_COM : FALSE" in cell_text
        assert "%BLOCK IONIC_CONSTRAINTS" in cell_text
        assert "PHONON_SUM_RULE_METHOD : NONE" in param_text
        assert definition.parameters["phonon_source_run_ids_by_label"][unrelaxed_ts_key] is None
        assert definition.parameters["phonon_source_unrelaxed_by_label"][unrelaxed_ts_key] is True
        recorded_fp = definition.parameters["phonon_source_fingerprints_by_label"][unrelaxed_ts_key]
        assert isinstance(recorded_fp, str) and recorded_fp

        # Build result from a 1-imaginary-mode saddle phonon output: w1 must be None (shown as '–').
        _ts_saddle_phonon_file(output_root / seed, seed, muon_freqs_cm=(-350.0, 1800.0, 2400.0))
        artifacts = collect_job_artifacts(output_root / seed, seed, want_phonon=True)
        parsed = replace(completed_castep_result(), unconstrained_muon_force_eV_per_A=0.02)
        built = controller.build_result(job, parsed, CalculationRun(job_id=job.id), artifacts)
        assert built.payload["phonon_scope"] == "muon_only"
        assert built.payload["source_relaxation_run_id"] is None
        assert built.payload["source_unrelaxed_transition_state"] is True
        assert built.payload["source_geometry_fingerprint"] == recorded_fp
        assert built.payload["w1_entanglement_witness"] is None
        assert built.payload["unconstrained_muon_force_eV_per_A"] == pytest.approx(0.02)

        job.status = JobStatus.COMPLETED
        result = _store_phonon_result(document, job, built.payload)
        row = _rows_by_key(controller)[unrelaxed_ts_key]
        # The analysis window reads the pre-screen's charge state, which has no job.
        _host, _relaxed, charge_state, _mark, _note = controller._analysis_site_context(result)
        assert charge_state == "positive_muon"
        assert row.mode == "Muon only"
        assert row.witness == "–"
        assert row.hessian == "1 imag (unrelaxed estimate)"
        assert row.hessian_warning is True
        assert row.warnings == ()

    def test_a_converged_neb_peak_is_asked_about_as_one_and_its_result_says_so(
        self, tmp_path: Path, answered_choices: list[dict[str, object]]
    ) -> None:
        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, peak_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        mark_converged_neb_peak(document, peak_key)
        controller = _quantum_document_controller(service, document, output_root)
        controller.ensure_definition([peak_key, relaxed_ts_key])

        # A relaxed transition state is not asked about.
        assert controller.pre_submit_check([relaxed_ts_key]) is True
        assert answered_choices == []
        assert controller.pre_submit_check([peak_key]) is False
        (question,) = answered_choices
        assert question["title"] == "Run muon-only Hessian at NEB peak?"
        assert question["text"] == (
            f"{controller.site_name(peak_key)} is the climbing image of a converged NEB "
            "calculation.\n\n"
            "The muon-only Hessian evaluates the curvature of the potential energy surface at "
            "the NEB peak with the host atoms held fixed.\n\n"
            "Check that the result contains one unstable mode corresponding to the reaction "
            "coordinate."
        )
        assert question["choices"] == [("run", "Run Hessian"), ("cancel", "Cancel")]
        assert (question["default"], question["escape"]) == ("cancel", "cancel")
        # With the band's tolerance recorded, the question gives it.
        mark_converged_neb_peak(document, peak_key, force_tolerance=0.08)
        assert controller.pre_submit_check([peak_key]) is False
        assert str(answered_choices[-1]["text"]).startswith(
            f"{controller.site_name(peak_key)} is the climbing image of an NEB calculation "
            "converged to a force tolerance of 0.08 eV/Å.\n\n"
        )

        (job,) = controller.materialize([peak_key])
        seed = controller.active_definition().parameters["job_seed_names_by_label"][peak_key]
        _ts_saddle_phonon_file(output_root / seed, seed, muon_freqs_cm=(-350.0, 1800.0, 2400.0))
        artifacts = collect_job_artifacts(output_root / seed, seed, want_phonon=True)
        # The site moves while its job runs: the result still names the geometry it ran on.
        site = controller.candidate_by_key(peak_key).site
        position = site.initial_fractional_position
        site.initial_fractional_position = [0.5, 0.32, 0.25]
        parsed = replace(completed_castep_result(), unconstrained_muon_force_eV_per_A=0.07)
        built = controller.build_result(job, parsed, CalculationRun(job_id=job.id), artifacts)
        assert built.payload["source_unrelaxed_transition_state"] is True
        assert built.payload["source_converged_neb_peak"] is True
        assert built.payload["geom_force_tol_eV_per_A"] == pytest.approx(0.08)
        job.status = JobStatus.COMPLETED
        _store_phonon_result(document, job, built.payload)

        row = _rows_by_key(controller)[peak_key]
        assert row.hessian == "1 imag (NEB peak) (earlier)"
        site.initial_fractional_position = position
        row = _rows_by_key(controller)[peak_key]
        assert (row.hessian, row.hessian_warning, row.warnings) == ("1 imag (NEB peak)", False, ())

    def test_fresh_seed_directory_allocated_when_geometry_or_mode_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )

        def _seed_for_job(job: Job) -> str:
            active = controller.active_definition()
            if active is not None:
                for row_key, job_id in active.parameters.get("phonon_job_ids_by_label", {}).items():
                    if str(job_id) == str(job.id):
                        return str(
                            active.parameters.get("job_seed_names_by_label", {}).get(
                                row_key, job.label
                            )
                        )
            return job.label

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda job: output_root / _seed_for_job(job),
            job_seed_name=_seed_for_job,
        )
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "run")

        # 1. Run unrelaxed TS pre-screen in initial seed directory with a .check file.
        (job_unrelaxed,) = controller.materialize([unrelaxed_ts_key])
        definition = controller.active_definition()
        assert definition is not None
        seed_1 = definition.parameters["job_seed_names_by_label"][unrelaxed_ts_key]
        (output_root / seed_1 / f"{seed_1}.check").write_text("stale check", encoding="utf-8")
        _ts_saddle_phonon_file(output_root / seed_1, seed_1, muon_freqs_cm=(-350.0, 1800.0, 2400.0))
        artifacts = collect_job_artifacts(output_root / seed_1, seed_1, want_phonon=True)
        built = controller.build_result(
            job_unrelaxed,
            completed_castep_result(),
            CalculationRun(job_id=job_unrelaxed.id),
            artifacts,
        )
        job_unrelaxed.status = JobStatus.COMPLETED
        _store_phonon_result(document, job_unrelaxed, built.payload)

        # Nudge the unrelaxed TS geometry -> fingerprint changes -> row marks (earlier) & edited!
        ts_site = document.sites[controller.candidate_by_key(unrelaxed_ts_key).site.id]
        ts_site.initial_fractional_position = [0.5, 0.32, 0.25]
        row = _rows_by_key(controller)[unrelaxed_ts_key]
        assert row.zpe_mark == "earlier"
        assert row.hessian == "1 imag (unrelaxed estimate) (earlier)"
        assert row.status == "edited"

        # Re-planning moves the job to a fresh seed folder (never touching seed_1's .check).
        planned = controller.plan_jobs([unrelaxed_ts_key])
        assert planned == [job_unrelaxed]
        moved_folder = controller.planned_folder(job_unrelaxed.id)
        assert moved_folder is not None
        assert moved_folder.name != seed_1
        accepted = controller.accept_submission(
            [unrelaxed_ts_key], None, planned, (), lambda _jobs: ([], [])
        )
        assert accepted is not None
        seed_2 = definition.parameters["job_seed_names_by_label"][unrelaxed_ts_key]
        assert seed_2 == moved_folder.name and seed_2 != seed_1
        assert (output_root / seed_2 / f"{seed_2}.cell").is_file()
        assert not (output_root / seed_2 / f"{seed_2}.check").exists()

        # 2. Switching Mode (Muon only -> Full cell) on a completed relaxed TS marks it edited
        #    and allocates a fresh seed directory when re-run.
        (job_ts,) = controller.materialize([relaxed_ts_key])
        ts_seed_1 = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        (output_root / ts_seed_1 / f"{ts_seed_1}.check").write_text(
            "muon only check", encoding="utf-8"
        )
        _ts_saddle_phonon_file(
            output_root / ts_seed_1, ts_seed_1, muon_freqs_cm=(-300.0, 1700.0, 2200.0)
        )
        ts_artifacts = collect_job_artifacts(output_root / ts_seed_1, ts_seed_1, want_phonon=True)
        ts_built = controller.build_result(
            job_ts, completed_castep_result(), CalculationRun(job_id=job_ts.id), ts_artifacts
        )
        job_ts.status = JobStatus.COMPLETED
        _store_phonon_result(document, job_ts, ts_built.payload)
        assert _rows_by_key(controller)[relaxed_ts_key].status == "completed"

        params, advanced, extras = workflow_row_configuration(definition, relaxed_ts_key)
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload(
                params,
                advanced,
                {**dict(extras), "phonon_scope": "full_cell"},
            ),
        )
        assert _rows_by_key(controller)[relaxed_ts_key].status == "edited"
        assert _rows_by_key(controller)[relaxed_ts_key].mode == "Full cell"

        # Switching Mode back to Muon only restores completed status without a rerun.
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload(
                params,
                advanced,
                {**dict(extras), "phonon_scope": "muon_only"},
            ),
        )
        assert _rows_by_key(controller)[relaxed_ts_key].status == "completed"

        # Switch back to Full cell and verify fresh seed allocation on rerun.
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload(
                params,
                advanced,
                {**dict(extras), "phonon_scope": "full_cell"},
            ),
        )
        assert _rows_by_key(controller)[relaxed_ts_key].status == "edited"

        planned_full = controller.plan_jobs([relaxed_ts_key])
        assert planned_full == [job_ts]
        moved_full = controller.planned_folder(job_ts.id)
        assert moved_full is not None and moved_full.name != ts_seed_1
        controller.accept_submission(
            [relaxed_ts_key], None, planned_full, (), lambda _jobs: ([], [])
        )
        ts_seed_2 = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        assert ts_seed_2 == moved_full.name and ts_seed_2 != ts_seed_1
        param_full = (output_root / ts_seed_2 / f"{ts_seed_2}.param").read_text(encoding="utf-8")
        assert "PHONON_SUM_RULE_METHOD : NONE" not in param_full

    def test_honest_hessian_verdicts_for_transition_states_and_equilibrium_warnings_preserved(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.science.quantum_phonons import NON_POSITIVE_MUON_MODES_WARNING

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        definition = controller.ensure_definition([eq_key, relaxed_ts_key])
        assert definition is not None
        eq_job = _bind_phonon(service, document, definition, eq_key, status=JobStatus.COMPLETED)
        ts_job = _bind_phonon(
            service, document, definition, relaxed_ts_key, status=JobStatus.COMPLETED
        )

        # Equilibrium site with imaginary mode keeps its warning intact (no Hessian verdict).
        _store_phonon_result(
            document,
            eq_job,
            {
                "phonon_scope": "full_cell",
                "muon_zpe_total_eV": 0.25,
                "muon_zpe_modes": [
                    {"mode_index": 4, "frequency_cm": -250.0, "participation": 0.99},
                    {"mode_index": 5, "frequency_cm": 1900.0, "participation": 0.99},
                    {"mode_index": 6, "frequency_cm": 2100.0, "participation": 0.99},
                ],
                "phonon_warnings": [NON_POSITIVE_MUON_MODES_WARNING],
            },
        )

        cases = [
            (
                {
                    "phonon_scope": "muon_only",
                    "w1_entanglement_witness": None,
                    "muon_zpe_total_eV": 0.25,
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -310.0, "participation": 1.0},
                        {"mode_index": 2, "frequency_cm": 1900.0, "participation": 1.0},
                        {"mode_index": 3, "frequency_cm": 2100.0, "participation": 1.0},
                    ],
                    "phonon_warnings": [NON_POSITIVE_MUON_MODES_WARNING],
                },
                "1 imag (muon)",
                False,
                (),
            ),
            (
                {
                    "phonon_scope": "full_cell",
                    "muon_zpe_total_eV": 0.25,
                    "phonon_mode_eigenvalues_cm": [
                        -310.0,
                        0.0,
                        0.0,
                        0.0,
                        220.0,
                        250.0,
                        1900.0,
                        2100.0,
                    ],
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -310.0, "participation": 0.99},
                        {"mode_index": 7, "frequency_cm": 1900.0, "participation": 0.99},
                        {"mode_index": 8, "frequency_cm": 2100.0, "participation": 0.99},
                    ],
                    "phonon_warnings": [NON_POSITIVE_MUON_MODES_WARNING],
                },
                "1 imag (full)",
                False,
                (),
            ),
            (
                {
                    "phonon_scope": "muon_only",
                    "muon_zpe_total_eV": 0.35,
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": 1400.0, "participation": 1.0},
                        {"mode_index": 2, "frequency_cm": 1900.0, "participation": 1.0},
                        {"mode_index": 3, "frequency_cm": 2100.0, "participation": 1.0},
                    ],
                },
                "0 imag ⚠",
                True,
                (),
            ),
            (
                {
                    "phonon_scope": "muon_only",
                    "muon_zpe_total_eV": 0.13,
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -310.0, "participation": 1.0},
                        {"mode_index": 2, "frequency_cm": -120.0, "participation": 1.0},
                        {"mode_index": 3, "frequency_cm": 2100.0, "participation": 1.0},
                    ],
                    "phonon_warnings": [NON_POSITIVE_MUON_MODES_WARNING],
                },
                "2 imag ⚠",
                True,
                (NON_POSITIVE_MUON_MODES_WARNING,),
            ),
            (
                {
                    "phonon_scope": "muon_only",
                    "muon_zpe_total_eV": 0.25,
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -2.0, "participation": 1.0},
                        {"mode_index": 2, "frequency_cm": 1900.0, "participation": 1.0},
                        {"mode_index": 3, "frequency_cm": 2100.0, "participation": 1.0},
                    ],
                },
                "near-zero mode ⚠",
                True,
                (),
            ),
            (
                {
                    "phonon_scope": "muon_only",
                    "muon_zpe_total_eV": 0.25,
                    "unconstrained_muon_force_eV_per_A": 0.25,
                    "geom_force_tol_eV_per_A": 0.05,
                    "muon_zpe_modes": [
                        {"mode_index": 1, "frequency_cm": -310.0, "participation": 1.0},
                        {"mode_index": 2, "frequency_cm": 1900.0, "participation": 1.0},
                        {"mode_index": 3, "frequency_cm": 2100.0, "participation": 1.0},
                    ],
                },
                "non-stationary ⚠",
                True,
                (),
            ),
        ]

        for payload, expected_hessian, expected_warning, expected_zpe_warnings in cases:
            _store_phonon_result(document, ts_job, payload)
            rows = _rows_by_key(controller)
            assert rows[eq_key].hessian == ""
            assert NON_POSITIVE_MUON_MODES_WARNING in rows[eq_key].warnings
            assert rows[relaxed_ts_key].hessian == expected_hessian
            assert rows[relaxed_ts_key].hessian_warning is expected_warning
            assert rows[relaxed_ts_key].warnings == expected_zpe_warnings

    def test_validate_artifacts_surfaces_residual_force_refusal_clearly(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, _eq_key, _relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        job = _quantum_job(service, document, "quantum_ts_unrelaxed", QUANTUM_PHONON_CALC_TYPE)
        parsed = CastepResult(
            completed=False,
            error_message="Error: structure is not relaxed and residual forces exceed tolerance.",
        )
        artifacts = ParsedJobArtifacts(phonon_missing=True)

        reason = controller.validate_artifacts(
            job, parsed, CalculationRun(job_id=job.id), artifacts
        )
        assert reason is not None
        assert "residual forces" in reason
        assert "Relax the structure" in reason
        assert "quantum_ts_unrelaxed.phonon" in reason

        # Generic geometry syntax error and paths mentioning "unrelaxed" must NOT misclassify.
        for non_refusal in (
            "Error: Invalid geometry block syntax in cell file.",
            "Could not open /work/unrelaxed/quantum_ts_unrelaxed.cell",
            "Failed to parse residual forces column.",
        ):
            generic = CastepResult(completed=False, error_message=non_refusal)
            generic_reason = controller.validate_artifacts(
                job, generic, CalculationRun(job_id=job.id), artifacts
            )
            assert generic_reason is not None
            assert "because of residual forces" not in generic_reason
            assert non_refusal in generic_reason

    def test_ensure_and_run_muon_hessian_adds_row_respects_prescreen_confirm_and_launches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        local_backend = RecordingBackend()
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=local_backend
        )

        # Declining unrelaxed confirmation adds the TS row (defaulting to Muon only) but does not submit.
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "cancel")
        assert controller.ensure_and_run_muon_hessian(unrelaxed_ts_key, target="local") is False
        assert local_backend.calls == []
        assert _rows_by_key(controller)[unrelaxed_ts_key].mode == "Muon only"

        # Confirming submits the unrelaxed TS as Muon only.
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "run")
        assert controller.ensure_and_run_muon_hessian(unrelaxed_ts_key, target="local") is True
        assert len(local_backend.calls) == 1

        # Relaxed TS previously configured as Full cell (not yet run) switches to Muon only and launches
        # without triggering the unrelaxed confirmation.
        definition = controller.ensure_definition([relaxed_ts_key])
        assert definition is not None
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload({}, (), {"phonon_scope": "full_cell"}),
        )
        assert _rows_by_key(controller)[relaxed_ts_key].mode == "Full cell"
        confirm_called: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda *_a, **_kw: confirm_called.append("called") or "cancel",
        )
        assert controller.ensure_and_run_muon_hessian(relaxed_ts_key, target="local") is True
        assert confirm_called == []
        assert len(local_backend.calls) == 2
        assert _rows_by_key(controller)[relaxed_ts_key].mode == "Muon only"

    def test_mode_only_change_on_completed_row_submits_with_real_move_aware_folder_resolver(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #1: plan_move must not hide a completed row's previous inputs from replacement."""

        from uuid import UUID

        from mufinder.app.workflow_controllers.base import RunAgainPlan, job_folder, job_seed

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                document,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(document, defn, key),
            )

        def _resolve_seed(job: Job) -> str:
            return job_seed(holders, job, _resolve_dir)

        resubmitted: list[list[UUID]] = []

        def _prepare_resub(jobs, **_where):
            resubmitted.append([job.id for job in jobs])
            return RunAgainPlan(
                start_again_job_ids=frozenset(job.id for job in jobs),
                apply=lambda _cont, restarted, _cleaned: [
                    setattr(job, "status", JobStatus.DEFINED) for job in restarted
                ],
            )

        local_backend = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local_backend,
            job_output_directory=_resolve_dir,
            job_seed_name=_resolve_seed,
            prepare_jobs_for_resubmission=_prepare_resub,
        )
        holders.append(controller)

        # Complete a Muon-only phonon run in seed_1.
        (job,) = controller.materialize([relaxed_ts_key])
        definition = controller.active_definition()
        assert definition is not None
        seed_1 = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        _ts_saddle_phonon_file(output_root / seed_1, seed_1, muon_freqs_cm=(-300.0, 1700.0, 2200.0))
        artifacts = collect_job_artifacts(output_root / seed_1, seed_1, want_phonon=True)
        built = controller.build_result(
            job, completed_castep_result(), CalculationRun(job_id=job.id), artifacts
        )
        job.status = JobStatus.COMPLETED
        _store_phonon_result(document, job, built.payload)
        assert _rows_by_key(controller)[relaxed_ts_key].status == "completed"

        # Change ONLY Mode (Muon only -> Full cell) and submit through the full submit cycle.
        params, advanced, extras = workflow_row_configuration(definition, relaxed_ts_key)
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload(params, advanced, {**dict(extras), "phonon_scope": "full_cell"}),
        )
        assert _rows_by_key(controller)[relaxed_ts_key].status == "edited"

        controller.submit([relaxed_ts_key], target="local")

        assert resubmitted == [[job.id]]
        assert len(local_backend.calls) == 1
        submitted_jobs, extras_sent = local_backend.calls[0]
        assert submitted_jobs == [job]
        assert "run_again" in extras_sent
        seed_2 = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        assert seed_2 != seed_1
        assert (output_root / seed_2 / f"{seed_2}.param").is_file()
        assert "PHONON_SUM_RULE_METHOD : NONE" not in (
            output_root / seed_2 / f"{seed_2}.param"
        ).read_text(encoding="utf-8")

    def test_unrelaxed_ts_on_magnetic_host_defaults_spin_polarized_and_writes_host_spins(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #3: magnetic host spins carry into unrelaxed TS defaults and .cell/.param."""

        service = ProjectService()
        document, output_root, _eq_key, _relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        host = document.structures[document.project.host_structure_id]
        host.properties["atomic_spins"] = [2.0, -2.0]

        controller = _quantum_document_controller(service, document, output_root)
        definition = controller.ensure_definition([unrelaxed_ts_key])
        assert definition is not None
        runtime = controller.runtime_configuration(definition, unrelaxed_ts_key)
        assert runtime["spin_polarized"] is True

        controller.materialize([unrelaxed_ts_key])
        seed = definition.parameters["job_seed_names_by_label"][unrelaxed_ts_key]
        cell_text = (output_root / seed / f"{seed}.cell").read_text(encoding="utf-8")
        param_text = (output_root / seed / f"{seed}.param").read_text(encoding="utf-8")
        assert "SPIN_POLARIZED : TRUE" in param_text
        assert "SPIN=2" in cell_text
        assert "SPIN=-2" in cell_text

        # Also verify a promoted spinless .ts peak on an AFM CoF2 2x1x1 host runs spin-polarized
        # with the geometrically mapped Co sublattice moments (Science review P1).
        from mufinder.castep_io.ts_parser import TransitionStateImage
        from mufinder.services.stopping_sites import promote_neb_peak_to_transition_state
        from mufinder.workflow.energy_barriers import NUDGED_ELASTIC_BAND_CALC_TYPE

        a_ang, c_ang, u = 4.695, 3.18, 0.306
        cof2_host = Structure(
            label="CoF2",
            lattice_vectors=[[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, c_ang]],
            species=["Co", "Co", "F", "F", "F", "F"],
            fractional_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [u, u, 0.0],
                [1.0 - u, 1.0 - u, 0.0],
                [0.5 + u, 0.5 - u, 0.5],
                [0.5 - u, 0.5 + u, 0.5],
            ],
            properties={"atomic_spins": [3.0, -3.0, 0.0, 0.0, 0.0, 0.0]},
        )
        document.structures[cof2_host.id] = cof2_host
        document.project.host_structure_id = cof2_host.id
        super_lat = np.asarray([[2.0 * a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, c_ang]])
        peak_species = tuple(["Co"] * 4 + ["F"] * 8 + ["H:mu"])
        peak_fracs = [
            [0.75, 0.5, 0.5],
            [0.0, 0.0, 0.0],
            [0.25, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            *[
                [(cell_x + pos[0]) / 2.0, pos[1], pos[2]]
                for cell_x in (0.0, 1.0)
                for pos in cof2_host.fractional_positions[2:]
            ],
            [0.25, 0.0, 0.5],
        ]
        carts = tuple(
            tuple(float(v) for v in (np.asarray(p) @ super_lat).tolist()) for p in peak_fracs
        )
        imgs = [
            TransitionStateImage(
                label=lbl,
                iteration=1,
                reaction_coordinate=rc,
                energy=e,
                lattice_vectors=tuple(tuple(float(v) for v in row) for row in super_lat.tolist()),
                species=peak_species,
                cartesian_positions=carts,
                forces=tuple((0.0, 0.0, 0.0) for _ in peak_species),
            )
            for lbl, rc, e in (("REA", 0.0, -200.0), ("TST", 0.5, -199.6), ("PRO", 1.0, -200.0))
        ]
        neb_res = Result(
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"barrier_height_eV": 0.4, "image_energies_eV": [-200.0, -199.6, -200.0]},
        )
        document.results[neb_res.id] = neb_res
        promoted = promote_neb_peak_to_transition_state(
            document, neb_res, images=imgs, label="cof2_ts"
        )
        defn_cof2 = controller.ensure_definition([promoted.source_key])
        assert defn_cof2 is not None
        assert (
            controller.runtime_configuration(defn_cof2, promoted.source_key)["spin_polarized"]
            is True
        )
        controller.materialize([promoted.source_key])
        cof2_seed = defn_cof2.parameters["job_seed_names_by_label"][promoted.source_key]
        cof2_param = (output_root / cof2_seed / f"{cof2_seed}.param").read_text(encoding="utf-8")
        cof2_cell = (output_root / cof2_seed / f"{cof2_seed}.cell").read_text(encoding="utf-8")
        assert "SPIN_POLARIZED : TRUE" in cof2_param
        assert cof2_cell.count("SPIN=3") == 2
        assert cof2_cell.count("SPIN=-3") == 2

    def test_moving_existing_phonon_job_preserves_shared_legacy_singlepoint_seed(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #4: moving an existing phonon job keeps its companion legacy singlepoint's seed."""

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        definition = controller.ensure_definition([relaxed_ts_key])
        assert definition is not None
        singlepoint = _bind_legacy_singlepoint(service, document, definition, relaxed_ts_key)
        (phonon,) = controller.materialize([relaxed_ts_key])
        original_seed = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        assert "singlepoint_seed_names_by_label" not in definition.parameters

        # Switch Mode -> planning moves the existing phonon job to a fresh seed folder.
        params, advanced, extras = workflow_row_configuration(definition, relaxed_ts_key)
        store_workflow_row_configuration(
            definition,
            relaxed_ts_key,
            row_settings_payload(params, advanced, {**dict(extras), "phonon_scope": "full_cell"}),
        )
        planned = controller.plan_jobs([relaxed_ts_key])
        assert planned == [phonon]
        accepted = controller.accept_submission(
            [relaxed_ts_key], None, planned, (), lambda _jobs: ([], [])
        )
        assert accepted is not None

        new_seed = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        assert new_seed != original_seed
        assert (
            definition.parameters["singlepoint_seed_names_by_label"][relaxed_ts_key]
            == original_seed
        )

        def resolve_seed(defn, key):
            return quantum_seed_name_for_key(document, defn, key)

        assert job_output_directory(document, singlepoint, quantum_seed_name=resolve_seed) == (
            output_root / original_seed
        )
        assert job_output_directory(document, phonon, quantum_seed_name=resolve_seed) == (
            output_root / new_seed
        )

    def test_geometry_invalidated_completed_row_requires_confirmation_before_replacing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Finding #5: replacing a geometry-invalidated completed phonon result requires confirmation."""

        from mufinder.app import workflow_table_utils
        from mufinder.app.workflow_controllers.base import RunAgainPlan, job_folder, job_seed

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                document,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(document, defn, key),
            )

        def _resolve_seed(job: Job) -> str:
            return job_seed(holders, job, _resolve_dir)

        local_backend = RecordingBackend()
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local_backend,
            job_output_directory=_resolve_dir,
            job_seed_name=_resolve_seed,
            prepare_jobs_for_resubmission=lambda jobs, **_where: RunAgainPlan(
                start_again_job_ids=frozenset(job.id for job in jobs),
                apply=lambda _cont, restarted, _cleaned: [
                    setattr(job, "status", JobStatus.DEFINED) for job in restarted
                ],
            ),
        )
        holders.append(controller)
        (job_ts,) = controller.materialize([relaxed_ts_key])
        definition = controller.active_definition()
        assert definition is not None
        seed = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        _ts_saddle_phonon_file(output_root / seed, seed, muon_freqs_cm=(-300.0, 1700.0, 2200.0))
        artifacts = collect_job_artifacts(output_root / seed, seed, want_phonon=True)
        built = controller.build_result(
            job_ts, completed_castep_result(), CalculationRun(job_id=job_ts.id), artifacts
        )
        job_ts.status = JobStatus.COMPLETED
        _store_phonon_result(document, job_ts, built.payload)

        # Shift the relaxed TS geometry without using Configure -> row becomes edited / (earlier).
        ts_cand = controller.candidate_by_key(relaxed_ts_key)
        assert ts_cand is not None
        ts_cand.structure.fractional_positions[-1] = [0.5, 0.31, 0.25]
        assert _rows_by_key(controller)[relaxed_ts_key].zpe_mark == "earlier"
        assert _rows_by_key(controller)[relaxed_ts_key].status == "edited"

        prompts: list[dict[str, object]] = []

        def _decline(_parent, title, text, choices, **kwargs):
            prompts.append({"title": title, "text": text, "choices": choices, **kwargs})
            return "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _decline)
        assert controller.pre_submit_check([relaxed_ts_key, eq_key]) is False
        assert len(prompts) == 1
        assert prompts[0]["title"] == "Replace earlier phonon result?"
        assert prompts[0]["default"] == "cancel"
        assert prompts[0]["escape"] == "cancel"
        assert prompts[0]["destructive"] == ("replace",)
        assert ("replace", "Replace and run") in prompts[0]["choices"]

        # Confirming replacement allows submission.
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "replace")
        assert controller.pre_submit_check([relaxed_ts_key]) is True
        controller.submit([relaxed_ts_key], target="local")
        assert len(local_backend.calls) == 1

        # A completed row whose parameters changed WITHOUT a geometry change does not re-prompt here.
        (job_eq,) = controller.materialize([eq_key])
        eq_seed = definition.parameters["job_seed_names_by_label"][eq_key]
        _ts_saddle_phonon_file(
            output_root / eq_seed, eq_seed, muon_freqs_cm=(1200.0, 1700.0, 2200.0)
        )
        eq_artifacts = collect_job_artifacts(output_root / eq_seed, eq_seed, want_phonon=True)
        eq_built = controller.build_result(
            job_eq, completed_castep_result(), CalculationRun(job_id=job_eq.id), eq_artifacts
        )
        job_eq.status = JobStatus.COMPLETED
        _store_phonon_result(document, job_eq, eq_built.payload)
        store_workflow_row_configuration(
            definition,
            eq_key,
            row_settings_payload({"cut_off_energy": ValueWithUnit(650.0, "eV")}, (), {}),
        )
        eq_prompts: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _parent, title, *_a, **_kw: eq_prompts.append(title) or "cancel",
        )
        assert controller.pre_submit_check([eq_key]) is True
        assert eq_prompts == []

    def test_removing_user_ionic_constraints_in_full_cell_mode_marks_row_edited(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #6: removing user-supplied Full cell IONIC_CONSTRAINTS marks the row edited."""

        from mufinder.app.workflow_controllers.base import job_folder, job_seed
        from mufinder.castep_io.types import BlockSection

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                document,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(document, defn, key),
            )

        def _resolve_seed(job: Job) -> str:
            return job_seed(holders, job, _resolve_dir)

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=_resolve_dir,
            job_seed_name=_resolve_seed,
        )
        holders.append(controller)
        definition = controller.ensure_definition([eq_key, relaxed_ts_key])
        assert definition is not None

        # Full cell row with user-supplied IONIC_CONSTRAINTS.
        constraint_block = BlockSection(
            name="IONIC_CONSTRAINTS",
            rows=((1, "Si", 1, 1.0, 0.0, 0.0),),
        )
        store_workflow_row_configuration(
            definition,
            eq_key,
            row_settings_payload(
                {"basis_precision": "FINE", "ionic_constraints": constraint_block},
                ("ionic_constraints",),
                {"phonon_scope": "full_cell"},
            ),
        )
        (eq_job, ts_job) = controller.materialize([eq_key, relaxed_ts_key])
        eq_job.status = JobStatus.COMPLETED
        ts_job.status = JobStatus.COMPLETED
        _store_phonon_result(
            document, eq_job, {"phonon_scope": "full_cell", "muon_zpe_total_eV": 0.4}
        )
        _store_phonon_result(
            document, ts_job, {"phonon_scope": "muon_only", "muon_zpe_total_eV": 0.3}
        )

        assert _rows_by_key(controller)[eq_key].status == "completed"
        # Untouched Muon-only row with workflow-generated constraints remains completed.
        assert _rows_by_key(controller)[relaxed_ts_key].status == "completed"

        # Removing user-supplied IONIC_CONSTRAINTS in Full cell mode must flip eq_key to edited.
        store_workflow_row_configuration(
            definition,
            eq_key,
            row_settings_payload({"basis_precision": "FINE"}, (), {"phonon_scope": "full_cell"}),
        )
        assert _rows_by_key(controller)[eq_key].status == "edited"

    def test_mixed_mode_selection_with_unrelaxed_ts_shows_mixed_locked_and_preserves_modes(
        self, qapp, tmp_path: Path
    ) -> None:
        """Finding #8: selecting Full cell + unrelaxed TS displays locked Mixed and preserves each mode."""

        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog

        service = ProjectService()
        document, output_root, eq_key, _relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        definition = controller.ensure_definition([eq_key, unrelaxed_ts_key])
        assert definition is not None

        req = controller.configure_request([eq_key, unrelaxed_ts_key])
        assert req is not None
        assert req.phonon_scope_mixed is True
        assert req.phonon_scope_locked is True
        unrelaxed_cand = controller.candidate_by_key(unrelaxed_ts_key)
        assert unrelaxed_cand is not None
        assert controller.site_names([unrelaxed_cand])[0] in req.phonon_scope_lock_reason
        assert "Configure relaxed and unrelaxed sites separately" in req.phonon_scope_lock_reason
        assert "Displacements depend on each site's mode" in req.intro_text

        dialog = QuantumCorrectionsConfigDialog(
            specs=controller.parameter_specs(),
            intro_text=req.intro_text,
            phonon_scope=req.phonon_scope,
            phonon_scope_mixed=req.phonon_scope_mixed,
            phonon_scope_locked=req.phonon_scope_locked,
            phonon_scope_lock_reason=req.phonon_scope_lock_reason,
        )
        try:
            assert not dialog._phonon_scope_combo.isEnabled()
            assert dialog._phonon_scope_combo.currentText() == "Mixed"
            assert dialog._phonon_scope_combo.toolTip() == req.phonon_scope_lock_reason
            assert dialog.phonon_scope_edited() is False
        finally:
            dialog.close()

        # Applying an unrelated edit leaves each row's mode untouched.
        controller.apply_configuration(
            [eq_key, unrelaxed_ts_key],
            configure_result({"cut_off_energy": ValueWithUnit(600.0, "eV")}),
            {},
        )
        assert controller.effective_phonon_scope(definition, eq_key) == "full_cell"
        assert controller.effective_phonon_scope(definition, unrelaxed_ts_key) == "muon_only"

    def test_historical_relaxed_ts_result_keeps_relaxed_verdict_after_reset_to_unrelaxed(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #9: historical relaxed Hessian keeps '(muon) (earlier)' even if live TS resets."""

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        (ts_job,) = controller.materialize([relaxed_ts_key])
        definition = controller.active_definition()
        assert definition is not None
        seed = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        _ts_saddle_phonon_file(output_root / seed, seed, muon_freqs_cm=(-310.0, 1900.0, 2100.0))
        artifacts = collect_job_artifacts(output_root / seed, seed, want_phonon=True)
        built = controller.build_result(
            ts_job, completed_castep_result(), CalculationRun(job_id=ts_job.id), artifacts
        )
        ts_job.status = JobStatus.COMPLETED
        _store_phonon_result(document, ts_job, built.payload)
        assert _rows_by_key(controller)[relaxed_ts_key].hessian == "1 imag (muon)"

        # Reset the TS site back to an unrelaxed candidate -> live candidate is UnrelaxedTransitionStateSource.
        from uuid import UUID

        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.source_candidates import SITE_KEY_CHARGE_STATE_PROPERTY

        site = document.sites[UUID(relaxed_ts_key)]
        site.properties[SITE_KEY_CHARGE_STATE_PROPERTY] = POSITIVE_MUON_CHARGE_STATE
        site.relaxation_run_id = None
        site.status = "candidate"
        site.initial_fractional_position = [0.5, 0.25, 0.25]

        row = _rows_by_key(controller)[relaxed_ts_key]
        assert row.zpe_mark == "earlier"
        assert row.hessian == "1 imag (muon) (earlier)"
        assert "unrelaxed estimate" not in row.hessian

    def test_refresh_view_resolves_candidates_once_without_per_row_lookup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Findings #10 & #6: refresh_view resolves eligible candidates once even with completed rows."""

        from mufinder.app.workflow_controllers.base import job_folder, job_seed

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                document,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(document, defn, key),
            )

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=_resolve_dir,
            job_seed_name=lambda job: job_seed(holders, job, _resolve_dir),
        )
        holders.append(controller)
        all_keys = [eq_key, relaxed_ts_key, unrelaxed_ts_key]
        controller.ensure_definition(all_keys)

        # First verify ready rows.
        calls = {"candidates": 0, "candidate_by_key": 0}
        orig_candidates = controller.candidates
        orig_by_key = controller.candidate_by_key

        def _counted_candidates():
            calls["candidates"] += 1
            return orig_candidates()

        def _counted_by_key(key: str):
            calls["candidate_by_key"] += 1
            return orig_by_key(key)

        monkeypatch.setattr(controller, "candidates", _counted_candidates)
        monkeypatch.setattr(controller, "candidate_by_key", _counted_by_key)

        controller.refresh_view()
        assert calls["candidates"] == 1
        assert calls["candidate_by_key"] == 0

        # Now materialize and complete all 3 rows with disk inputs + results, clear the edit cache,
        # and refresh again: completed-row checks must still reuse the single candidate pass.
        monkeypatch.setattr(controller, "candidates", orig_candidates)
        monkeypatch.setattr(controller, "candidate_by_key", orig_by_key)
        jobs = controller.materialize(all_keys)
        definition = controller.active_definition()
        assert definition is not None
        for row_key, job in zip(all_keys, jobs, strict=True):
            seed = definition.parameters["job_seed_names_by_label"][row_key]
            freqs = (1200.0, 1700.0, 2200.0) if row_key == eq_key else (-310.0, 1700.0, 2200.0)
            _ts_saddle_phonon_file(output_root / seed, seed, muon_freqs_cm=freqs)
            artifacts = collect_job_artifacts(output_root / seed, seed, want_phonon=True)
            built = controller.build_result(
                job, completed_castep_result(), CalculationRun(job_id=job.id), artifacts
            )
            job.status = JobStatus.COMPLETED
            _store_phonon_result(document, job, built.payload)
        controller._changed_since_run.clear()

        calls["candidates"] = 0
        calls["candidate_by_key"] = 0
        monkeypatch.setattr(controller, "candidates", _counted_candidates)
        monkeypatch.setattr(controller, "candidate_by_key", _counted_by_key)

        controller.refresh_view()
        assert calls["candidates"] == 1
        assert calls["candidate_by_key"] == 0

    def test_ensure_and_run_muon_hessian_returns_false_when_resubmission_cancelled_or_blocked(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding #11: ensure_and_run_muon_hessian returns True only when a job is dispatched."""

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )

        # Case 1: user cancels resubmission confirmation on an ended job -> returns False.
        local_cancelled = RecordingBackend()
        ctrl_cancelled = _quantum_document_controller(
            service,
            document,
            output_root,
            local_backend=local_cancelled,
            prepare_jobs_for_resubmission=lambda _jobs, **_where: None,
        )
        (ended_job,) = ctrl_cancelled.materialize([relaxed_ts_key])
        set_job_state(ended_job, "failed")
        assert ctrl_cancelled.ensure_and_run_muon_hessian(relaxed_ts_key, target="local") is False
        assert local_cancelled.calls == []

        # Case 2: jobs_free_to_start refuses the job (folder conflict) -> returns False.
        local_blocked = RecordingBackend()
        ctx = make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _d: output_root,
            local_backend=local_blocked,
        )
        ctrl_blocked = QuantumCorrectionsController(
            replace(ctx, jobs_free_to_start=lambda _jobs: []),
            _stub_quantum_deps(),
            _FakeQuantumView(),
        )
        assert ctrl_blocked.ensure_and_run_muon_hessian(relaxed_ts_key, target="local") is False
        assert local_blocked.calls == []

    def test_full_cell_run_with_user_constraints_and_sum_rule_none_stays_completed(
        self,
        tmp_path: Path,
    ) -> None:
        """Round 2 #1: recorded full_cell scope wins, and legacy fallback verifies full host freezing."""

        from mufinder.app.workflow_controllers.base import job_folder, job_seed
        from mufinder.app.workflow_controllers.quantum_corrections import (
            _phonon_scope_from_input_texts,
        )
        from mufinder.castep_io.input_diff import read_job_inputs
        from mufinder.castep_io.types import BlockSection

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                document,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(document, defn, key),
            )

        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=_resolve_dir,
            job_seed_name=lambda job: job_seed(holders, job, _resolve_dir),
        )
        holders.append(controller)
        definition = controller.ensure_definition([eq_key, relaxed_ts_key])
        assert definition is not None

        # Full cell job with user-supplied partial IONIC_CONSTRAINTS + FIX_COM : FALSE + PHONON_SUM_RULE_METHOD : NONE.
        partial_constraints = BlockSection(
            name="IONIC_CONSTRAINTS",
            rows=((1, "Si", 1, 1.0, 0.0, 0.0),),
        )
        store_workflow_row_configuration(
            definition,
            eq_key,
            row_settings_payload(
                {
                    "basis_precision": "FINE",
                    "ionic_constraints": partial_constraints,
                    "fix_com": False,
                    "phonon_sum_rule_method": "NONE",
                },
                ("ionic_constraints", "fix_com", "phonon_sum_rule_method"),
                {"phonon_scope": "full_cell"},
            ),
        )
        (eq_job, ts_job) = controller.materialize([eq_key, relaxed_ts_key])
        eq_job.status = JobStatus.COMPLETED
        ts_job.status = JobStatus.COMPLETED
        _store_phonon_result(
            document, eq_job, {"phonon_scope": "full_cell", "muon_zpe_total_eV": 0.4}
        )
        _store_phonon_result(
            document, ts_job, {"phonon_scope": "muon_only", "muon_zpe_total_eV": 0.3}
        )

        # With recorded scope present, Full cell row stays completed (NOT misclassified as muon_only).
        assert _rows_by_key(controller)[eq_key].status == "completed"

        # Even if phonon_scopes_by_label and Result.data['phonon_scope'] are both absent (legacy),
        # partial constraints do NOT look like muon_only, while true muon_only inputs DO.
        definition.parameters.pop("phonon_scopes_by_label", None)
        for res in document.results.values():
            if isinstance(res.data, dict):
                res.data.pop("phonon_scope", None)
        controller._changed_since_run.clear()

        eq_seed = definition.parameters["job_seed_names_by_label"][eq_key]
        ts_seed = definition.parameters["job_seed_names_by_label"][relaxed_ts_key]
        eq_inputs = read_job_inputs(output_root / eq_seed, eq_seed)
        ts_inputs = read_job_inputs(output_root / ts_seed, ts_seed)
        assert eq_inputs is not None and ts_inputs is not None
        assert _phonon_scope_from_input_texts(eq_inputs) == "full_cell"
        assert _phonon_scope_from_input_texts(ts_inputs) == "muon_only"
        assert _rows_by_key(controller)[eq_key].status == "completed"

    def test_mixed_mode_configure_dialog_validates_every_affected_row_against_muon_only_rules(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Round 2 #2: mixed Full cell + Muon only Configure validates each row against its mode."""

        from mufinder.app.workflow_controllers import quantum_corrections as qc_module
        from mufinder.app.workflow_dialogs import (
            PHONON_SCOPE_MUON_ONLY_LABEL,
            QuantumCorrectionsConfigDialog,
        )
        from mufinder.app.workflow_parameters import (
            kpoint_exclusive_hint,
            mixed_parameter_names,
            shared_parameter_values,
        )
        from mufinder.castep_io.types import BlockSection

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        definition = controller.ensure_definition([eq_key, relaxed_ts_key])
        assert definition is not None

        # Pre-store IONIC_CONSTRAINTS on the Full cell equilibrium row only.
        store_workflow_row_configuration(
            definition,
            eq_key,
            row_settings_payload(
                {
                    "basis_precision": "FINE",
                    "ionic_constraints": BlockSection(
                        name="IONIC_CONSTRAINTS",
                        rows=((1, "Si", 1, 1.0, 0.0, 0.0),),
                    ),
                },
                ("ionic_constraints",),
                {"phonon_scope": "full_cell"},
            ),
        )

        built_dialogs: list[QuantumCorrectionsConfigDialog] = []

        def _capture_dialog(build, request, **_kwargs):
            dialog = build(
                values=shared_parameter_values(request.row_values),
                preferred_exclusive=kpoint_exclusive_hint(request.row_values),
                advanced_names=tuple(sorted(request.advanced_names)),
                mixed_names=mixed_parameter_names(request.row_values),
            )
            built_dialogs.append(dialog)
            return None

        monkeypatch.setattr(qc_module, "run_source_configure_dialog", _capture_dialog)
        request = controller.configure_request([eq_key, relaxed_ts_key])
        assert request is not None
        controller.run_configure_dialog(request)
        (dialog,) = built_dialogs
        try:
            # 1. Keeping Mode as Mixed leaves Full cell's IONIC_CONSTRAINTS on Full cell only -> valid!
            assert dialog.phonon_scope() is None
            assert dialog.validate() == []

            # 2. Adding FIX_COM : TRUE while Mode stays Mixed must fail for the Muon only row!
            before_advanced = dialog.advanced_names()
            dialog.set_advanced_names((*before_advanced, "fix_com"))
            fix_com_editor = dialog._rows["fix_com"].editor
            if hasattr(fix_com_editor, "setCurrentText"):
                fix_com_editor.setCurrentText("True")
            elif hasattr(fix_com_editor, "setChecked"):
                fix_com_editor.setChecked(True)
            errs_mixed_fix_com = dialog.validate()
            assert any("FIX_COM" in err for err in errs_mixed_fix_com), errs_mixed_fix_com

            # Clear FIX_COM back to valid state.
            dialog.set_advanced_names(before_advanced)
            assert dialog.validate() == []

            # 3. Switching Mode to Muon only while eq_key retains untouched mixed IONIC_CONSTRAINTS
            #    must fail validation naming IONIC_CONSTRAINTS!
            muon_idx = dialog._phonon_scope_combo.findText(PHONON_SCOPE_MUON_ONLY_LABEL)
            assert muon_idx >= 0
            dialog._phonon_scope_combo.setCurrentIndex(muon_idx)
            errs_switch = dialog.validate()
            assert any("IONIC_CONSTRAINTS" in err for err in errs_switch), errs_switch
        finally:
            dialog.close()

    def test_ensure_and_run_muon_hessian_cancelled_dialog_and_never_launches_full_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Round 2 #3 & #4: cancelled final dialog returns False; completed/active Full cell never launches as Full cell."""

        from mufinder.app import workflow_table_utils
        from mufinder.app.workflow_controllers.base import RunAgainPlan, job_folder, job_seed

        service = ProjectService()
        document, output_root, _eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )

        # 1. Cancelled final submission dialog (RecordingBackend(accept=False)) returns False.
        cancelled_backend = RecordingBackend(accept=False)
        ctrl_cancel = _quantum_document_controller(
            service, document, output_root, local_backend=cancelled_backend
        )
        assert ctrl_cancel.ensure_and_run_muon_hessian(relaxed_ts_key, target="local") is False
        assert len(cancelled_backend.calls) == 1

        # 2. Completed Full cell TS row (even with edited parameters so it is otherwise submittable!):
        #    declining replacement returns False and NEVER submits a Full cell job.
        service2 = ProjectService()
        doc2, root2, _eq2, ts_key2, _unrel2 = _host_with_eq_and_ts(service2, tmp_path / "full")
        holders: list[QuantumCorrectionsController] = []

        def _resolve_dir(job: Job) -> Path | None:
            return job_folder(
                holders,
                doc2,
                job,
                quantum_seed_name=lambda defn, key: quantum_seed_name_for_key(doc2, defn, key),
            )

        local2 = RecordingBackend(accept=True)
        ctrl2 = _quantum_document_controller(
            service2,
            doc2,
            root2,
            local_backend=local2,
            job_output_directory=_resolve_dir,
            job_seed_name=lambda job: job_seed(holders, job, _resolve_dir),
            prepare_jobs_for_resubmission=lambda jobs, **_where: RunAgainPlan(
                start_again_job_ids=frozenset(job.id for job in jobs),
                apply=lambda _cont, restarted, _cleaned: [
                    setattr(job, "status", JobStatus.DEFINED) for job in restarted
                ],
            ),
        )
        holders.append(ctrl2)
        defn2 = ctrl2.ensure_definition([ts_key2])
        assert defn2 is not None
        store_workflow_row_configuration(
            defn2, ts_key2, row_settings_payload({}, (), {"phonon_scope": "full_cell"})
        )
        (full_job,) = ctrl2.materialize([ts_key2])
        full_seed = defn2.parameters["job_seed_names_by_label"][ts_key2]
        _ts_saddle_phonon_file(root2 / full_seed, full_seed, muon_freqs_cm=(-300.0, 1700.0, 2200.0))
        artifacts = collect_job_artifacts(root2 / full_seed, full_seed, want_phonon=True)
        built = ctrl2.build_result(
            full_job, completed_castep_result(), CalculationRun(job_id=full_job.id), artifacts
        )
        full_job.status = JobStatus.COMPLETED
        _store_phonon_result(doc2, full_job, built.payload)
        # Edit cut_off_energy so the Full cell row is ready/edited — must still NOT launch Full cell!
        store_workflow_row_configuration(
            defn2,
            ts_key2,
            row_settings_payload(
                {"cut_off_energy": ValueWithUnit(650.0, "eV")}, (), {"phonon_scope": "full_cell"}
            ),
        )

        prompts: list[dict[str, object]] = []

        def _decline(_parent, title, text, choices, **kwargs):
            prompts.append({"title": title, "text": text, "choices": choices, **kwargs})
            return "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _decline)
        assert ctrl2.ensure_and_run_muon_hessian(ts_key2, target="local") is False
        assert local2.calls == []
        assert len(prompts) == 1
        assert prompts[0]["title"] == "Replace full-cell phonon result?"
        assert prompts[0]["default"] == "cancel"
        assert prompts[0]["escape"] == "cancel"
        assert ctrl2.effective_phonon_scope(defn2, ts_key2) == "full_cell"

        # Confirming switches to Muon only and dispatches a Muon-only job in a fresh folder.
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_kw: "switch")
        assert ctrl2.ensure_and_run_muon_hessian(ts_key2, target="local") is True
        assert len(local2.calls) == 1
        assert ctrl2.effective_phonon_scope(defn2, ts_key2) == "muon_only"
        new_seed = defn2.parameters["job_seed_names_by_label"][ts_key2]
        assert new_seed != full_seed
        assert "PHONON_SUM_RULE_METHOD : NONE" in (
            root2 / new_seed / f"{new_seed}.param"
        ).read_text(encoding="utf-8")

        # 3. Active Full cell job -> returns False immediately without switching or submitting.
        store_workflow_row_configuration(
            defn2, ts_key2, row_settings_payload({}, (), {"phonon_scope": "full_cell"})
        )
        set_job_state(full_job, "running")
        assert ctrl2.ensure_and_run_muon_hessian(ts_key2, target="local") is False
        assert len(local2.calls) == 1

    def test_missing_hessians_go_in_one_submission_as_muon_only_rows(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answered_choices: list[dict[str, object]],
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )

        outcomes = controller.run_missing_muon_hessians([relaxed_ts_key, eq_key], target="local")

        assert [(item.source_key, item.outcome) for item in outcomes] == [
            (relaxed_ts_key, "submitted"),
            (eq_key, "submitted"),
        ]
        assert answered_choices == []
        assert len(backend.calls) == 1
        assert len(backend.calls[0][0]) == 2
        rows = _rows_by_key(controller)
        # A stopping site defaults to Full cell on this page; from the card it is a muon-only Hessian.
        assert rows[eq_key].mode == "Muon only"
        assert rows[relaxed_ts_key].mode == "Muon only"
        assert set(_phonon_scope_by_key(controller).values()) == {"muon_only"}

    def test_a_source_with_a_row_or_a_job_is_never_submitted_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        controller.run_missing_muon_hessians([eq_key], target="local")
        controller.ensure_definition([relaxed_ts_key])
        backend.calls.clear()

        outcomes = controller.run_missing_muon_hessians([eq_key, relaxed_ts_key], target="local")

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("skipped", "already in Quantum Corrections"),
            ("skipped", "already in Quantum Corrections"),
        ]
        assert backend.calls == []

    def test_an_unrelaxed_saddle_is_asked_about_once_and_left_out_when_declined(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answered_choices: list[dict[str, object]],
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, unrelaxed_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )

        outcomes = controller.run_missing_muon_hessians([unrelaxed_key, eq_key], target="local")

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("skipped", "not relaxed"),
            ("submitted", ""),
        ]
        (question,) = answered_choices
        assert question["title"] == "Run unrelaxed transition-state pre-screen?"
        assert controller.site_name(unrelaxed_key) in str(question["text"])
        # With others going ahead, the safe answer says what it does.
        assert question["choices"] == [("run", "Run pre-screen"), ("cancel", "Skip pre-screen")]
        assert (question["default"], question["escape"]) == ("cancel", "cancel")
        assert unrelaxed_key not in _rows_by_key(controller)
        assert len(backend.calls) == 1

    def test_an_unrelaxed_saddle_alone_is_cancelled_by_the_pre_screen_question(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answered_choices: list[dict[str, object]],
    ) -> None:
        service = ProjectService()
        document, output_root, _eq, _relaxed, unrelaxed_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )

        (outcome,) = controller.run_missing_muon_hessians([unrelaxed_key], target="local")

        assert (outcome.outcome, outcome.reason) == ("skipped", "not relaxed")
        assert answered_choices[0]["choices"] == [("run", "Run pre-screen"), ("cancel", "Cancel")]
        assert backend.calls == []
        assert unrelaxed_key not in {row.key for row in controller.listed_rows()}

    def test_several_neb_peaks_are_listed_with_the_tolerance_each_band_reached(
        self, tmp_path: Path, answered_choices: list[dict[str, object]]
    ) -> None:
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, output_root, _eq, _relaxed, first = _host_with_eq_and_ts(service, tmp_path)
        second = create_transition_state_site(document, (0.25, 0.5, 0.25), label="peak").source_key
        mark_converged_neb_peak(document, first, force_tolerance=0.08)
        mark_converged_neb_peak(document, second)
        controller = _quantum_document_controller(service, document, output_root)
        controller.ensure_definition([first, second])

        assert controller.pre_submit_check([first, second]) is False

        (question,) = answered_choices
        assert str(question["text"]).startswith(
            "2 selected sites are climbing images of converged NEB calculations, with the force "
            f"tolerance each band reached: {controller.site_name(first)} to 0.08 eV/Å, "
            f"{controller.site_name(second)}.\n\n"
        )

    @pytest.mark.parametrize("accepted", ["Run pre-screen", "Run Hessian", "both"])
    def test_neb_peaks_and_unrelaxed_saddles_in_one_batch_are_asked_about_apart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: str
    ) -> None:
        from mufinder.app import workflow_table_utils
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, output_root, _eq, _relaxed, unrelaxed_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        peak_key = create_transition_state_site(
            document, (0.25, 0.5, 0.25), label="peak"
        ).source_key
        mark_converged_neb_peak(document, peak_key)
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        asked: list[tuple[str, str]] = []

        def _answer(_parent, _title, _text, choices, **_kwargs):
            (_run, run_label), (_cancel, safe_label) = choices
            asked.append((run_label, safe_label))
            return "run" if accepted in (run_label, "both") else "cancel"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _answer)

        outcomes = controller.run_missing_muon_hessians([unrelaxed_key, peak_key], target="local")

        # Once each; what the second safe answer does depends on what still goes on.
        assert asked == [
            ("Run pre-screen", "Skip pre-screen"),
            ("Run Hessian", "Cancel" if accepted == "Run Hessian" else "Skip Hessian"),
        ]
        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("skipped", "not relaxed") if accepted == "Run Hessian" else ("submitted", ""),
            ("skipped", "not confirmed") if accepted == "Run pre-screen" else ("submitted", ""),
        ]

    def test_an_accepted_pre_screen_is_submitted_without_asking_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, unrelaxed_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        from mufinder.app import workflow_table_utils

        questions: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _parent, title, *_args, **_kwargs: questions.append(title) or "run",
        )

        outcomes = controller.run_missing_muon_hessians([unrelaxed_key, eq_key], target="local")

        assert [item.outcome for item in outcomes] == ["submitted", "submitted"]
        assert len(questions) == 1
        assert _rows_by_key(controller)[unrelaxed_key].mode == "Muon only"

    def test_a_dismissed_submission_dialog_submits_and_lists_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(accept=False)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )

        outcomes = controller.run_missing_muon_hessians([eq_key, relaxed_ts_key], target="local")

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("refused", "not submitted"),
            ("refused", "not submitted"),
        ]
        assert len(backend.calls) == 1
        assert controller.listed_rows() == []
        # Run again after dismissing: both still missing, both go.
        backend.accept = True
        backend.start = True
        again = controller.run_missing_muon_hessians([eq_key, relaxed_ts_key], target="local")
        assert [item.outcome for item in again] == ["submitted", "submitted"]

    def test_a_source_that_changed_while_the_dialog_was_open_is_left_out_at_acceptance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        asked: list[list[str]] = []

        def _recheck(keys) -> dict[str, str]:
            # The first time the batch is asked it applies; at acceptance the saddle was reclassified.
            asked.append(list(keys))
            if len(asked) > 1 and relaxed_ts_key in keys:
                return {relaxed_ts_key: "no longer part of this hop"}
            return {}

        outcomes = controller.run_missing_muon_hessians(
            [relaxed_ts_key, eq_key], target="local", recheck=_recheck
        )

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("skipped", "no longer part of this hop"),
            ("submitted", ""),
        ]
        assert set(_rows_by_key(controller)) >= {eq_key}
        assert relaxed_ts_key not in {row.key for row in controller.listed_rows()}
        definition = controller.active_definition()
        assert definition is not None
        assert relaxed_ts_key not in definition.parameters["phonon_job_ids_by_label"]

    def test_everything_left_out_at_acceptance_starts_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        asked: list[list[str]] = []

        def _recheck(keys) -> dict[str, str]:
            asked.append(list(keys))
            return {key: "no longer missing" for key in keys} if len(asked) > 1 else {}

        (outcome,) = controller.run_missing_muon_hessians(
            [eq_key], target="local", recheck=_recheck
        )

        assert (outcome.outcome, outcome.reason) == ("skipped", "no longer missing")
        assert controller.listed_rows() == []
        assert not any(job.calc_type == QUANTUM_PHONON_CALC_TYPE for job in document.jobs.values())

    def test_a_full_cell_endpoint_result_is_never_replaced_by_a_batch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        controller.ensure_definition([eq_key])
        (job,) = controller.materialize([eq_key])
        set_job_state(job, JobStatus.COMPLETED)

        (outcome,) = controller.run_missing_muon_hessians([eq_key], target="local")

        assert outcome.outcome == "skipped"
        assert backend.calls == []
        assert _phonon_scope_by_key(controller).get(eq_key, "full_cell") == "full_cell"

    def test_the_pages_own_submission_of_a_stopping_site_stays_full_cell_after_a_batch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        controller.run_missing_muon_hessians([relaxed_ts_key], target="local")

        controller.ensure_definition([eq_key])

        assert _rows_by_key(controller)[eq_key].mode == "Full cell"

    def test_configure_and_run_a_row_by_key_refuse_a_source_the_page_does_not_list(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )

        assert controller.configure_row(eq_key) is False
        assert controller.run_row(eq_key, target="local") is False
        assert backend.calls == []

        controller.ensure_definition([eq_key])
        (job,) = controller.materialize([eq_key])
        # The row holds a job: an action bound to no job, or to another, is refused.
        assert controller.shows_row(eq_key, job.id) is True
        assert controller.configure_row(eq_key) is False
        assert controller.run_row(eq_key, target="local", job_id=uuid4()) is False
        assert backend.calls == []
        assert controller.run_row(eq_key, target="local", job_id=job.id) is True
        assert len(backend.calls) == 1

    def test_showing_a_job_the_page_has_no_row_for_selects_no_other_row(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, _relaxed, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        controller.ensure_definition([eq_key])

        assert controller.show_row(eq_key, uuid4()) is False

    def test_cancel_by_key_acts_only_on_the_job_the_row_shows_while_it_runs(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        cancelled: list[list[object]] = []

        class _Window:
            def __getattr__(self, _name):
                return lambda *_args, **_kwargs: None

            def cancel_jobs(self, jobs, **_kw):
                cancelled.append(list(jobs))

        controller = _quantum_document_controller(service, document, output_root, window=_Window())
        controller.ensure_definition([eq_key, relaxed_ts_key])
        eq_job, ts_job = controller.materialize([eq_key, relaxed_ts_key])
        set_job_state(eq_job, JobStatus.ACTIVE)

        assert controller.cancel_row_job(relaxed_ts_key, eq_job.id) is False
        assert controller.cancel_row_job(relaxed_ts_key, ts_job.id) is False  # not running
        assert controller.cancel_row_job(eq_key, eq_job.id) is True
        assert cancelled == [[eq_job]]
        set_job_state(eq_job, JobStatus.ENDED)
        assert controller.cancel_row_job(eq_key, eq_job.id) is False
        assert (
            controller.site_name(eq_key)
            == controller.site_names([controller.candidate_by_key(eq_key)])[0]
        )
        assert controller.site_name("no-such-key") == "'no-such-key'"

    def test_a_source_whose_geometry_moved_while_the_dialog_was_open_is_left_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=RecordingBackend(start=True)
        )
        real_describe = controller.describe_rows

        def _relaxed_meanwhile(keys, **kwargs):
            described = real_describe(keys, **kwargs)
            if described is None or controller.planned_for_key(relaxed_ts_key) is None:
                return described
            # At acceptance the saddle reads as relaxed again by another run.
            active, root, rows = described
            rows = [
                (
                    key,
                    replace(
                        spec, provenance={**spec.provenance, "source_relaxation_run_id": "newer"}
                    )
                    if key == relaxed_ts_key
                    else spec,
                    job,
                )
                for key, spec, job in rows
            ]
            return active, root, rows

        monkeypatch.setattr(controller, "describe_rows", _relaxed_meanwhile)

        outcomes = controller.run_missing_muon_hessians([relaxed_ts_key, eq_key], target="local")

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("skipped", "its geometry changed"),
            ("submitted", ""),
        ]
        assert relaxed_ts_key not in {row.key for row in controller.listed_rows()}

    @pytest.mark.parametrize("left", [JobStatus.ENDED, JobStatus.DEFINED])
    def test_a_hessian_the_runner_did_not_take_is_not_reported_submitted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: JobStatus
    ) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        holder: dict[str, object] = {}

        def _runner(jobs, **kwargs):
            accept_submission(jobs, kwargs)
            # The runner takes the stopping site's job; the saddle's it fails or skips.
            controller = holder["controller"]
            for job in jobs:
                failed = controller.key_for_job(job.id) == relaxed_ts_key
                set_job_state(job, left if failed else JobStatus.ACTIVE)

        controller = _quantum_document_controller(
            service, document, output_root, local_backend=_runner
        )
        holder["controller"] = controller

        outcomes = controller.run_missing_muon_hessians([eq_key, relaxed_ts_key], target="local")

        assert [(item.outcome, item.reason) for item in outcomes] == [
            ("submitted", ""),
            ("refused", "did not start"),
        ]

    def test_a_running_legacy_singlepoint_of_an_earlier_definition_is_not_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.domain.models import CalculationDefinition
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        backend = RecordingBackend(start=True)
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=backend
        )
        earlier = controller.active_definition()
        assert earlier is not None
        _bind_legacy_singlepoint(service, document, earlier, eq_key, status=JobStatus.ACTIVE)
        newer = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"configuration": {"selected_sources": [relaxed_ts_key]}},
        )
        newer.created_at = earlier.created_at + timedelta(days=1)
        document.calculations[newer.id] = newer
        assert controller.active_definition() is newer

        assert controller.missing_hessian_reason(eq_key) == "already has a Hessian job"
        (outcome,) = controller.run_missing_muon_hessians([eq_key], target="local")
        assert outcome.outcome == "skipped"
        assert backend.calls == []

    def test_a_finished_legacy_singlepoint_leaves_its_hessian_missing(self, tmp_path: Path) -> None:
        from mufinder.domain.models import CalculationDefinition
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        earlier = controller.active_definition()
        assert earlier is not None
        _bind_legacy_singlepoint(service, document, earlier, eq_key, status=JobStatus.COMPLETED)
        newer = CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"configuration": {"selected_sources": [relaxed_ts_key]}},
        )
        newer.created_at = earlier.created_at + timedelta(days=1)
        document.calculations[newer.id] = newer

        # A finished singlepoint is no Hessian: a phonon job may follow it.
        assert controller.missing_hessian_reason(eq_key) == ""

    def test_the_hessian_scope_is_the_mode_the_row_or_job_runs_with(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(
            service, document, output_root, local_backend=RecordingBackend(start=True)
        )
        assert controller.hessian_scope(eq_key) == ""

        controller.ensure_definition([eq_key])
        # Staged on this page, a stopping site runs in the full cell.
        assert controller.hessian_scope(eq_key) == "Full cell"

        (outcome,) = controller.run_missing_muon_hessians([relaxed_ts_key], target="local")
        assert outcome.outcome == "submitted"
        (job,) = controller.jobs_for_keys([relaxed_ts_key])
        assert controller.hessian_scope(relaxed_ts_key, job.id) == "Muon only"
        assert controller.hessian_scope(relaxed_ts_key, uuid4()) == ""

    def test_quantum_controller_repairs_stale_phonon_job_label_and_output_folder(
        self,
        tmp_path: Path,
    ) -> None:
        """Materializing reuses a stale UUID-suffixed phonon job, repairs its label and resolves its folder."""

        service = ProjectService()
        document, _definition, candidates, output_root = _seed_quantum_document(service, tmp_path)
        site_key = next(iter(candidates))
        resolve_dir = _resolve_quantum_directory(document)
        controller = _quantum_document_controller(
            service,
            document,
            output_root,
            job_output_directory=resolve_dir,
        )

        definition = controller.ensure_definition([site_key])
        assert definition is not None
        stale_job = service.add_job(
            document,
            label=f"quantum_phonon_siteA_{site_key[:8]}",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        definition.parameters["phonon_job_ids_by_label"] = {site_key: str(stale_job.id)}

        jobs = controller.materialize([site_key])

        assert [job.id for job in jobs] == [stale_job.id]
        assert stale_job.label == "quantum_phonon_siteA"
        assert definition.parameters["phonon_job_ids_by_label"][site_key] == str(stale_job.id)
        output_dir = resolve_dir(stale_job)
        assert output_dir is not None
        assert output_dir.name == "quantum_siteA"

    def test_answering_rows_once_reads_quantum_listed_rows_and_orphans_once_per_block(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Inside answering_rows_once, Quantum key_for_job reads listed rows, results and orphans once."""

        from mufinder.services.source_candidates import job_row_key, result_row_key

        service = ProjectService()
        document, output_root, eq_key, relaxed_ts_key, _unrelaxed_ts_key = _host_with_eq_and_ts(
            service, tmp_path
        )
        controller = _quantum_document_controller(service, document, output_root)
        listed_keys = [eq_key, relaxed_ts_key]
        listed_jobs = controller.materialize(listed_keys)
        for job in listed_jobs:
            set_job_state(job, "failed")

        # Add a completed orphan phonon result and an ended orphan phonon job bound to an ineligible key.
        orphan_done = service.add_job(
            document,
            label="quantum_orphan_done",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        orphan_done.status = JobStatus.COMPLETED
        orphan_run = CalculationRun(job_id=orphan_done.id, status=JobStatus.COMPLETED)
        document.runs[orphan_run.id] = orphan_run
        orphan_result = Result(
            calculation_run_id=orphan_run.id,
            result_type=QUANTUM_PHONON_CALC_TYPE,
            data={"zpe_eV": 0.4},
        )
        document.results[orphan_result.id] = orphan_result
        orphan_run.result_id = orphan_result.id

        orphan_failed = service.add_job(
            document,
            label="quantum_orphan_failed",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        set_job_state(orphan_failed, "failed")
        definition = controller.active_definition()
        assert definition is not None
        definition.parameters["phonon_job_ids_by_label"]["missing_site_key"] = str(orphan_failed.id)

        counts = {"listed_rows": 0, "candidates": 0, "newest_results": 0, "definitions": 0}
        orig_listed = controller.listed_rows
        orig_candidates = controller.candidates
        orig_newest = controller.newest_results
        orig_definitions = controller.definitions

        def counted_listed(*args, **kwargs):
            counts["listed_rows"] += 1
            return orig_listed(*args, **kwargs)

        def counted_candidates(*args, **kwargs):
            counts["candidates"] += 1
            return orig_candidates(*args, **kwargs)

        def counted_newest(*args, **kwargs):
            counts["newest_results"] += 1
            return orig_newest(*args, **kwargs)

        def counted_definitions(*args, **kwargs):
            counts["definitions"] += 1
            return orig_definitions(*args, **kwargs)

        monkeypatch.setattr(controller, "listed_rows", counted_listed)
        monkeypatch.setattr(controller, "candidates", counted_candidates)
        monkeypatch.setattr(controller, "newest_results", counted_newest)
        monkeypatch.setattr(controller, "definitions", counted_definitions)

        with controller.answering_rows_once():
            for _pass in range(2):
                assert [controller.key_for_job(job.id) for job in listed_jobs] == listed_keys
                assert controller.key_for_job(orphan_done.id) == result_row_key(orphan_result.id)
                assert controller.key_for_job(orphan_failed.id) == job_row_key(orphan_failed.id)

        assert counts["listed_rows"] == 1
        assert counts["candidates"] == 1
        assert counts["newest_results"] == 1
        # active_definition() once during index build + definitions() once for def_and_key_by_job.
        assert counts["definitions"] <= 2

        # Outside the block the index is cleared.
        assert controller.key_for_job(listed_jobs[0].id) == listed_keys[0]
        assert counts["listed_rows"] == 2
