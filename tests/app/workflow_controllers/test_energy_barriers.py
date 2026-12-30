"""Tests for :class:`EnergyBarriersController`.

Covers the lazily created view, the ``.ts`` result payload, source-key
materialization, ``NUM_FARMS`` rendering and ``validate_artifacts``.
"""

from __future__ import annotations

import copy
import json
import re

import dataclasses

from datetime import timedelta
from functools import partial
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

from mufinder.app.workflow_dialogs import (
    NudgedElasticBandConfigDialog,
    run_source_configure_dialog,
)
from mufinder.app.workflow_parameters import mixed_parameter_names
from mufinder.app.workflow_controllers.energy_barrier_card import hop_card_model
from mufinder.castep_io.types import BlockSection, ValueWithUnit

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition as _CalculationDefinition
from mufinder.domain.models import CalculationRun
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.project_service import ProjectService
from mufinder.domain.models import Result as _Result
from mufinder.science.energy_barriers import (
    HopSymmetry,
    MagneticCounterpart,
    TransitionStateDiscovery,
    hop_cartesian_vector,
)
from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
from mufinder.domain.models import Structure as _Structure
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    TRANSITION_STATE_SEARCH_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
)

import mufinder.app.workflow_controllers.energy_barriers as energy_barriers_controller_module
from mufinder.app.workflow_controllers.energy_barriers import (
    EnergyBarriersController,
    EnergyBarriersDeps,
    MAGNETIC_COUNTERPART_TOOLTIP,
    magnetic_counterpart_note,
)

from tests.support.jobs import set_job_state
from tests.support.parameter_dialogs import record_parameter_dialog_intros
from tests.support.structures import fcc_cu_host
from tests.support.energy_barriers import (
    NEB_TS_FIXTURE as _NEB_TS_FIXTURE,
    FakeMuonHessianOwner,
    FakeSaddleRelaxationOwner,
    bind_muon_hessian,
    seed_unrelaxed_transition_state,
    write_neb_log,
    add_band as _add_band,
    neb_job as _neb_job,
    attach_comparable_relaxation_rows as _attach_comparable_relaxation_rows,
    attach_endpoint_energies_and_zpe as _attach_endpoint_energies_and_zpe,
    seed_energy_barriers_document as _seed_energy_barriers_document,
    seed_relaxed_transition_state as _seed_relaxed_transition_state,
)
from tests.support.controllers import (
    RecordingSweepWindow,
    start_again_by_reset,
    configure_result,
    RecordingBackend,
    completed_castep_result,
    make_context,
    no_artifacts,
)


# --------------------------------------------------------------------------- #
# Energy barriers (NEB): the LAST of the seven migrations. Distinguished by
# source-key provenance, IDPP intermediate interpolation in materialize, a ``.ts``
# transition-state ``build_result`` payload, and a LAZILY-CREATED view reached via
# a ``view_getter`` (the only sanctioned constructor-shape deviation). These tests
# pin: the view_getter no-ops before creation (refresh and result dispatch both
# work with no view), the ``.ts`` payload, and source-key materialize.
# --------------------------------------------------------------------------- #


class _FakeExplorerView:
    """Minimal TransitionStateExplorerWidget stand-in for controller tests."""

    def __init__(self) -> None:
        self.hops_calls: list[dict] = []
        self.hop_candidates_calls: list[tuple[str, tuple]] = []
        self.discovering_calls: list[tuple[str, bool]] = []
        self.saved_calls: list[tuple[list, str | None]] = []
        self.cluster_available_calls: list[bool] = []
        self.selected_site_id: str | None = None
        self.active_hop_key: str = ""
        self.clear_calls: int = 0
        self.failures: dict[str, str] = {}
        self.unavailable: dict[str, str] = {}
        self.hop_symmetries: dict[str, object] = {}
        self.catalogue_sites: dict[str, object] = {}

    def clear(self) -> None:
        self.clear_calls += 1
        self.hops_calls.append({"hops": []})
        self.saved_calls.append(([], None))
        self.selected_site_id = None
        self.active_hop_key = ""

    def set_hops(self, hops, **kwargs) -> None:
        hop_list = list(hops)
        self.hops_calls.append({"hops": hop_list, **kwargs})
        keys = [h.key for h in hop_list]
        if self.active_hop_key not in keys:
            self.active_hop_key = keys[0] if keys else ""

    def set_hop_candidates(self, hop_key: str, candidates, **kwargs) -> None:
        self.hop_candidates_calls.append((hop_key, tuple(candidates)))
        self.hop_symmetries[hop_key] = kwargs.get("hop_symmetry")
        self.catalogue_sites[hop_key] = kwargs.get("catalogue_sites")
        self.failures.pop(hop_key, None)
        self.unavailable.pop(hop_key, None)

    def set_hop_discovering(self, hop_key: str, discovering: bool) -> None:
        self.discovering_calls.append((hop_key, discovering))
        if discovering:
            self.failures.pop(hop_key, None)

    def set_hop_discovery_failed(self, hop_key: str, reason: str) -> None:
        self.failures[hop_key] = reason

    def set_hop_unavailable(self, hop_key: str, reason: str) -> None:
        self.unavailable[hop_key] = reason

    def discovery_failed_for(self, hop_key: str) -> bool:
        return hop_key in self.failures

    def select_hop(self, hop_key: str) -> None:
        self.active_hop_key = hop_key

    def set_saved_transition_states(self, rows, *, selected_site_id=None) -> None:
        self.saved_calls.append((list(rows), selected_site_id))
        if selected_site_id is not None:
            self.selected_site_id = selected_site_id

    def set_cluster_available(self, available: bool) -> None:
        self.cluster_available_calls.append(available)

    def selected_saved_site_id(self) -> str | None:
        return self.selected_site_id

    def selected_hop_key(self) -> str:
        return self.active_hop_key


class _FakeEnergyBarriersView:
    """Minimal EnergyBarriersWidget stand-in for controller tests.

    ``choose_open`` is whether the Choose transition state dialog is on screen,
    which is when the controller discovers candidate loci.
    """

    def __init__(self, *, choose_open: bool = True) -> None:
        self.endpoint_calls: list[dict] = []
        self.sources: list[list] = []
        self.neb_previews: list[dict] = []
        self.path_previews: list[dict] = []
        self.cleared_previews: list[str | None] = []
        self.path_symmetry_notes: list[str] = []
        self.counterpart_notes: list[tuple] = []
        self.cards: list[object] = []
        self.transition_state_explorer = _FakeExplorerView()
        self.choose_open = choose_open
        self.current_key = ""
        self.opened_for: list[str] = []

    def choose_dialog_open(self) -> bool:
        return self.choose_open

    def open_choose_dialog(self, hop_key: str = "") -> None:
        self.choose_open = True
        self.opened_for.append(hop_key)

    def current_hop_key(self) -> str:
        return self.current_key

    def row_for_key(self, key: str):
        rows = self.sources[-1] if self.sources else []
        return next((row for row in rows if row.key == key), None)

    def row_status_for_key(self, key: str) -> str:
        # As the page reads it: a stale row's status is "stale".
        row = self.row_for_key(key)
        if row is None:
            return ""
        return "stale" if row.stale or row.saddle_stale else row.status

    def set_hop_card(self, model) -> None:
        self.cards.append(model)

    def set_path_symmetry_note(self, text: str) -> None:
        self.path_symmetry_notes.append(text)

    def set_magnetic_counterpart_notes(self, notes) -> None:
        self.counterpart_notes.append(tuple(notes))

    def set_endpoints(self, **kwargs) -> None:
        self.endpoint_calls.append(kwargs)

    def set_sources(self, rows) -> None:
        self.sources.append(list(rows))

    def set_neb_preview(self, **kwargs) -> None:
        self.neb_previews.append(kwargs)

    def set_path_preview(self, **kwargs) -> None:
        self.path_previews.append(kwargs)

    def clear_neb_preview(self, *, message: str | None = None) -> None:
        self.cleared_previews.append(message)


def _stub_energy_barriers_deps(**overrides) -> EnergyBarriersDeps:
    base = dict(
        handle_structure_host_mismatch=lambda _mismatch: True,
        handle_site_host_mismatch=lambda _mismatch: True,
        show_warning=lambda _title, _text: None,
        dialog_parent=lambda: None,
    )
    base.update(overrides)
    return EnergyBarriersDeps(**base)


def _path_removal_page(tmp_path: Path, *, file_answer: str | None = "delete"):
    """Three paths, each with its band job and a folder of files, on a recording window.

    Returns the controller, the view, the window, the document, the jobs by
    path key, the output folder and the saves asked for.
    """

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, paths=3
    )
    jobs = {}
    for key in ("source-key", "source-key-2", "source-key-3"):
        job = _neb_job(service, document, f"neb_{key}", NUDGED_ELASTIC_BAND_CALC_TYPE)
        job.status = JobStatus.ENDED
        definition.parameters["job_ids_by_label"][key] = str(job.id)
        (output_root / job.label).mkdir(parents=True)
        (output_root / job.label / f"{job.label}.cell").write_text("cell")
        jobs[key] = job
    window = RecordingSweepWindow(file_answer=file_answer)
    persisted: list[str] = []
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(
        service,
        document,
        output_root,
        view_getter=lambda: view,
        window=window,
        persisted=persisted,
        job_output_directory=lambda job: output_root / job.label,
    )
    return controller, view, window, document, jobs, output_root, persisted


def _counterpart(host: tuple[float, float, float], distance: float) -> MagneticCounterpart:
    return MagneticCounterpart(
        position=(0.0, 0.25, 0.25), host_position=host, distance_ang=distance, in_catalogue=False
    )


def _unbroken(text: str) -> str:
    """``text`` with the spaces inside each parenthesised position made non-breaking."""

    return re.sub(r"\([^)]*\)", lambda match: match.group(0).replace(" ", "\u00a0"), text)


def _neb_controller(
    service: ProjectService,
    document,
    output_root,
    *,
    deps=None,
    view_getter=lambda: None,
    **context_kwargs,
):
    import dataclasses

    persisted = context_kwargs.pop("persisted", None)
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _definition: output_root,
        **context_kwargs,
    )
    if persisted is not None:
        context = dataclasses.replace(
            context, persist_ui_state=lambda **_: persisted.append("persist")
        )
    return EnergyBarriersController(context, deps or _stub_energy_barriers_deps(), view_getter)


def _materialized_neb_param(tmp_path: Path, row_settings) -> str:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings=row_settings
    )
    jobs = _neb_controller(service, document, output_root).materialize(["source-key"])
    assert len(jobs) == 1
    return (output_root / jobs[0].label / f"{jobs[0].label}.param").read_text(encoding="utf-8")


def _magnetic_same_site_document(
    service: ProjectService,
    tmp_path: Path,
    muon: tuple[float, float, float],
    charge_state: str,
    max_length: float = 2.0,
):
    """The seeded project with equal and opposite spins on the two Si, ``siteA``'s muon at
    ``muon`` and ``siteA`` as both endpoints, its stored hops listed as the positive
    muon's were (keep or reverse every spin), which is how hops of either charge state
    were listed before one policy applied."""

    from mufinder.domain.charge_states import muon_relaxation_calc_type
    from mufinder.science.energy_barriers import enumerate_distinct_muon_paths

    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    host = document.structures[document.project.host_structure_id]
    host.properties["atomic_spins"] = [1.0, -1.0]
    relaxed = document.structures[UUID(source["reactant_structure_id"])]
    relaxed.fractional_positions[-1] = list(muon)
    document.jobs[UUID(source["reactant_job_id"])].calc_type = muon_relaxation_calc_type(
        charge_state
    )
    site = source["reactant_site_id"]
    paths = enumerate_distinct_muon_paths(
        pristine_structure=host,
        reactant_structure=relaxed,
        product_structure=relaxed,
        max_distance_ang=max_length,
        charge_state="positive_muon",
    )
    stored = [
        {
            **source,
            "key": f"{site}:{site}:{index}",
            "label": f"siteA_to_siteA_path{index}",
            "path_index": index,
            "product_site_id": source["reactant_site_id"],
            "product_run_id": source["reactant_run_id"],
            "product_job_id": source["reactant_job_id"],
            "product_structure_id": source["reactant_structure_id"],
            "path_start_fractional": list(path.start_fractional),
            "path_end_fractional": list(path.end_fractional),
            "path_length_ang": path.length_ang,
            "charge_state": charge_state,
        }
        for index, path in enumerate(paths, start=1)
    ]
    document.ui_state["energy_barriers_form"] = {"generated_sources": stored}
    definition.parameters["configuration"]["sources"] = [dict(entry) for entry in stored]
    return document, definition, output_root, site, stored


def _bind_band(service, document, definition, key: str) -> None:
    job = _neb_job(service, document, f"band_{key}", NUDGED_ELASTIC_BAND_CALC_TYPE)
    definition.parameters["job_ids_by_label"][key] = str(job.id)


def _rows(document) -> list[dict]:
    return document.ui_state["energy_barriers_form"]["generated_sources"]


# --------------------------------------------------------------------------- #
# PR 10.9: Site catalogue endpoints, Transition states explorer wiring,
# shared saddles, Ito et al. ΔZPE barriers, TS-seeded NEB provenance,
# peak promotion, imaginary-mode tangent angle, and stale guards.
# --------------------------------------------------------------------------- #


#: A Gamma-point Hessian whose one imaginary mode is 10° from a hop along a.
_ALIGNED_PHONON_TEXT = "\n".join(
    [
        " BEGIN header",
        " Number of ions 3",
        " Number of branches 1",
        " Number of wavevectors 1",
        " Frequencies in cm-1",
        " Unit cell vectors (A)",
        "   5.000000 0.000000 0.000000",
        "   0.000000 5.000000 0.000000",
        "   0.000000 0.000000 5.000000",
        " Fractional Co-ordinates",
        "      1   0.980000 0.000000 0.000000   Si  28.0855",
        "      2   0.520000 0.500000 0.500000   Si  28.0855",
        "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
        " END header",
        " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
        "      1   -380.000000",
        " Phonon Eigenvectors",
        " Mode Ion   X                          Y                          Z",
        "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
        "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
        "    1   3   0.984808 0.000000  0.173648 0.000000  0.000000 0.000000",
    ]
)


# --------------------------------------------------------------------------- #
# The step card: what it says about the current hop and what it offers.
# --------------------------------------------------------------------------- #


class _RecordingEmit:
    """A signal stand-in that records what it emits."""

    def __init__(self, into: list[object]) -> None:
        self._into = into

    def emit(self, value: object) -> None:
        self._into.append(value)


def _visible_actions(card) -> set[str]:
    return {action for action, state in card.actions.items() if state.visible}


def _card_for(controller, view, key: str = "source-key"):
    controller.refresh_view()
    view.current_key = key
    card = controller.hop_card(key)
    if card is not None:
        # Every caveat and note shows once per card, however many lines it applies to.
        texts = [text for line in card.lines.values() if line.visible for text in line.details]
        duplicated = {text for text in texts if texts.count(text) > 1}
        assert not duplicated, duplicated
    return card


# --------------------------------------------------------------------------- #
# The step card's Hessian lines, carried out through Quantum Corrections.
# --------------------------------------------------------------------------- #


def _hessian_card_hop(tmp_path: Path, *, paths: int = 1, **deps):
    """A hop linked to a relaxed saddle with no muon Hessian anywhere, and its controller.

    Returns the service, document, definition, source, saddle record, controller,
    view, the fake Quantum Corrections, the status messages and the warnings.
    """

    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(
        service, tmp_path, paths=paths
    )
    _attach_endpoint_energies_and_zpe(service, document, source)
    ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS card")
    owner = deps.pop("muon_hessians", None) or FakeMuonHessianOwner()
    statuses: list[str] = []
    warnings: list[tuple[str, str]] = []
    view = _FakeEnergyBarriersView(choose_open=False)
    controller = _neb_controller(
        service,
        document,
        output_root,
        view_getter=lambda: view,
        statuses=statuses,
        deps=_stub_energy_barriers_deps(
            muon_hessians=owner,
            show_warning=lambda title, text: warnings.append((title, text)),
            **deps,
        ),
    )
    keys = ["source-key", *(f"source-key-{n}" for n in range(2, paths + 1))]
    assert controller.set_path_saddle(keys, ts_record.id) is True
    return (
        service,
        document,
        definition,
        source,
        ts_record,
        controller,
        view,
        owner,
        statuses,
        warnings,
    )


def _shown_card(controller, view, key: str = "source-key"):
    card = _card_for(controller, view, key)
    # The fake view has no card widget to move the focus on.
    view.current_key = ""
    return card


def _hessian_line(controller, line_id: str, key: str = "source-key"):
    projection = controller.hop_projection(key)
    return {
        "hessian": projection.saddle_hessian,
        "initial_hessian": projection.initial_hessian,
        "final_hessian": projection.final_hessian,
    }[line_id]


def _bind_on_current_geometry(service, document, controller, line_id: str, **kwargs):
    from mufinder.services.source_candidates import phonon_source_candidate_by_key

    key = _hessian_line(controller, line_id).source_key
    candidate = phonon_source_candidate_by_key(document, key)
    return bind_muon_hessian(service, document, key, source_run_id=candidate.run.id, **kwargs)


def _higher_order_saddle(service, document, tmp_path: Path, definition, source):
    """Link a relaxed saddle whose muon Hessian finds two imaginary modes, one across the hop."""

    source["path_start_fractional"] = [0.00, 0.50, 0.25]
    source["path_end_fractional"] = [0.50, 0.50, 0.25]
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"][0] = source
    definition.parameters["configuration"]["sources"][0] = source
    lines = [
        " BEGIN header",
        " Number of ions 3",
        " Number of branches 3",
        " Number of wavevectors 1",
        " Frequencies in cm-1",
        " Unit cell vectors (A)",
        "   5.000000 0.000000 0.000000",
        "   0.000000 5.000000 0.000000",
        "   0.000000 0.000000 5.000000",
        " Fractional Co-ordinates",
        "      1   0.000000 0.000000 0.000000   Si  28.0855",
        "      2   0.500000 0.500000 0.500000   Si  28.0855",
        "      3   0.250000 0.500000 0.250000   H:mu   0.113429",
        " END header",
        " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
        "      1   -450.000000",
        "      2   -250.000000",
        "      3   1500.000000",
        " Phonon Eigenvectors",
        " Mode Ion   X                          Y                          Z",
    ]
    for mode, vector in (
        (1, "1.0 0.0  0.0 0.0  0.0 0.0"),
        (2, "0.0 0.0  1.0 0.0  0.0 0.0"),
        (3, "0.0 0.0  0.0 0.0  1.0 0.0"),
    ):
        lines.append(f"    {mode}   1   0.0 0.0  0.0 0.0  0.0 0.0")
        lines.append(f"    {mode}   2   0.0 0.0  0.0 0.0  0.0 0.0")
        lines.append(f"    {mode}   3   {vector}")
    phonon_file = tmp_path / "higher_order.phonon"
    phonon_file.write_text("\n".join(lines), encoding="utf-8")
    record, _job, _structure, result = _seed_relaxed_transition_state(
        service,
        document,
        name="Ridge TS",
        host_fractional=(0.25, 0.50, 0.25),
        phonon_zpe_eV=0.4,
        phonon_file=phonon_file,
    )
    _set_muon_modes(result, (-450.0, -250.0, 1500.0))
    return record


def _set_muon_modes(result, frequencies_cm) -> None:
    result.data["muon_frequencies_cm"] = list(frequencies_cm)
    result.data["muon_zpe_modes"] = [{"frequency_cm": freq} for freq in frequencies_cm]


def _nudge_controller(tmp_path: Path, *, paths: int = 1):
    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(
        service, tmp_path, paths=paths
    )
    record = _higher_order_saddle(service, document, tmp_path, definition, source)
    statuses: list[str] = []
    warnings: list[tuple[str, str]] = []
    controller = _neb_controller(
        service,
        document,
        output_root,
        statuses=statuses,
        deps=_stub_energy_barriers_deps(
            show_warning=lambda title, text: warnings.append((title, text))
        ),
    )
    keys = ["source-key", *(f"source-key-{n}" for n in range(2, paths + 1))]
    assert controller.set_path_saddle(keys, record.id) is True
    return document, definition, record, controller, statuses, warnings


class TestEnergyBarriersControllerLifecycle:
    def test_energy_barriers_controller_handles_both_ts_and_neb_calc_types(
        self, tmp_path: Path
    ) -> None:
        """Both the NEB and transition-state-search calc types are owned so the
        ``.ts``-producing pair is coherent for result dispatch."""

        service = ProjectService()
        document = service.create_project(tmp_path / "eb.mufinder", "EB")
        controller = EnergyBarriersController(
            make_context(document=document),
            _stub_energy_barriers_deps(),
            lambda: _FakeEnergyBarriersView(),
        )
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        tss = _neb_job(service, document, "barrier_tss", TRANSITION_STATE_SEARCH_CALC_TYPE)
        other = service.add_job(
            document,
            label="u",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_uep_source",
        )
        assert controller.handles_job(neb) is True
        assert controller.handles_job(tss) is True
        assert controller.handles_job(other) is False

    def test_energy_barriers_controller_refresh_view_noops_when_view_never_created(self) -> None:
        """The sanctioned lazy-view deviation: when the getter returns ``None`` (the
        view was never opened), refresh_view is a strict no-op — it never touches any
        view. This is what lets refresh run safely before the workflow route opens."""

        calls: list[str] = []

        def _getter():
            calls.append("getter")
            return None

        controller = EnergyBarriersController(
            make_context(document=None), _stub_energy_barriers_deps(), _getter
        )
        controller.refresh_view()  # must not raise, must not build any rows
        assert calls == ["getter"]  # getter consulted, then no-op

    def test_energy_barriers_controller_refresh_view_clears_when_document_none(self) -> None:
        """With a real (lazily-created) view but no document, refresh clears all three
        tables — distinct from the getter-None no-op above."""

        view = _FakeEnergyBarriersView()
        controller = EnergyBarriersController(
            make_context(document=None), _stub_energy_barriers_deps(), lambda: view
        )
        controller.refresh_view()
        assert view.endpoint_calls[-1]["reactant"] is None
        assert view.endpoint_calls[-1]["product"] is None
        assert view.endpoint_calls[-1]["has_eligible_endpoints"] is False
        assert view.sources == [[]]
        assert view.transition_state_explorer.clear_calls == 1

    def test_refresh_shares_candidates_and_picks_up_saddle_edits(self, tmp_path, monkeypatch):
        service = ProjectService()
        document, definition, _, root = _seed_energy_barriers_document(service, tmp_path, paths=20)
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, root, view_getter=lambda: view)
        calls = []
        original = controller.candidates

        def candidates():
            calls.append(True)
            return original()

        monkeypatch.setattr(controller, "candidates", candidates)
        controller.refresh_view()
        assert len(view.sources[-1]) == 20
        assert len(calls) == 1
        definition.parameters["configuration"]["sources"][0]["saddle_stale_reason"] = "Removed"
        controller.refresh_view()
        assert len(calls) == 2
        assert (
            next(row for row in view.sources[-1] if row.key == "source-key").status
            == "stale saddle"
        )

    def test_energy_barriers_controller_refresh_view_fills_barriers_in_the_path_row(
        self,
        tmp_path: Path,
    ) -> None:
        """A finished band's barriers land in its path's row, in whole meV."""

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, row_settings={"num_farms": 3}
        )
        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        job.status = JobStatus.COMPLETED
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        result = _Result(
            calculation_run_id=run.id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={
                "num_images": 7,
                "transition_state_file": "/tmp/barrier.ts",
                "image_energies_eV": [-1.0, -0.8, -0.9],
            },
        )
        run.result_id = result.id
        document.runs[run.id] = run
        document.results[result.id] = result

        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        endpoint_state = view.endpoint_calls[-1]
        assert endpoint_state["reactant"].label == "siteA"
        assert endpoint_state["product"].label == "siteB"
        assert endpoint_state["has_eligible_endpoints"] is True
        assert len(view.sources[-1]) == 1
        source_row = view.sources[-1][0]
        assert source_row.hop == "siteA → siteB"
        assert source_row.path_length == "2.5 Å"
        assert source_row.farms == "3"
        assert source_row.status == "completed"
        assert (
            source_row.barrier_forward,
            source_row.barrier_reverse,
            source_row.delta_energy,
        ) == (
            "+200 meV",
            "+100 meV",
            "+100 meV",
        )
        assert source_row.method == "NEB"
        assert source_row.band_key == str(result.id)
        assert source_row.transition_state_file == "/tmp/barrier.ts"

    def test_energy_barriers_path_without_a_band_shows_dashes(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        row = view.sources[-1][0]
        assert row.status == "ready"
        assert (row.barrier_forward, row.barrier_reverse, row.delta_energy) == ("–", "–", "–")
        assert row.band_key == ""

    def test_energy_barriers_band_without_a_path_keeps_its_own_row(self, tmp_path: Path) -> None:
        """A finished band no path names stays on the page, and can be removed with its job."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        job, result = _add_band(service, document)
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        assert [row.key for row in view.sources[-1]] == ["source-key", str(result.id)]
        band_row = view.sources[-1][1]
        assert band_row.hop == "barrier_neb"
        assert band_row.path_length == ""
        assert band_row.barrier_forward == "+200 meV"
        assert band_row.method == "NEB"
        assert controller.jobs_for_keys([str(result.id)]) == [job]
        assert controller.jobs_for_removed_sources([str(result.id)]) == {
            str(result.id): [(None, job)]
        }
        assert controller.configure_request([str(result.id)]) is None

    def test_energy_barriers_path_that_ran_again_shows_its_newest_band(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        job, older = _add_band(service, document)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        newer = _Result(
            calculation_run_id=older.calculation_run_id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={"image_energies_eV": [-1.0, -0.5, -0.9]},
            created_at=older.created_at + timedelta(hours=1),
        )
        document.results = {newer.id: newer, older.id: older}
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        assert [row.barrier_forward for row in view.sources[-1]] == ["+500 meV"]

    def test_energy_barriers_show_path_shows_the_hop_until_a_band_exists(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.show_path("source-key")

        preview = view.path_previews[-1]
        # The step card names the hop, its length and charge state.
        card = view.cards[-1]
        assert card.key == "source-key"
        assert card.heading == "siteA → siteB"
        assert card.subheading == "2.5 Å  ·  positive muon"
        assert preview["structure"].origin == "energy_barriers_path_preview"
        step = np.subtract(preview["end_cartesian"], preview["start_cartesian"])
        assert np.linalg.norm(step) == pytest.approx(
            np.linalg.norm(
                hop_cartesian_vector(
                    source["path_start_fractional"],
                    source["path_end_fractional"],
                    preview["structure"].lattice_vectors,
                )
            )
        )

        ts_path = tmp_path / "barrier.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        job, _result = _add_band(service, document, ts_path)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

        controller.show_path("source-key")

        band = view.neb_previews[-1]
        assert len(band["image_rows"]) == 7
        assert band["image_rows"][1].label == "Image 2"
        # The fixture's band moves one atom 1.568 Å in six equal steps.
        assert band["image_rows"][1].distance == "0.261 Å"
        assert band["image_rows"][-1].distance_value == pytest.approx(1.5681, abs=5e-5)
        assert band["image_rows"][0].energy == "0 meV"
        assert band["image_rows"][3].energy == "+121 meV"
        # The profile export names the hop as the page does, the project by name and the band's job.
        assert band["path_name"]() == "siteA → siteB"
        provenance = band["provenance"]()
        assert provenance.project_name == document.project.name
        assert provenance.source_jobs == (f"{job.label} (id {job.id})",)
        # Read at export time: a job renamed since the band was shown is named as it is now,
        # and so is the path, as the page's table names it at that moment.
        job.label = "renamed_neb"
        assert band["provenance"]().source_jobs == (f"renamed_neb (id {job.id})",)
        reactant_site = next(site for site in document.sites.values() if site.label == "siteA")
        reactant_site.label = "siteC"
        controller.refresh_view()
        assert view.sources[-1][0].hop == "siteC → siteB"
        assert band["path_name"]() == "siteC → siteB"

        controller.show_path("")
        assert view.cleared_previews[-1] is None

    def test_energy_barriers_show_path_hands_the_view_the_hops_symmetry_copies(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.show_path("source-key")

        preview = view.path_previews[-1]
        start = tuple(preview["start_cartesian"])
        end = tuple(preview["end_cartesian"])
        copies = preview["copies"](start, end)
        # Copies of the hop in the initial cell's frame: each as long as the hop.
        assert copies
        length = np.linalg.norm(np.subtract(end, start))
        assert all(
            np.linalg.norm(np.subtract(copy_end, copy_start)) == pytest.approx(length)
            for copy_start, copy_end in copies
        )

        # A hop Add hops found is not a hop under the symmetry has no copies.
        generated = document.ui_state["energy_barriers_form"]["generated_sources"][0]
        generated["stale_reason"] = (
            "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
            "Its end is not an image of the relaxed site."
        )
        controller.show_path("source-key")
        assert view.path_previews[-1]["copies"](start, end) == ()
        generated.pop("stale_reason")

        # A band's copies are found in its first image's frame.
        ts_path = tmp_path / "barrier.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        job, _result = _add_band(service, document, ts_path)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        controller.show_path("source-key")
        band = view.neb_previews[-1]
        first, last = band["structures"][0], band["structures"][-1]
        # The band file holds an fcc Cu cell: with Cu as the host its hop has copies.
        cu = fcc_cu_host(first.lattice_vectors[0][0])
        document.structures[cu.id] = cu
        document.project.host_structure_id = cu.id
        start = np.asarray(first.fractional_positions[-1]) @ np.asarray(first.lattice_vectors)
        end = np.asarray(last.fractional_positions[-1]) @ np.asarray(last.lattice_vectors)
        band_copies = band["copies"](tuple(start), tuple(end))
        assert band_copies
        assert all(
            np.linalg.norm(np.subtract(copy_end, copy_start))
            == pytest.approx(np.linalg.norm(end - start))
            for copy_start, copy_end in band_copies
        )

    def test_energy_barriers_show_path_says_why_it_cannot_show_a_path(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        host_id = document.project.host_structure_id
        document.project.host_structure_id = None
        controller.show_path("source-key")
        assert "pristine host structure is required" in view.cleared_previews[-1]
        document.project.host_structure_id = host_id

        job, _result = _add_band(service, document, tmp_path / "gone.ts")
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        controller.show_path("source-key")
        assert view.cleared_previews[-1] == (
            "siteA → siteB: Could not find NEB band file:\ngone.ts"
        )

        (tmp_path / "gone.ts").write_text("not a band", encoding="utf-8")
        controller.show_path("source-key")
        assert view.cleared_previews[-1] == "siteA → siteB: the band file could not be read"

        # The last image of the band has another cell, so no distance along the band exists.
        lines = _NEB_TS_FIXTURE.read_text(encoding="utf-8").splitlines()
        last_cell_line = max(index for index, line in enumerate(lines) if "<-- h" in line)
        first_value = lines[last_cell_line].split()[0]
        lines[last_cell_line] = lines[last_cell_line].replace(first_value, "9.00000000E+000", 1)
        (tmp_path / "gone.ts").write_text("\n".join(lines), encoding="utf-8")
        controller.show_path("source-key")
        assert view.cleared_previews[-1] == (
            "siteA → siteB: The band's images must share the same simulation cell."
        )

    def test_energy_barriers_endpoints_sharing_a_label_name_their_job(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        for site in document.sites.values():
            site.label = "same"
        controller = _neb_controller(service, document, output_root)

        labels = [row.label for row in controller.endpoint_rows()]

        assert len(set(labels)) == 2
        assert all(label.startswith("same · ") for label in labels)

    def test_energy_barriers_band_of_an_ineligible_path_names_sites_and_charge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        job, _result = _add_band(service, document)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        monkeypatch.setattr(controller, "candidates", lambda: [])

        controller.refresh_view()

        row = view.sources[-1][0]
        assert row.key == "source-key"
        assert row.hop == "siteA → siteB · positive muon"
        assert row.barrier_forward == "+200 meV"

    def test_energy_barriers_same_named_hops_give_their_direction(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        second = {
            **source,
            "key": "source-key-2",
            "path_index": 2,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.0, 0.0, 0.25],
            "path_length_ang": 1.25,
        }
        first = {
            **source,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.25, 0.25, 0.0],
            "path_length_ang": 1.768,
        }
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [first, second]
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        # One site pair: the shorter hop comes first, whatever its direction's name.
        assert [row.hop for row in view.sources[-1]] == [
            "siteA → siteB along c",
            "siteA → siteB along [1 1 0]",
        ]

    def test_energy_barriers_hops_sort_by_the_site_names_the_table_shows(
        self, tmp_path: Path
    ) -> None:
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            rename_stopping_site,
            stopping_site_by_key,
        )

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        backward = {
            **source,
            "key": "source-key-back",
            "reactant_site_id": source["product_site_id"],
            "product_site_id": source["reactant_site_id"],
            "reactant_structure_id": source["product_structure_id"],
            "product_structure_id": source["reactant_structure_id"],
            "reactant_job_id": source["product_job_id"],
            "product_job_id": source["reactant_job_id"],
            "reactant_run_id": source["product_run_id"],
            "product_run_id": source["reactant_run_id"],
        }
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source, backward]
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        assert [row.hop for row in view.sources[-1]] == ["siteA → siteB", "siteB → siteA"]

        reconcile_stopping_sites(document)
        site_a = stopping_site_by_key(document, controller.candidates()[0].reactant.key)
        assert site_a is not None
        rename_stopping_site(document, site_a.id, "zeta")
        controller.refresh_view()

        # The catalogue name is what the Hop column shows, so it is what orders the pairs.
        assert [row.hop for row in view.sources[-1]] == ["siteB → zeta", "zeta → siteB"]

    def test_energy_barriers_hop_and_endpoints_name_a_site_alike(self, tmp_path: Path) -> None:
        """The endpoint label minus its energy is the name the hop gives the site."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        endpoint_state = view.endpoint_calls[-1]
        names = [
            endpoint_state["reactant"].label.split(" (")[0],
            endpoint_state["product"].label.split(" (")[0],
        ]
        assert view.sources[-1][0].hop == f"{names[0]} → {names[1]}"

    def test_energy_barriers_dialog_heading_gives_the_direction_of_same_named_hops(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        sources = [
            {
                **source,
                "path_start_fractional": [0.0, 0.0, 0.0],
                "path_end_fractional": [0.0, 0.0, 0.25],
            },
            {
                **source,
                "key": "source-key-2",
                "path_index": 2,
                "path_start_fractional": [0.0, 0.0, 0.0],
                "path_end_fractional": [0.25, 0.25, 0.0],
            },
        ]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = sources
        controller = _neb_controller(service, document, output_root)

        request = controller.configure_request(["source-key"])

        assert request.intro_text == "Included paths: 'siteA → siteB along c · 2.5 Å'"


class TestEnergyBarriersControllerPathRemovalAndSymmetry:
    def test_energy_barriers_path_removal_asks_about_the_paths_in_the_order_given(
        self,
        tmp_path: Path,
    ) -> None:
        controller, view, window, document, jobs, output_root, persisted = _path_removal_page(
            tmp_path
        )

        controller.remove_keys(["source-key-3", "source-key", "source-key-2"])

        folders = [str(question["text"]).rsplit(" ", 1)[-1] for question in window.file_questions]
        assert folders == ["neb_source-key-3.", "neb_source-key.", "neb_source-key-2."]
        assert window.file_questions[0]["title"] == "Remove path with files"
        assert [question["text"] for question in window.file_questions] == [
            f"Path siteA → siteB ({position} of 3 being removed) has associated files in {folder}"
            for position, folder in enumerate(folders, start=1)
        ]
        assert window.file_questions[0]["include_apply_all"] is True
        assert window.file_questions[0]["keep_text"] == (
            "or 'Cancel' to keep every path being removed, with its job and files."
        )
        assert all(job.id not in document.jobs for job in jobs.values())
        assert not any(output_root.iterdir())
        assert controller.neb_candidates() == []
        assert window.cleanup_reports == ["Removed 3 energy-barrier paths"]
        assert view.sources[-1] == []
        assert persisted == ["persist"]

    def test_energy_barriers_path_removal_cancels_a_running_job_before_its_record_goes(
        self,
        tmp_path: Path,
    ) -> None:
        controller, _view, window, document, jobs, output_root, _persisted = _path_removal_page(
            tmp_path
        )
        running = jobs["source-key"]
        running.status = JobStatus.ACTIVE
        record_there: list[bool] = []
        # The cancel is confirmed at once, so the record goes with its path.
        window.cancel_jobs = lambda cancelled, **_kw: (
            record_there.extend(
                job.id in document.jobs and (output_root / job.label).is_dir() for job in cancelled
            )
            or window.cancelled.append([set_job_state(job, "cancelled").id for job in cancelled])
        )

        assert controller.cancelled_job_count(["source-key", "source-key-2"]) == 1
        controller.remove_keys(["source-key", "source-key-2"])

        assert window.cancelled == [[running.id]]
        assert record_there == [True]
        assert running.id not in document.jobs and jobs["source-key-2"].id not in document.jobs
        assert jobs["source-key-3"].id in document.jobs

    def test_energy_barriers_path_removal_cancelled_at_a_file_question_changes_nothing(
        self,
        tmp_path: Path,
    ) -> None:
        controller, view, window, document, jobs, output_root, persisted = _path_removal_page(
            tmp_path, file_answer=None
        )
        jobs["source-key"].status = JobStatus.ACTIVE

        controller.remove_keys(["source-key", "source-key-2"])

        assert len(window.file_questions) == 1
        assert window.cancelled == []
        assert all(job.id in document.jobs for job in jobs.values())
        assert all((output_root / job.label).is_dir() for job in jobs.values())
        assert len(controller.neb_candidates()) == 3
        # The page is not redrawn, so its selection stays.
        assert view.sources == []
        assert window.cleanup_reports == [] and persisted == []

    def test_energy_barriers_path_that_keeps_one_of_its_jobs_stays_and_the_project_is_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        controller, _view, window, document, jobs, output_root, persisted = _path_removal_page(
            tmp_path
        )
        # A second job for the first path, in a set an older configuration stored paths in.
        service = controller._context.project_service
        legacy_job = _neb_job(
            service, document, "tss_source-key", TRANSITION_STATE_SEARCH_CALC_TYPE
        )
        (output_root / legacy_job.label).mkdir()
        legacy = _CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={"job_ids_by_label": {"source-key": str(legacy_job.id)}},
        )
        document.calculations[legacy.id] = legacy
        cleanup = controller._context.job_file_cleanup
        delete_path = cleanup.delete_path

        def fail_on_neb(path: Path) -> None:
            if path.name == "neb_source-key":
                raise PermissionError("locked")
            delete_path(path)

        monkeypatch.setattr(cleanup, "delete_path", fail_on_neb)
        service.save_project(document)

        def save(**_kwargs) -> None:
            persisted.append("persist")
            service.save_project(document)

        controller._context = dataclasses.replace(controller._context, persist_ui_state=save)

        controller.remove_keys(["source-key"])

        assert window.warnings[0][1].startswith("Could not update files for path siteA → siteB:")
        assert jobs["source-key"].id in document.jobs
        assert legacy_job.id not in document.jobs
        assert "source-key" in [candidate.key for candidate in controller.neb_candidates()]
        assert window.cleanup_reports == ["Removed no energy-barrier paths"]
        # The job that went is gone from disk: the saved project does not bring it back.
        assert persisted == ["persist"]
        reopened = service.load_project(document.project_root)
        assert legacy_job.id not in reopened.jobs
        assert jobs["source-key"].id in reopened.jobs
        assert "source-key" in [
            source["key"]
            for source in reopened.ui_state["energy_barriers_form"]["generated_sources"]
        ]

    def test_energy_barriers_path_removal_without_a_job_just_drops_the_path(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, paths=2
        )
        window = RecordingSweepWindow()
        controller = _neb_controller(service, document, output_root, window=window)

        assert controller.cancelled_job_count(["source-key"]) == 0
        controller.remove_keys(["source-key"])

        assert window.file_questions == []
        assert [candidate.key for candidate in controller.neb_candidates()] == ["source-key-2"]
        assert window.cleanup_reports == ["Removed 1 energy-barrier path"]

    @pytest.mark.parametrize(
        ("host_spins", "charge_state", "note"),
        [
            (None, "positive_muon", "Hops use crystal symmetry."),
            ([0.0, 0.0], "muonium", "Hops use crystal symmetry."),
            # The body-centre translation swaps the two Si; with equal and opposite
            # spins it reverses every spin, which a positive muon's hops may use.
            (
                [1.0, -1.0],
                "positive_muon",
                "Hops use spin-preserving and spin-reversing symmetry, the same as the crystal "
                "symmetry.",
            ),
            # Muonium's hops keep the host's spins, so the swap is not used.
            (
                [1.0, -1.0],
                "muonium",
                "Hops use spin-preserving symmetry, lower than the crystal symmetry.",
            ),
            # Unequal moments: the swap maps the spins onto neither pattern.
            (
                [2.0, -1.0],
                "positive_muon",
                "Hops use spin-preserving and spin-reversing symmetry, lower than the crystal "
                "symmetry.",
            ),
        ],
    )
    def test_energy_barriers_controller_refresh_view_states_the_path_symmetry(
        self, tmp_path: Path, host_spins: list[float] | None, charge_state: str, note: str
    ) -> None:
        from mufinder.domain.charge_states import muon_relaxation_calc_type

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host = document.structures[document.project.host_structure_id]
        if host_spins is not None:
            host.properties["atomic_spins"] = host_spins
        for job_field in ("reactant_job_id", "product_job_id"):
            document.jobs[UUID(source[job_field])].calc_type = muon_relaxation_calc_type(
                charge_state
            )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        assert view.path_symmetry_notes[-1] == note
        assert controller.path_symmetry_note("") == ""
        assert controller.path_symmetry_note("not-a-site") == ""

    @pytest.mark.parametrize(
        ("host_spins", "charge_state", "product_muon", "expected"),
        [
            # Crystal symmetry, and a positive muon whose hops may reverse every spin: the
            # crystal orbit of the octahedral site is one class.
            (None, "muonium", (0.0, 0.5, 0.0), 0),
            ([1.0, -1.0], "positive_muon", (0.0, 0.5, 0.0), 0),
            # Muonium keeps the spins, so the body-centre swap no longer relates the face
            # centres to the edge centres: each site has one counterpart, not catalogued.
            ([1.0, -1.0], "muonium", (0.0, 0.5, 0.0), 2),
            # The final site sits at the initial site's counterpart, and the reverse.
            ([1.0, -1.0], "muonium", (0.5, 0.5, 0.0), 0),
        ],
    )
    def test_energy_barriers_controller_reports_magnetic_counterparts_not_in_the_catalogue(
        self,
        tmp_path: Path,
        host_spins: list[float] | None,
        charge_state: str,
        product_muon: tuple[float, float, float],
        expected: int,
    ) -> None:
        from mufinder.domain.charge_states import muon_relaxation_calc_type

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host = document.structures[document.project.host_structure_id]
        if host_spins is not None:
            host.properties["atomic_spins"] = host_spins
        for side, muon in (("reactant", (0.5, 0.0, 0.0)), ("product", product_muon)):
            document.jobs[UUID(source[f"{side}_job_id"])].calc_type = muon_relaxation_calc_type(
                charge_state
            )
            document.structures[UUID(source[f"{side}_structure_id"])].fractional_positions[-1] = (
                list(muon)
            )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        notes = view.counterpart_notes[-1]
        assert len(notes) == expected
        for note in notes:
            assert re.search(
                # A position keeps to one line: no breaking space inside it.
                r"has 1 magnetic counterpart at \([0-9.,\u00a0]+\) that is not in the site "
                r"catalogue\. Relax a muon there to list hops between them\.$",
                note.text,
            )
            assert note.tooltip.startswith(MAGNETIC_COUNTERPART_TOOLTIP)
            assert "2.50 Å from the site." in note.tooltip
            assert note.description.startswith(note.text)
        assert [note.endpoint for note in notes] == ["initial", "final"][:expected]
        if expected:
            # The notes name the sites as the catalogue does now.
            document.sites[UUID(source["reactant_site_id"])].label = "renamed"
            controller.refresh_view()
            assert view.counterpart_notes[-1][0].text.startswith("renamed has 1")
            # The final site's relaxation moves onto the initial site's counterpart, under
            # the same structure: each site now covers the other's counterpart.
            document.structures[UUID(source["product_structure_id"])].fractional_positions[-1] = [
                0.5,
                0.5,
                0.0,
            ]
            controller.refresh_view()
            assert view.counterpart_notes[-1] == ()

    def test_a_counterpart_line_names_up_to_three_positions(self) -> None:
        one = magnetic_counterpart_note("Site 1", [_counterpart((0.0, 0.5, 0.5), 1.59)])
        assert one is not None
        assert one.text == _unbroken(
            "Site 1 has 1 magnetic counterpart at (0, 0.5, 0.5) that is not in the site "
            "catalogue. Relax a muon there to list hops between them."
        )
        assert one.description == " ".join([one.text, *one.tooltip.split("\n")])

        two = magnetic_counterpart_note(
            "Site 1", [_counterpart((0.0, 0.5, 0.5), 1.59), _counterpart((0.25, 1.0, 0.125), 2.0)]
        )
        assert two is not None
        assert two.text.startswith(
            _unbroken(
                "Site 1 has 2 magnetic counterparts, at (0, 0.5, 0.5) and (0.25, 0, 0.125), that "
                "are not in the site catalogue."
            )
        )

        five = magnetic_counterpart_note(
            "Site 1", [_counterpart((0.1 * index, 0.0, 0.0), 1.0 + index) for index in range(1, 6)]
        )
        assert five is not None
        assert _unbroken("at (0.1, 0, 0), (0.2, 0, 0), (0.3, 0, 0) and 2 more, that") in five.text
        # The tooltip and the accessible description give all five.
        assert "(0.5, 0, 0)" in five.tooltip and "(0.5, 0, 0)" in five.description
        assert _unbroken("(0.5, 0, 0)") not in five.text

    def test_editing_host_spins_drops_the_chooser_hops_found_under_the_old_spins(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        calls = len(view.transition_state_explorer.hops_calls)
        controller.refresh_view()
        assert len(view.transition_state_explorer.hops_calls) == calls

        # The host is edited in place: same structure, new spins. The chooser is given its
        # hops again, so no candidate found under the old spins is shown.
        document.structures[document.project.host_structure_id].properties["atomic_spins"] = [
            2.0,
            -1.0,
        ]
        controller.refresh_view()

        assert len(view.transition_state_explorer.hops_calls) == calls + 1

    def test_energy_barriers_controller_path_symmetry_note_follows_host_spin_edits(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)
        host = document.structures[document.project.host_structure_id]
        reactant = source["reactant_site_id"]

        assert controller.path_symmetry_note(reactant) == ("Hops use crystal symmetry.")
        host.properties["atomic_spins"] = [2.0, -1.0]
        assert controller.path_symmetry_note(reactant).endswith("lower than the crystal symmetry.")


class TestEnergyBarriersControllerResultsAndSubmission:
    def test_energy_barriers_controller_build_result_ts_payload(self, tmp_path: Path) -> None:
        """build_result parses the completed ``.ts`` file and contributes the
        transition-state payload — the fields the former inline result block assigned.
        Uses the real ``neb_path.ts`` fixture so the science path matches the inline
        guard's parse."""

        service = ProjectService()
        document = service.create_project(tmp_path / "eb.mufinder", "EB")
        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        run = CalculationRun(job_id=job.id)

        output_dir = document.project_root / "files" / "energy_barriers_neb" / "barrier"
        output_dir.mkdir(parents=True)
        ts_path = output_dir / "barrier.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")

        deps = _stub_energy_barriers_deps()
        controller = EnergyBarriersController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: output_dir,
                job_seed_name=lambda _job: "barrier",
            ),
            deps,
            lambda: None,  # view never created: result dispatch must still work
        )

        artifacts = collect_job_artifacts(output_dir, "barrier", want_ts=True)
        result = controller.build_result(job, completed_castep_result(), run, artifacts)

        payload = result.payload
        assert payload["transition_state_file"] == "files/energy_barriers_neb/barrier/barrier.ts"
        assert payload["num_images"] == 7
        assert payload["image_labels"] == ["REA", "TST", "TST", "TST", "TST", "TST", "PRO"]
        assert payload["barrier_height_eV"] == pytest.approx(0.1214, abs=2e-3)
        assert len(payload["reaction_coordinates"]) == 7
        assert len(payload["image_energies_eV"]) == 7
        # build_result contributes no output files or derived structures.
        assert result.output_files == []
        assert result.derived_structure_ids == []

    def test_energy_barriers_controller_band_structures_are_in_angstrom(
        self,
        tmp_path: Path,
    ) -> None:
        """show_path hands the view one ``Structure`` per image, with the
        ``.ts`` geometry already converted from Bohr to Å: the fixture's 6.8431966 Bohr
        fcc Cu cell must reach the viewer as ~3.6213 Å, not 1.89 times too large."""

        service = ProjectService()
        document = service.create_project(tmp_path / "eb.mufinder", "EB")
        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        job.status = JobStatus.COMPLETED
        # A result of a project moved from Windows, read through its own output.
        relative = "files/energy_barriers_neb/barrier/barrier.ts"
        ts_path = document.project_root / relative
        ts_path.parent.mkdir(parents=True)
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        result = _Result(
            calculation_run_id=run.id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data={
                "num_images": 7,
                "transition_state_file": "C:\\work\\eb.mufinder\\" + relative.replace("/", "\\"),
            },
            output_files=[relative],
        )
        run.result_id = result.id
        document.runs[run.id] = run
        document.results[result.id] = result

        view = _FakeEnergyBarriersView()
        controller = EnergyBarriersController(
            make_context(document=document, project_service=service),
            _stub_energy_barriers_deps(),
            lambda: view,
        )

        controller.show_path(str(result.id))

        assert view.cleared_previews == []
        preview = view.neb_previews[-1]
        assert view.cards[-1].heading == "barrier_neb"
        structures = preview["structures"]
        assert [structure.label for structure in structures] == [
            f"barrier_neb {label}" for label in ("REA", "TST", "TST", "TST", "TST", "TST", "PRO")
        ]
        reactant = structures[0]
        assert reactant.lattice_vectors[0] == pytest.approx([3.6213, 0.0, 0.0], abs=1e-4)
        assert reactant.lattice_vectors[1] == pytest.approx([0.0, 3.6213, 0.0], abs=1e-4)
        assert reactant.lattice_vectors[2] == pytest.approx([0.0, 0.0, 3.6213], abs=1e-4)
        assert reactant.species == ["Cu", "Cu", "Cu", "Cu", "H:mu"]
        # Fractional coordinates are unit-free, so they only come out right when the
        # lattice and the Cartesian positions were converted together.
        assert reactant.fractional_positions[1] == pytest.approx([0.5, 0.5, 0.0])
        assert reactant.fractional_positions[4] == pytest.approx([0.5, 0.5, 0.5])
        assert structures[-1].fractional_positions[4] == pytest.approx([0.25, 0.25, 0.25])

    def test_energy_barriers_controller_build_result_missing_dir_is_empty(
        self, tmp_path: Path
    ) -> None:
        """If the job's output directory can't be resolved, build_result yields an
        empty result rather than crashing (validate_artifacts fails such jobs
        first)."""

        service = ProjectService()
        document = service.create_project(tmp_path / "eb.mufinder", "EB")
        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        run = CalculationRun(job_id=job.id)
        deps = _stub_energy_barriers_deps()
        controller = EnergyBarriersController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: None,
            ),
            deps,
            lambda: None,
        )
        assert (
            controller.build_result(
                job, completed_castep_result(), run, ParsedJobArtifacts()
            ).payload
            == {}
        )

    def test_energy_barriers_controller_pre_submit_check_blocks_on_structure_mismatch(
        self,
        tmp_path: Path,
    ) -> None:
        """An unresolved structure host mismatch refuses the submission: the guard
        returns False, so no submission plan is built and nothing is dispatched."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        other_host = _Structure(
            label="other host",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[other_host.id] = other_host
        document.project.host_structure_id = other_host.id
        mismatches: list[object] = []
        local = RecordingBackend()
        infos: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(
                handle_structure_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False
            ),
            local_backend=local,
            infos=infos,
        )

        assert controller.pre_submit_check(["source-key"]) is False
        controller.submit(["source-key"], target="local")
        assert len(mismatches) == 2  # once per check
        assert local.calls == []  # nothing dispatched
        assert infos == []  # silent refusal

    def test_energy_barriers_controller_pre_submit_check_passes_without_document(self) -> None:
        controller = EnergyBarriersController(
            make_context(document=None), _stub_energy_barriers_deps(), lambda: None
        )
        assert controller.pre_submit_check(["source-key"]) is True

    def test_energy_barriers_controller_materialize_source_key_provenance(
        self, tmp_path: Path
    ) -> None:
        """materialize writes ``job_ids_by_label`` keyed by SOURCE KEY and stamps each
        spec with ``provenance={"source_key": key}`` — the NEB provenance contract.

        Uses the real science stack (``prepare_transition_state_structures`` /
        ``idpp_intermediate_structure`` / ``expand_nudged_elastic_band_jobs``)."""

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        persisted: list[str] = []
        controller = _neb_controller(service, document, output_root, persisted=persisted)

        jobs = controller.materialize(["source-key"])

        assert len(jobs) == 1
        created = jobs[0]
        assert created.calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE
        # job_ids_by_label is keyed by the SOURCE KEY, mapping to the new job id.
        assert definition.parameters["job_ids_by_label"] == {"source-key": str(created.id)}
        assert persisted == ["persist"]
        param_text = (output_root / created.label / f"{created.label}.param").read_text(
            encoding="utf-8"
        )
        # An unconfigured path runs the default (odd) image count.
        assert "TSSEARCH_MAX_PATH_POINTS : 11" in param_text

    def test_energy_barriers_controller_materialize_saves_only_what_is_not_saved_yet(
        self,
        tmp_path: Path,
    ) -> None:
        """Returning an ended row's job, left as it was, writes nothing; a change is saved."""

        from tests.support.jobs import set_job_state

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        persisted: list[str] = []
        controller = _neb_controller(service, document, output_root, persisted=persisted)
        (job,) = controller.materialize(["source-key"])
        set_job_state(job, "failed")
        service.save_project(document)
        service.settle_ui_state(document)
        persisted.clear()

        assert controller.materialize(["source-key"]) == [job]
        assert persisted == []

        job.label = f"{job.label} (renamed)"
        assert controller.materialize(["source-key"]) == [job]
        assert persisted == ["persist"]

    def test_energy_barriers_controller_submit_local_reaches_local_backend(
        self, tmp_path: Path
    ) -> None:
        """The full submit path (pre_submit_check → plan → materialize → backend)
        dispatches the newly-created NEB job to the LOCAL backend — the flow the
        lazy-view submit lambda invokes."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        local = RecordingBackend()
        cluster = RecordingBackend()
        controller = _neb_controller(
            service, document, output_root, local_backend=local, cluster_backend=cluster
        )

        controller.submit(["source-key"], target="local")

        assert cluster.calls == []
        assert len(local.calls) == 1
        assert len(local.calls[0][0]) == 1
        assert local.calls[0][0][0].calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE

    def test_energy_barriers_controller_submit_cluster_reaches_cluster_backend(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        local = RecordingBackend()
        cluster = RecordingBackend()
        controller = _neb_controller(
            service, document, output_root, local_backend=local, cluster_backend=cluster
        )

        controller.submit(["source-key"], target="cluster")

        assert local.calls == []
        assert len(cluster.calls) == 1
        assert cluster.calls[0][0][0].calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE

    def test_energy_barriers_controller_materialize_writes_num_farms(self, tmp_path: Path) -> None:
        """The per-row task-farm count reaches the generated ``.param`` as NUM_FARMS.

        The farm count is stored in the row's configuration extras by the NEB
        configure dialog (it is not a CASTEP keyword row), so it has to be read from
        extras at materialize time -- the point at which the job directory is
        written."""

        assert "NUM_FARMS : 3" in _materialized_neb_param(tmp_path, {"num_farms": 3})

    def test_a_saved_farm_count_above_the_most_castep_accepts_writes_that_most(
        self,
        tmp_path: Path,
    ) -> None:
        # A value the Farms box can no longer hold: CASTEP 26.11 rejects NUM_FARMS above 999.
        assert "NUM_FARMS : 999" in _materialized_neb_param(tmp_path, {"num_farms": 5000})

    def test_energy_barriers_controller_materialize_omits_num_farms_when_off(
        self,
        tmp_path: Path,
    ) -> None:
        assert "NUM_FARMS" not in _materialized_neb_param(tmp_path, None)


class TestEnergyBarriersControllerSubmissionAndResults:
    @pytest.mark.parametrize("seeded", [False, True])
    @pytest.mark.parametrize(("charge_state", "charge"), [("positive_muon", 1), ("muonium", 0)])
    def test_fresh_and_resubmitted_bands_write_their_charge_after_reopening(
        self, tmp_path: Path, charge_state: str, charge: int, seeded: bool
    ) -> None:
        from mufinder.app.workflow_controllers.energy_barriers import NEB_SEED_PROVENANCE_MAPPING
        from mufinder.domain.charge_states import muon_relaxation_calc_type

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path, row_settings={"parameter_values": {"charge": 5}}
        )
        for side in ("reactant", "product"):
            document.jobs[UUID(source[f"{side}_job_id"])].calc_type = muon_relaxation_calc_type(
                charge_state
            )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            {**source, "charge_state": charge_state}
        ]
        if seeded:
            saddle, *_ = _seed_relaxed_transition_state(
                service, document, charge_state=charge_state
            )
            linker = _neb_controller(service, document, output_root)
            assert linker.set_path_saddle(["source-key"], saddle.id) is True

        def submit_reopened(document):
            service.save_project(document)
            document = service.load_project(document.project_root)
            backend = RecordingBackend()
            controller = _neb_controller(
                service,
                document,
                output_root,
                local_backend=backend,
                prepare_jobs_for_resubmission=start_again_by_reset(service),
            )
            controller.submit(["source-key"], target="local")
            ((jobs, _kwargs),) = backend.calls
            return document, jobs[0], output_root / jobs[0].label / f"{jobs[0].label}.param"

        document, job, param_path = submit_reopened(document)
        written = param_path.read_text(encoding="utf-8")
        assert re.findall(r"(?mi)^\s*charge\b.*$", written) == [f"CHARGE : {charge}"]
        (snapshot,) = next(
            definition.parameters[NEB_SEED_PROVENANCE_MAPPING]
            for definition in document.calculations.values()
            if NEB_SEED_PROVENANCE_MAPPING in definition.parameters
        ).values()
        assert snapshot["seeding_mode"] == ("relaxed_ts" if seeded else "auto_idpp")

        # A band written without its charge gets it when it is submitted again.
        param_path.write_text(written.replace(f"CHARGE : {charge}\n", ""), encoding="utf-8")
        set_job_state(job, JobStatus.ENDED)
        _document, again, param_path = submit_reopened(document)
        assert again.id == job.id
        assert param_path.read_text(encoding="utf-8") == written

    def test_a_hop_whose_endpoint_charge_states_differ_is_refused_with_the_reason(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.jobs[UUID(source["product_job_id"])].calc_type = "castep_muonium_relaxation"
        warnings: list[tuple[str, str]] = []
        backend = RecordingBackend()
        controller = _neb_controller(
            service,
            document,
            output_root,
            local_backend=backend,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        controller.submit(["source-key"], target="local")

        assert backend.calls == []
        ((title, text),) = warnings
        assert title == "Path cannot be submitted"
        assert (
            text.startswith("'siteA → siteB · positive muon · 2.5 Å': ") and "do not match" in text
        )
        assert controller.materialize(["source-key"]) == []

    def test_energy_barriers_controller_materialize_ignores_num_farms_parameter_row(
        self,
        tmp_path: Path,
    ) -> None:
        """A persisted ``num_farms`` keyword row must not override the row's extras.

        The extras value is what ``_task_farming_for_job`` reports to the runners
        (deciding whether to read ``<seed>_farm001.*``) and what submission
        validates the rank count against. If a keyword row could win in the rendered
        .param, CASTEP would farm one way while MuFinder assumed another -- so the
        dedicated control stays authoritative and the keyword row is dropped."""

        param_text = _materialized_neb_param(
            tmp_path, {"parameter_values": {"num_farms": 7}, "num_farms": 3}
        )

        assert "NUM_FARMS : 3" in param_text
        assert "NUM_FARMS : 7" not in param_text

    def test_energy_barriers_controller_generate_paths_validates_its_inputs(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        infos: list[tuple[str, str]] = []
        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, text: warnings.append((title, text))
            ),
            infos=infos,
        )
        reactant, product = source["reactant_site_id"], source["product_site_id"]

        controller.generate_paths(reactant, "")
        assert infos[-1][0] == "Select endpoints"
        controller.generate_paths(reactant, product, "-1")
        assert warnings == [
            ("Invalid path length", "Maximum path length must be greater than zero.")
        ]
        document.jobs[UUID(source["product_job_id"])].calc_type = "castep_muonium_relaxation"
        controller.generate_paths(reactant, product)
        assert infos[-1][0] == "Charge-state mismatch"
        assert document.ui_state["energy_barriers_form"]["generated_sources"] == [source]

    def test_add_hops_that_finds_no_hop_says_so_and_changes_nothing(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        infos: list[tuple[str, str]] = []
        persisted: list[str] = []
        controller = _neb_controller(
            service, document, output_root, infos=infos, persisted=persisted
        )
        before = copy.deepcopy(document.ui_state["energy_barriers_form"])

        # No hop between the two sites is as short as 0.01 Å.
        added = controller.generate_paths(
            source["reactant_site_id"], source["product_site_id"], "0.01"
        )

        assert added is False
        assert infos[-1][0] == "No hops found"
        assert "raise it or leave it blank for Auto" in infos[-1][1]
        assert document.ui_state["energy_barriers_form"] == before
        assert persisted == []

    @pytest.mark.slow
    def test_energy_barriers_controller_generates_and_removes_paths(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        persisted: list[str] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service, document, output_root, view_getter=lambda: view, persisted=persisted
        )
        reactant, product = source["reactant_site_id"], source["product_site_id"]

        controller.select_endpoints(product, reactant)
        state = document.ui_state["energy_barriers_form"]
        assert (state["selected_reactant_key"], state["selected_product_key"]) == (
            product,
            reactant,
        )

        controller.generate_paths(reactant, product, "4.0")

        state = document.ui_state["energy_barriers_form"]
        assert (state["selected_reactant_key"], state["selected_product_key"]) == (
            reactant,
            product,
        )
        assert state["max_path_length_ang"] == 4.0
        keys = [generated["key"] for generated in state["generated_sources"]]
        # The stored path is generated again and keeps its key; the new paths are
        # numbered after it.
        assert keys[0] == "source-key"
        assert keys[1:] == [f"{reactant}:{product}:{index}" for index in range(2, len(keys) + 1)]
        assert persisted == ["persist"]
        assert view.endpoint_calls[-1]["max_path_length_text"] == "4"

        # Removing the original path drops it from the form state and from the
        # definition, which is deleted once it holds no path.
        assert controller.remove_rows(["source-key"]) == (definition.id,)
        assert "source-key" not in [generated["key"] for generated in state["generated_sources"]]
        assert definition.id not in document.calculations

    def test_energy_barriers_controller_regeneration_keeps_paths_with_jobs(
        self, tmp_path: Path
    ) -> None:
        # A stored path this pass no longer generates keeps its row when an NEB job
        # is bound to it, and no new path takes its key.
        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        stored = document.ui_state["energy_barriers_form"]["generated_sources"][0]
        stored["key"] = f"{source['reactant_site_id']}:{source['product_site_id']}:1"
        stored["path_end_fractional"] = [0.6, 0.25, 0.25]
        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        definition.parameters["job_ids_by_label"][stored["key"]] = str(job.id)
        controller = _neb_controller(service, document, output_root)
        reactant, product = source["reactant_site_id"], source["product_site_id"]

        controller.generate_paths(reactant, product, "4.0")

        generated = document.ui_state["energy_barriers_form"]["generated_sources"]
        # The row stays as stored, with why it was left out: (0.6, 0.25, 0.25) is no image
        # of the relaxed final site.
        kept_row = dict(generated[0])
        reason = kept_row.pop("stale_reason")
        assert kept_row == stored
        assert "final position is not a symmetry image of the relaxed final site" in reason
        assert [entry["path_index"] for entry in generated] == list(range(1, len(generated) + 1))
        assert len({entry["key"] for entry in generated}) == len(generated)

        # Without the job the stale path is replaced.
        del definition.parameters["job_ids_by_label"][stored["key"]]
        controller.generate_paths(reactant, product, "4.0")

        generated = document.ui_state["energy_barriers_form"]["generated_sources"]
        assert stored["path_end_fractional"] not in [
            entry["path_end_fractional"] for entry in generated
        ]

    def test_regenerating_muonium_hops_splits_a_family_without_copying_its_band(
        self,
        tmp_path: Path,
    ) -> None:
        # Muonium at (1/4, 0, 1/2): an operation that reverses every spin fixes the site, so
        # the 1.77 Å family the positive muon's operations gave is two families of muonium.
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.25, 0.0, 0.5), "muonium", max_length=3.0
        )
        (family,) = [row for row in stored if round(row["path_length_ang"], 3) == 1.768]
        _bind_band(service, document, definition, family["key"])
        # A same-site hop stored end to start is the same hop.
        reversed_row = next(row for row in stored if row is not family)
        reversed_row["path_start_fractional"], reversed_row["path_end_fractional"] = (
            reversed_row["path_end_fractional"],
            reversed_row["path_start_fractional"],
        )
        _bind_band(service, document, definition, reversed_row["key"])

        # Loading changes nothing: the stored rows come back as saved.
        service.save_project(document)
        document = service.load_project(document.project_root)
        definition = next(iter(document.calculations.values()))
        assert _rows(document) == stored

        controller = _neb_controller(service, document, output_root)
        assert controller.generate_paths(site, site, "3.0")

        rows = _rows(document)
        children = [row for row in rows if round(row["path_length_ang"], 3) == 1.768]
        assert len(children) == 2
        # One child keeps the stored key, so the band stays with exactly one hop.
        assert [row["key"] for row in children].count(family["key"]) == 1
        assert sum(row["key"] in definition.parameters["job_ids_by_label"] for row in children) == 1
        assert reversed_row["key"] in [row["key"] for row in rows]
        assert not any(row.get("stale_reason") for row in rows)
        assert len({row["key"] for row in rows}) == len(rows)

        # Adding the hops again changes nothing more.
        controller.generate_paths(site, site, "3.0")
        assert _rows(document) == rows

    @pytest.mark.parametrize("with_band", [True, False])
    def test_regenerating_muonium_hops_drops_or_flags_a_hop_to_a_magnetic_counterpart(
        self, tmp_path: Path, with_band: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Muonium at (0.2, 0.2, 0.2): the 0.87 Å hop ends where only an operation that
        # reverses every spin takes the relaxed site, its magnetic counterpart.
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "muonium"
        )
        (to_counterpart,) = [row for row in stored if round(row["path_length_ang"], 3) == 0.866]
        if with_band:
            _bind_band(service, document, definition, to_counterpart["key"])
        warnings: list[tuple[str, str]] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, text: warnings.append((title, text))
            ),
        )

        assert controller.generate_paths(site, site, "2.0")

        rows = {row["key"]: row for row in _rows(document)}
        if not with_band:
            assert to_counterpart["key"] not in rows
            return
        kept = rows[to_counterpart["key"]]
        assert kept["path_end_fractional"] == to_counterpart["path_end_fractional"]
        explanation = (
            "this hop is not valid under spin-preserving symmetry. Its final position is not "
            "a symmetry image of the relaxed final site. Relax a muon at that position "
            "separately and add the hop to it."
        )
        assert kept["stale_reason"] == f"Not listed by Add hops: {explanation}"
        assert controller.pre_submit_check([to_counterpart["key"]]) is False
        assert warnings[-1] == ("Path cannot be submitted", kept["stale_reason"])
        # The row the page shows keeps its job's status and says why in its tooltip.
        (row,) = [row for row in view.sources[-1] if row.key == to_counterpart["key"]]
        assert row.status != "stale"
        assert kept["stale_reason"] in row.tooltip
        # Choose… explains the hop itself rather than asking for Add hops again.
        explorer = view.transition_state_explorer
        explorer.active_hop_key = to_counterpart["key"]
        discovered: list[object] = []
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "discover_transition_state_candidates",
            lambda **kwargs: discovered.append(kwargs),
        )
        view.choose_open = True
        controller.refresh_view()
        # No transition state is looked for: the hop is not valid. That is the hop's
        # state, not a failed search, so there is nothing to retry.
        assert discovered == []
        assert explorer.unavailable[to_counterpart["key"]] == (
            explanation[:1].upper() + explanation[1:]
        )
        assert to_counterpart["key"] not in explorer.failures
        view.choose_open = False
        # The flag survives saving, and adding the hops again gives the same rows.
        service.save_project(document)
        reopened = service.load_project(document.project_root)
        assert _rows(reopened) == _rows(document)
        before = [dict(row) for row in _rows(document)]
        controller.generate_paths(site, site, "2.0")
        assert _rows(document) == before

    @pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
    def test_a_shorter_max_length_leaves_a_valid_hop_with_a_band_as_it_was(
        self, tmp_path: Path, charge_state: str
    ) -> None:
        from mufinder.science.energy_barriers import hop_endpoints_reachable

        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), charge_state, max_length=3.0
        )
        host = document.structures[document.project.host_structure_id]
        relaxed = document.structures[UUID(stored[0]["reactant_structure_id"])]
        reachable = hop_endpoints_reachable(
            pristine_structure=host,
            reactant_structure=relaxed,
            product_structure=relaxed,
            hops=[(row["path_start_fractional"], row["path_end_fractional"]) for row in stored],
            charge_state=charge_state,
        )
        # The longest hop that is still a hop under the charge state's operations, and,
        # for muonium, the 0.87 Å hop to the site's magnetic counterpart, which is not.
        long_hop = max(
            (row for row, ends in zip(stored, reachable, strict=True) if all(ends)),
            key=lambda row: row["path_length_ang"],
        )
        assert long_hop["path_length_ang"] > 2.0
        _bind_band(service, document, definition, long_hop["key"])
        invalid = [row for row, ends in zip(stored, reachable, strict=True) if not all(ends)]
        for row in invalid:
            _bind_band(service, document, definition, row["key"])
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(site, site, "2.0")

        rows = {row["key"]: row for row in _rows(document)}
        # Not listed because of the length only: kept as it was, and submittable.
        assert rows[long_hop["key"]] == long_hop
        assert controller.pre_submit_check([long_hop["key"]]) is True
        # Not a hop under muonium's operations: flagged.
        assert [bool(rows[row["key"]].get("stale_reason")) for row in invalid] == [True] * len(
            invalid
        )
        assert bool(invalid) is (charge_state == "muonium")
        # Adding the hops again with the longer length lists it again, under its own key.
        assert controller.generate_paths(site, site, "3.0")
        assert long_hop["key"] in {row["key"] for row in _rows(document)}
        assert not any(
            row.get("stale_reason")
            for row in _rows(document)
            if row["key"] not in {entry["key"] for entry in invalid}
        )

    @pytest.mark.parametrize("durable", ["job", "settings", None])
    def test_adding_hops_never_moves_a_hop_with_a_job_or_settings(
        self, tmp_path: Path, durable: str | None
    ) -> None:
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "positive_muon"
        )
        row = stored[0]
        # The same hop by the body-centre translation, which reverses every spin: a positive
        # muon's operation, so the hop matches its listed family but lies elsewhere.
        for field in ("path_start_fractional", "path_end_fractional"):
            row[field] = [value + 0.5 for value in row[field]]
        if durable == "job":
            _bind_band(service, document, definition, row["key"])
        elif durable == "settings":
            definition.parameters["configuration"].setdefault("row_settings", {})[row["key"]] = {
                "parameter_values": {"tssearch_neb_max_iter": 24}
            }
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(site, site, "2.0")

        (kept,) = [entry for entry in _rows(document) if entry["key"] == row["key"]]
        moved = kept["path_start_fractional"] != row["path_start_fractional"]
        # Only a hop with nothing made for its positions takes the listed hop's positions.
        assert moved is (durable is None)
        assert not kept.get("stale_reason")

    def test_a_shorter_max_length_leaves_a_positive_muon_hop_with_a_band_submittable(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "positive_muon", max_length=3.0
        )
        long_hop = max(stored, key=lambda row: row["path_length_ang"])
        assert long_hop["path_length_ang"] > 2.0
        _bind_band(service, document, definition, long_hop["key"])
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(site, site, "2.0")

        (kept,) = [row for row in _rows(document) if row["key"] == long_hop["key"]]
        assert kept == long_hop
        assert controller.pre_submit_check([long_hop["key"]]) is True

    @pytest.mark.parametrize("where", ["definition only", "nothing listed"])
    def test_add_hops_judges_every_stored_copy_of_a_hop(self, tmp_path: Path, where: str) -> None:
        # Muonium at (0.2, 0.2, 0.2): the 0.87 Å hop ends at the site's magnetic counterpart.
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "muonium"
        )
        (invalid,) = [row for row in stored if round(row["path_length_ang"], 3) == 0.866]
        _bind_band(service, document, definition, invalid["key"])
        search = _CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={"configuration": {"sources": [dict(invalid)]}},
        )
        document.calculations[search.id] = search
        if where == "definition only":
            # Stored only in a transition-state-search definition, as older projects hold it.
            document.ui_state["energy_barriers_form"]["generated_sources"] = [
                row for row in stored if row["key"] != invalid["key"]
            ]
        controller = _neb_controller(service, document, output_root)

        added = controller.generate_paths(
            site, site, "2.0" if where == "definition only" else "0.01"
        )

        assert added is (where == "definition only")
        (copy_in_definition,) = search.parameters["configuration"]["sources"]
        assert copy_in_definition["stale_reason"].startswith("Not listed by Add hops:")
        assert controller.pre_submit_check([invalid["key"]]) is False
        # No listed hop takes the flagged hop's key.
        keys = [row["key"] for row in _rows(document)]
        assert len(set(keys)) == len(keys)

    def test_add_hops_keeps_a_band_key_held_only_in_its_neb_definition(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "muonium"
        )
        (invalid,) = [row for row in stored if round(row["path_length_ang"], 3) == 0.866]
        _bind_band(service, document, definition, invalid["key"])
        # The band's hop survives only in its NEB definition.
        document.ui_state["energy_barriers_form"]["generated_sources"] = [
            row for row in stored if row["key"] != invalid["key"]
        ]
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(site, site, "2.0")

        # No listed hop takes the band's key, and the band's hop says why it is not valid.
        assert invalid["key"] not in [row["key"] for row in _rows(document)]
        (copy_in_definition,) = [
            row
            for row in definition.parameters["configuration"]["sources"]
            if row["key"] == invalid["key"]
        ]
        assert copy_in_definition["stale_reason"].startswith("Not listed by Add hops:")

    def test_add_hops_removes_an_invalid_hop_with_nothing_made_for_it_everywhere(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "muonium"
        )
        (invalid,) = [row for row in stored if round(row["path_length_ang"], 3) == 0.866]
        search = _CalculationDefinition(
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
            parameters={"configuration": {"sources": [dict(invalid)]}},
        )
        document.calculations[search.id] = search
        controller = _neb_controller(service, document, output_root)

        # Max length leaves no hop to list; the stored hops are still judged.
        assert controller.generate_paths(site, site, "0.01") is False

        assert invalid["key"] not in [row["key"] for row in _rows(document)]
        assert search.parameters["configuration"]["sources"] == []

    def test_adding_hops_keeps_a_legacy_row_of_the_pairs_other_charge_state(
        self, tmp_path: Path
    ) -> None:
        from mufinder.domain.charge_states import muon_relaxation_calc_type
        from mufinder.domain.enums import WorkflowStage

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        muonium_job = service.add_job(
            document,
            label="muonium relaxation",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type("muonium"),
        )
        # Saved without a charge state, no job of its own: its endpoint job says muonium.
        legacy = {
            key: value
            for key, value in source.items()
            if key not in ("charge_state", "reactant_run_id")
        }
        legacy.update(key="legacy-muonium", reactant_job_id=str(muonium_job.id))
        document.ui_state["energy_barriers_form"]["generated_sources"].append(legacy)
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(
            source["reactant_site_id"], source["product_site_id"], "4.0"
        )

        assert "legacy-muonium" in [row["key"] for row in _rows(document)]

    def test_regenerating_positive_muon_hops_in_an_antiferromagnet_keeps_every_key(
        self,
        tmp_path: Path,
    ) -> None:
        # The positive muon's operations are the ones its hops were listed with.
        service = ProjectService()
        document, _definition, output_root, site, stored = _magnetic_same_site_document(
            service, tmp_path, (0.2, 0.2, 0.2), "positive_muon"
        )
        controller = _neb_controller(service, document, output_root)

        assert controller.generate_paths(site, site, "2.0")

        rows = _rows(document)
        assert [row["key"] for row in rows] == [row["key"] for row in stored]
        assert [row["path_end_fractional"] for row in rows] == [
            row["path_end_fractional"] for row in stored
        ]
        assert not any(row.get("stale_reason") for row in rows)


class TestEnergyBarriersControllerPathConfiguration:
    @pytest.mark.parametrize(
        ("name", "stored", "shown"),
        [
            (
                "tssearch_neb_spring_constant",
                {"value": 3.5, "unit": "eV/ang**2"},
                ValueWithUnit(3.5, "eV/ang**2"),
            ),
            ("tssearch_neb_tangent_mode", "SPLINE", "SPLINE"),
            ("tssearch_neb_method", "FIRE", "FIRE"),
            ("tssearch_neb_max_iter", 24, 24),
            ("tssearch_neb_normed", False, False),
        ],
    )
    def test_neb_value_stored_earlier_stays_as_an_added_parameter(
        self,
        qapp,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        stored: object,
        shown: object,
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, row_settings={"parameter_values": {name: stored}}
        )
        controller = _neb_controller(service, document, output_root)

        request = controller.configure_request(["source-key"])

        assert request is not None
        monkeypatch.setattr(
            NudgedElasticBandConfigDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
        )
        result = run_source_configure_dialog(
            partial(NudgedElasticBandConfigDialog, specs=controller.parameter_specs()), request
        )

        assert result is not None
        assert result.values[name] == shown
        assert name in result.advanced_names

    def test_neb_keyword_differing_between_paths_is_shown_as_mixed(
        self, qapp, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service,
            tmp_path,
            row_settings={"parameter_values": {"tssearch_neb_max_iter": 24}},
        )
        controller = _neb_controller(service, document, output_root)

        request = controller.configure_request(["source-key"])
        assert request is not None
        other_row = {
            name: value
            for name, value in request.row_values[0].items()
            if name != "tssearch_neb_max_iter"
        }
        mixed = mixed_parameter_names((request.row_values[0], other_row))

        dialog = NudgedElasticBandConfigDialog(
            specs=controller.parameter_specs(),
            values=other_row,
            advanced_names=request.advanced_names,
            mixed_names=mixed,
        )

        assert "tssearch_neb_max_iter" in dialog.untouched_mixed_names()
        assert "tssearch_neb_max_iter" in dialog._rows
        dialog.close()

    def test_neb_configure_spin_polarized_reset_follows_path_spin_default(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_parameters import with_parameter_defaults

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)

        def _reset_and_accept(dialog: NudgedElasticBandConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor.set_value(False)  # type: ignore[union-attr]
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_and_accept)

        # Seeded reactant structure has nonzero atomic spins: defaults to True and resets to True.
        spin_request = controller.configure_request(["source-key"])
        assert spin_request is not None
        assert spin_request.default_overrides == {"spin_polarized": True}
        assert spin_request.row_values[0]["spin_polarized"] is True

        spin_result = run_source_configure_dialog(
            partial(
                NudgedElasticBandConfigDialog,
                specs=with_parameter_defaults(
                    controller.parameter_specs(), spin_request.default_overrides
                ),
            ),
            spin_request,
        )
        assert spin_result is not None
        assert spin_result.values["spin_polarized"] is True

        # Clearing the reactant's atomic spins makes it a spinless path: defaults and resets to Unspecified.
        reactant_structure = document.structures[UUID(source["reactant_structure_id"])]
        reactant_structure.properties["atomic_spins"] = [0.0] * len(reactant_structure.species)
        spinless_request = controller.configure_request(["source-key"])
        assert spinless_request is not None
        assert spinless_request.default_overrides == {}
        assert "spin_polarized" not in spinless_request.row_values[0]

        spinless_result = run_source_configure_dialog(
            partial(
                NudgedElasticBandConfigDialog,
                specs=with_parameter_defaults(
                    controller.parameter_specs(), spinless_request.default_overrides
                ),
            ),
            spinless_request,
        )
        assert spinless_result is not None
        assert "spin_polarized" not in spinless_result.values

    def test_neb_dialog_heading_falls_back_when_the_endpoints_no_longer_resolve(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)
        monkeypatch.setattr(controller, "candidates", lambda: [])

        # No eligible endpoint any more: the stored sites still name the hop.
        request = controller.configure_request(["source-key"])
        assert request is not None
        assert request.intro_text == "Included paths: 'siteA → siteB · 2.5 Å'"

        # Without its sites the heading says so, and never shows the internal key.
        del document.sites[UUID(source["reactant_site_id"])]
        request = controller.configure_request(["source-key"])
        assert request is not None
        assert request.intro_text == "Included paths: Unnamed hop · 2.5 Å"

    def test_energy_barriers_controller_configure_request_and_apply(self, tmp_path: Path) -> None:
        from mufinder.app.workflow_config_codecs import workflow_row_configuration

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, row_settings={"num_farms": 2}
        )
        controller = _neb_controller(service, document, output_root)

        request = controller.configure_request(["source-key", "missing"])

        assert request is not None
        assert request.keys == ("source-key",)
        assert request.title == "Configure NEB parameters"
        assert request.intro_text == "Included paths: 'siteA → siteB · 2.5 Å'"
        assert request.read_only is False
        assert request.num_farms == 2
        assert request.species_options == ("Si", "H:mu")
        assert request.row_values[0]["tssearch_max_path_points"] == 11

        controller.apply_configuration(
            request.keys,
            configure_result({"tssearch_max_path_points": 8, "spin_polarized": True}),
            {"num_farms": 4},
        )

        params, _advanced, extras = workflow_row_configuration(definition, "source-key")
        assert extras == {"num_farms": 4}
        assert params == {"tssearch_max_path_points": 8, "spin_polarized": True}
        # An even image count is rounded up for climbing-image NEB.
        assert (
            controller.row_configuration(definition, "source-key")[0]["tssearch_max_path_points"]
            == 9
        )

        job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        inspected = controller.configure_request(["source-key"])
        assert inspected is not None
        assert (inspected.title, inspected.read_only) == ("Inspect NEB parameters", True)
        assert controller.configure_request(["missing"]) is None

    @pytest.mark.parametrize("status", ["failed", "stopped", "cancelled"])
    def test_energy_barriers_farm_count_edit_on_an_ended_row_takes_effect_on_the_rerun(
        self, tmp_path: Path, status: str
    ) -> None:
        """An ended NEB row is editable, and running it again writes the new ``NUM_FARMS``.

        The farm count in the row extras decides which files the runners read, and
        the ``.param`` decides what CASTEP does. Every run of an ended row rebuilds
        the ``.param`` from the row, so an edit on an ended row keeps the two in step.
        """

        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from tests.support.jobs import set_job_state

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, row_settings={"num_farms": 2}
        )

        _reset = start_again_by_reset(service)

        local = RecordingBackend()
        controller = _neb_controller(
            service,
            document,
            output_root,
            local_backend=local,
            prepare_jobs_for_resubmission=_reset,
        )
        (job,) = controller.materialize(["source-key"])
        param_path = output_root / job.label / f"{job.label}.param"
        assert "NUM_FARMS : 2" in param_path.read_text(encoding="utf-8")
        set_job_state(job, status)

        request = controller.configure_request(["source-key"])
        assert request is not None
        assert (request.title, request.read_only) == ("Configure NEB parameters", False)

        controller.apply_configuration(request.keys, configure_result(), {"num_farms": 4})
        controller.submit(["source-key"], target="local")

        assert local.calls[0][0] == [job]
        assert job.status == JobStatus.DEFINED
        assert workflow_row_configuration(definition, "source-key")[2] == {"num_farms": 4}
        assert "NUM_FARMS : 4" in param_path.read_text(encoding="utf-8")

    @pytest.mark.parametrize(("entered", "effective"), [(40, 41), (41, 41), (7, 7)])
    def test_energy_barriers_row_configuration_stores_the_image_count_castep_runs(
        self, tmp_path: Path, entered: int, effective: int
    ) -> None:
        """``TSSEARCH_MAX_PATH_POINTS`` counts intermediate images; climbing is locked on.

        With climbing on, CASTEP adds one image to an even count, so the effective
        count is the next odd number and an odd count is kept as entered.
        """

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)
        request = controller.configure_request(["source-key"])
        assert request is not None

        controller.apply_configuration(
            request.keys, configure_result({"tssearch_max_path_points": entered}), {}
        )

        values = controller.row_configuration(definition, "source-key")[0]
        assert values["tssearch_max_path_points"] == effective

    @pytest.mark.parametrize(
        (
            "project_cutoff",
            "project_grid",
            "reactant_defaults",
            "row_params",
            "expected_cell",
            "absent_cell",
            "expected_param",
            "absent_param",
        ),
        [
            pytest.param(
                500.0,
                (4, 4, 4),
                {},
                {
                    "basis_precision": "FINE",
                    "kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang"),
                },
                "KPOINT_MP_SPACING 0.05 1/ang",
                "KPOINT_MP_GRID",
                "BASIS_PRECISION : FINE",
                "CUT_OFF_ENERGY",
                id="basis_and_spacing_override_project_cutoff_and_grid",
            ),
            pytest.param(
                None,
                None,
                {
                    "basis_precision": "FINE",
                    "kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang"),
                },
                {
                    "cut_off_energy": ValueWithUnit(600.0, "eV"),
                    "kpoint_mp_grid": (2, 2, 2),
                },
                "KPOINT_MP_GRID 2 2 2",
                "KPOINT_MP_SPACING",
                "CUT_OFF_ENERGY : 600 eV",
                "BASIS_PRECISION",
                id="cutoff_and_grid_override_inherited_basis_and_spacing",
            ),
            pytest.param(
                500.0,
                (4, 4, 4),
                {
                    "basis_precision": "MEDIUM",
                    "kpoint_mp_spacing": ValueWithUnit(0.08, "1/ang"),
                },
                {
                    "cut_off_energy": ValueWithUnit(600.0, "eV"),
                    "kpoint_mp_grid": (2, 2, 2),
                },
                "KPOINT_MP_GRID 2 2 2",
                "KPOINT_MP_SPACING",
                "CUT_OFF_ENERGY : 600 eV",
                "BASIS_PRECISION",
                id="three_layer_grid_override_not_clobbered_by_dict_order",
            ),
            pytest.param(
                500.0,
                (4, 4, 4),
                {},
                {
                    "basis_precision": "FINE",
                    "kpoints_list": BlockSection("kpoints_list", ((0.0, 0.0, 0.0, 1.0),)),
                },
                "%BLOCK KPOINTS_LIST",
                "KPOINT_MP_GRID",
                "BASIS_PRECISION : FINE",
                "CUT_OFF_ENERGY",
                id="basis_and_kpoints_list_override_project_cutoff_and_grid",
            ),
        ],
    )
    def test_energy_barriers_mutually_exclusive_row_choices_drop_inherited_partners(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        project_cutoff: float | None,
        project_grid: tuple[int, int, int] | None,
        reactant_defaults: dict[str, object],
        row_params: dict[str, object],
        expected_cell: str,
        absent_cell: str,
        expected_param: str,
        absent_param: str,
    ) -> None:
        """Choosing basis precision/cutoff or k-point spacing/grid drops the inherited partner."""

        from mufinder.workflow.renderer import render_job

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.project.recommended_cutoff_energy = project_cutoff
        document.project.recommended_kpoint_grid = project_grid
        controller = _neb_controller(service, document, output_root)
        if reactant_defaults:
            monkeypatch.setattr(
                controller,
                "_reactant_defaults_for_candidate",
                lambda *_args, **_kwargs: dict(reactant_defaults),
            )
        controller.apply_configuration(["source-key"], configure_result(row_params), {})

        values = controller.row_configuration(definition, "source-key")[0]
        assert absent_param.lower() not in values
        assert absent_cell.lower() not in values

        described = controller.describe_rows(["source-key"])
        assert described is not None
        _active, _root, rows = described
        assert len(rows) == 1
        spec = rows[0][1]
        assert spec is not None
        cell_text, param_text = render_job(spec)
        assert expected_cell in cell_text
        assert absent_cell not in cell_text
        assert expected_param in param_text
        assert absent_param not in param_text

    def test_energy_barriers_controller_path_preview(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)

        preview = controller.path_preview("source-key")

        assert preview is not None
        assert preview.title == "siteA → siteB"
        assert preview.structure.origin == "energy_barriers_path_preview"
        assert preview.start_fractional == tuple(source["path_start_fractional"])
        assert preview.end_fractional == tuple(source["path_end_fractional"])
        assert controller.path_preview("missing") is None
        document.project.host_structure_id = None
        with pytest.raises(ValueError, match="pristine host structure is required"):
            controller.path_preview("source-key")

    @pytest.mark.parametrize(
        "calc_type", [NUDGED_ELASTIC_BAND_CALC_TYPE, TRANSITION_STATE_SEARCH_CALC_TYPE]
    )
    def test_energy_barriers_controller_validate_artifacts_checks_ts(
        self, tmp_path: Path, calc_type: str
    ) -> None:
        service = ProjectService()
        document = service.create_project(tmp_path / "e.mufinder", "E")
        controller = EnergyBarriersController(
            make_context(document=document), _stub_energy_barriers_deps(), lambda: None
        )
        job = _neb_job(service, document, "neb_path", calc_type)
        run = CalculationRun(job_id=job.id)
        parsed = CastepResult(completed=True, total_energy=-1.0)

        assert (
            controller.validate_artifacts(job, parsed, run, ParsedJobArtifacts(ts_missing=True))
            == "Expected CASTEP path output was not found: neb_path.ts"
        )
        # Under task farming the collector looked for the farmed name; report that.
        assert (
            controller.validate_artifacts(
                job,
                parsed,
                run,
                ParsedJobArtifacts(ts_missing=True, ts_path=tmp_path / "neb_path_farm001.ts"),
            )
            == "Expected CASTEP path output was not found: neb_path_farm001.ts"
        )
        assert (
            controller.validate_artifacts(
                job, parsed, run, ParsedJobArtifacts(ts_error="truncated band")
            )
            == "Failed to parse CASTEP path output: truncated band"
        )
        assert controller.validate_artifacts(job, parsed, run, no_artifacts()) is None

    def test_energy_barriers_controller_materialize_gives_a_path_its_own_folder(
        self,
        tmp_path: Path,
    ) -> None:
        """A path whose job name another job has gets a free one, and keeps it when written again."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        (first,) = _neb_controller(service, document, output_root).materialize(["source-key"])
        name = first.label
        document.jobs.pop(first.id)
        _definition.parameters["job_ids_by_label"].clear()
        other = service.add_job(
            document,
            label=name,
            workflow_stage=WorkflowStage.ENERGY_BARRIERS,
            calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        )
        cell = output_root / name / f"{name}.cell"
        before = cell.read_text(encoding="utf-8")
        cell.write_text("another job's cell", encoding="utf-8")
        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda job: output_root / job.label,
        )

        (job,) = controller.materialize(["source-key"])
        (again,) = controller.materialize(["source-key"])

        assert other.id != job.id == again.id
        assert job.label == f"{name}_2"
        assert (output_root / job.label / f"{job.label}.cell").read_text(encoding="utf-8") == before
        assert cell.read_text(encoding="utf-8") == "another job's cell"


class TestEnergyBarriersControllerNebDialogAndEndpoints:
    def test_neb_dialog_names_the_paths_it_opens_for(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            {
                **source,
                "path_start_fractional": [0.0, 0.0, 0.0],
                "path_end_fractional": [0.0, 0.0, 0.25],
            },
            {
                **source,
                "key": "source-key-2",
                "path_index": 2,
                "path_start_fractional": [0.0, 0.0, 0.0],
                "path_end_fractional": [0.25, 0.25, 0.0],
            },
        ]
        controller = _neb_controller(service, document, output_root)

        one = controller.configure_request(["source-key"])
        several = controller.configure_request(["source-key", "source-key-2"])

        assert one is not None and several is not None
        assert one.intro_text == "Included paths: 'siteA → siteB along c · 2.5 Å'"
        assert several.intro_text.startswith(
            "Included paths: 'siteA → siteB along c · 2.5 Å', 'siteA → siteB along "
        )
        opened = record_parameter_dialog_intros(monkeypatch)
        controller.configure_paths(["source-key", "source-key-2"])
        assert several.intro_full_text == several.intro_text
        assert opened[0].accessible_name == several.intro_full_text

    def test_neb_dialog_names_a_finished_path_without_its_sites_as_the_table_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        job, _result = _add_band(service, document)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        del document.sites[UUID(source["reactant_site_id"])]
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        monkeypatch.setattr(controller, "candidates", lambda: [])

        controller.refresh_view()
        request = controller.configure_request(["source-key"])

        (row,) = view.sources[-1]
        assert row.hop.startswith("barrier_neb")
        assert request is not None
        assert request.intro_text == f"Included paths: '{row.hop} · {row.path_length}'"

    def test_neb_dialog_gives_each_path_its_length_as_the_table_does(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            {**source, "path_length_ang": 2.501},
            {**source, "key": "source-key-2", "path_index": 2, "path_length_ang": 2.502},
        ]
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()
        request = controller.configure_request(["source-key", "source-key-2"])

        lengths = [row.path_length for row in view.sources[-1]]
        assert lengths == ["2.501 Å", "2.502 Å"]
        assert request is not None
        assert all(f"· {length}" in request.intro_text for length in lengths)

    def test_neb_explicit_unspecified_overrides_reactant_param_and_omits_spin_polarized(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reactant_dir = tmp_path / "reactant_run"
        reactant_dir.mkdir(parents=True, exist_ok=True)
        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda _job: reactant_dir,
        )
        (candidate,) = controller.candidates()
        seed = job_seed_name(candidate.reactant.job, lambda _job: reactant_dir)
        (reactant_dir / f"{seed}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
            encoding="utf-8",
        )

        def _choose_unspecified(dialog: NudgedElasticBandConfigDialog) -> int:
            editor = dialog._rows["spin_polarized"].editor
            assert editor is not None
            assert editor.value() is True
            editor._combo.setCurrentIndex(0)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _choose_unspecified)
        controller.configure_paths(["source-key"])

        params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
        assert params["spin_polarized"] is None
        reopened = controller.configure_request(["source-key"])
        assert reopened is not None
        assert "spin_polarized" not in reopened.row_values[0]

        # Reopening the dialog displays Unspecified rather than reverting to True.
        seen_reopened: list[object] = []

        def _inspect_reopened(dialog: NudgedElasticBandConfigDialog) -> int:
            editor = dialog._rows["spin_polarized"].editor
            assert editor is not None
            seen_reopened.append(editor.value())
            return QDialog.DialogCode.Rejected

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _inspect_reopened)
        controller.configure_paths(["source-key"])
        assert seen_reopened == [None]

        (job,) = controller.materialize(["source-key"])
        (param_path,) = output_root.rglob("*.param")
        param_text = param_path.read_text(encoding="utf-8")
        assert "SPIN_POLARIZED" not in param_text
        assert job.label

    def test_neb_spin_polarized_reset_prefers_reactant_param_over_structural_spins(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reactant_dir = tmp_path / "reactant_run"
        reactant_dir.mkdir(parents=True, exist_ok=True)
        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda _job: reactant_dir,
        )
        (candidate,) = controller.candidates()
        # Confirm the reactant structure carries nonzero spins, yet its .param ran SPIN_POLARIZED : FALSE.
        assert controller._structure_has_spins(candidate.reactant.structure)
        seed = job_seed_name(candidate.reactant.job, lambda _job: reactant_dir)
        (reactant_dir / f"{seed}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : FALSE\n",
            encoding="utf-8",
        )

        request = controller.configure_request(["source-key"])
        assert request is not None
        assert request.default_overrides == {"spin_polarized": False}

        def _reset_and_accept(dialog: NudgedElasticBandConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor.set_value(True)  # type: ignore[union-attr]
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_and_accept)
        controller.configure_paths(["source-key"])
        params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
        assert params["spin_polarized"] is False

    def test_neb_dialog_accepted_after_its_job_completes_stores_without_asking(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)
        (job,) = controller.materialize(["source-key"])
        set_job_state(job, "failed")
        asked: list[object] = []
        monkeypatch.setattr(
            "mufinder.app.workflow_table_utils.confirm_destructive",
            lambda *args, **kwargs: asked.append(args) or False,
        )

        def _complete_then_accept(dialog: NudgedElasticBandConfigDialog) -> int:
            # A check of the job finds its output while the editable dialog is open.
            set_job_state(job, "completed")
            dialog.set_values({"tssearch_max_path_points": 13})
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _complete_then_accept)
        controller.configure_paths(["source-key"])

        params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
        assert params["tssearch_max_path_points"] == 13
        assert asked == []
        assert controller.build_states()["source-key"].status == "completed"

    def test_neb_batch_reset_restores_each_paths_own_spin_default(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reverse_source = {
            **source,
            "key": "source-key-2",
            "path_index": 2,
            "reactant_site_id": source["product_site_id"],
            "product_site_id": source["reactant_site_id"],
            "reactant_structure_id": source["product_structure_id"],
            "product_structure_id": source["reactant_structure_id"],
            "reactant_run_id": source["product_run_id"],
            "product_run_id": source["reactant_run_id"],
            "reactant_job_id": source["product_job_id"],
            "product_job_id": source["reactant_job_id"],
        }
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            source,
            reverse_source,
        ]
        definition.parameters["configuration"]["sources"] = [source, reverse_source]

        job_dirs: dict[object, Path] = {}
        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda job: job_dirs.get(job.id),
        )
        candidates_by_key = {candidate.key: candidate for candidate in controller.candidates()}
        assert set(candidates_by_key) == {"source-key", "source-key-2"}
        for key, spin_text in (("source-key", "TRUE"), ("source-key-2", "FALSE")):
            reactant_job = candidates_by_key[key].reactant.job
            run_dir = tmp_path / f"reactant_{key}"
            run_dir.mkdir(parents=True, exist_ok=True)
            job_dirs[reactant_job.id] = run_dir
            seed = job_seed_name(reactant_job, lambda job: job_dirs.get(job.id))
            (run_dir / f"{seed}.param").write_text(
                f"TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : {spin_text}\n",
                encoding="utf-8",
            )

        # First set both paths to Unspecified in one batch.
        def _choose_unspecified(dialog: NudgedElasticBandConfigDialog) -> int:
            dialog._rows["spin_polarized"].editor._combo.setCurrentIndex(0)  # type: ignore[union-attr]
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _choose_unspecified)
        controller.configure_paths(["source-key", "source-key-2"])
        assert workflow_row_configuration(definition, "source-key")[0]["spin_polarized"] is None
        assert workflow_row_configuration(definition, "source-key-2")[0]["spin_polarized"] is None

        # Batch Reset restores each path's own reactant spin default (True vs False).
        def _reset_spin(dialog: NudgedElasticBandConfigDialog) -> int:
            dialog._reset_parameter("spin_polarized")
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_spin)
        controller.configure_paths(["source-key", "source-key-2"])
        assert workflow_row_configuration(definition, "source-key")[0]["spin_polarized"] is True
        assert workflow_row_configuration(definition, "source-key-2")[0]["spin_polarized"] is False

    def test_neb_magnetic_path_without_endpoint_job_seeds_true_and_keeps_spin_polarized_untouched(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_config_codecs import workflow_row_configuration
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)
        # Simulate a saved path whose endpoint structures carry spins while the endpoint job record is missing.
        monkeypatch.setattr(controller, "candidates", lambda: [])

        request = controller.configure_request(["source-key"])
        assert request is not None
        assert request.row_values[0]["spin_polarized"] is True
        assert request.default_overrides == {"spin_polarized": True}

        seen_initial: list[object] = []

        def _accept_untouched(dialog: NudgedElasticBandConfigDialog) -> int:
            editor = dialog._rows["spin_polarized"].editor
            assert editor is not None
            seen_initial.append(editor.value())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _accept_untouched)
        controller.configure_paths(["source-key"])

        assert seen_initial == [True]
        params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
        assert params["spin_polarized"] is True
        (job,) = controller.materialize(["source-key"])
        (param_path,) = output_root.rglob("*.param")
        assert "SPIN_POLARIZED : TRUE" in param_path.read_text(encoding="utf-8")
        assert job.label

    def test_neb_missing_product_job_still_inherits_reactant_param_spin_false(
        self, tmp_path: Path, qapp
    ) -> None:
        from mufinder.services.source_candidates import job_seed_name

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reactant_job = document.jobs[UUID(source["reactant_job_id"])]
        reactant_dir = tmp_path / "reactant_run"
        reactant_dir.mkdir(parents=True, exist_ok=True)
        seed = job_seed_name(reactant_job, lambda _job: reactant_dir)
        (reactant_dir / f"{seed}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : FALSE\n",
            encoding="utf-8",
        )
        # Remove only the product job so self.candidates() drops the path while reactant stays readable.
        del document.jobs[UUID(source["product_job_id"])]

        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda job: reactant_dir if job.id == reactant_job.id else None,
        )
        assert controller.candidates() == []

        request = controller.configure_request(["source-key"])
        assert request is not None
        assert request.row_values[0]["spin_polarized"] is False
        assert request.default_overrides == {"spin_polarized": False}

        (job,) = controller.materialize(["source-key"])
        (param_path,) = output_root.rglob("*.param")
        assert "SPIN_POLARIZED : FALSE" in param_path.read_text(encoding="utf-8")
        assert job.label

    @pytest.mark.parametrize(
        ("initial_farms", "edit_to", "expected_mixed", "expected_farms"),
        [
            pytest.param((2, 4), None, True, (2, 4), id="mixed-untouched-preserves-each"),
            pytest.param((None, 4), None, True, (1, 4), id="mixed-default-and-4-untouched"),
            pytest.param((2, 4), 3, True, (3, 3), id="mixed-changed-to-3"),
            pytest.param((2, 4), 1, True, (1, 1), id="mixed-changed-to-1"),
            pytest.param((2, 2), None, False, (2, 2), id="agreed-untouched-preserves-2"),
        ],
    )
    def test_neb_batch_configure_mixed_and_agreed_num_farms(
        self,
        tmp_path: Path,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
        initial_farms: tuple[int | None, int | None],
        edit_to: int | None,
        expected_mixed: bool,
        expected_farms: tuple[int, int],
    ) -> None:
        from PySide6.QtWidgets import QDialog

        from mufinder.app.workflow_config_codecs import (
            num_farms_from_extras,
            workflow_row_configuration,
        )

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            {**source, "key": "source-key", "path_index": 1},
            {
                **source,
                "key": "source-key-2",
                "path_index": 2,
                "path_end_fractional": [0.25, 0.25, 0.0],
            },
        ]
        row_settings: dict[str, dict[str, object]] = {}
        for key, farms in zip(("source-key", "source-key-2"), initial_farms, strict=True):
            entry: dict[str, object] = {"parameter_values": {}}
            if farms is not None:
                entry["num_farms"] = farms
            row_settings[key] = entry
        definition.parameters["configuration"] = {"row_settings": row_settings}
        controller = _neb_controller(service, document, output_root)

        request = controller.configure_request(["source-key", "source-key-2"])
        assert request is not None
        assert request.num_farms_mixed is expected_mixed
        assert request.num_farms == (1 if expected_mixed else (initial_farms[0] or 1))

        seen_mixed: list[bool] = []

        def _exec(dialog: NudgedElasticBandConfigDialog) -> int:
            seen_mixed.append(dialog.num_farms_mixed())
            assert dialog._num_farms_mixed_marker.isHidden() is (not expected_mixed)
            assert dialog._mixed_notice.isHidden() is (not expected_mixed)
            if edit_to is not None:
                dialog._num_farms_spin.setValue(edit_to)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _exec)
        controller.configure_paths(["source-key", "source-key-2"])

        assert seen_mixed == [expected_mixed]
        extras_first = workflow_row_configuration(definition, "source-key")[2]
        extras_second = workflow_row_configuration(definition, "source-key-2")[2]
        assert (
            num_farms_from_extras(extras_first),
            num_farms_from_extras(extras_second),
        ) == expected_farms
        if initial_farms[0] is None and edit_to is None:
            assert "num_farms" not in extras_first

    def test_energy_barriers_choose_endpoint_uses_stopping_sites_and_rejects_ts_in_generate_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import muon_sites_dialog

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _ts_job, _ts_struct, _ts_phonon = _seed_relaxed_transition_state(
            service, document
        )
        warnings: list[tuple[str, str]] = []
        persisted: list[str] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            persisted=persisted,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        seen_requests: list[object] = []

        def _fake_choose_sites(_doc, request, **_kwargs):
            seen_requests.append(request)
            return muon_sites_dialog.SiteChoice(keys=(source["product_site_id"],))

        monkeypatch.setattr(muon_sites_dialog, "choose_sites", _fake_choose_sites)
        controller.choose_endpoint("reactant")

        assert len(seen_requests) == 1
        assert seen_requests[0].accepted_kinds == "stopping_sites"
        assert seen_requests[0].many is False
        assert (
            document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["selected_reactant_key"]
            == source["product_site_id"]
        )
        assert persisted == ["persist"]

        # Generating paths with a transition state as an endpoint is refused cleanly.
        controller.generate_paths(ts_record.source_key, source["product_site_id"], "4.0")
        assert warnings
        assert "equilibrium" in warnings[-1][1].lower() or "endpoint" in warnings[-1][1].lower()

    @pytest.mark.parametrize(("exchanges", "order"), [(True, 2), (None, None)])
    def test_energy_barriers_save_transition_state_converts_supercell_coords_to_host_fractional(
        self, tmp_path: Path, exchanges, order
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import TransitionStateSavePayload
        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # Supercell fractional (0.25, 0.25, 0.25) in a 2x1x1 supercell (a=10 Å vs host a=5 Å)
        # corresponds to Cartesian (2.5, 1.25, 1.25) Å, i.e. host fractional (0.5, 0.25, 0.25).
        persisted: list[str] = []
        refreshed: list[bool] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            persisted=persisted,
            deps=_stub_energy_barriers_deps(
                refresh_site_consumers=lambda reclass: refreshed.append(reclass)
            ),
        )

        payload = TransitionStateSavePayload(
            hop_key="source-key",
            fractional_position=(0.25, 0.25, 0.25),
            unwrapped_fractional_position=(0.25, 0.25, 0.25),
            cartesian_position_ang=(2.5, 1.25, 1.25),
            start_fractional=(0.25, 0.25, 0.25),
            end_fractional=(0.75, 0.25, 0.25),
            locus_dimension=1,
            symmetry_constraint_count=2,
            constraint_normals_cartesian=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            wyckoff_label="2a",
            site_symmetry_symbol="2mm",
            source="symmetry_locus",
            clearance_ang=1.42,
            uep_potential_ev=-0.25,
            hop_angle_deg=0.0,
            exchanges_endpoints=exchanges,
            stabilizer_order=order,
            locus_coordinates_ang=(0.15,),
        )
        record = controller.save_transition_state(payload)

        assert record is not None
        assert record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert record.fractional_position == pytest.approx((0.5, 0.25, 0.25), abs=1e-6)
        # Symmetry not established at a moved position is saved as unknown, not as identity:
        # read back from the project's site record.
        from mufinder.services.stopping_sites import transition_state_metadata_for_charge

        metadata = transition_state_metadata_for_charge(
            document.sites[record.representative_site_id], record.charge_state
        )
        assert "exchanges_endpoints" in metadata and "stabilizer_order" in metadata
        assert metadata["exchanges_endpoints"] is exchanges
        assert metadata["stabilizer_order"] == order
        assert view.transition_state_explorer.selected_site_id == str(record.id)
        assert persisted == ["persist"]
        assert refreshed == [False]

    def test_opening_a_project_with_hops_from_a_drifted_cell_leaves_them_as_saved(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # The initial cell drifted 0.1 Å along a. The stored hop runs from its raw relaxed
        # muon to the final cell's, which is not a hop once the drift is taken out: in the
        # initial cell's frame the final site is at x = 0.77.
        reactant = document.structures[UUID(source["reactant_structure_id"])]
        reactant.fractional_positions = [[0.0, 0.0, 0.0], [0.54, 0.5, 0.5], [0.27, 0.25, 0.25]]
        for stored in (
            *document.ui_state["energy_barriers_form"]["generated_sources"],
            *definition.parameters["configuration"]["sources"],
        ):
            stored["path_start_fractional"] = [0.27, 0.25, 0.25]
            stored["path_end_fractional"] = [0.75, 0.25, 0.25]
            stored["path_length_ang"] = 2.4
        service.save_project(document)

        def saved_files() -> dict[str, bytes]:
            root = document.project_root
            return {
                str(path.relative_to(root)): path.read_bytes()
                for path in sorted(root.rglob("*.json"))
                # Saving rewrites the project header, and opening the page records its
                # endpoint pickers in the UI state, whatever the hops are.
                if path.name not in {"project.json", "state.json"}
            }

        def stored_hops() -> object:
            state = json.loads((document.project_root / "state.json").read_text())
            return state["energy_barriers_form"]["generated_sources"]

        before, hops_before = saved_files(), stored_hops()
        reopened = service.load_project(document.project_root)
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, reopened, output_root, view_getter=lambda: view)
        controller.refresh_view()
        assert controller.path_preview("source-key") is not None
        service.save_project(reopened)

        after = saved_files()
        assert {name: after[name] for name in before} == before
        assert stored_hops() == hops_before
        (stored,) = hops_before
        assert stored["path_start_fractional"] == [0.27, 0.25, 0.25]
        assert stored["path_end_fractional"] == [0.75, 0.25, 0.25]

    def test_a_saved_transition_state_is_put_in_the_pristine_host_it_relaxes_in(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import TransitionStateSavePayload
        from mufinder.services.stopping_sites import transition_state_metadata_for_charge

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # The hop's initial cell relaxed with its whole host 0.1 Å along a, so the explorer's
        # positions are 0.1 Å along a from the pristine host's.
        reactant = document.structures[UUID(source["reactant_structure_id"])]
        reactant.fractional_positions = [[0.0, 0.0, 0.0], [0.54, 0.5, 0.5], [0.27, 0.25, 0.25]]
        controller = _neb_controller(
            service, document, output_root, view_getter=lambda: _FakeEnergyBarriersView()
        )

        record = controller.save_transition_state(
            TransitionStateSavePayload(
                hop_key="source-key",
                fractional_position=(0.52, 0.25, 0.25),
                unwrapped_fractional_position=(0.52, 0.25, 0.25),
                cartesian_position_ang=(2.6, 1.25, 1.25),
                start_fractional=(0.27, 0.25, 0.25),
                end_fractional=(0.77, 0.25, 0.25),
                locus_dimension=0,
                symmetry_constraint_count=3,
                constraint_normals_cartesian=(),
                wyckoff_label="",
                site_symmetry_symbol=None,
                source="symmetry_locus",
                clearance_ang=1.4,
                uep_potential_ev=None,
                hop_angle_deg=0.0,
                exchanges_endpoints=True,
                stabilizer_order=2,
                locus_coordinates_ang=(),
            )
        )

        assert record is not None
        assert record.fractional_position == pytest.approx((0.5, 0.25, 0.25), abs=1e-9)
        metadata = transition_state_metadata_for_charge(
            document.sites[record.representative_site_id], record.charge_state
        )
        assert metadata["supercell_fractional_position"] == pytest.approx(
            [0.5, 0.25, 0.25], abs=1e-9
        )
        # The hop it was found on stays in the hop's own frame.
        assert metadata["hop_start_fractional"] == pytest.approx([0.27, 0.25, 0.25])


class TestEnergyBarriersControllerSaddlesAndHessians:
    def test_energy_barriers_explorer_handoffs_relax_hessian_modes_reclassify_nudge_catalogue_remove(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils
        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        phonon_file = tmp_path / "ts.phonon"
        phonon_file.write_text(
            "\n".join(
                [
                    " BEGIN header",
                    " Number of ions 3",
                    " Number of branches 3",
                    " Number of wavevectors 1",
                    " Frequencies in cm-1",
                    " Unit cell vectors (A)",
                    "   5.000000 0.000000 0.000000",
                    "   0.000000 5.000000 0.000000",
                    "   0.000000 0.000000 5.000000",
                    " Fractional Co-ordinates",
                    "      1   0.980000 0.000000 0.000000   Si  28.0855",
                    "      2   0.520000 0.500000 0.500000   Si  28.0855",
                    "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
                    " END header",
                    " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
                    "      1   -450.000000",
                    "      2   -220.000000",
                    "      3    600.000000",
                    " Phonon Eigenvectors",
                    " Mode Ion   X                          Y                          Z",
                    "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   3   1.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   3   0.000000 0.000000  1.000000 0.000000  0.000000 0.000000",
                    "    3   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    3   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    3   3   0.000000 0.000000  0.000000 0.000000  1.000000 0.000000",
                ]
            ),
            encoding="utf-8",
        )
        ts_record, _ts_job, _ts_struct, ts_phonon = _seed_relaxed_transition_state(
            service, document, name="TS ridge", phonon_zpe_eV=0.45, phonon_file=phonon_file
        )
        staged_calls: list[tuple] = []
        hessian_calls: list[tuple] = []
        opened_modes: list[str] = []
        opened_catalogue: list[object] = []
        refreshed: list[bool] = []
        warnings: list[tuple[str, str]] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                saddle_relaxations=FakeSaddleRelaxationOwner(
                    stage_transition_state_row=lambda site_id, **kw: (
                        staged_calls.append((site_id, kw)) or "staged-key"
                    )
                ),
                muon_hessians=FakeMuonHessianOwner(
                    ensure_and_run_muon_hessian=lambda source_key, **kw: (
                        hessian_calls.append((source_key, kw)) or True
                    )
                ),
                open_phonon_analysis=lambda result_id: opened_modes.append(result_id),
                open_site_catalogue=lambda site_id: opened_catalogue.append(site_id),
                refresh_site_consumers=lambda reclass: refreshed.append(reclass),
                show_warning=lambda t, m: warnings.append((t, m)),
                has_cluster_profiles=lambda: True,
            ),
        )

        # Relax hand-off
        assert controller.stage_transition_state_relaxation(str(ts_record.id)) == "staged-key"
        assert staged_calls[0][0] == ts_record.representative_site_id
        assert "show_page" not in staged_calls[0][1]

        # Hessian hand-off (with cluster choice dialog -> cluster)
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "cluster")
        assert controller.run_transition_state_hessian(str(ts_record.id)) is True
        assert hessian_calls == [(ts_record.source_key, {"target": "cluster"})]

        # Open modes hand-off
        controller.open_transition_state_modes(str(ts_record.id))
        assert opened_modes == [str(ts_phonon.id)]

        # Open Site catalogue focused on selected TS
        view.transition_state_explorer.selected_site_id = str(ts_record.id)
        controller.open_site_catalogue()
        assert opened_catalogue == [ts_record.id]

        # Nudge off ridge creates a new child TS displaced transversely along y
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "plus")
        nudged = controller.nudge_transition_state_off_ridge_action(str(ts_record.id))
        assert nudged is not None
        assert nudged.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        assert nudged.id != ts_record.id
        assert abs(nudged.fractional_position[1] - ts_record.fractional_position[1]) > 1e-3

        # Removing TS with relaxation job is refused cleanly; removing fresh unrelaxed TS succeeds
        assert controller.remove_transition_state(str(ts_record.id)) is False
        assert warnings and "relaxation job" in warnings[-1][0].lower()

        fresh_ts = create_transition_state_site(
            document, (0.5, 0.5, 0.25), name="Fresh TS", charge_state="positive_muon"
        )
        assert controller.remove_transition_state(str(fresh_ts.id)) is True
        assert fresh_ts.id not in document.stopping_sites

        # Reclassifying relaxed TS as stopping site confirms and updates site consumers
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)
        assert controller.mark_transition_state_as_stopping_site(str(ts_record.id)) is True
        assert (
            document.stopping_sites[ts_record.id].origin_kind
            != STOPPING_SITE_TRANSITION_STATE_ORIGIN
        )
        assert True in refreshed

    def test_energy_barriers_link_shared_saddle_preserves_across_configure_and_generate(
        self, tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_config_codecs import workflow_row_configuration

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path, paths=2
        )
        ts_pos, _j1, _s1, _p1 = _seed_relaxed_transition_state(
            service, document, name="Shared TS", charge_state="positive_muon"
        )
        ts_mu0, _j2, _s2, _p2 = _seed_relaxed_transition_state(
            service, document, name="Mu0 TS", charge_state="muonium"
        )
        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        # Charge-state mismatch is rejected
        assert controller.set_path_saddle(["source-key"], ts_mu0.id) is False
        assert warnings and "charge" in warnings[-1][0].lower()

        # Linking one TS across two paths stores saddle extras in both row_settings
        assert controller.set_path_saddle(["source-key", "source-key-2"], ts_pos.id) is True
        for key in ("source-key", "source-key-2"):
            _p, _a, extras = workflow_row_configuration(definition, key)
            assert extras["saddle_site_id"] == str(ts_pos.id)

        # Editing NEB parameters via Configure… preserves the saddle extras
        def _accept_farms(dialog: NudgedElasticBandConfigDialog) -> int:
            dialog._num_farms_spin.setValue(4)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _accept_farms)
        controller.configure_paths(["source-key"])
        _p, _a, extras_after = workflow_row_configuration(definition, "source-key")
        assert extras_after["num_farms"] == 4
        assert extras_after["saddle_site_id"] == str(ts_pos.id)

        # Regenerating paths carries saddle_site_id onto the matching physical hop
        controller.generate_paths(source["reactant_site_id"], source["product_site_id"], "4.0")
        _p, _a, extras_regen = workflow_row_configuration(definition, "source-key")
        assert extras_regen["saddle_site_id"] == str(ts_pos.id)

        # Resetting to None restores Auto (IDPP)
        assert controller.set_path_saddle(["source-key"], None) is True
        _p, _a, extras_cleared = workflow_row_configuration(definition, "source-key")
        assert "saddle_site_id" not in extras_cleared

    def test_energy_barriers_linked_saddle_barriers_show_signed_negative_zpe_and_caveats(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service,
            document,
            source,
            reactant_energy_eV=-100.000,
            product_energy_eV=-100.010,
            reactant_zpe_eV=0.600,
            product_zpe_eV=0.580,
            phonon_scope="muon_only",
        )
        ts_record, ts_job, _s, _p = _seed_relaxed_transition_state(
            service,
            document,
            name="Low-ZPE TS",
            total_energy_eV=-99.950,  # ΔE_cl = +50 meV forward, +60 meV reverse
            phonon_zpe_eV=0.500,  # ΔZPE = -100 meV -> Fwd + ΔZPE = -50 meV!
            phonon_scope="full_cell",  # Mixed phonon scope -> '*' caveat!
        )
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ts_job,
            ],
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        row = view.sources[-1][0]
        # The NEB column keeps the job's status; the Method column says the energies are direct.
        assert row.status == "ready"
        assert row.method == "direct"
        assert row.saddle_seed.startswith("Low-ZPE TS")
        assert row.barrier_forward == "+50 meV"
        assert row.barrier_forward_zpe == "\N{MINUS SIGN}50 meV*"
        assert row.barrier_reverse == "+60 meV"
        assert (
            "Direct saddle + ΔZPE: Forward \N{MINUS SIGN}50 meV, Reverse \N{MINUS SIGN}20 meV"
            in row.tooltip
        )
        assert "Full cell and Muon only phonon calculations" in row.tooltip

    def test_hop_projection_is_none_without_a_document_or_a_row(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        controller = _neb_controller(service, document, output_root)

        assert controller.hop_projection("no-such-key") is None
        projection = controller.hop_projection("source-key")
        assert projection is not None and projection.key == "source-key"

        assert _neb_controller(service, None, output_root).hop_projection("source-key") is None

    def test_hop_projection_direct_energy_is_against_the_hops_own_initial_run(
        self,
        tmp_path: Path,
    ) -> None:
        """The endpoint picker moves the saved transition state's ΔE, never the hop's."""

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service, document, source, reactant_energy_eV=-100.000, product_energy_eV=-100.010
        )
        ts_record, ts_job, _s, _p = _seed_relaxed_transition_state(
            service, document, name="Picker TS", total_energy_eV=-99.950
        )
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ts_job,
            ],
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        def saved_delta_e() -> str:
            controller.refresh_view()
            rows = view.transition_state_explorer.saved_calls[-1][0]
            return next(row for row in rows if row.site_id == str(ts_record.id)).delta_energy_mev

        form = document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]
        seen: dict[str, tuple[str, float | None]] = {}
        for picked in (source["reactant_site_id"], source["product_site_id"]):
            form["selected_reactant_key"] = picked
            projection = controller.hop_projection("source-key")
            assert projection is not None and projection.direct is not None
            seen[picked] = (saved_delta_e(), projection.direct.forward_eV)

        # The saved table follows the picker: +50 meV from the initial site, +60 from the final.
        assert seen[source["reactant_site_id"]][0] == "+50"
        assert seen[source["product_site_id"]][0] == "+60"
        # The hop's direct energy stays against its own initial run.
        for _delta_text, forward_ev in seen.values():
            assert forward_ev == pytest.approx(0.050)

    def test_energy_barriers_ts_seeded_neb_materialises_intermediate_and_snapshots_provenance(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.workflow_controllers.energy_barriers import NEB_SEED_PROVENANCE_MAPPING

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _ts_job, _ts_struct, _ts_phonon = _seed_relaxed_transition_state(
            service,
            document,
            name="Off-axis TS",
            host_fractional=(
                0.5,
                0.40,
                0.25,
            ),  # distinctly off the (0.5, 0.25, 0.25) linear midpoint!
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        (job,) = controller.materialize(["source-key"])

        cell_files = list(output_root.rglob("*.cell"))
        assert len(cell_files) == 1
        cell_text = cell_files[0].read_text(encoding="utf-8")
        assert "%BLOCK POSITIONS_FRAC_INTERMEDIATE" in cell_text
        assert "0.400000" in cell_text or "0.4 " in cell_text

        provenance_map = definition.parameters[NEB_SEED_PROVENANCE_MAPPING]
        snap = provenance_map[str(job.id)]
        assert snap["seeding_mode"] == "relaxed_ts"
        assert snap["seeded_saddle_site_id"] == str(ts_record.id)
        assert snap["seeded_saddle_run_id"] == str(
            document.sites[ts_record.representative_site_id].relaxation_run_id
        )

        # Complete the NEB job and copy provenance into Result.data via build_result
        job_dir = cell_files[0].parent
        ts_path = job_dir / f"{job_dir.name}.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
        artifacts = collect_job_artifacts(job_dir, job_dir.name, want_ts=True)
        built = controller.build_result(job, completed_castep_result(), run, artifacts)
        assert built.payload["seeding_mode"] == "relaxed_ts"
        assert built.payload["seeded_saddle_site_id"] == str(ts_record.id)
        result = _Result(
            calculation_run_id=run.id,
            result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
            data=dict(built.payload),
        )
        run.result_id = result.id
        job.status = JobStatus.COMPLETED
        document.runs[run.id] = run
        document.results[result.id] = result

        # Changing live saddle link to Auto (IDPP) NEVER relabels the completed band!
        assert controller.set_path_saddle(["source-key"], None) is True
        row = view.sources[-1][0]
        assert row.status == "completed"
        assert "Off-axis TS" in row.saddle_seed

    def test_energy_barriers_promote_neb_peak_preserves_distorted_supercell_and_rejects_endpoint_max(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN
        from mufinder.services.stopping_sites import transition_state_metadata_for_charge

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_path = tmp_path / "barrier.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        job, result = _add_band(service, document, ts_path)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        warnings: list[tuple[str, str]] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        controller.refresh_view()
        assert view.sources[-1][0].can_promote_peak is True

        promoted = controller.promote_neb_peak("source-key")
        assert promoted is not None
        assert promoted.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
        muon_site = document.sites[promoted.representative_site_id]
        ts_meta = transition_state_metadata_for_charge(muon_site, "positive_muon")
        seeded_id = UUID(str(ts_meta["seed_structure_id"]))
        assert seeded_id in document.structures
        assert view.transition_state_explorer.selected_site_id == str(promoted.id)
        (saved,) = view.transition_state_explorer.saved_calls[-1][0]
        assert saved.is_converged_neb_peak is False

        # Saved again once its log shows the band converged at this image.
        write_neb_log(ts_path)
        peak = controller.promote_neb_peak("source-key")
        rows, _selected = view.transition_state_explorer.saved_calls[-1]
        saved = {row.site_id: row for row in rows}[str(peak.id)]
        assert saved.is_converged_neb_peak is True
        assert saved.is_relaxed is False

        # Monotonic band whose maximum is at an endpoint is rejected cleanly
        mono_lines = _NEB_TS_FIXTURE.read_text(encoding="utf-8").splitlines()
        energy_counter = 0
        for idx, line in enumerate(mono_lines):
            if "<-- E" in line:
                parts = line.split()
                parts[0] = f"{-10.0 - energy_counter * 0.1:.10E}"
                mono_lines[idx] = "  " + "  ".join(parts)
                energy_counter += 1
        mono_path = tmp_path / "monotonic.ts"
        mono_path.write_text("\n".join(mono_lines), encoding="utf-8")
        result.data["transition_state_file"] = str(mono_path)
        controller._ts_file_cache.clear()
        assert controller.promote_neb_peak("source-key") is None
        assert warnings

    def test_energy_barriers_imaginary_mode_tangent_angle_in_preview(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # A result of a project moved from Windows, read through its own output.
        relative = "files/quantum_corrections/aligned/aligned.phonon"
        phonon_file = document.project_root / relative
        phonon_file.parent.mkdir(parents=True)
        phonon_file.write_text(_ALIGNED_PHONON_TEXT, encoding="utf-8")
        ts_record, _j, _s, phonon_result = _seed_relaxed_transition_state(
            service, document, name="Aligned TS", phonon_zpe_eV=0.40, phonon_file=phonon_file
        )
        phonon_result.data["phonon_file"] = "C:\\work\\Demo.mufinder\\" + relative.replace(
            "/", "\\"
        )
        phonon_result.output_files = [relative]
        controller = _neb_controller(service, document, output_root)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        preview = controller.path_preview("source-key")
        assert preview is not None
        assert preview.saddle_cartesian is not None
        assert "imag mode 10.0° from hop" in preview.title

    def test_hop_card_mode_angle_follows_the_linked_saddles_hessian(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        phonon_file = tmp_path / "aligned.phonon"
        phonon_file.write_text(_ALIGNED_PHONON_TEXT, encoding="utf-8")
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(
            service, document, name="Aligned TS", phonon_zpe_eV=0.40, phonon_file=phonon_file
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        view.current_key = "source-key"
        controller.show_path("source-key")
        angle = "Imaginary mode 10.0° from the hop"
        assert angle in view.cards[-1].lines["hessian"].details

        # The Hessian goes, with nothing on the row to redraw the viewer: the card drops
        # the angle on its next refresh rather than keeping the old mode's.
        phonon_result_id = controller.hop_projection("source-key").saddle.phonon_result_id
        assert phonon_result_id is not None
        del document.results[phonon_result_id]
        assert angle not in controller.hop_card("source-key").lines["hessian"].details

    def test_energy_barriers_stale_endpoint_and_stale_saddle_blocked_from_submission(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            set_stopping_site_kind,
        )

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reconcile_stopping_sites(document)
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(service, document, name="TS stale")
        warnings: list[tuple[str, str]] = []
        local = RecordingBackend()
        controller = _neb_controller(
            service,
            document,
            output_root,
            local_backend=local,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        # Reclassifying the linked saddle to an equilibrium site marks the saddle stale and blocks run
        set_stopping_site_kind(document, ts_record.id, "stopping_site")
        assert controller.build_states()["source-key"].status == "stale"
        assert controller.pre_submit_check(["source-key"]) is False
        controller.submit(["source-key"], target="local")
        assert local.calls == []
        assert warnings

        # Clear the stale saddle, then reclassify the reactant endpoint to a transition state
        assert controller.set_path_saddle(["source-key"], None) is True
        reactant_record = next(
            r
            for r in document.stopping_sites.values()
            if str(r.representative_site_id) == source["reactant_site_id"]
        )
        set_stopping_site_kind(document, reactant_record.id, "transition_state")
        assert controller.build_states()["source-key"].status == "stale"
        assert controller.pre_submit_check(["source-key"]) is False
        controller.submit(["source-key"], target="local")
        assert local.calls == []

        # Row status uses the compact "stale endpoint" badge while the tooltip and the step card keep the full reason.
        stale_row = next(row for row in controller._path_rows() if row.key == "source-key")
        assert stale_row.status == "stale endpoint"
        assert stale_row.stale is True
        assert "Reclassified as a transition state." in stale_row.stale_reason
        assert "Reclassified as a transition state." in stale_row.tooltip
        preview = controller.path_preview("source-key")
        assert preview is not None
        assert "Reclassified as a transition state." in preview.notes

    def test_nudge_off_ridge_requires_current_hessian_while_open_modes_stays_available(
        self,
        tmp_path: Path,
    ) -> None:
        """Earlier or unconfirmed Hessians disable nudging but remain inspectable via Open modes."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        phonon_file = tmp_path / "ridge_old.phonon"
        phonon_file.write_text(
            "\n".join(
                [
                    " BEGIN header",
                    " Number of ions 3",
                    " Number of branches 3",
                    " Number of wavevectors 1",
                    " Frequencies in cm-1",
                    " Unit cell vectors (A)",
                    "   5.000000 0.000000 0.000000",
                    "   0.000000 5.000000 0.000000",
                    "   0.000000 0.000000 5.000000",
                    " Fractional Co-ordinates",
                    "      1   0.000000 0.000000 0.000000   Si  28.0855",
                    "      2   0.500000 0.500000 0.500000   Si  28.0855",
                    "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
                    " END header",
                    " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
                    "      1   -450.000000",
                    "      2   -220.000000",
                    "      3    600.000000",
                    " Phonon Eigenvectors",
                    " Mode Ion   X                          Y                          Z",
                    "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   3   1.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   3   0.000000 0.000000  1.000000 0.000000  0.000000 0.000000",
                    "    3   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    3   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    3   3   0.000000 0.000000  0.000000 0.000000  1.000000 0.000000",
                ]
            ),
            encoding="utf-8",
        )
        ts_record, _ts_job, _ts_struct, ts_phonon = _seed_relaxed_transition_state(
            service, document, name="TS stale ridge", phonon_zpe_eV=0.45, phonon_file=phonon_file
        )
        assert ts_phonon is not None
        # Mark the phonon result as coming from an earlier relaxation run.
        ts_phonon.data["source_relaxation_run_id"] = "00000000-0000-0000-0000-000000000001"

        opened_modes: list[str] = []
        warnings: list[tuple[str, str]] = []
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                open_phonon_analysis=lambda rid: opened_modes.append(rid),
                show_warning=lambda t, m: warnings.append((t, m)),
            ),
        )

        controller.refresh_view()
        saved_rows = view.transition_state_explorer.saved_calls[-1][0]
        row = next(r for r in saved_rows if r.site_id == str(ts_record.id))
        assert row.has_completed_hessian is True
        assert row.can_nudge_off_ridge is False
        assert "earlier" in row.hessian

        # Historical modes remain inspectable via Open modes.
        controller.open_transition_state_modes(str(ts_record.id))
        assert opened_modes == [str(ts_phonon.id)]

        # Direct nudge attempt is refused cleanly without creating a child record.
        before_count = len(document.stopping_sites)
        assert controller.nudge_transition_state_off_ridge_action(str(ts_record.id)) is None
        assert len(document.stopping_sites) == before_count
        assert warnings and "earlier or unconfirmed geometry" in warnings[-1][1]

    def test_active_uep_field_ignores_completed_uep_jobs_from_previous_host(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_active_uep_field filters completed UEP source jobs to structures of the active host."""

        from datetime import datetime, timedelta, timezone
        from mufinder.domain.workflows import UEP_SOURCE_CALC_TYPE

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        active_host = document.structures[document.project.host_structure_id]
        old_host = _Structure(
            label="old-host",
            origin="imported",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Cu"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[old_host.id] = old_host

        # Newer completed UEP job configured on old_host.
        old_job = service.add_job(
            document,
            label="uep_old_host",
            workflow_stage=WorkflowStage.UEP,
            calc_type=UEP_SOURCE_CALC_TYPE,
        )
        old_job.status = JobStatus.COMPLETED
        old_job.completed_at = datetime(2026, 6, 2, tzinfo=timezone.utc)
        old_def = _CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source_set",
            input_structure_ids=[old_host.id],
            parameters={"job_ids_by_label": {"old": str(old_job.id)}},
        )
        document.calculations[old_def.id] = old_def

        def _write_uep_files(job_obj) -> None:
            folder = output_root / job_obj.label
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{job_obj.label}.den_fmt").write_text("den", encoding="utf-8")
            (folder / f"{job_obj.label}.castep").write_text("castep", encoding="utf-8")

        _write_uep_files(old_job)

        loaded_paths: list[Path] = []
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "load_uep_source",
            lambda *, den_fmt_path, **_kw: loaded_paths.append(den_fmt_path) or object(),
        )
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "UepField",
            lambda source: ("field", source),
        )

        controller = _neb_controller(
            service,
            document,
            output_root,
            job_output_directory=lambda job_obj: output_root / job_obj.label,
            job_seed_name=lambda job_obj: job_obj.label,
        )
        # Only the old-host UEP job exists -> UEP must stay unavailable for active_host.
        field, sig = controller._active_uep_field(document, active_host)
        assert field is None and sig is None
        assert loaded_paths == []

        # Add an older UEP job on a pristine relaxation derived from active_host -> MUST be picked.
        derived_host = _Structure(
            label="relaxed-active-host",
            origin="pristine_relaxation",
            parent_structure_id=active_host.id,
            lattice_vectors=active_host.lattice_vectors,
            species=list(active_host.species),
            fractional_positions=[list(p) for p in active_host.fractional_positions],
        )
        document.structures[derived_host.id] = derived_host
        active_job = service.add_job(
            document,
            label="uep_active_host",
            workflow_stage=WorkflowStage.UEP,
            calc_type=UEP_SOURCE_CALC_TYPE,
        )
        active_job.status = JobStatus.COMPLETED
        active_job.completed_at = old_job.completed_at - timedelta(days=1)
        active_def = _CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source_set",
            input_structure_ids=[derived_host.id],
            parameters={"job_ids_by_label": {"active": str(active_job.id)}},
        )
        document.calculations[active_def.id] = active_def
        _write_uep_files(active_job)

        field2, sig2 = controller._active_uep_field(document, active_host)
        assert field2 is not None and sig2 is not None
        assert len(loaded_paths) == 1
        assert loaded_paths[0].parent.name == "uep_active_host"

    def test_remove_transition_state_blocks_when_staged_in_muon_relaxation_form(
        self,
        tmp_path: Path,
    ) -> None:
        """Removing a freshly staged TS with no job yet must be blocked to avoid dangling IDs."""

        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record = create_transition_state_site(
            document,
            fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            name="Staged TS",
        )
        assert ts_record.representative_site_id is not None
        # Stage the TS in muon_relaxation_form without creating any job yet.
        document.ui_state["muon_relaxation_form"] = {
            "rows": [
                {
                    "site_id": str(ts_record.representative_site_id),
                    "charge_state": "positive_muon",
                    "label": "Staged TS",
                }
            ]
        }
        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        assert controller.remove_transition_state(str(ts_record.id)) is False
        assert ts_record.id in document.stopping_sites
        assert ts_record.representative_site_id in document.sites
        assert warnings and "staged" in warnings[-1][0].lower()

        # Once unstaged from muon_relaxation_form, removal succeeds cleanly.
        document.ui_state["muon_relaxation_form"] = {"rows": []}
        assert controller.remove_transition_state(str(ts_record.id)) is True
        assert ts_record.id not in document.stopping_sites
        assert ts_record.representative_site_id not in document.sites

    def test_saved_ts_hessian_uses_shared_provenance_and_respects_recorded_force(
        self,
        tmp_path: Path,
    ) -> None:
        """Saved TS Hessian rows use phonon_result_source_state and never mix earlier/later forces."""

        from mufinder.services.source_candidates import PHONON_SOURCE_FINGERPRINT_MAPPING

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, ts_job, _ts_struct, ts_phonon = _seed_relaxed_transition_state(
            service, document, name="Force TS", phonon_zpe_eV=0.42
        )
        assert ts_phonon is not None
        ts_run = next(run for run in document.runs.values() if run.job_id == ts_job.id)
        assert ts_run.result_id is not None
        relax_result = document.results[ts_run.result_id]

        # Case A (current geometry): relaxation force is tiny (0.01), but phonon result recorded 0.25 > 0.05.
        relax_result.data["unconstrained_muon_force_eV_per_A"] = 0.01
        relax_result.data["geom_force_tol_eV_per_A"] = 0.05
        ts_phonon.data["unconstrained_muon_force_eV_per_A"] = 0.25
        ts_phonon.data["geom_force_tol_eV_per_A"] = 0.05
        ts_phonon.data["muon_zpe_modes"] = [
            {"frequency_cm": -410.0, "muon_weight": 0.99},
            {"frequency_cm": 900.0, "muon_weight": 0.99},
            {"frequency_cm": 1100.0, "muon_weight": 0.99},
        ]

        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        row_a = next(
            r
            for r in view.transition_state_explorer.saved_calls[-1][0]
            if r.site_id == str(ts_record.id)
        )
        assert row_a.hessian_verdict_kind == "non_stationary_force"

        # Case B (row-vs-result fingerprint conflict -> earlier geometry): later relaxation has high force
        # 0.40, while the earlier phonon recorded 0.01 -> must stay first_order_saddle (earlier)!
        phonon_def = next(
            d
            for d in document.calculations.values()
            if d.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
        )
        phonon_def.parameters[PHONON_SOURCE_FINGERPRINT_MAPPING] = {
            ts_record.source_key: "different-row-fingerprint"
        }
        ts_phonon.data["unconstrained_muon_force_eV_per_A"] = 0.01
        relax_result.data["unconstrained_muon_force_eV_per_A"] = 0.40

        controller.refresh_view()
        row_b = next(
            r
            for r in view.transition_state_explorer.saved_calls[-1][0]
            if r.site_id == str(ts_record.id)
        )
        assert row_b.hessian_verdict_kind == "first_order_saddle"
        assert "earlier" in row_b.hessian
        assert "earlier" in row_b.zpe_mev
        assert row_b.can_nudge_off_ridge is False


class TestEnergyBarriersControllerDiscoveryAndBandHistory:
    def test_explorer_defers_candidate_discovery_until_tab_and_hop_are_inspected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Discovery runs only for the hop Choose transition state shows, and only while it is open."""

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # Add a second generated hop to the project form state and definition.
        second_source = dict(source)
        second_source["key"] = "source-key-2"
        second_source["path_start_fractional"] = [0.25, 0.25, 0.25]
        second_source["path_end_fractional"] = [0.25, 0.75, 0.25]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
            source,
            second_source,
        ]
        definition.parameters["sources"] = [source, second_source]

        calls: list[tuple[tuple[float, ...], tuple[float, ...]]] = []

        def _counting_enumerate(**kwargs):
            calls.append((tuple(kwargs["start_fractional"]), tuple(kwargs["end_fractional"])))
            return TransitionStateDiscovery(candidates=(), hop_symmetry=HopSymmetry.IDENTITY_ONLY)

        monkeypatch.setattr(
            energy_barriers_controller_module,
            "discover_transition_state_candidates",
            _counting_enumerate,
        )

        # With the dialog closed, refresh_view discovers no hop, and neither does a hop change.
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        assert calls == []
        assert len(view.transition_state_explorer.hops_calls[-1]["hops"]) == 2
        view.transition_state_explorer.active_hop_key = "source-key-2"
        controller._on_explorer_hop_changed("source-key-2")
        assert calls == []
        view.transition_state_explorer.active_hop_key = "source-key"

        # Opening the dialog discovers ONLY the hop it shows (hop 1).
        view.choose_open = True
        controller._on_choose_dialog_opened()
        assert len(calls) == 1
        # A refresh with the dialog open discovers nothing new.
        controller.refresh_view()
        assert len(calls) == 1

        # Choosing hop 2 in the dialog discovers ONLY hop 2.
        view.transition_state_explorer.active_hop_key = "source-key-2"
        controller._on_explorer_hop_changed("source-key-2")
        assert len(calls) == 2

        # Back to hop 1: from the cache, with no further discovery, and its hop line kept.
        view.transition_state_explorer.active_hop_key = "source-key"
        controller._on_explorer_hop_changed("source-key")
        assert len(calls) == 2
        assert view.transition_state_explorer.hop_symmetries["source-key"] is (
            HopSymmetry.IDENTITY_ONLY
        )

    def test_explorer_discovery_failure_is_not_cached_and_retry_runs_it_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        attempts: list[int] = []

        def _flaky_enumerate(**_kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise ValueError("The hop's endpoints coincide.")
            return TransitionStateDiscovery(candidates=(), hop_symmetry=HopSymmetry.UNDETERMINED)

        monkeypatch.setattr(
            energy_barriers_controller_module,
            "discover_transition_state_candidates",
            _flaky_enumerate,
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        explorer = view.transition_state_explorer

        view.choose_open = True
        controller._on_choose_dialog_opened()
        assert attempts == [1]
        assert explorer.failures == {"source-key": "The hop's endpoints coincide."}
        assert explorer.hop_candidates_calls == []

        # Retry discovers again: the failure was not cached. Symmetry that could not be
        # determined is an answer, not a failure: the explorer shows its hop line.
        controller._retry_hop_candidates("source-key")
        assert attempts == [1, 1]
        assert explorer.failures == {}
        assert explorer.hop_candidates_calls[-1] == ("source-key", ())
        assert explorer.hop_symmetries["source-key"] is HopSymmetry.UNDETERMINED

    def test_the_chooser_notes_catalogued_sites_at_candidates_as_the_catalogue_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        discoveries: list[object] = []
        discover = energy_barriers_controller_module.discover_transition_state_candidates

        def _counting(**kwargs):
            discoveries.append(1)
            return discover(**kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "discover_transition_state_candidates", _counting
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        explorer = view.transition_state_explorer
        view.choose_open = True
        controller.refresh_view()
        assert discoveries == [1]
        assert explorer.catalogue_sites["source-key"] == {}
        _hop, plain = explorer.hop_candidates_calls[-1]
        assert not any(candidate.catalogue_matches for candidate in plain)

        # A transition state relaxed at the hop's midpoint: the same candidates, now
        # annotated, with no discovery run again.
        _seed_relaxed_transition_state(service, document, name="TS 1")
        controller.refresh_view()

        assert discoveries == [1]
        (note,) = explorer.catalogue_sites["source-key"].values()
        assert note.name == "TS 1" and note.is_transition_state and not note.hessian_tested
        assert "catalogued transition state, positive muon" in note.detail
        _hop, annotated = explorer.hop_candidates_calls[-1]
        matched = [candidate for candidate in annotated if candidate.catalogue_matches]
        assert matched and matched[0].fractional_position == pytest.approx((0.5, 0.25, 0.25))
        # Nothing is reclassified or linked by a match.
        assert [c.verdict for c in annotated] == [c.verdict for c in plain]
        row_settings = definition.parameters["configuration"].get("row_settings", {})
        assert not row_settings.get("source-key", {}).get("saddle_site_id")

        # Refreshing again with nothing changed gives the explorer nothing new.
        calls = len(explorer.hop_candidates_calls)
        controller.refresh_view()
        assert len(explorer.hop_candidates_calls) == calls

    def test_a_new_hop_list_matches_only_the_shown_hop_with_the_catalogue(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, paths=3
        )
        _seed_relaxed_transition_state(service, document, name="TS 1")
        matched_hops: list[str] = []
        match = energy_barriers_controller_module.transition_state_catalogue_matches

        def _counting(document, hop, discovery, **kwargs):
            matched_hops.append(hop.key)
            return match(document, hop, discovery, **kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "transition_state_catalogue_matches", _counting
        )
        view = _FakeEnergyBarriersView(choose_open=True)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        explorer = view.transition_state_explorer
        for key in ("source-key-2", "source-key"):
            explorer.active_hop_key = key
            controller._on_explorer_hop_changed(key)
        assert set(matched_hops) == {"source-key", "source-key-2"}

        # The hop list changes while the window is open: only the shown hop is matched.
        form = document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]
        form["generated_sources"] = form["generated_sources"][:2]
        matched_hops.clear()
        controller.refresh_view()
        assert set(matched_hops) == {"source-key"}

        # And while it is closed, none is.
        view.choose_open = False
        controller._on_choose_dialog_closed()
        form["generated_sources"] = form["generated_sources"][:1]
        matched_hops.clear()
        controller.refresh_view()
        assert matched_hops == []

    def test_the_chooser_lists_a_catalogued_site_on_an_exchange_plane_and_saves_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import TransitionStateSavePayload
        from mufinder.services.stopping_sites import transition_state_metadata_for_charge

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        discoveries: list[object] = []
        discover = energy_barriers_controller_module.discover_transition_state_candidates

        def _counting(**kwargs):
            discoveries.append(1)
            return discover(**kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "discover_transition_state_candidates", _counting
        )
        view = _FakeEnergyBarriersView(choose_open=True)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        explorer = view.transition_state_explorer
        _hop, plain = explorer.hop_candidates_calls[-1]

        # A site relaxed on the hop's exchange plane while Choose… is open: listed as two
        # candidates (it and its mirror copy) with no discovery run again.
        _seed_relaxed_transition_state(
            service, document, name="TS plane", host_fractional=(0.5, 0.2, 0.32)
        )
        controller.refresh_view()

        assert discoveries == [1]
        _hop, listed = explorer.hop_candidates_calls[-1]
        added = [c for c in listed if c.source == "catalogue_site"]
        assert len(listed) == len(plain) + 2 == len(plain) + len(added)
        (note,) = explorer.catalogue_sites["source-key"].values()
        assert note.name == "TS plane"

        # Saved like any other candidate, with its method recorded and read back.
        first = added[0]
        record = controller.save_transition_state(
            TransitionStateSavePayload(
                hop_key="source-key",
                fractional_position=first.fractional_position,
                unwrapped_fractional_position=first.unwrapped_fractional_position,
                cartesian_position_ang=first.cartesian_position_ang,
                start_fractional=(0.25, 0.25, 0.25),
                end_fractional=(0.75, 0.25, 0.25),
                locus_dimension=first.locus_dimension,
                symmetry_constraint_count=first.symmetry_constraint_count,
                constraint_normals_cartesian=tuple(
                    tuple(float(v) for v in row) for row in first.locus.constraint_normals_cartesian
                ),
                wyckoff_label=first.wyckoff_label,
                site_symmetry_symbol=first.site_symmetry_symbol,
                source=first.source,
                clearance_ang=first.clearance_ang,
                uep_potential_ev=None,
                hop_angle_deg=None,
                exchanges_endpoints=first.exchanges_endpoints,
                stabilizer_order=first.stabilizer_order,
                locus_coordinates_ang=(0.0, 0.0),
            )
        )
        assert record is not None
        service.save_project(document)
        reopened = service.load_project(document.project_root)
        metadata = transition_state_metadata_for_charge(
            reopened.sites[record.representative_site_id], record.charge_state
        )
        assert metadata["candidate_source"] == "catalogue_site"

    def test_a_band_held_only_by_its_definition_says_why_its_hop_is_not_valid(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reason = (
            "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
            "Relax a muon at that position separately and add the hop to it."
        )
        definition.parameters["configuration"]["sources"][0]["stale_reason"] = reason
        job, _result = _add_band(service, document)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
        # Only the NEB definition holds the hop now: its row is the band's alone.
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        (row,) = view.sources[-1]
        assert reason in row.tooltip

    def test_a_hop_flagged_after_its_search_failed_shows_its_state_not_retry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )

        def _fails(**_kwargs):
            raise ValueError("The hop's endpoints coincide.")

        monkeypatch.setattr(
            energy_barriers_controller_module, "discover_transition_state_candidates", _fails
        )
        view = _FakeEnergyBarriersView(choose_open=True)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()
        explorer = view.transition_state_explorer
        assert explorer.failures == {"source-key": "The hop's endpoints coincide."}

        # Add hops then flags the hop with the same key and positions.
        reason = (
            "Not listed by Add hops: this hop is not valid under spin-preserving symmetry. "
            "Relax a muon at that position separately and add the hop to it."
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"][0][
            "stale_reason"
        ] = reason
        controller.refresh_view()

        assert explorer.unavailable["source-key"].startswith("This hop is not valid under")

    def test_path_rows_skips_evaluate_path_barriers_for_unlinked_ready_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Paths without a linked saddle or completed NEB band skip evaluate_path_barriers."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(service, document, name="Linked TS")

        real_eval = energy_barriers_controller_module.evaluate_path_barriers
        eval_calls = 0

        def _counting_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            return real_eval(*args, **kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "evaluate_path_barriers", _counting_eval
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()
        assert eval_calls == 0

        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        assert eval_calls >= 1

    def test_a_table_rebuild_shares_one_input_owner_lookup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each table hands one lookup to all its comparisons: it resolves every job's folder."""

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(service, document, name="Linked TS")
        controller = _neb_controller(service, document, output_root)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        seen: list[object] = []
        for name in ("evaluate_path_barriers", "compare_relaxation_comparability"):
            real = getattr(energy_barriers_controller_module, name)

            def recording(*args, _real=real, **kwargs):
                seen.append(kwargs["input_owners"])
                return _real(*args, **kwargs)

            monkeypatch.setattr(energy_barriers_controller_module, name, recording)

        for rows in (
            controller._path_rows,
            lambda: controller._saved_transition_state_rows(document),
        ):
            seen.clear()
            rows()
            assert seen and seen[0] is not None
            assert len({id(owners) for owners in seen}) == 1

    def test_completed_band_preserves_recorded_seed_label_across_renames_and_later_links(
        self,
        tmp_path: Path,
    ) -> None:
        """Completed NEB bands keep their snapshotted seed mode/name across renames and post-hoc links."""

        from mufinder.services.stopping_sites import rename_stopping_site

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_a, _ja, _sa, _pa = _seed_relaxed_transition_state(service, document, name="Original TS")
        ts_b, _jb, _sb, _pb = _seed_relaxed_transition_state(
            service, document, name="Post-hoc TS", host_fractional=(0.25, 0.50, 0.25)
        )
        ts_path = tmp_path / "band_seed.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        job, result = _add_band(service, document, ts_path)
        definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        # Case A: Completed Auto (IDPP) band + later linked TS keeps Auto (IDPP) as historical seed.
        result.data["seeding_mode"] = "auto_idpp"
        assert controller.set_path_saddle(["source-key"], ts_b.id) is True
        row_a = view.sources[-1][0]
        assert row_a.saddle_seed == "Auto (IDPP) (linked: Post-hoc TS)"

        # Case B: Completed TS-seeded band keeps its recorded snapshot name even after catalogue rename.
        result.data["seeding_mode"] = "relaxed_ts"
        result.data["seeded_saddle_site_id"] = str(ts_a.id)
        result.data["seeded_saddle_site_name"] = "Original TS"
        assert controller.set_path_saddle(["source-key"], ts_a.id) is True
        rename_stopping_site(document, ts_a.id, "Renamed TS")
        controller.refresh_view()
        row_b = view.sources[-1][0]
        assert row_b.saddle_seed == "Original TS"
        # The card names the live link on its candidate line; the Seed line says the band
        # seeds from it and keeps the band's recorded seed.
        card_b = _card_for(controller, view, "source-key")
        assert card_b.lines["candidate"].status == "Renamed TS"
        assert card_b.lines["candidate"].tone == ""
        seed_line = card_b.lines["seed"]
        assert seed_line.status in {"Linked saddle (relaxed)", "Linked saddle (unrelaxed)"}
        assert seed_line.tone == ""
        assert "Submitted with: Original TS (relaxed)" in seed_line.details

        # The band was seeded from this very saddle, relaxed: nothing to add.
        result.data["seeded_saddle_site_name"] = "Renamed TS"
        controller.refresh_view()
        assert _card_for(controller, view, "source-key").lines["seed"].details == ()
        # The same saddle, but the band recorded it unrelaxed: say how it was submitted.
        result.data["seeding_mode"] = "unrelaxed_ts"
        controller.refresh_view()
        assert _card_for(controller, view, "source-key").lines["seed"].details == (
            "Submitted with: Renamed TS (unrelaxed)",
        )
        result.data["seeding_mode"] = "relaxed_ts"
        result.data["seeded_saddle_site_name"] = "Original TS"

        # Case C: Linking a distinct TS afterwards keeps Original TS primary and surfaces Post-hoc TS.
        assert controller.set_path_saddle(["source-key"], ts_b.id) is True
        row_c = view.sources[-1][0]
        assert row_c.saddle_seed == "Original TS (linked: Post-hoc TS)"

    def test_imaginary_mode_rotation_preserves_purely_imaginary_complex_eigenvector_phase(
        self,
        tmp_path: Path,
    ) -> None:
        """Symmetry rotation must not drop the imaginary part of a purely imaginary Gamma eigenvector."""

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # Cubic host (5x5x5): hop runs along y from (0.25, 0.25, 0.25) -> (0.25, 0.75, 0.25),
        # midpoint (0.25, 0.50, 0.25). The TS sits at symmetry-equivalent (0.50, 0.25, 0.25),
        # requiring a 90° rotation R swapping x <-> y, with a PURELY IMAGINARY mode along x: (0+1j, 0, 0)!
        source["path_start_fractional"] = [0.25, 0.25, 0.25]
        source["path_end_fractional"] = [0.25, 0.75, 0.25]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source]
        definition.parameters["sources"] = [source]

        phonon_file = tmp_path / "pure_imag_phase.phonon"
        phonon_file.write_text(
            "\n".join(
                [
                    " BEGIN header",
                    " Number of ions 3",
                    " Number of branches 1",
                    " Number of wavevectors 1",
                    " Frequencies in cm-1",
                    " Unit cell vectors (A)",
                    "   5.000000 0.000000 0.000000",
                    "   0.000000 5.000000 0.000000",
                    "   0.000000 0.000000 5.000000",
                    " Fractional Co-ordinates",
                    "      1   0.000000 0.000000 0.000000   Si  28.0855",
                    "      2   0.500000 0.500000 0.500000   Si  28.0855",
                    "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
                    " END header",
                    " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
                    "      1   -400.000000",
                    " Phonon Eigenvectors",
                    " Mode Ion   X                          Y                          Z",
                    "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   3   0.000000 1.000000  0.000000 0.000000  0.000000 0.000000",
                ]
            ),
            encoding="utf-8",
        )
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(
            service,
            document,
            name="Rotated TS",
            host_fractional=(0.50, 0.25, 0.25),
            phonon_zpe_eV=0.40,
            phonon_file=phonon_file,
        )
        controller = _neb_controller(service, document, output_root)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        preview = controller.path_preview("source-key")
        assert preview is not None
        assert "imag mode 0.0° from hop" in preview.title

    def test_preview_and_describe_rows_share_pristine_spin_aware_saddle_mapping(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both path_preview and describe_rows map saddles via pristine spin-aware nearest_symmetry_image."""

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host = document.structures[document.project.host_structure_id]
        host.properties["atomic_spins"] = [3.0, -3.0]
        # Place endpoints directly on the spin-down sublattice (0.60, 0.60, 0.70) -> (0.40, 0.60, 0.70)
        # with midpoint (0.50, 0.60, 0.70), and distort host atom 1 in the relaxed endpoint cells so
        # reading symmetry from prepared.reactant would lose the BCC translation.
        start_pos = [0.60, 0.60, 0.70]
        end_pos = [0.40, 0.60, 0.70]
        reactant_struct = document.structures[UUID(source["reactant_structure_id"])]
        product_struct = document.structures[UUID(source["product_structure_id"])]
        reactant_struct.fractional_positions = [[0.97, 0.99, 0.01], [0.53, 0.51, 0.49], start_pos]
        product_struct.fractional_positions = [[0.97, 0.99, 0.01], [0.53, 0.51, 0.49], end_pos]
        reactant_struct.properties["atomic_spins"] = [3.0, -3.0, 0.0]
        product_struct.properties["atomic_spins"] = [3.0, -3.0, 0.0]
        source["path_start_fractional"] = start_pos
        source["path_end_fractional"] = end_pos
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source]
        definition.parameters["sources"] = [source]

        # Put the TS at (0.00, 0.10, 0.20) on the spin-up sublattice (related to (0.50, 0.60, 0.70)
        # ONLY by the spin-flipping +(0.5, 0.5, 0.5) translation).
        ts_record, _j, ts_struct, _p = _seed_relaxed_transition_state(
            service,
            document,
            name="Spin-aware TS",
            host_fractional=(0.00, 0.10, 0.20),
        )
        ts_struct.fractional_positions[0] = [0.0, 0.0, 0.0]
        ts_struct.fractional_positions[1] = [0.5, 0.5, 0.5]
        ts_struct.properties["atomic_spins"] = [3.0, -3.0, 0.0]

        recorded_ts_fracs: list[tuple[float, float, float] | None] = []
        real_seeded = energy_barriers_controller_module.seeded_intermediate_structure

        def _spy_seeded(*args, **kwargs):
            recorded_ts_fracs.append(kwargs.get("ts_fractional"))
            return real_seeded(*args, **kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "seeded_intermediate_structure", _spy_seeded
        )

        controller = _neb_controller(service, document, output_root)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        # Positive muon: global spin flip (+3 <-> -3) allowed -> both preview and describe_rows map
        # (0.00, 0.10, 0.20) onto (0.50, 0.60, 0.70) despite atom distortions in prepared.reactant.
        preview_pos = controller.path_preview("source-key")
        assert preview_pos is not None and preview_pos.saddle_cartesian is not None
        preview_frac_pos = np.asarray(preview_pos.saddle_cartesian) / 5.0
        np.testing.assert_allclose(preview_frac_pos, (0.50, 0.60, 0.70), atol=1e-6)

        described = controller.describe_rows(["source-key"])
        assert described[2] and recorded_ts_fracs
        np.testing.assert_allclose(recorded_ts_fracs[-1], preview_frac_pos, atol=1e-6)

        # Muonium: reversing every spin is not one of its operations, so neither preview nor
        # describe_rows maps the seed onto the spin-flipped midpoint (0.50, 0.60, 0.70).
        from mufinder.domain.charge_states import muon_relaxation_calc_type

        for job_key in ("reactant_job_id", "product_job_id"):
            job_obj = document.jobs[UUID(source[job_key])]
            job_obj.calc_type = muon_relaxation_calc_type("muonium")
        reactant_struct.properties["atomic_spins"] = [3.0, -3.0, 1.0]
        product_struct.properties["atomic_spins"] = [3.0, -3.0, 1.0]
        source["charge_state"] = "muonium"
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source]
        definition.parameters["sources"] = [source]
        ts_mu, _jm, ts_mu_struct, _pm = _seed_relaxed_transition_state(
            service,
            document,
            name="Spin-aware Mu TS",
            charge_state="muonium",
            host_fractional=(0.00, 0.10, 0.20),
        )
        ts_mu_struct.fractional_positions[0] = [0.0, 0.0, 0.0]
        ts_mu_struct.fractional_positions[1] = [0.5, 0.5, 0.5]
        ts_mu_struct.properties["atomic_spins"] = [3.0, -3.0, 1.0]
        assert controller.set_path_saddle(["source-key"], ts_mu.id) is True

        preview_mu = controller.path_preview("source-key")
        assert preview_mu is not None and preview_mu.saddle_cartesian is not None
        preview_frac_mu = np.asarray(preview_mu.saddle_cartesian) / 5.0
        assert not np.allclose(preview_frac_mu, (0.50, 0.60, 0.70), atol=1e-3)

        described_mu = controller.describe_rows(["source-key"])
        assert described_mu[2] and len(recorded_ts_fracs) >= 2
        np.testing.assert_allclose(recorded_ts_fracs[-1], preview_frac_mu, atol=1e-6)

    def test_saddle_links_outside_active_neb_definition_resolve_migrate_and_reset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Saddle links persisted in form row_settings or generated_sources work even with no NEB def."""

        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # Give both relaxed endpoints energies so linked-saddle barriers evaluate directly.
        for site in document.sites.values():
            site.total_energy_eV = -100.0
        ts_a, ja, _sa, _pa = _seed_relaxed_transition_state(
            service, document, name="Form TS", total_energy_eV=-99.75
        )
        ts_b, jb, _sb, _pb = _seed_relaxed_transition_state(
            service,
            document,
            name="Migrated TS",
            host_fractional=(0.25, 0.50, 0.25),
            total_energy_eV=-99.60,
        )
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ja,
                jb,
            ],
        )
        # Drop all NEB definitions so NO active NEB definition exists.
        for defn_id in [
            d.id
            for d in document.calculations.values()
            if d.workflow_stage == WorkflowStage.ENERGY_BARRIERS
        ]:
            document.calculations.pop(defn_id, None)
        assert all(
            d.workflow_stage != WorkflowStage.ENERGY_BARRIERS
            for d in document.calculations.values()
        )

        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        # Case A: saddle stored only in ui_state["energy_barriers_form"]["row_settings"].
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["row_settings"] = {
            "source-key": {
                "saddle_site_id": str(ts_a.id),
                "saddle_source_key": ts_a.source_key,
            }
        }
        controller.refresh_view()
        row_a = view.sources[-1][0]
        assert row_a.saddle_seed == "Form TS"
        assert row_a.method == "direct"
        assert row_a.barrier_forward == "+250 meV"

        # choose_saddle_for_paths detects the form-stored link and offers "Use Auto (IDPP)".
        prompt_choices: list[tuple[str, ...]] = []

        def _choose_auto(_parent, _title, _text, *, choices, **_kwargs):
            prompt_choices.append(tuple(label for _key, label in choices))
            return "auto"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose_auto)
        controller.choose_saddle_for_paths(["source-key"])
        assert prompt_choices and "Use Auto (IDPP)" in prompt_choices[-1]
        assert "row_settings" not in document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]
        assert view.sources[-1][0].saddle_seed == "Auto (IDPP)"
        assert controller.active_definition() is None

        # Case B: saddle stored directly on generated_sources[0] (no active NEB definition).
        form_sources = document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"]
        form_sources[0]["saddle_site_id"] = str(ts_a.id)
        form_sources[0]["saddle_source_key"] = ts_a.source_key
        controller.refresh_view()
        assert view.sources[-1][0].saddle_seed == "Form TS"
        assert view.sources[-1][0].method == "direct"

        # Updating to ts_b migrates the link onto the NEB definition and clears generated_sources.
        assert controller.set_path_saddle(["source-key"], ts_b.id) is True
        assert view.sources[-1][0].saddle_seed == "Migrated TS"
        assert "saddle_site_id" not in form_sources[0]
        assert "saddle_source_key" not in form_sources[0]

        # Case C: removing a TS clears form row_settings and generated_sources links too.
        from mufinder.services.stopping_sites import create_transition_state_site

        unrelaxed_ts = create_transition_state_site(
            document, (0.5, 0.5, 0.25), charge_state="positive_muon", name="Removable Form TS"
        )
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["row_settings"] = {
            "source-key": {
                "saddle_site_id": str(unrelaxed_ts.id),
                "saddle_source_key": unrelaxed_ts.source_key,
            }
        }
        form_sources[0]["saddle_site_id"] = str(unrelaxed_ts.id)
        form_sources[0]["saddle_source_key"] = unrelaxed_ts.source_key
        assert controller.remove_transition_state(str(unrelaxed_ts.id)) is True
        assert "row_settings" not in document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]
        assert "saddle_site_id" not in form_sources[0]

    def test_imaginary_mode_angle_requires_current_hessian_while_open_modes_keeps_history(
        self,
        tmp_path: Path,
    ) -> None:
        """Mode-tangent angles require PhononZpeSource.CURRENT, while Open modes still opens history."""

        from mufinder.services.source_candidates import PHONON_SOURCE_FINGERPRINT_MAPPING

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        source["path_start_fractional"] = [0.25, 0.25, 0.25]
        source["path_end_fractional"] = [0.75, 0.25, 0.25]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source]
        definition.parameters["sources"] = [source]

        phonon_file = tmp_path / "stale_angle.phonon"
        phonon_file.write_text(
            "\n".join(
                [
                    " BEGIN header",
                    " Number of ions 3",
                    " Number of branches 1",
                    " Number of wavevectors 1",
                    " Frequencies in cm-1",
                    " Unit cell vectors (A)",
                    "   5.000000 0.000000 0.000000",
                    "   0.000000 5.000000 0.000000",
                    "   0.000000 0.000000 5.000000",
                    " Fractional Co-ordinates",
                    "      1   0.000000 0.000000 0.000000   Si  28.0855",
                    "      2   0.500000 0.500000 0.500000   Si  28.0855",
                    "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
                    " END header",
                    " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
                    "      1   -400.000000",
                    " Phonon Eigenvectors",
                    " Mode Ion   X                          Y                          Z",
                    "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   3   1.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                ]
            ),
            encoding="utf-8",
        )
        ts_record, _j, _s, ts_phonon = _seed_relaxed_transition_state(
            service,
            document,
            name="Angle TS",
            host_fractional=(0.50, 0.25, 0.25),
            phonon_zpe_eV=0.40,
            phonon_file=phonon_file,
        )
        assert ts_phonon is not None
        opened_results: list[str] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(open_phonon_analysis=opened_results.append),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        # Current Hessian: hop preview reports the imaginary-mode angle.
        current_preview = controller.path_preview("source-key")
        assert current_preview is not None
        assert "imag mode 0.0° from hop" in current_preview.title

        # Also check band helper with current vs stale Hessian.
        ts_path = tmp_path / "angle_band.ts"
        ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
        band_job, band_result = _add_band(service, document, ts_path)
        images = controller._band_images(band_result)
        assert images is not None
        assert (
            controller._imaginary_mode_angle_for_band(document, images, ts_record, None) is not None
        )

        # Mark the Hessian as EARLIER via row-vs-result fingerprint mismatch.
        phonon_def = next(
            d
            for d in document.calculations.values()
            if d.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
        )
        phonon_def.parameters[PHONON_SOURCE_FINGERPRINT_MAPPING] = {
            ts_record.source_key: "older-geometry-fingerprint"
        }

        stale_preview = controller.path_preview("source-key")
        assert stale_preview is not None
        assert "imag mode" not in stale_preview.title
        assert controller._imaginary_mode_angle_for_band(document, images, ts_record, None) is None

        # Historical modes remain inspectable via Open modes.
        controller.open_transition_state_modes(str(ts_record.id))
        assert opened_results == [str(ts_phonon.id)]
        assert band_job.id in document.jobs


class TestEnergyBarriersControllerEndpointAndCardProjections:
    def test_historical_quantum_definition_blocks_ts_removal_and_surfaces_saved_state(
        self,
        tmp_path: Path,
    ) -> None:
        """Historical Quantum Corrections definitions still guard TS removal and populate saved rows."""

        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _j, _s, ts_phonon = _seed_relaxed_transition_state(
            service, document, name="Historical Phonon TS", phonon_zpe_eV=0.38
        )
        assert ts_phonon is not None
        # Detach relaxation job so only the historical phonon job remains as a removal blocker.
        if ts_record.representative_job_id is not None:
            document.jobs.pop(ts_record.representative_job_id, None)
            ts_record.representative_job_id = None

        hist_def = next(
            d
            for d in document.calculations.values()
            if d.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS
        )
        # Add a newer active Quantum Corrections definition that does NOT contain ts_record.
        newer_active_def = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            created_at=hist_def.created_at + timedelta(hours=1),
            parameters={"phonon_job_ids_by_source_key": {}, "job_ids_by_label": {}},
        )
        document.calculations[newer_active_def.id] = newer_active_def

        warnings: list[tuple[str, str]] = []
        opened: list[str] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, msg: warnings.append((title, msg)),
                open_phonon_analysis=opened.append,
            ),
        )

        # Removal must be blocked because the historical quantum definition still owns a phonon job.
        assert controller.remove_transition_state(str(ts_record.id)) is False
        assert ts_record.id in document.stopping_sites
        assert warnings and "phonon job" in warnings[-1][0].lower()

        # Saved transition states table and Open modes both find the historical definition's result.
        controller.refresh_view()
        saved_row = next(
            row
            for row in view.transition_state_explorer.saved_calls[-1][0]
            if row.site_id == str(ts_record.id)
        )
        assert saved_row.has_completed_hessian is True
        assert "380" in saved_row.zpe_mev
        controller.open_transition_state_modes(str(ts_record.id))
        assert opened == [str(ts_phonon.id)]

    def test_legacy_path_without_charge_state_derives_charge_from_endpoint_job(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stored paths omitting charge_state derive charge from reactant_job_id for linking and NEB."""

        from mufinder.domain.charge_states import muon_relaxation_calc_type

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        pos_ts, _jp, _sp, _pp = _seed_relaxed_transition_state(
            service, document, name="Pos TS", charge_state="positive_muon"
        )
        mu_ts, _jm, _sm, _pm = _seed_relaxed_transition_state(
            service,
            document,
            name="Mu TS",
            charge_state="muonium",
            host_fractional=(0.25, 0.50, 0.25),
        )
        # Strip legacy charge_state key from stored generated_sources and definition sources.
        source.pop("charge_state", None)
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [dict(source)]
        definition.parameters["configuration"]["sources"] = [dict(source)]

        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(show_warning=lambda t, m: warnings.append((t, m))),
        )

        # Positive-muon endpoint job: links positive_muon TS cleanly and rejects muonium TS.
        assert controller.set_path_saddle(["source-key"], pos_ts.id) is True
        assert controller.set_path_saddle(["source-key"], mu_ts.id) is False
        assert warnings and "charge-state mismatch" in warnings[-1][0].lower()

        # Switch endpoint jobs to muonium while STILL omitting charge_state from the stored source.
        for job_field in ("reactant_job_id", "product_job_id"):
            document.jobs[UUID(source[job_field])].calc_type = muon_relaxation_calc_type("muonium")
        assert controller.set_path_saddle(["source-key"], mu_ts.id) is True

        # describe_rows derives muonium from reactant_job_id and passes it on.
        captured_charges: list[str | None] = []
        real_prepare = energy_barriers_controller_module.prepare_transition_state_structures

        def _spy_prepare(*args, **kwargs):
            captured_charges.append(kwargs.get("charge_state"))
            return real_prepare(*args, **kwargs)

        monkeypatch.setattr(
            energy_barriers_controller_module, "prepare_transition_state_structures", _spy_prepare
        )
        described = controller.describe_rows(["source-key"])
        assert described is not None and described[2]
        assert captured_charges == ["muonium"]

    def test_endpoint_rows_and_default_selection_match_active_host_picker_records(
        self,
        tmp_path: Path,
    ) -> None:
        """Default and restored endpoints follow the active host's selectable StoppingSite records."""

        from mufinder.services.stopping_sites import reconcile_stopping_sites
        from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        document.sites[UUID(source["reactant_site_id"])].total_energy_eV = -100.0
        document.sites[UUID(source["product_site_id"])].total_energy_eV = -99.9
        reconcile_stopping_sites(document)
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        # Initially both active-host single relaxations are offered.
        assert len(controller.endpoint_rows()) == 2

        # Group both relaxations into a single cluster represented by siteA -> picker offers only siteA.
        host = document.structures[document.project.host_structure_id]
        reactant_job_id = UUID(source["reactant_job_id"])
        product_job_id = UUID(source["product_job_id"])
        workspace = clustered_workspace(
            host,
            [ClusterSpec(1, reactant_job_id, (0.25, 0.25, 0.25), 0.0, "8c")],
            name="Grouped",
        )
        workspace["job_ids"] = [str(reactant_job_id), str(product_job_id)]
        workspace["clustering"]["result"]["cluster_labels"] = [1, 1]
        workspace["clustering"]["result"]["clusters"][0]["size"] = 2
        workspace["clustering"]["result"]["clusters"][0]["representative_index"] = 0
        store_workspaces(document, workspace)
        reconcile_stopping_sites(document)

        grouped_keys = [row.key for row in controller.endpoint_rows()]
        assert grouped_keys == [source["reactant_site_id"]]

        # Switch to a second host with no relaxed stopping sites -> no stale host_a endpoint is offered
        # or persisted into energy_barriers_form.
        other_host = _Structure(
            label="host_b",
            origin="imported",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Cu"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[other_host.id] = other_host
        document.project.host_structure_id = other_host.id
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY].pop("selected_reactant_key", None)
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY].pop("selected_product_key", None)

        assert controller.endpoint_rows() == []
        controller.refresh_view()
        assert view.endpoint_calls[-1]["reactant"] is None
        assert view.endpoint_calls[-1]["product"] is None
        assert view.endpoint_calls[-1]["has_eligible_endpoints"] is False
        assert "selected_reactant_key" not in document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]

    def test_reference_endpoint_picks_comparable_same_charge_fallback_when_reactant_charge_differs(
        self,
        tmp_path: Path,
    ) -> None:
        """When saved reactant has another charge, TS ΔE and staging pick a comparable same-charge site."""

        from mufinder.domain.charge_states import muon_relaxation_calc_type
        from mufinder.domain.models import MuonSite
        from mufinder.services.stopping_sites import (
            create_transition_state_site,
            reconcile_stopping_sites,
        )

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host = document.structures[document.project.host_structure_id]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["selected_reactant_key"] = source[
            "reactant_site_id"
        ]

        def _add_muonium_endpoint(label: str, *, scale_x: int, energy_ev: float) -> MuonSite:
            species = ["Si", "Si"] * scale_x + ["H:mu"]
            positions = [[0.0, 0.0, 0.0], [0.5 / scale_x, 0.5, 0.5]]
            if scale_x == 2:
                positions.extend([[0.5, 0.0, 0.0], [0.75, 0.5, 0.5]])
            positions.append([0.25 / scale_x, 0.25, 0.25])
            struct = _Structure(
                label=f"{label} relaxed",
                origin="muon_relaxation",
                lattice_vectors=[[5.0 * scale_x, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
                species=species,
                fractional_positions=positions,
                parent_structure_id=host.id,
                properties={"source_workflow_stage": "muon_relaxation"},
            )
            document.structures[struct.id] = struct
            job = service.add_job(
                document,
                label=f"mu-{label}",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=muon_relaxation_calc_type("muonium"),
            )
            job.status = JobStatus.COMPLETED
            run = CalculationRun(
                job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True
            )
            res = _Result(
                calculation_run_id=run.id,
                data={"total_energy": energy_ev},
                derived_structure_ids=[struct.id],
            )
            run.result_id = res.id
            document.runs[run.id] = run
            document.results[res.id] = res
            site = MuonSite(
                label=label,
                status="relaxed",
                relaxation_run_id=run.id,
                source_structure_id=host.id,
                total_energy_eV=energy_ev,
            )
            document.sites[site.id] = site
            return site

        # 1x1x1 muonium site added first (incomparable with a 2x1x1 TS), then two 2x1x1 sites.
        mu_small = _add_muonium_endpoint("mu_small", scale_x=1, energy_ev=-200.0)
        mu_super_hi = _add_muonium_endpoint("mu_super_hi", scale_x=2, energy_ev=-400.0)
        mu_super_lo = _add_muonium_endpoint("mu_super_lo", scale_x=2, energy_ev=-400.5)

        # Relaxed 2x1x1 muonium TS at -400.2 eV -> ΔE = +300 meV relative to mu_super_lo.
        ts_rec = create_transition_state_site(
            document,
            (0.5, 0.25, 0.25),
            charge_state="muonium",
            name="Mu 2x1x1 TS",
            supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        assert ts_rec.representative_site_id is not None
        ts_struct = _Structure(
            label="Mu 2x1x1 TS relaxed",
            origin="muon_relaxation",
            lattice_vectors=[[10.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "Si", "Si", "Si", "H:mu"],
            fractional_positions=[
                [0.0, 0.0, 0.0],
                [0.25, 0.5, 0.5],
                [0.5, 0.0, 0.0],
                [0.75, 0.5, 0.5],
                [0.25, 0.25, 0.25],
            ],
            parent_structure_id=host.id,
            properties={"source_workflow_stage": "muon_relaxation"},
        )
        document.structures[ts_struct.id] = ts_struct
        ts_job = service.add_job(
            document,
            label="mu-ts-2x1x1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type("muonium"),
        )
        ts_job.status = JobStatus.COMPLETED
        ts_run = CalculationRun(
            job_id=ts_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        ts_res = _Result(
            calculation_run_id=ts_run.id,
            data={"total_energy": -400.2},
            derived_structure_ids=[ts_struct.id],
        )
        ts_run.result_id = ts_res.id
        document.runs[ts_run.id] = ts_run
        document.results[ts_res.id] = ts_res
        ts_site = document.sites[ts_rec.representative_site_id]
        ts_site.status = "relaxed"
        ts_site.relaxation_run_id = ts_run.id
        ts_site.total_energy_eV = -400.2
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[document.runs[mu_small.relaxation_run_id].job_id],
                document.jobs[document.runs[mu_super_hi.relaxation_run_id].job_id],
                document.jobs[document.runs[mu_super_lo.relaxation_run_id].job_id],
                ts_job,
            ],
        )
        reconcile_stopping_sites(document)

        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()

        row = next(
            r
            for r in view.transition_state_explorer.saved_calls[-1][0]
            if r.site_id == str(ts_rec.id)
        )
        assert row.delta_energy_mev == "+300"
        assert "mu_super_lo" in row.tooltip

        # Staging an unrelaxed 2x1x1 muonium TS also picks mu_super_lo as its reference endpoint.
        ref_for_staging = controller._reference_endpoint_for_charge(
            document, "muonium", preferred_supercell_matrix=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        assert ref_for_staging is not None
        assert ref_for_staging.site.id == mu_super_lo.id

    def test_afm_supercell_muonium_ts_preserves_subcell_across_save_preview_and_neb_seeding(
        self,
        tmp_path: Path,
    ) -> None:
        """AFM k=(1/2,0,0) 2x1x1 supercell with muonium keeps -S subcell TS across save, preview, and NEB."""

        from mufinder.app.transition_state_explorer_widget import TransitionStateSavePayload
        from mufinder.domain.charge_states import muon_relaxation_calc_type
        from mufinder.domain.models import MuonSite
        from mufinder.services.source_candidates import (
            UnrelaxedTransitionStateSource,
            phonon_source_candidate_by_key,
        )
        from mufinder.services.stopping_sites import reconcile_stopping_sites

        service = ProjectService()
        document = service.create_project(tmp_path / "afm_mu.mufinder", "AFMMu")
        host = _Structure(
            label="AFMFe",
            origin="imported",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
            properties={"atomic_spins": [3.0], "propagation_vector": [0.5, 0.0, 0.0]},
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id
        super_lat = [[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]

        ids: dict[str, dict[str, str]] = {}
        for side, label, muon in (
            ("reactant", "muA", [0.65, 0.25, 0.50]),
            ("product", "muB", [0.65, 0.75, 0.50]),
        ):
            relaxed = _Structure(
                label=f"{label} relaxed",
                origin="muon_relaxation",
                lattice_vectors=super_lat,
                species=["Fe", "Fe", "H:mu"],
                fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], muon],
                parent_structure_id=host.id,
                properties={
                    "atomic_spins": [3.0, -3.0, 1.0],
                    "source_workflow_stage": "muon_relaxation",
                },
            )
            document.structures[relaxed.id] = relaxed
            job = service.add_job(
                document,
                label=f"mu-{label}",
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                calc_type=muon_relaxation_calc_type("muonium"),
            )
            job.status = JobStatus.COMPLETED
            run = CalculationRun(
                job_id=job.id, status=JobStatus.COMPLETED, convergence_achieved=True
            )
            res = _Result(calculation_run_id=run.id, derived_structure_ids=[relaxed.id])
            run.result_id = res.id
            document.runs[run.id] = run
            document.results[res.id] = res
            site = MuonSite(
                label=label, status="relaxed", relaxation_run_id=run.id, source_structure_id=host.id
            )
            document.sites[site.id] = site
            ids[side] = {
                "site": str(site.id),
                "run": str(run.id),
                "job": str(job.id),
                "structure": str(relaxed.id),
            }

        source = {
            "key": "afm-hop",
            "label": "muA_to_muB_path1",
            "path_index": 1,
            **{
                f"{side}_{field}_id": val
                for side, fields in ids.items()
                for field, val in fields.items()
            },
            "path_start_fractional": [0.65, 0.25, 0.50],
            "path_end_fractional": [0.65, 0.75, 0.50],
            "path_length_ang": 2.0,
            "charge_state": "muonium",
        }
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY] = {"generated_sources": [source]}
        output_root = document.project_root / "files" / "energy_barriers_neb"
        reconcile_stopping_sites(document)

        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        # 1. Save TS on the -S subcell at supercell frac [0.65, 0.50, 0.50] (cart [5.2, 2.0, 2.0]).
        payload = TransitionStateSavePayload(
            hop_key="afm-hop",
            fractional_position=(0.65, 0.50, 0.50),
            unwrapped_fractional_position=(0.65, 0.50, 0.50),
            cartesian_position_ang=(5.2, 2.0, 2.0),
            locus_dimension=2,
            symmetry_constraint_count=1,
            constraint_normals_cartesian=((0.0, 1.0, 0.0),),
            wyckoff_label="2e",
            site_symmetry_symbol="m",
            clearance_ang=1.8,
            uep_potential_ev=None,
            hop_angle_deg=180.0,
            locus_coordinates_ang=(0.0, 0.0),
            source="symmetry_locus",
            start_fractional=(0.65, 0.25, 0.50),
            end_fractional=(0.65, 0.75, 0.50),
            exchanges_endpoints=True,
            stabilizer_order=2,
        )
        ts_rec = controller.save_transition_state(payload)
        assert ts_rec is not None

        # Unrelaxed TS structure must preserve [0.65, 0.50, 0.50] on the -S subcell (not [0.15, 0.5, 0.5]).
        unrelaxed_cand = phonon_source_candidate_by_key(
            document, ts_rec.source_key, include_unrelaxed_transition_states=True
        )
        assert isinstance(unrelaxed_cand, UnrelaxedTransitionStateSource)
        np.testing.assert_allclose(
            unrelaxed_cand.structure.fractional_positions[-1], (0.65, 0.50, 0.50), atol=1e-6
        )

        # Preview and describe_rows for unrelaxed TS both stay on the -S subcell [0.65, 0.50, 0.50].
        assert controller.set_path_saddle(["afm-hop"], ts_rec.id) is True
        preview_unrelaxed = controller.path_preview("afm-hop")
        assert preview_unrelaxed is not None and preview_unrelaxed.saddle_cartesian is not None
        np.testing.assert_allclose(preview_unrelaxed.saddle_cartesian, (5.2, 2.0, 2.0), atol=1e-5)

        described_unrelaxed = controller.describe_rows(["afm-hop"])
        assert described_unrelaxed is not None and described_unrelaxed[2]
        _key, spec_unrelaxed, _existing = described_unrelaxed[2][0]
        assert spec_unrelaxed is not None
        assert spec_unrelaxed.provenance["seeding_mode"] == "unrelaxed_ts"

        # 2. Relax the TS on the -S subcell: describe_rows MUST succeed (not silently drop via EnergyBarrierError).
        assert ts_rec.representative_site_id is not None
        ts_struct = _Structure(
            label="TS relaxed",
            origin="muon_relaxation",
            lattice_vectors=super_lat,
            species=["Fe", "Fe", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.65, 0.50, 0.50]],
            parent_structure_id=host.id,
            properties={
                "atomic_spins": [3.0, -3.0, 1.0],
                "source_workflow_stage": "muon_relaxation",
            },
        )
        document.structures[ts_struct.id] = ts_struct
        ts_job = service.add_job(
            document,
            label="mu-ts-relaxed",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=muon_relaxation_calc_type("muonium"),
        )
        ts_job.status = JobStatus.COMPLETED
        ts_run = CalculationRun(
            job_id=ts_job.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        ts_res = _Result(calculation_run_id=ts_run.id, derived_structure_ids=[ts_struct.id])
        ts_run.result_id = ts_res.id
        document.runs[ts_run.id] = ts_run
        document.results[ts_res.id] = ts_res
        ts_site = document.sites[ts_rec.representative_site_id]
        ts_site.status = "relaxed"
        ts_site.relaxation_run_id = ts_run.id
        reconcile_stopping_sites(document)

        preview_relaxed = controller.path_preview("afm-hop")
        assert preview_relaxed is not None and preview_relaxed.saddle_cartesian is not None
        np.testing.assert_allclose(preview_relaxed.saddle_cartesian, (5.2, 2.0, 2.0), atol=1e-5)

        described_relaxed = controller.describe_rows(["afm-hop"])
        assert described_relaxed is not None and described_relaxed[2]
        _key, spec_relaxed, _existing = described_relaxed[2][0]
        assert spec_relaxed is not None
        assert spec_relaxed.provenance["seeding_mode"] == "relaxed_ts"
        from mufinder.castep_io.cell_writer import write_cell

        unrelaxed_cell_text = write_cell(spec_unrelaxed.cell_file)
        assert "POSITIONS_FRAC_INTERMEDIATE" in unrelaxed_cell_text
        assert "H:mu 0.65 0.5 0.5 SPIN=1" in unrelaxed_cell_text

        cell_text = write_cell(spec_relaxed.cell_file)
        assert "POSITIONS_FRAC_INTERMEDIATE" in cell_text
        assert "H:mu 0.65 0.5 0.5 SPIN=1" in cell_text

    def test_phonon_on_different_symmetry_image_rotates_mode_angles_and_ridge_nudge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mode angles and off-ridge nudges rotate eigenvectors from the .phonon file's own muon image."""

        from mufinder.app import workflow_table_utils
        from mufinder.services.quantum_results import DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        # Hop along x: (0.00, 0.50, 0.25) -> (0.50, 0.50, 0.25), midpoint (0.25, 0.50, 0.25).
        source["path_start_fractional"] = [0.00, 0.50, 0.25]
        source["path_end_fractional"] = [0.50, 0.50, 0.25]
        document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [source]
        definition.parameters["configuration"]["sources"] = [source]

        # .phonon has the muon at symmetry-equivalent image (0.50, 0.25, 0.25) (x <-> y swapped
        # relative to the TS site at (0.25, 0.50, 0.25)!).
        # In the .phonon frame:
        # - Mode 1 (-450 cm^-1) is along y -> rotates to x (0° from the x-hop!).
        # - Mode 2 (-250 cm^-1) is along x -> rotates to y (90° transverse to the x-hop!).
        phonon_file = tmp_path / "other_image.phonon"
        phonon_file.write_text(
            "\n".join(
                [
                    " BEGIN header",
                    " Number of ions 3",
                    " Number of branches 2",
                    " Number of wavevectors 1",
                    " Frequencies in cm-1",
                    " Unit cell vectors (A)",
                    "   5.000000 0.000000 0.000000",
                    "   0.000000 5.000000 0.000000",
                    "   0.000000 0.000000 5.000000",
                    " Fractional Co-ordinates",
                    "      1   0.000000 0.000000 0.000000   Si  28.0855",
                    "      2   0.500000 0.500000 0.500000   Si  28.0855",
                    "      3   0.500000 0.250000 0.250000   H:mu   0.113429",
                    " END header",
                    " q-pt=    1  0.000000  0.000000  0.000000   1.000000",
                    "      1   -450.000000",
                    "      2   -250.000000",
                    " Phonon Eigenvectors",
                    " Mode Ion   X                          Y                          Z",
                    "    1   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    1   3   0.000000 0.000000  1.000000 0.000000  0.000000 0.000000",
                    "    2   1   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   2   0.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                    "    2   3   1.000000 0.000000  0.000000 0.000000  0.000000 0.000000",
                ]
            ),
            encoding="utf-8",
        )
        ts_record, ts_job, ts_struct, _ts_phonon = _seed_relaxed_transition_state(
            service,
            document,
            name="Image-swapped TS",
            host_fractional=(0.25, 0.50, 0.25),
            phonon_zpe_eV=0.40,
            phonon_file=phonon_file,
        )
        controller = _neb_controller(service, document, output_root)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        # 1. Hop mode angle reads 0.0° (rotated from .phonon's (0.50, 0.25, 0.25) to hop midpoint (0.25, 0.50, 0.25)).
        preview = controller.path_preview("source-key")
        assert preview is not None
        assert "imag mode 0.0° from hop" in preview.title

        # 1b. Band mode angle with rigid host drift (+0.08 in x) on peak image also reads 0.0°.
        from mufinder.castep_io.ts_parser import TransitionStateImage

        lat_5 = ((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0))
        drift_x = 0.08
        drifted_images = [
            TransitionStateImage(
                label=label,
                iteration=1,
                reaction_coordinate=rxn,
                energy=energy,
                lattice_vectors=lat_5,
                species=("Si", "Si", "H:mu"),
                cartesian_positions=(
                    (5.0 * drift_x, 0.0, 0.0),
                    (5.0 * (0.5 + drift_x), 2.5, 2.5),
                    (5.0 * (mu_x + drift_x), 2.5, 1.25),
                ),
                forces=((0.0, 0.0, 0.0),) * 3,
            )
            for label, rxn, mu_x, energy in (
                ("REA", 0.0, 0.00, -100.0),
                ("TST", 0.5, 0.25, -99.7),
                ("PRO", 1.0, 0.50, -100.0),
            )
        ]
        band_angle = controller._imaginary_mode_angle_for_band(
            document, drifted_images, ts_record, None
        )
        assert band_angle == pytest.approx(0.0, abs=1e-4)

        # 2. Nudge off ridge rotates .phonon modes into ts_struct's frame (0.25, 0.50, 0.25),
        # so the transverse mode shifts the muon purely along y on the seed structure (NOT along the x-hop)!
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "plus")
        child = controller.nudge_transition_state_off_ridge_action(str(ts_record.id))
        assert child is not None
        seed_struct_id = UUID(str(child.grouping["seed_structure_id"]))
        nudged_struct = document.structures[seed_struct_id]
        delta_frac = np.asarray(nudged_struct.fractional_positions[-1]) - np.asarray(
            ts_struct.fractional_positions[-1]
        )
        delta_frac = delta_frac - np.round(delta_frac)
        assert abs(float(delta_frac[0])) < 1e-6
        assert abs(float(delta_frac[1])) == pytest.approx(0.02, abs=1e-6)
        assert abs(float(delta_frac[2])) < 1e-6

        # 3. Also confirm the saved readout rejects NaN / negative geom_force_tol_eV_per_A.
        from mufinder.services.energy_barrier_hops import saved_transition_state_readout

        ts_run = next(run for run in document.runs.values() if run.job_id == ts_job.id)
        assert ts_run.result_id is not None
        for bad_tol in (float("nan"), -0.05, 0.0):
            document.results[ts_run.result_id].data["geom_force_tol_eV_per_A"] = bad_tol
            readout = saved_transition_state_readout(document, ts_record, relax_rows_by_job={})
            assert readout.force_tolerance_eV_per_A == pytest.approx(
                DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
            )
        assert ts_struct.id in document.structures

    def test_hop_card_of_an_unlinked_hop_offers_choosing_a_saddle_and_running_the_neb(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        card = _card_for(controller, view)

        assert card.heading == "siteA → siteB"
        assert card.subheading == "2.5 Å  ·  positive muon"
        assert card.lines["candidate"].status == "Auto (no saddle linked)"
        assert "relaxation" not in card.lines and "hessian" not in card.lines
        assert "result" not in card.lines
        assert card.lines["seed"].status == "Auto (IDPP)"
        assert card.lines["band"].status == "ready"
        assert card.lines["band"].details == ("Farms: Off",)
        assert _visible_actions(card) == {
            "choose_ts",
            "choose_seed",
            "configure",
            "run_local",
            "run_cluster",
        }
        assert card.actions["configure"].text == "Configure…"

    def test_hop_card_shows_a_failed_band_a_direct_result_and_an_active_hessian_at_once(
        self,
        tmp_path: Path,
    ) -> None:
        """Each route says what it has done, side by side, whatever the other has done."""

        from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE, QUANTUM_PHONON_SET_CALC_TYPE

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service, document, source, reactant_energy_eV=-100.000, product_energy_eV=-100.010
        )
        ts_record, ts_job, _s, _p = _seed_relaxed_transition_state(
            service, document, name="Direct TS", total_energy_eV=-99.950
        )
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ts_job,
            ],
        )
        # The transition state's muon Hessian is running.
        phonon_job = service.add_job(
            document,
            label="phonon-direct_ts",
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_CALC_TYPE,
        )
        set_job_state(phonon_job, "running")
        hessians = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"phonon_job_ids_by_label": {ts_record.source_key: str(phonon_job.id)}},
        )
        document.calculations[hessians.id] = hessians
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        # The hop's NEB job failed.
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        set_job_state(neb, "failed")
        definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)

        card = _card_for(controller, view)

        assert card.lines["candidate"].status == "Direct TS"
        assert card.lines["relaxation"].status.startswith("relaxed")
        assert card.lines["hessian"].status == "running"
        # The barriers are the Result line's status; what they are follows once, below.
        assert card.lines["result"].status == "Forward +50 meV  ·  Reverse +60 meV"
        assert card.lines["result"].details[-1] == "Direct energy difference; connection unverified"
        assert card.lines["seed"].status == "Linked saddle (relaxed)"
        assert card.lines["band"].status == "failed"
        # Status colours are for statuses only: the linked name reads in the normal colour.
        assert card.lines["candidate"].tone == ""
        assert card.lines["seed"].tone == ""
        visible = _visible_actions(card)
        # No second Hessian while one runs; the failed band can be inspected or run again.
        assert "run_hessian" not in visible
        assert {
            "choose_ts",
            "unlink",
            "inspect",
            "run_local",
            "run_cluster",
            "reset_auto",
        } <= visible
        assert "cancel" not in visible and "save_peak" not in visible

    def test_hop_card_says_once_why_a_linked_saddle_is_stale(self, tmp_path: Path) -> None:
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            set_stopping_site_kind,
        )

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reconcile_stopping_sites(document)
        ts_record, _j, _s, _p = _seed_relaxed_transition_state(service, document, name="TS stale")
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        set_stopping_site_kind(document, ts_record.id, "stopping_site")

        card = _card_for(controller, view)

        # The Seed line says the link is stale; why shows once on the card.
        assert card.lines["seed"].status == "Linked saddle (stale)"
        assert card.lines["seed"].tone == "warning"
        texts = [
            text
            for line in card.lines.values()
            if line.visible
            for text in (line.status, *line.details)
        ]
        assert len([text for text in texts if "Reclassified" in text]) == 1, texts

    def test_hop_card_of_a_stale_hop_offers_only_what_still_applies(self, tmp_path: Path) -> None:
        from mufinder.services.stopping_sites import (
            reconcile_stopping_sites,
            set_stopping_site_kind,
        )

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        reconcile_stopping_sites(document)
        reactant_record = next(
            r
            for r in document.stopping_sites.values()
            if str(r.representative_site_id) == source["reactant_site_id"]
        )
        set_stopping_site_kind(document, reactant_record.id, "transition_state")
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        card = _card_for(controller, view)

        assert "Stale: " in card.subheading
        assert "Reclassified as a transition state." in card.subheading
        assert card.lines["band"].tone == "warning"
        # Nothing that would change or run the hop: only removing it from the table applies.
        assert _visible_actions(card) == set()

    def test_hop_card_of_a_result_only_band_shows_what_is_recorded(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _job, result = _add_band(service, document)
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        card = _card_for(controller, view, str(result.id))

        assert card.heading == "barrier_neb"
        assert card.subheading.startswith("Result only: ")
        assert card.lines["band"].status == "completed"
        # The band's barriers show once, on one line; no Farms line was recorded.
        assert card.lines["band"].details[0] == (
            "Highest sampled image: Forward +200 meV  ·  Reverse +100 meV"
        )
        assert not any("Farms" in text for text in card.lines["band"].details)
        # No hop is left, so the card shows no direct route: nothing live to report.
        assert not {"candidate", "relaxation", "hessian", "result"} & set(card.lines)
        assert _visible_actions(card) <= {"save_peak"}
        # No hop is left to link and the band recorded no seed: the card does not guess IDPP.
        assert card.lines["seed"].status == "Not recorded"
        assert card.lines["seed"].details == ()


class TestEnergyBarriersControllerCatalogueAndProjections:
    def test_hop_card_unlink_and_cancel_ask_first(self, tmp_path: Path, monkeypatch) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS card")
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        asked: list[tuple] = []
        answers = [False, True, False]
        monkeypatch.setattr(
            energy_barriers_controller_module.workflow_table_utils,
            "confirm_destructive",
            lambda _parent, *args, **kwargs: asked.append((args, kwargs)) or answers.pop(0),
        )

        controller.run_card_action("unlink", "source-key")
        assert controller.hop_projection("source-key").link.name == "TS card"
        controller.run_card_action("reset_auto", "source-key")
        assert controller.hop_projection("source-key").link.is_auto
        title, text = asked[0][0][:2]
        assert (title, text) == (
            "Unlink transition state",
            "Unlink 'TS card' from 'siteA → siteB'?",
        )
        assert asked[0][1]["accept_label"] == "Unlink"
        assert asked[1][0][0] == "Reset NEB seed"
        assert asked[1][1]["accept_label"] == "Reset to 'Auto'"

        # Cancel asks with the row menu's words and keeps the job when the answer is no.
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        set_job_state(neb, "running")
        definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)
        cancelled: list[object] = []
        view.cancel_requested = _RecordingEmit(cancelled)
        controller.run_card_action("cancel", "source-key")
        assert asked[2][0][:2] == ("Cancel calculations", "Cancel 1 calculation?")
        assert cancelled == []

    def test_table_and_card_withhold_a_direct_barrier_once_an_endpoint_is_relaxed_again(
        self,
        tmp_path: Path,
    ) -> None:
        from tests.services.test_energy_barrier_hops import _comparable_endpoints_and_saddle

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        record, _job, _structure, _phonon = _comparable_endpoints_and_saddle(
            service, document, source
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], record.id) is True
        controller.refresh_view()
        row = view.row_for_key("source-key")
        assert (row.method, row.barrier_forward) == ("direct", "+50 meV")

        # A rerun of the initial site's job: a new run, and the site's energy follows it.
        site = document.sites[UUID(source["reactant_site_id"])]
        rerun = CalculationRun(
            job_id=UUID(source["reactant_job_id"]),
            status=JobStatus.COMPLETED,
            convergence_achieved=True,
            run_index=1,
        )
        rerun_result = _Result(calculation_run_id=rerun.id, data={"final_energy_eV": -101.0})
        rerun.result_id = rerun_result.id
        document.runs[rerun.id] = rerun
        document.results[rerun_result.id] = rerun_result
        site.record_relaxation(rerun.id, total_energy_eV=-101.0, fractional_position=None)
        controller.refresh_view()

        row = view.row_for_key("source-key")
        assert (row.method, row.barrier_forward) == ("", "–")
        assert "initial site was relaxed again" in row.tooltip
        card = _card_for(controller, view, "source-key")
        assert card.lines["result"].status == "No comparable energy difference"

    def test_hop_card_nudges_across_its_own_hop_not_the_explorers(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS card")
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        nudged: list[tuple[str, str]] = []
        monkeypatch.setattr(
            controller,
            "nudge_transition_state_off_ridge_action",
            lambda site_id, hop_key="": nudged.append((site_id, hop_key)),
        )
        view.transition_state_explorer.select_hop("another-hop")

        controller.run_card_action("nudge", "source-key")

        # The transverse direction is the card's hop, whatever the explorer shows.
        assert nudged == [(str(ts_record.id), "source-key")]

    def test_hop_card_stages_the_relaxation_with_its_own_hops_endpoint(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record = seed_unrelaxed_transition_state(document, name="TS card")
        staged: list[dict] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                saddle_relaxations=FakeSaddleRelaxationOwner(
                    stage_transition_state_row=lambda _site, **kwargs: (
                        staged.append(kwargs) or "row"
                    )
                )
            ),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        # Add hops last picked the other site as the initial endpoint.
        document.ui_state["energy_barriers_form"]["selected_reactant_key"] = source[
            "product_site_id"
        ]
        used: list[str] = []
        real_values = energy_barriers_controller_module.source_relaxation_parameter_values
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "source_relaxation_parameter_values",
            lambda job, directory: used.append(str(job.id)) or real_values(job, directory),
        )

        # The endpoint's folder holds its own inputs.
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "observed_relaxation_settings",
            lambda _document, _job, _directory: {},
        )

        controller.run_card_action("stage_relaxation", "source-key")

        # The card's hop starts from its own initial endpoint, not the dialog's last pick.
        assert used == [source["reactant_job_id"]]
        assert len(staged) == 1

    def test_a_transition_state_of_another_host_is_not_linked(self, tmp_path: Path) -> None:
        from dataclasses import replace as _replace
        from uuid import uuid4

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS other")
        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, text: warnings.append((title, text))
            ),
        )
        # The same charge state, saved while another crystal was the active host.
        document.stopping_sites[ts_record.id] = _replace(ts_record, host_structure_id=uuid4())

        assert controller.link_transition_state("source-key", str(ts_record.id)) is False
        assert warnings[-1][0] == "Host mismatch"
        assert controller.hop_projection("source-key").link.is_auto

    def test_a_running_neb_keeps_its_transition_state_from_every_entry_point(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS card")
        other, _job2, _s2, _p2 = _seed_relaxed_transition_state(service, document, name="TS other")
        warnings: list[tuple[str, str]] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, text: warnings.append((title, text))
            ),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        set_job_state(neb, "running")
        definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)

        # Link to this hop, the seed chooser and Unlink all end in set_path_saddle.
        assert controller.link_transition_state("source-key", str(other.id)) is False
        assert controller.set_path_saddle(["source-key"], None) is False
        assert warnings[-1][0] == "NEB job running"
        assert controller.hop_projection("source-key").link.name == "TS card"
        card = _card_for(controller, view, "source-key")
        assert card.actions["unlink"].visible and not card.actions["unlink"].enabled
        assert not card.actions["choose_seed"].enabled
        # Reset to Auto says why it is disabled, as Unlink does.
        assert not card.actions["reset_auto"].enabled
        assert card.actions["reset_auto"].tooltip.startswith("Wait for the NEB job to finish")

        # Nothing may reclassify or remove the transition state the running band uses.
        assert card.actions["mark_stopping"].visible
        assert not card.actions["mark_stopping"].enabled
        assert card.actions["mark_stopping"].tooltip == (
            "Wait for the NEB job to finish before reclassifying or removing its transition state."
        )
        held_rows = {row.site_id: row for row in controller._saved_transition_state_rows(document)}
        assert held_rows[str(ts_record.id)].held_reason.startswith("Wait for the NEB job")
        assert held_rows[str(other.id)].held_reason == ""
        warnings.clear()
        assert controller.mark_transition_state_as_stopping_site(str(ts_record.id)) is False
        assert controller.remove_transition_state(str(ts_record.id)) is False
        assert [title for title, _text in warnings] == ["NEB job running", "NEB job running"]
        assert ts_record.id in document.stopping_sites
        assert document.stopping_sites[ts_record.id].origin_kind == "transition_state"
        assert controller.hop_projection("source-key").link.name == "TS card"

    def test_a_running_neb_of_an_older_definition_still_holds_its_transition_state(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS old")
        warnings: list[tuple[str, str]] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            deps=_stub_energy_barriers_deps(
                show_warning=lambda title, text: warnings.append((title, text))
            ),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        set_job_state(neb, "running")
        definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)
        # A newer NEB definition becomes the active one; the running job stays with the old.
        newer = copy.deepcopy(definition)
        newer.id = UUID(int=definition.id.int ^ 1)
        newer.created_at = definition.created_at + timedelta(hours=1)
        newer.parameters["job_ids_by_label"] = {}
        document.calculations[newer.id] = newer
        assert controller.active_definition() is newer

        assert controller.mark_transition_state_as_stopping_site(str(ts_record.id)) is False
        assert controller.remove_transition_state(str(ts_record.id)) is False
        assert [title for title, _text in warnings] == ["NEB job running", "NEB job running"]
        assert document.stopping_sites[ts_record.id].origin_kind == "transition_state"

    def test_an_active_neb_keeps_its_status_and_cancel_when_its_link_goes_stale(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.services.stopping_sites import set_stopping_site_kind

        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record, _job, _s, _p = _seed_relaxed_transition_state(service, document, name="TS gone")
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
        set_job_state(neb, "running")
        definition.parameters["job_ids_by_label"]["source-key"] = str(neb.id)
        # Another page (the Site catalogue) reclassifies the saddle under the running job.
        set_stopping_site_kind(document, ts_record.id, "stopping_site")

        controller.refresh_view()
        row = next(row for row in view.sources[-1] if row.key == "source-key")
        assert row.status == "running"
        assert not row.stale and not row.saddle_stale
        assert "Linked saddle is stale" in row.tooltip
        card = _card_for(controller, view, "source-key")
        assert card.actions["cancel"].visible
        assert card.lines["band"].status == "running"

        # Once the job has ended, the row is stale.
        set_job_state(neb, "failed")
        controller.refresh_view()
        row = next(row for row in view.sources[-1] if row.key == "source-key")
        assert row.status == "stale saddle"
        assert row.saddle_stale

    def test_hop_card_choose_opens_the_dialog_on_the_hop(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
        controller.refresh_view()

        controller.run_card_action("choose_ts", "source-key")

        assert view.opened_for == ["source-key"]

    def test_hop_card_without_a_project_or_hop_is_empty(self, tmp_path: Path) -> None:
        service = ProjectService()
        _document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(service, None, output_root, view_getter=lambda: view)

        controller.refresh_view()

        assert view.cards[-1].key == ""
        assert view.cards[-1].lines == {}

    def test_hop_card_opens_an_endpoints_hessian_modes(self, tmp_path: Path) -> None:
        """``Open modes`` on an endpoint line opens that endpoint's own Hessian result."""

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service,
            document,
            source,
            reactant_zpe_eV=0.6,
            product_zpe_eV=0.58,
            muon_force_eV_per_A=0.01,
        )
        ts_record, _ts_job, _s, _p = _seed_relaxed_transition_state(service, document)
        opened: list[str] = []
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(open_phonon_analysis=opened.append),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        card = _card_for(controller, view)
        projection = controller.hop_projection("source-key")

        assert projection is not None
        assert projection.initial_hessian is not None and projection.final_hessian is not None
        assert card.lines["initial_hessian"].status == "Minimum · ZPE 600 meV"
        assert card.lines["final_hessian"].status == "Minimum · ZPE 580 meV"
        assert {"open_initial_modes", "open_final_modes"} <= _visible_actions(card)
        controller.run_card_action("open_final_modes", "source-key")
        controller.run_card_action("open_initial_modes", "source-key")
        assert opened == [
            str(projection.final_hessian.result_id),
            str(projection.initial_hessian.result_id),
        ]

    def test_staging_takes_no_settings_from_inputs_a_newer_job_wrote_over(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        ts_record = seed_unrelaxed_transition_state(document, name="TS card")
        owner = FakeSaddleRelaxationOwner()
        view = _FakeEnergyBarriersView(choose_open=False)
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: view,
            deps=_stub_energy_barriers_deps(saddle_relaxations=owner),
        )
        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        monkeypatch.setattr(
            energy_barriers_controller_module,
            "observed_relaxation_settings",
            lambda _document, _job, _directory: None,
        )

        controller.stage_transition_state_relaxation(str(ts_record.id), hop_key="source-key")

        ((name, _args, kwargs),) = owner.calls
        assert name == "stage_transition_state_row"
        assert kwargs["parameter_values"] is None


class TestEnergyBarriersControllerHessianActions:
    def test_run_missing_hessians_submits_every_missing_hessian_in_one_go(
        self, tmp_path: Path
    ) -> None:
        _service, _document, _definition, _source, _ts, controller, view, owner, statuses, _w = (
            _hessian_card_hop(tmp_path)
        )
        card = _shown_card(controller, view)
        assert card.actions["run_missing_hessians"].text == "Run 3 missing Hessians…"
        keys = [
            _hessian_line(controller, line).source_key
            for line in ("hessian", "initial_hessian", "final_hessian")
        ]

        controller.run_card_action("run_missing_hessians", "source-key")

        ((name, args, kwargs),) = owner.calls
        assert name == "run_missing_muon_hessians"
        assert args == (keys,)
        assert kwargs["target"] == "local"
        assert statuses[-1] == "Submitted 3 muon Hessians"

    def test_run_missing_hessians_asks_where_once_when_a_cluster_is_set_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        _service, _document, _definition, _source, _ts, controller, view, owner, _statuses, _w = (
            _hessian_card_hop(tmp_path, has_cluster_profiles=lambda: True)
        )
        _shown_card(controller, view)
        asked: list[dict] = []
        answer = ["cancel"]

        def _choose(_parent, title, text, choices, **kwargs):
            asked.append({"title": title, "text": text, "choices": choices, **kwargs})
            return answer[0]

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose)

        controller.run_card_action("run_missing_hessians", "source-key")
        assert owner.calls == []
        assert asked[0]["title"] == "Run missing Hessians"
        assert "3 muon-only Hessians" in asked[0]["text"]
        assert "the saddle, the initial site and the final site" in asked[0]["text"]
        assert (asked[0]["default"], asked[0]["escape"]) == ("cancel", "cancel")

        answer[0] = "cluster"
        controller.run_card_action("run_missing_hessians", "source-key")
        assert len(asked) == 2
        assert owner.calls[0][2]["target"] == "cluster"

    def test_a_hessian_that_got_a_job_meanwhile_is_skipped_not_submitted_twice(
        self,
        tmp_path: Path,
    ) -> None:
        holder: dict[str, object] = {}

        def _submit(keys, *, target, recheck):
            from mufinder.services.muon_hessians import MuonHessianSubmission

            # The saddle's Hessian was started from Quantum Corrections while the dialogs were open.
            _bind_on_current_geometry(
                holder["service"],
                holder["document"],
                holder["controller"],
                "hessian",
                status=JobStatus.ACTIVE,
            )
            reasons = recheck(keys)
            return tuple(
                MuonHessianSubmission(key, "skipped", reasons[key])
                if key in reasons
                else MuonHessianSubmission(key, "submitted")
                for key in keys
            )

        owner = FakeMuonHessianOwner(run_missing_muon_hessians=_submit)
        service, document, _definition, _source, _ts, controller, view, _owner, statuses, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        holder.update(service=service, document=document, controller=controller)
        _shown_card(controller, view)

        controller.run_card_action("run_missing_hessians", "source-key")

        assert statuses[-1] == "Submitted 2 muon Hessians; skipped the saddle: no longer missing"

    def test_a_source_relaxed_again_during_the_questions_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_controllers import energy_barriers as energy_barriers_module

        holder: dict[str, object] = {}

        def _submit(keys, *, target, recheck):
            from mufinder.services.muon_hessians import MuonHessianSubmission

            # The saddle is relaxed again while the questions are open: same key, new geometry.
            saddle_key = holder["saddle_key"]
            real = energy_barriers_module.phonon_source_geometry_fingerprint
            monkeypatch.setattr(
                energy_barriers_module,
                "phonon_source_geometry_fingerprint",
                lambda candidate: "moved" if candidate.key == saddle_key else real(candidate),
            )
            reasons = recheck(keys)
            return tuple(
                MuonHessianSubmission(key, "skipped", reasons[key])
                if key in reasons
                else MuonHessianSubmission(key, "submitted")
                for key in keys
            )

        owner = FakeMuonHessianOwner(run_missing_muon_hessians=_submit)
        _service, _document, _definition, _source, _ts, controller, view, _owner, statuses, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        holder["saddle_key"] = _hessian_line(controller, "hessian").source_key
        _shown_card(controller, view)

        controller.run_card_action("run_missing_hessians", "source-key")

        assert statuses[-1] == "Submitted 2 muon Hessians; skipped the saddle: its geometry changed"

    def test_cancelling_a_running_hessian_quantum_corrections_cannot_reach_points_to_the_dashboard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        owner = FakeMuonHessianOwner(cancel_row_job=False)
        service, document, _definition, _source, _ts, controller, view, _o, statuses, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        _bind_on_current_geometry(
            service, document, controller, "final_hessian", status=JobStatus.ACTIVE
        )
        _shown_card(controller, view)
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

        controller.run_card_action("cancel_final_hessian", "source-key")
        assert statuses[-1] == (
            "Quantum Corrections does not show this Hessian's job; cancel it from the Job Dashboard"
        )

    def test_a_staged_hessian_whose_row_holds_another_job_is_not_run_from_the_card(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        owner = FakeMuonHessianOwner(shows_row=False)
        _service, document, _definition, _source, _ts, controller, view, _o, statuses, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        final_key = _hessian_line(controller, "final_hessian").source_key
        listed = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"configuration": {"selected_sources": [final_key]}},
        )
        document.calculations[listed.id] = listed
        _shown_card(controller, view)

        controller.run_card_action("run_final_hessian_local", "source-key")

        assert owner.names() == ["shows_row"]
        assert statuses[-1] == (
            "Quantum Corrections does not show this Hessian's row; open it from that page"
        )

    def test_run_missing_hessians_does_nothing_once_nothing_is_missing(
        self, tmp_path: Path
    ) -> None:
        service, document, _definition, _source, _ts, controller, view, owner, statuses, _w = (
            _hessian_card_hop(tmp_path)
        )
        _shown_card(controller, view)
        for line in ("hessian", "initial_hessian", "final_hessian"):
            _bind_on_current_geometry(service, document, controller, line)

        controller.run_card_action("run_missing_hessians", "source-key")

        assert owner.calls == []
        assert statuses[-1] == "This hop's Hessians changed; the card shows them as they are now"

    def test_a_staged_hessians_buttons_act_on_its_quantum_corrections_row(
        self, tmp_path: Path
    ) -> None:
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        _service, document, _definition, _source, _ts, controller, view, owner, _s, _w = (
            _hessian_card_hop(tmp_path)
        )
        final_key = _hessian_line(controller, "final_hessian").source_key
        listed = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"configuration": {"selected_sources": [final_key]}},
        )
        document.calculations[listed.id] = listed
        _shown_card(controller, view)

        for action in (
            "configure_final_hessian",
            "run_final_hessian_local",
            "run_final_hessian_cluster",
            "show_final_hessian",
        ):
            controller.run_card_action(action, "source-key")

        assert [(name, args, kwargs) for name, args, kwargs in owner.calls] == [
            ("shows_row", (final_key, None), {}),
            ("configure_row", (final_key, None), {}),
            ("shows_row", (final_key, None), {}),
            ("run_row", (final_key,), {"target": "local", "job_id": None}),
            ("shows_row", (final_key, None), {}),
            ("run_row", (final_key,), {"target": "cluster", "job_id": None}),
            ("show_row", (final_key, None), {}),
        ]

    def test_cancelling_a_shared_endpoints_hessian_names_the_other_hops_using_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service, document, _definition, _source, _ts, controller, view, owner, _s, _w = (
            _hessian_card_hop(tmp_path, paths=2)
        )
        job, _result, _qdef = _bind_on_current_geometry(
            service, document, controller, "initial_hessian", status=JobStatus.ACTIVE
        )
        initial_key = _hessian_line(controller, "initial_hessian").source_key
        _shown_card(controller, view)
        asked: list[tuple] = []
        answer = [False]

        def _confirm(_parent, title, text, detail="", accept_label="", reject_label="", **_kw):
            asked.append((title, text, detail, accept_label, reject_label))
            return answer[0]

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)

        controller.run_card_action("cancel_initial_hessian", "source-key")
        assert "cancel_row_job" not in owner.names()
        title, text, detail, accept, reject = asked[0]
        assert (title, accept, reject) == (
            "Cancel muon Hessian",
            "Cancel Hessian",
            workflow_table_utils.DONT_CANCEL_TEXT,
        )
        assert text == f"Cancel the muon Hessian of '{initial_key}' (positive muon)?"
        assert detail.startswith("1 other hop uses this Hessian and will lose it too: ")

        answer[0] = True
        controller.run_card_action("cancel_initial_hessian", "source-key")
        assert owner.calls[-1] == ("cancel_row_job", (initial_key, job.id), {})

    def test_cancelling_a_hessian_many_hops_use_names_three_and_counts_the_rest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service, document, _definition, _source, _ts, controller, view, _owner, _s, _w = (
            _hessian_card_hop(tmp_path, paths=6)
        )
        _bind_on_current_geometry(
            service, document, controller, "initial_hessian", status=JobStatus.ACTIVE
        )
        _shown_card(controller, view)
        details: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _p, _t, _text, detail="", **_k: details.append(detail) or False,
        )

        controller.run_card_action("cancel_initial_hessian", "source-key")

        (detail,) = details
        assert detail.startswith("5 other hops use this Hessian and will lose it too: ")
        assert detail.endswith(" and 2 more.")
        assert detail.count("→") == 3

    def test_cancelling_the_saddles_hessian_names_the_other_hops_linking_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service, document, _definition, _source, _ts, controller, view, owner, _s, _w = (
            _hessian_card_hop(tmp_path, paths=2)
        )
        _bind_on_current_geometry(service, document, controller, "hessian", status=JobStatus.ACTIVE)
        _shown_card(controller, view)
        asked: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _p, _t, _text, detail="", **_k: asked.append(detail) or False,
        )

        controller.run_card_action("cancel_saddle_hessian", "source-key")

        assert asked[0].startswith("1 other hop uses this Hessian")

    def test_a_hessian_button_acts_only_on_the_job_the_card_showed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service, document, _definition, _source, _ts, controller, view, owner, statuses, _w = (
            _hessian_card_hop(tmp_path)
        )
        _bind_on_current_geometry(
            service, document, controller, "initial_hessian", status=JobStatus.ENDED
        )
        _shown_card(controller, view)
        # Run again from Quantum Corrections before the card's button was pressed.
        _bind_on_current_geometry(
            service, document, controller, "initial_hessian", status=JobStatus.ACTIVE
        )
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

        controller.run_card_action("inspect_initial_hessian", "source-key")
        controller.run_card_action("cancel_initial_hessian", "source-key")

        assert owner.calls == []
        assert statuses[-1] == "This Hessian changed; the card shows it as it is now"

    def test_inspecting_a_failed_hessian_says_where_else_to_look_when_its_row_is_gone(
        self,
        tmp_path: Path,
    ) -> None:
        owner = FakeMuonHessianOwner(inspect_row_failure=False)
        service, document, _definition, _source, _ts, controller, view, _o, statuses, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        job, _r, _d = _bind_on_current_geometry(
            service, document, controller, "final_hessian", status=JobStatus.ENDED
        )
        _shown_card(controller, view)

        controller.run_card_action("inspect_final_hessian", "source-key")

        final_key = _hessian_line(controller, "final_hessian").source_key
        assert owner.calls == [("inspect_row_failure", (final_key, job.id), {})]
        assert statuses[-1].endswith("inspect it from the Job Dashboard")

    def test_a_second_click_while_a_hessian_action_is_open_does_nothing(
        self, tmp_path: Path
    ) -> None:
        from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

        holder: dict[str, object] = {}

        def _configure(_key, _job_id=None):
            # The dialog is open: the user clicks Run missing Hessians… on the card again.
            holder["again"] = holder["controller"].run_hessian_action(
                "run_missing_hessians", "source-key"
            )
            return True

        owner = FakeMuonHessianOwner(configure_row=_configure)
        _service, document, _definition, _source, _ts, controller, view, _o, _s, _w = (
            _hessian_card_hop(tmp_path, muon_hessians=owner)
        )
        holder["controller"] = controller
        saddle_key = _hessian_line(controller, "hessian").source_key
        listed = _CalculationDefinition(
            workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
            calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
            parameters={"configuration": {"selected_sources": [saddle_key]}},
        )
        document.calculations[listed.id] = listed
        _shown_card(controller, view)

        controller.run_card_action("configure_saddle_hessian", "source-key")

        assert holder["again"] is False
        assert owner.names() == ["shows_row", "configure_row"]


class TestEnergyBarriersControllerRelinkingAndTableResults:
    def test_unlinking_one_hop_keeps_the_other_hops_link(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        _service, _document, _definition, _source, ts, controller, _view, _o, _s, _w = (
            _hessian_card_hop(tmp_path, paths=2)
        )
        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

        assert controller.unlink_saddle("source-key", route="direct") is True

        assert controller.hop_projection("source-key").link.is_auto
        assert controller.hop_projection("source-key-2").link.site_id == ts.id

    def test_nudging_from_the_card_links_the_child_to_this_hop_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        document, _definition, record, controller, statuses, warnings = _nudge_controller(
            tmp_path, paths=2
        )
        projection = controller.hop_projection("source-key")
        assert projection.saddle_actions.can_nudge, projection.saddle_hessian
        assert hop_card_model(projection, row_status="ready").actions["nudge"].visible
        details: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda *_a, **kwargs: details.append(kwargs.get("detail", "")) or "plus",
        )

        child = controller.nudge_transition_state_off_ridge_action(
            str(record.id), hop_key="source-key"
        )

        assert child is not None, warnings
        # The question says the hop's link is replaced, and that the parent keeps its other links.
        assert details[0].startswith(
            f"The new transition state replaces '{record.name}' on the hop 'siteA"
        )
        assert "''s" not in details[0]
        assert "with its links to other hops" in details[0]
        from mufinder.services.stopping_sites import transition_state_metadata_for_charge

        child_meta = transition_state_metadata_for_charge(
            document.sites[child.representative_site_id], child.charge_state
        )
        assert child_meta.get("parent_transition_state_id") == str(record.id)
        assert controller.hop_projection("source-key").link.site_id == child.id
        # The parent keeps its link on the other hop.
        assert controller.hop_projection("source-key-2").link.site_id == record.id
        assert record.id in document.stopping_sites
        assert (
            statuses[-1]
            == f"Created nudged transition state '{child.name}' and linked it to this hop"
        )
        # The card now shows the child, not yet relaxed.
        card = hop_card_model(controller.hop_projection("source-key"), row_status="ready")
        assert card.lines["relaxation"].status == "not staged"

    def test_a_refused_relink_keeps_the_child_and_the_parents_link(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        document, definition, record, controller, statuses, warnings = _nudge_controller(tmp_path)
        monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "plus")
        real_set_path_saddle = controller.set_path_saddle

        def _start_the_neb_then_relink(keys, site_id):
            # The hop's NEB starts after the child is saved, before it is linked.
            neb = _neb_job(ProjectService(), document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
            set_job_state(neb, "running")
            definition.parameters.setdefault("job_ids_by_label", {})["source-key"] = str(neb.id)
            return real_set_path_saddle(keys, site_id)

        monkeypatch.setattr(controller, "set_path_saddle", _start_the_neb_then_relink)

        child = controller.nudge_transition_state_off_ridge_action(
            str(record.id), hop_key="source-key"
        )

        assert child is not None
        assert child.id in document.stopping_sites
        assert controller.hop_projection("source-key").link.site_id == record.id
        assert warnings[-1][0] == "NEB job running"
        assert statuses[-1] == (
            f"Created nudged transition state '{child.name}'; this hop still links '{record.name}'"
        )

    def test_a_nudge_whose_hop_or_hessian_changed_during_the_question_creates_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils
        from mufinder.app.workflow_controllers import energy_barriers as energy_barriers_module

        document, definition, record, controller, _statuses, warnings = _nudge_controller(tmp_path)
        sites_before = set(document.stopping_sites)

        def _answer_then_start_the_neb(*_a, **_k):
            neb = _neb_job(ProjectService(), document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
            set_job_state(neb, "running")
            definition.parameters.setdefault("job_ids_by_label", {})["source-key"] = str(neb.id)
            return "plus"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _answer_then_start_the_neb)
        assert (
            controller.nudge_transition_state_off_ridge_action(str(record.id), hop_key="source-key")
            is None
        )
        assert warnings[-1][1].startswith("Wait for the hop's NEB job to finish")
        assert set(document.stopping_sites) == sites_before

        document2, _d2, record2, controller2, _s2, warnings2 = _nudge_controller(tmp_path / "moved")
        sites_before2 = set(document2.stopping_sites)

        def _answer_then_relax_again(*_a, **_k):
            # Another relaxation finishes: the saddle's geometry is not the one the modes are from.
            monkeypatch.setattr(
                energy_barriers_module, "phonon_source_geometry_fingerprint", lambda _c: "moved"
            )
            return "plus"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", _answer_then_relax_again)
        assert (
            controller2.nudge_transition_state_off_ridge_action(
                str(record2.id), hop_key="source-key"
            )
            is None
        )
        assert warnings2[-1] == (
            "Nudge off ridge unavailable",
            f"'{record2.name}' or its Hessian changed while the question was open. Nothing was "
            "created; nudge again to use them as they are now.",
        )
        assert set(document2.stopping_sites) == sites_before2

    def test_the_card_does_not_nudge_a_first_order_saddle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        document, _definition, record, controller, _statuses, warnings = _nudge_controller(tmp_path)
        phonon = next(
            result
            for result in document.results.values()
            if result.data.get("muon_frequencies_cm") == [-450.0, -250.0, 1500.0]
        )
        _set_muon_modes(phonon, (-450.0, 900.0, 1500.0))
        asked: list[object] = []
        monkeypatch.setattr(
            workflow_table_utils, "confirm_choice", lambda *_a, **_k: asked.append(1) or "plus"
        )
        sites_before = set(document.stopping_sites)

        child = controller.nudge_transition_state_off_ridge_action(
            str(record.id), hop_key="source-key"
        )

        assert child is None
        assert asked == []
        assert set(document.stopping_sites) == sites_before
        assert warnings[-1][0] == "Nudge off ridge unavailable"
        assert "2 or more unstable muon modes" in warnings[-1][1]

    @pytest.mark.parametrize(
        ("force", "cell", "warns", "hessian_lines"),
        [
            (
                0.01,
                "1 imag (muon)",
                False,
                ["Hessian: One unstable mode with the host fixed"],
            ),
            (
                None,
                "1 imag (pre-screen)",
                True,
                [
                    "Hessian: Pre-screen: 1 unstable mode with the host fixed",
                    "No muon force is recorded.",
                ],
            ),
            (
                0.5,
                "1 imag (pre-screen) ⚠",
                True,
                [
                    "Hessian: Pre-screen: 1 unstable mode with the host fixed ⚠",
                    "|F_μ| = 0.5000 eV/Å exceeds the tolerance 0.05 eV/Å.",
                ],
            ),
        ],
        ids=["force-passes", "force-unknown", "force-fails"],
    )
    def test_the_saved_table_words_a_hessian_as_the_card_does(
        self, tmp_path: Path, force: float | None, cell: str, warns: bool, hessian_lines: list[str]
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        record, _job, _structure, phonon = _seed_relaxed_transition_state(
            service, document, phonon_zpe_eV=0.45
        )
        assert phonon is not None
        _set_muon_modes(phonon, (-350.0, 1100.0, 1300.0))
        if force is not None:
            phonon.data["unconstrained_muon_force_eV_per_A"] = force
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        row = next(
            item
            for item in view.transition_state_explorer.saved_calls[-1][0]
            if item.site_id == str(record.id)
        )
        assert row.hessian == cell
        assert row.hessian_is_warning is warns
        tooltip = row.tooltip.splitlines()
        start = tooltip.index(hessian_lines[0])
        assert tooltip[start : start + len(hessian_lines)] == hessian_lines
        if len(hessian_lines) == 1:
            # The status says it all: no detail line follows it.
            assert start + 1 == len(tooltip) or not tooltip[start + 1][:1].islower()
        assert "first-order" not in row.tooltip and "confirmed" not in row.tooltip.lower()

    @pytest.mark.parametrize(
        ("force", "verdict"),
        [
            (0.01, "One unstable mode with the host fixed"),
            (None, "Pre-screen: 1 unstable mode with the host fixed"),
        ],
        ids=["force-passes", "force-unknown"],
    )
    def test_the_hops_table_words_the_saddle_hessian_as_the_card_does(
        self, tmp_path: Path, force: float | None, verdict: str
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service, document, source, reactant_zpe_eV=0.6, product_zpe_eV=0.58
        )
        ts_record, ts_job, _s, phonon = _seed_relaxed_transition_state(
            service, document, phonon_zpe_eV=0.5
        )
        assert phonon is not None
        _set_muon_modes(phonon, (-350.0, 1100.0, 1300.0))
        if force is not None:
            phonon.data["unconstrained_muon_force_eV_per_A"] = force
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ts_job,
            ],
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        assert controller.set_path_saddle(["source-key"], ts_record.id) is True

        row = view.sources[-1][0]
        assert f"Saddle Hessian: {verdict}" in row.tooltip.splitlines()

    def test_the_saved_table_keeps_a_pre_screen_host_mode_in_its_cell(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        record, _job, _structure, phonon = _seed_relaxed_transition_state(
            service, document, phonon_zpe_eV=0.45, phonon_scope="full_cell"
        )
        assert phonon is not None
        _set_muon_modes(phonon, (-420.0, 1520.0, 1910.0))
        phonon.data["phonon_mode_eigenvalues_cm"] = [
            -420.0,
            -65.0,
            -0.4,
            0.0,
            0.3,
            210.0,
            1520.0,
            1910.0,
        ]
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        row = next(
            item
            for item in view.transition_state_explorer.saved_calls[-1][0]
            if item.site_id == str(record.id)
        )
        # No force recorded: a pre-screen, which keeps the host mode the checked cell names.
        assert row.hessian == "host instability (pre-screen) ⚠"
        assert row.hessian_is_warning is True
        assert "Hessian: Pre-screen: 2 unstable modes in the full cell, 1 of the host ⚠" in (
            row.tooltip.splitlines()
        )

    def test_the_saved_table_tooltip_names_the_earlier_geometry_a_hessian_read(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        record, _job, _structure, phonon = _seed_relaxed_transition_state(
            service, document, phonon_zpe_eV=0.45
        )
        assert phonon is not None
        _set_muon_modes(phonon, (-350.0, 1100.0, 1300.0))
        phonon.data["source_relaxation_run_id"] = "00000000-0000-0000-0000-000000000001"
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        controller.refresh_view()

        row = next(
            item
            for item in view.transition_state_explorer.saved_calls[-1][0]
            if item.site_id == str(record.id)
        )
        assert row.hessian == "1 imag (pre-screen) (earlier)"
        tooltip = row.tooltip.splitlines()
        start = tooltip.index(
            "Hessian: Pre-screen: 1 unstable mode with the host fixed (earlier geometry)"
        )
        # The current relaxation's force is the |F_μ| cell's; the earlier Hessian run recorded none.
        assert tooltip[start + 1] == "The earlier geometry's Hessian run recorded no muon force."

    @pytest.mark.parametrize(
        ("constraint", "cell", "verdict"),
        [
            ("symmetry", "1 imag (muon)", "One unstable mode with the host fixed"),
            ("fixed", "1 imag (pre-screen)", "Pre-screen: 1 unstable mode with the host fixed"),
        ],
        ids=["held-by-symmetry", "fixed-muon"],
    )
    def test_a_relaxation_that_held_the_muon_by_symmetry_counts_as_force_checked(
        self, tmp_path: Path, constraint: str, cell: str, verdict: str
    ) -> None:
        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        _attach_endpoint_energies_and_zpe(
            service, document, source, reactant_zpe_eV=0.6, product_zpe_eV=0.58
        )
        ts_record, ts_job, _s, phonon = _seed_relaxed_transition_state(
            service, document, phonon_zpe_eV=0.5, muon_constraint=constraint
        )
        assert phonon is not None
        _set_muon_modes(phonon, (-350.0, 1100.0, 1300.0))
        _attach_comparable_relaxation_rows(
            document,
            [
                document.jobs[UUID(source["reactant_job_id"])],
                document.jobs[UUID(source["product_job_id"])],
                ts_job,
            ],
        )
        view = _FakeEnergyBarriersView()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

        assert controller.set_path_saddle(["source-key"], ts_record.id) is True
        controller.refresh_view()

        hop_row = view.sources[-1][0]
        assert f"Saddle Hessian: {verdict}" in hop_row.tooltip.splitlines()
        saved = next(
            item
            for item in view.transition_state_explorer.saved_calls[-1][0]
            if item.site_id == str(ts_record.id)
        )
        assert saved.hessian == cell
        assert f"Hessian: {verdict}" in saved.tooltip.splitlines()
        # The |F_μ| cell and the Relaxation line read the run's own constraint, as the verdict does.
        assert saved.muon_force_ev_per_a == (
            "n/a (sym)" if constraint == "symmetry" else "n/a (fixed)"
        )
        card = controller.hop_card("source-key")
        relaxation_why = (
            "symmetry fixes the muon's position"
            if constraint == "symmetry"
            else "the muon was held fixed"
        )
        assert any(relaxation_why in text for text in card.lines["relaxation"].details)
        # A pre-screen's ZPE still enters Fwd + ΔZPE, with no clause of its own.
        card_texts = [text for line in card.lines.values() for text in line.details]
        assert not any("ZPE comes from a pre-screen" in text for text in card_texts)
        assert card.lines["hessian"].status == verdict
        # The verdict needs no clause: the user guide explains the rule.
        assert not any("symmetry" in text for text in card.lines["hessian"].details)

    def test_energy_barriers_controller_neb_inherits_kpoints_from_reactant_relaxation_cell_file(
        self,
        tmp_path: Path,
    ) -> None:
        """NEB jobs inherit the k-point grid from the reactant relaxation's output cell file."""

        from mufinder.domain.models import Job, MuonSite
        from mufinder.services.job_paths import job_output_directory

        service = ProjectService()
        doc = service.create_project(
            tmp_path / "barrier_cell_kpoints_doc.mufinder", "BarrierCellKPoints"
        )
        doc.project.recommended_kpoint_grid = (4, 4, 4)
        # Deliberately omit recommended_kpoint_lattice so the project-default scaling path cannot work.

        host = _Structure(
            label="host",
            origin="imported",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        doc.structures[host.id] = host
        doc.project.host_structure_id = host.id

        supercell_species = ["Si"] * 8 + ["H:mu"]
        base_positions = [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ]
        relaxed_a = _Structure(
            label="siteA relaxed",
            origin="muon_relaxation",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            species=supercell_species,
            fractional_positions=[*base_positions, [0.125, 0.125, 0.125]],
            parent_structure_id=host.id,
            properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
        )
        relaxed_b = _Structure(
            label="siteB relaxed",
            origin="muon_relaxation",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            species=supercell_species,
            fractional_positions=[*base_positions, [0.375, 0.125, 0.125]],
            parent_structure_id=host.id,
            properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
        )
        doc.structures[relaxed_a.id] = relaxed_a
        doc.structures[relaxed_b.id] = relaxed_b

        job_a = Job(
            label="mu-site-a",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
            status=JobStatus.COMPLETED,
        )
        job_b = Job(
            label="mu-site-b",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
            status=JobStatus.COMPLETED,
        )
        doc.jobs[job_a.id] = job_a
        doc.jobs[job_b.id] = job_b
        run_a = CalculationRun(
            job_id=job_a.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        run_b = CalculationRun(
            job_id=job_b.id, status=JobStatus.COMPLETED, convergence_achieved=True
        )
        result_a = _Result(
            calculation_run_id=run_a.id,
            result_type=job_a.calc_type,
            data={"total_energy": -1.0},
            derived_structure_ids=[relaxed_a.id],
        )
        result_b = _Result(
            calculation_run_id=run_b.id,
            result_type=job_b.calc_type,
            data={"total_energy": -0.9},
            derived_structure_ids=[relaxed_b.id],
        )
        run_a.result_id = result_a.id
        run_b.result_id = result_b.id
        doc.runs[run_a.id] = run_a
        doc.runs[run_b.id] = run_b
        doc.results[result_a.id] = result_a
        doc.results[result_b.id] = result_b
        site_a = MuonSite(
            label="siteA", status="relaxed", relaxation_run_id=run_a.id, total_energy_eV=-1.0
        )
        site_b = MuonSite(
            label="siteB", status="relaxed", relaxation_run_id=run_b.id, total_energy_eV=-0.9
        )
        doc.sites[site_a.id] = site_a
        doc.sites[site_b.id] = site_b

        source_dir_a = (
            doc.project_root / "files" / WorkflowStage.MUON_RELAXATION.value / job_a.label
        )
        source_dir_a.mkdir(parents=True, exist_ok=True)
        (source_dir_a / f"{job_a.label}.cell").write_text(
            "\n".join(
                [
                    "%BLOCK LATTICE_CART",
                    "ang",
                    "8.0 0.0 0.0",
                    "0.0 8.0 0.0",
                    "0.0 0.0 8.0",
                    "%ENDBLOCK LATTICE_CART",
                    "%BLOCK POSITIONS_FRAC",
                    "Si 0.0 0.0 0.0",
                    "H:mu 0.125 0.125 0.125",
                    "%ENDBLOCK POSITIONS_FRAC",
                    "KPOINT_MP_GRID 2 2 2",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        def _resolve_dir(job: Job) -> Path | None:
            return job_output_directory(doc, job, quantum_seed_name=lambda _definition, _key: None)

        output_root = doc.project_root / "files" / WorkflowStage.ENERGY_BARRIERS.value
        controller = _neb_controller(
            service,
            doc,
            output_root,
            job_output_directory=_resolve_dir,
        )

        controller.generate_paths(str(site_a.id), str(site_b.id))
        candidate = controller.candidates()[0]
        jobs = controller.materialize([candidate.key])

        assert len(jobs) == 1
        output_dir = _resolve_dir(jobs[0])
        assert output_dir is not None
        cell_text = (output_dir / f"{output_dir.name}.cell").read_text(encoding="utf-8")
        # Must use supercell grid from reactant job's cell file, not the raw project default (4 4 4).
        assert "KPOINT_MP_GRID 2 2 2" in cell_text
        assert "KPOINT_MP_GRID 4 4 4" not in cell_text
