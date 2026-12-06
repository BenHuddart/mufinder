"""Tests for the structures a UEP workflow can run on and the page's selection."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Structure
from mufinder.services.project_service import ProjectService
from mufinder.services.uep_sources import (
    normalize_uep_source_selection,
    select_uep_source_structure,
    selected_uep_source_structure,
    store_uep_form_state,
    uep_definition_for_structure,
    uep_source_structures,
)

from tests.support.controllers import muon_host_document
from tests.support.structures import attach_pristine_relaxation_result as _record_relaxation_result


def _relaxed(host: Structure, label: str, *, parent=None, origin="pristine_relaxation"):
    return Structure(
        label=label,
        lattice_vectors=host.lattice_vectors,
        species=host.species,
        fractional_positions=host.fractional_positions,
        origin=origin,
        parent_structure_id=host.id if parent is None else parent,
    )


def test_source_structures_are_the_host_then_its_relaxations_by_label(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    beta = _relaxed(host, "beta")
    alpha = _relaxed(host, "Alpha")
    other_host = _relaxed(host, "other host", parent=uuid4())
    supercell = _relaxed(host, "supercell", origin="supercell")
    for structure in (beta, alpha, other_host, supercell):
        service.add_structure(document, structure)
        _record_relaxation_result(document, structure)

    assert uep_source_structures(document) == [host, alpha, beta]


def test_source_structures_need_an_active_host(tmp_path: Path) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    document.project.host_structure_id = None

    assert uep_source_structures(document) == []
    assert selected_uep_source_structure(document) is None


def test_selection_defaults_to_the_host_and_keeps_a_saved_choice(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed(host, "relaxed")
    service.add_structure(document, relaxed)
    _record_relaxation_result(document, relaxed)

    assert selected_uep_source_structure(document) is host

    document.ui_state["uep_form"] = {"name_prefix": "uep"}
    select_uep_source_structure(document, str(relaxed.id))
    assert document.ui_state["uep_form"] == {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed.id),
    }
    assert selected_uep_source_structure(document) is relaxed

    select_uep_source_structure(document, "")
    assert document.ui_state["uep_form"] == {"name_prefix": "uep"}
    assert selected_uep_source_structure(document) is host


def test_selection_falls_back_when_the_saved_id_is_unusable(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    for saved in ("not-a-uuid", str(uuid4()), 7):
        document.ui_state["uep_form"] = {"selected_source_structure_id": saved}
        assert selected_uep_source_structure(document) is host
    document.ui_state["uep_form"] = "not a form"
    assert selected_uep_source_structure(document) is host


def test_storing_the_form_keeps_a_choice_the_picker_cannot_show(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed(host, "relaxed")
    service.add_structure(document, relaxed)
    _record_relaxation_result(document, relaxed)
    select_uep_source_structure(document, str(relaxed.id))

    # An empty picker, or one still listing another project's structures.
    for reported in (None, str(uuid4())):
        store_uep_form_state(
            document, {"name_prefix": "next", "selected_source_structure_id": reported}
        )
        assert document.ui_state["uep_form"] == {
            "name_prefix": "next",
            "selected_source_structure_id": str(relaxed.id),
        }
        assert selected_uep_source_structure(document) is relaxed

    # A structure the picker offers is the page's choice.
    state = {"name_prefix": "next", "selected_source_structure_id": str(host.id)}
    store_uep_form_state(document, state)
    assert document.ui_state["uep_form"] == state
    assert selected_uep_source_structure(document) is host


def test_storing_the_form_never_stores_a_structure_the_page_does_not_offer(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    other_hosts_relaxation = _relaxed(host, "other host's", parent=uuid4())
    service.add_structure(document, other_hosts_relaxation)

    # Nothing stored, or a stored choice that is no longer offered: no choice is stored.
    for previous in (
        {},
        "not a form",
        {"selected_source_structure_id": str(other_hosts_relaxation.id)},
    ):
        for reported in (None, str(uuid4()), str(other_hosts_relaxation.id)):
            document.ui_state["uep_form"] = previous
            store_uep_form_state(
                document, {"name_prefix": "uep", "selected_source_structure_id": reported}
            )
            assert document.ui_state["uep_form"] == {
                "name_prefix": "uep",
                "selected_source_structure_id": None,
            }
            assert selected_uep_source_structure(document) is host

    # A form without the key gains none.
    document.ui_state["uep_form"] = {}
    store_uep_form_state(document, {"name_prefix": "uep"})
    assert document.ui_state["uep_form"] == {"name_prefix": "uep"}


def test_a_stored_structure_of_another_host_is_not_the_selection(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed(host, "relaxed")
    service.add_structure(document, relaxed)
    _record_relaxation_result(document, relaxed)
    select_uep_source_structure(document, str(relaxed.id))
    assert selected_uep_source_structure(document) is relaxed

    new_host = _relaxed(host, "new host", origin="imported")
    service.add_structure(document, new_host)
    document.project.host_structure_id = new_host.id

    assert selected_uep_source_structure(document) is new_host


def test_uep_definition_for_structure_resolves_each_source_independently(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed_a = _relaxed(host, "relaxed_a")
    relaxed_b = _relaxed(host, "relaxed_b")
    service.add_structure(document, relaxed_a)
    service.add_structure(document, relaxed_b)
    root = document.project_root / "files" / "uep"

    assert uep_definition_for_structure(document, host.id) is None

    host_old = service.register_uep_definition(
        document, input_structure_id=host.id, parameters={"rows": []}, output_directory=root
    )
    host_new = service.register_uep_definition(
        document, input_structure_id=host.id, parameters={"rows": []}, output_directory=root
    )
    relaxed_def = service.register_uep_definition(
        document, input_structure_id=relaxed_a.id, parameters={"rows": []}, output_directory=root
    )

    # Active key pointing at relaxed_a never leaks onto host or relaxed_b.
    document.ui_state["active_uep_definition_id"] = str(relaxed_def.id)
    assert (
        uep_definition_for_structure(document, host.id, active_key="active_uep_definition_id")
        is host_new
    )
    assert (
        uep_definition_for_structure(document, relaxed_a.id, active_key="active_uep_definition_id")
        is relaxed_def
    )
    assert (
        uep_definition_for_structure(document, relaxed_b.id, active_key="active_uep_definition_id")
        is None
    )

    # Active key pointing at a definition of the requested structure still wins for it.
    document.ui_state["active_uep_definition_id"] = str(host_old.id)
    assert (
        uep_definition_for_structure(document, host.id, active_key="active_uep_definition_id")
        is host_old
    )
    assert (
        uep_definition_for_structure(document, relaxed_a.id, active_key="active_uep_definition_id")
        is relaxed_def
    )


def test_source_structures_exclude_incomplete_failed_non_converged_and_unbacked_relaxations(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    converged = _relaxed(host, "Converged")
    unknown_conv = _relaxed(host, "Legacy completed")
    non_converged = _relaxed(host, "Unconverged")
    failed = _relaxed(host, "Failed")
    active = _relaxed(host, "Active")
    unbacked = _relaxed(host, "Unbacked")
    for structure in (converged, unknown_conv, non_converged, failed, active, unbacked):
        service.add_structure(document, structure)

    _record_relaxation_result(
        document, converged, status=JobStatus.COMPLETED, convergence_achieved=True
    )
    _record_relaxation_result(
        document, unknown_conv, status=JobStatus.COMPLETED, convergence_achieved=None
    )
    _record_relaxation_result(
        document, non_converged, status=JobStatus.COMPLETED, convergence_achieved=False
    )
    _record_relaxation_result(document, failed, status=JobStatus.ENDED, convergence_achieved=False)
    _record_relaxation_result(document, active, status=JobStatus.ACTIVE, convergence_achieved=None)

    assert uep_source_structures(document) == [host, converged, unknown_conv]


def test_promoted_relaxed_host_offers_itself_and_its_own_relaxations_only(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed_1 = _relaxed(host, "Relaxed — relax_1")
    sibling = _relaxed(host, "Relaxed — relax_2")
    child_of_relaxed = _relaxed(host, "Relaxed — child", parent=relaxed_1.id)
    for structure in (relaxed_1, sibling, child_of_relaxed):
        service.add_structure(document, structure)
        _record_relaxation_result(document, structure)

    document.project.host_structure_id = relaxed_1.id

    assert uep_source_structures(document) == [relaxed_1, child_of_relaxed]

    # Without any relaxation derived directly from relaxed_1, only relaxed_1 itself is offered.
    document.structures.pop(child_of_relaxed.id)
    assert uep_source_structures(document) == [relaxed_1]


def test_normalize_uep_source_selection_clears_stale_choice_and_keeps_offered(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    relaxed = _relaxed(host, "Relaxed")
    service.add_structure(document, relaxed)
    _record_relaxation_result(document, relaxed)

    # Absent uep_form stays absent.
    assert normalize_uep_source_selection(document) is host
    assert "uep_form" not in document.ui_state

    # Valid offered selection stays untouched.
    document.ui_state["uep_form"] = {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed.id),
    }
    assert normalize_uep_source_selection(document) is relaxed
    assert document.ui_state["uep_form"] == {
        "name_prefix": "uep",
        "selected_source_structure_id": str(relaxed.id),
    }

    # Switching active host makes the former host's relaxation unoffered and clears the stale id.
    new_host = _relaxed(host, "New host", origin="imported")
    service.add_structure(document, new_host)
    document.project.host_structure_id = new_host.id

    assert normalize_uep_source_selection(document) is new_host
    assert document.ui_state["uep_form"] == {"name_prefix": "uep"}
    assert selected_uep_source_structure(document) is new_host

    # Non-string, invalid UUID, and unknown UUID are also cleared; None is left untouched.
    for bad in ("not-a-uuid", str(uuid4()), 7, ""):
        document.ui_state["uep_form"] = {
            "name_prefix": "uep",
            "selected_source_structure_id": bad,
        }
        assert normalize_uep_source_selection(document) is new_host
        assert document.ui_state["uep_form"] == {"name_prefix": "uep"}

    document.ui_state["uep_form"] = {"name_prefix": "uep", "selected_source_structure_id": None}
    assert normalize_uep_source_selection(document) is new_host
    assert document.ui_state["uep_form"] == {
        "name_prefix": "uep",
        "selected_source_structure_id": None,
    }

    # Malformed non-dict uep_form does not raise; no active host clears stale id and returns None.
    document.ui_state["uep_form"] = "not a form"
    assert normalize_uep_source_selection(document) is new_host
    document.ui_state["uep_form"] = {"selected_source_structure_id": str(new_host.id)}
    document.project.host_structure_id = None
    assert normalize_uep_source_selection(document) is None
    assert document.ui_state["uep_form"] == {}


def test_selection_and_normalization_skip_result_scans_for_unset_or_host_id(
    tmp_path: Path, monkeypatch
) -> None:
    from mufinder.services import uep_sources as uep_sources_module

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    def _forbid_scan(*_args, **_kwargs):
        raise AssertionError("unexpected scan of document.results")

    monkeypatch.setattr(uep_sources_module, "completed_relaxation_results", _forbid_scan)
    monkeypatch.setattr(uep_sources_module, "has_completed_relaxation_result", _forbid_scan)

    for form in (
        None,
        {},
        {"selected_source_structure_id": None},
        {"selected_source_structure_id": str(host.id)},
    ):
        if form is None:
            document.ui_state.pop("uep_form", None)
        else:
            document.ui_state["uep_form"] = dict(form)
        assert selected_uep_source_structure(document) is host
        assert normalize_uep_source_selection(document) is host
