"""Tests for deterministic workflow job naming."""

from __future__ import annotations

import pytest

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import WorkflowStage
from mufinder.workflow.naming import (
    cluster_workflow_directory_fragment,
    job_name,
    labels_share_seed_name,
    normalized_seed_label,
    sanitize_remote_path_component,
    sanitize_remote_path_fragment,
)
from tests.support.jobs import make_job


def test_job_name_is_deterministic() -> None:
    assert job_name("convergence", "ecut_300") == job_name("convergence", "ecut_300")


def test_job_name_sanitizes_special_characters() -> None:
    assert job_name("conv test", "ecut 300/eV") == "conv_test_ecut_300_eV"


def test_job_name_rejects_empty_result() -> None:
    try:
        job_name("***", "///")
    except ValueError as exc:
        assert "at least one valid character" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid job name input")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" muon  site/1 ", "muon_site_1"), ("__x__", "x"), ("***", "workflow"), ("", "workflow")],
)
def test_sanitize_remote_path_component(value: str, expected: str) -> None:
    assert sanitize_remote_path_component(value) == expected


def test_sanitize_remote_path_fragment_keeps_separators_and_drops_empty_parts() -> None:
    assert (
        sanitize_remote_path_fragment(" /muon relaxation//positive muon/ ")
        == "muon_relaxation/positive_muon"
    )
    assert sanitize_remote_path_fragment(" / ") == "workflow"


def test_cluster_workflow_directory_fragment() -> None:
    positive = make_job(calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"])
    muonium = make_job(calc_type=MUON_RELAXATION_CALC_TYPES["muonium"])
    uep = make_job(workflow_stage=WorkflowStage.UEP, calc_type="castep_uep")
    pristine = make_job(workflow_stage=WorkflowStage.PRISTINE_RELAXATION, calc_type="castep_relax")

    assert cluster_workflow_directory_fragment([positive]) == "muon_relaxation/positivemuon"
    assert cluster_workflow_directory_fragment([muonium, muonium]) == "muon_relaxation/muonium"
    assert (
        cluster_workflow_directory_fragment([positive, muonium])
        == "muon_relaxation_mixed_charge_states"
    )
    assert cluster_workflow_directory_fragment([uep]) == "uep"
    assert cluster_workflow_directory_fragment([positive, uep]) == "mixed_workflows"
    assert cluster_workflow_directory_fragment([uep, pristine]) == "mixed_workflows"


@pytest.mark.parametrize(
    ("first", "second", "collides"),
    [
        ("Site_2", "Site 2", True),
        (" Site_2 ", "Site_2", True),
        ("Site_2", "Site/2", True),
        ("Site_2", "Site  2", True),
        ("Site_2", "_Site_2_", True),
        ("Site_2", "Site:2", True),
        ("***", "///", True),
        ("Site_2", "Site-2", False),
        ("Site_2", "Site.2", False),
        ("Site_2", "site_2", False),
        ("Site 1", "Site 2", False),
        ("", "***", False),
        ("   ", "   ", False),
    ],
)
def test_labels_share_seed_name_matches_job_name(first: str, second: str, collides: bool) -> None:
    assert labels_share_seed_name(first, second) is collides
    if first.strip() and second.strip():
        prefixes = ("positivemuon", "muonium", "pristine_relax", "uep")
        if normalized_seed_label(first) and normalized_seed_label(second):
            prefixes = ("", *prefixes)
        for prefix in prefixes:
            assert (job_name(prefix, first) == job_name(prefix, second)) is collides
        assert (normalized_seed_label(first) == normalized_seed_label(second)) is collides
