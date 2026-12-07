"""Tests for deterministic workflow job naming."""

from __future__ import annotations

import pytest

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import WorkflowStage
from mufinder.workflow.naming import (
    MAX_JOB_FOLDER_NAME_LENGTH,
    MAX_JOB_NAME_LENGTH,
    JobNameTooLongError,
    cluster_workflow_directory_fragment,
    compact_job_name,
    compact_suffixed_job_name,
    job_name,
    job_name_length_problem,
    labels_share_seed_name,
    normalized_seed_label,
    sanitize_remote_path_component,
    sanitize_remote_path_fragment,
    validate_job_folder_name,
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


def test_job_name_length_problem_enforces_limit_on_normalised_seed() -> None:
    prefix = "pristine_relax"
    max_suffix_len = MAX_JOB_NAME_LENGTH - len(prefix) - 1
    assert job_name_length_problem(prefix, "a" * max_suffix_len) is None

    problem = job_name_length_problem(prefix, "a" * (max_suffix_len + 1))
    assert problem is not None
    assert f"{MAX_JOB_NAME_LENGTH + 1} characters" in problem
    assert f"{MAX_JOB_NAME_LENGTH}-character limit" in problem

    # Collapsed punctuation does not count toward the normalised seed length.
    assert job_name_length_problem(prefix, "   " + "a" * max_suffix_len + "   ") is None


def test_validate_job_folder_name_checks_base_and_suffix_headroom_limits() -> None:
    validate_job_folder_name("a" * MAX_JOB_NAME_LENGTH)
    with pytest.raises(JobNameTooLongError, match=f"{MAX_JOB_NAME_LENGTH}-character limit"):
        validate_job_folder_name("a" * (MAX_JOB_NAME_LENGTH + 1))

    # A collision-suffixed folder name gets headroom up to MAX_JOB_FOLDER_NAME_LENGTH.
    validate_job_folder_name("a" * MAX_JOB_FOLDER_NAME_LENGTH, allow_suffix_headroom=True)
    with pytest.raises(JobNameTooLongError, match=f"{MAX_JOB_FOLDER_NAME_LENGTH}-character limit"):
        validate_job_folder_name("a" * (MAX_JOB_FOLDER_NAME_LENGTH + 1), allow_suffix_headroom=True)


def test_validate_job_folder_name_checks_utf8_byte_length() -> None:
    # 70 copies of "μ" is 70 characters but 140 UTF-8 bytes (> MAX_JOB_NAME_LENGTH).
    over_base = "μ" * 70
    assert len(over_base) <= MAX_JOB_NAME_LENGTH
    assert len(over_base.encode("utf-8")) > MAX_JOB_NAME_LENGTH
    with pytest.raises(JobNameTooLongError, match=f"{MAX_JOB_NAME_LENGTH}-character limit"):
        validate_job_folder_name(over_base)

    # 101 copies of "μ" is 202 UTF-8 bytes (> MAX_JOB_FOLDER_NAME_LENGTH).
    over_headroom = "μ" * 101
    assert len(over_headroom) <= MAX_JOB_FOLDER_NAME_LENGTH
    assert len(over_headroom.encode("utf-8")) > MAX_JOB_FOLDER_NAME_LENGTH
    with pytest.raises(JobNameTooLongError, match=f"{MAX_JOB_FOLDER_NAME_LENGTH}-character limit"):
        validate_job_folder_name(over_headroom, allow_suffix_headroom=True)


def test_compact_job_name_keeps_short_names_and_deterministically_compacts_overlong_ones() -> None:
    assert compact_job_name("barrier", "siteA_to_siteB_path1_neb") == job_name(
        "barrier", "siteA_to_siteB_path1_neb"
    )

    first = compact_job_name("barrier", f"{'r' * 65}_to_{'p' * 65}_path1_neb")
    second = compact_job_name("barrier", f"{'r' * 65}_to_{'p' * 65}_path2_neb")
    assert first == compact_job_name("barrier", f"{'r' * 65}_to_{'p' * 65}_path1_neb")
    assert len(first) <= MAX_JOB_NAME_LENGTH
    assert len(second) <= MAX_JOB_NAME_LENGTH
    assert first != second
    validate_job_folder_name(first)
    validate_job_folder_name(second)

    with pytest.raises(ValueError, match="at least 10"):
        compact_job_name("barrier", "siteA", max_length=9)


def test_compact_suffixed_job_name_preserves_short_seeds_and_bounds_overlong_ones() -> None:
    assert compact_suffixed_job_name("quantum_siteA", "phonon") == "quantum_siteA_phonon"
    assert compact_suffixed_job_name("quantum_siteA", "phonon_2") == "quantum_siteA_phonon_2"
    assert compact_suffixed_job_name("hyperfine_siteA", "2") == "hyperfine_siteA_2"

    # Exact 128-character suffixed seed stays unchanged.
    exact_base = "quantum_" + "s" * (MAX_JOB_NAME_LENGTH - len("quantum_") - len("_phonon"))
    assert compact_suffixed_job_name(exact_base, "phonon") == f"{exact_base}_phonon"

    # Two overlong seeds sharing the first 120 chars keep distinct bounded suffixed seeds.
    shared = "quantum_" + "s" * 112
    first = compact_suffixed_job_name(f"{shared}_alpha", "phonon")
    second = compact_suffixed_job_name(f"{shared}_beta", "phonon")
    third = compact_suffixed_job_name(f"{shared}_alpha", "phonon_2")
    for candidate, suffix in ((first, "_phonon"), (second, "_phonon"), (third, "_phonon_2")):
        assert len(candidate) <= MAX_JOB_NAME_LENGTH
        assert candidate.endswith(suffix)
        validate_job_folder_name(candidate)
    assert len({first, second, third}) == 3
    assert first == compact_suffixed_job_name(f"{shared}_alpha", "phonon")

    # Falls back to compact_job_name when suffix alone would leave no room for a head.
    fallback = compact_suffixed_job_name("quantum_" + "s" * 20, "very_long_suffix", max_length=12)
    assert len(fallback) <= 12

    with pytest.raises(ValueError, match="at least 10"):
        compact_suffixed_job_name("quantum_siteA", "phonon", max_length=9)


def test_compact_suffixed_job_name_preserves_base_leading_underscore_and_utf8_byte_budget() -> None:
    import ntpath

    assert compact_suffixed_job_name("_CON.abc", "phonon") == "_CON.abc_phonon"
    assert not ntpath.isreserved(compact_suffixed_job_name("_CON.abc", "phonon"))

    guarded_long = "_CON." + "a" * 123
    compacted = compact_suffixed_job_name(guarded_long, "2")
    assert compacted.startswith("_CON.")
    assert compacted.endswith("_2")
    assert len(compacted) <= MAX_JOB_NAME_LENGTH
    assert len(compacted.encode("utf-8")) <= MAX_JOB_NAME_LENGTH
    validate_job_folder_name(compacted)
    assert not ntpath.isreserved(compacted)

    # Multi-byte UTF-8 bases are truncated within the UTF-8 byte ceiling too.
    multibyte = compact_suffixed_job_name("μ" * 70, "2")
    assert multibyte.endswith("_2")
    assert len(multibyte) <= MAX_JOB_NAME_LENGTH
    assert len(multibyte.encode("utf-8")) <= MAX_JOB_NAME_LENGTH
    validate_job_folder_name(multibyte)
