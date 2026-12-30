"""Tests for resolving a job's directory, seed name and output files."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pytest

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Project, Result
from mufinder.services.job_paths import (
    JobInputOwners,
    conflicting_relaxation_outputs,
    definition_output_directory,
    folder_seed_owners,
    free_job_seed,
    job_directory_foreign,
    job_directory_link,
    job_directory_label,
    job_directory_link_refusal,
    job_directory_misplaced,
    job_directory_on_disk,
    job_directory_refusal,
    job_output_directory,
    job_output_files,
    job_seed_name,
    remote_directory_seed_name,
    resolved_path,
)
from mufinder.services.project_service import ProjectDocument
from mufinder.workflow.naming import job_name
from tests.support.jobs import empty_project_document, make_job


def _no_quantum_seed(_definition: CalculationDefinition, key: str) -> str:
    raise AssertionError(f"unexpected quantum lookup for {key}")


@pytest.fixture
def document(tmp_path: Path) -> ProjectDocument:
    return empty_project_document(tmp_path)


def _add_definition(document: ProjectDocument, **fields) -> CalculationDefinition:
    definition = CalculationDefinition(**fields)
    document.calculations[definition.id] = definition
    return definition


def test_only_latest_attempts_claim_shared_relaxation_outputs(
    document: ProjectDocument, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.services import job_paths as job_paths_module
    from mufinder.services.job_results import latest_runs_by_job

    calc_type = MUON_RELAXATION_CALC_TYPES["positive_muon"]
    first = make_job("first", calc_type=calc_type)
    second = make_job("second", calc_type=calc_type, created_at=first.created_at)
    for job in (first, second):
        document.jobs[job.id] = job
        result = Result(output_files=["shared.castep"])
        document.results[result.id] = result
        run = CalculationRun(job_id=job.id, result_id=result.id)
        document.runs[run.id] = run

    assert list(conflicting_relaxation_outputs(document).values()) == [{first.id, second.id}]

    precomputed = latest_runs_by_job(document)
    with monkeypatch.context() as mp:
        mp.setattr(
            job_paths_module,
            "latest_runs_by_job",
            lambda _doc: pytest.fail("should reuse provided latest_runs"),
        )
        assert list(conflicting_relaxation_outputs(document, latest_runs=precomputed).values()) == [
            {first.id, second.id}
        ]
        assert conflicting_relaxation_outputs(document, latest_runs={}) == {}

    retry = CalculationRun(job_id=second.id, run_index=2)
    document.runs[retry.id] = retry
    assert conflicting_relaxation_outputs(document) == {}


@pytest.mark.skipif(os.name == "nt", reason="Windows output claims on POSIX")
@pytest.mark.parametrize("difference", ["seed", "charge", "literal", "ambiguous", "link", "remote"])
def test_unproven_windows_output_claim_cannot_displace_a_native_job(
    document: ProjectDocument, difference: str
) -> None:
    folder = "files/muon_relaxation"
    relative = f"{folder}/positivemuon/s1/s1.castep"
    raw = relative.replace("/", "\\")
    path = document.project_root / relative
    path.parent.mkdir(parents=True)
    if difference == "literal":
        (document.project_root / raw).touch()
    if difference == "ambiguous":
        (document.project_root / folder.replace("/", "\\")).mkdir()
    if difference == "link":
        path.symlink_to(document.project_root / "missing")
    for windows in (True, False):
        charge = "muonium" if windows and difference == "charge" else "positive_muon"
        job = make_job(
            "a",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_CALC_TYPES[charge],
        )
        if windows and difference == "remote":
            job.remote_directory = "/remote/other"
        document.jobs[job.id] = job
        result = Result(output_files=[raw if windows else relative])
        document.results[result.id] = result
        run = CalculationRun(job_id=job.id, result_id=result.id)
        document.runs[run.id] = run
        _add_definition(
            document,
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            parameters={
                "output_directory": folder.replace("/", "\\") if windows else folder,
                "job_ids_by_label": {"a": str(job.id)},
                "job_seed_names_by_label": {
                    "a": "other" if windows and difference == "seed" else "s1"
                },
            },
        )
    assert conflicting_relaxation_outputs(document) == {}


def test_definition_output_directory_resolves_relative_paths(
    document: ProjectDocument, tmp_path: Path
) -> None:
    relative = CalculationDefinition(parameters={"output_directory": "files/uep"})
    absolute = CalculationDefinition(parameters={"output_directory": str(tmp_path / "elsewhere")})
    blank = CalculationDefinition(parameters={"output_directory": "  "})

    assert (
        definition_output_directory(document, relative) == document.project_root / "files" / "uep"
    )
    assert definition_output_directory(document, absolute) == tmp_path / "elsewhere"
    assert definition_output_directory(document, blank) is None
    assert definition_output_directory(None, relative) is None


@pytest.mark.parametrize("raw", [r"C:relative", r"\rooted", "../outside", r"files\..\out"])
def test_unusable_mapped_output_cannot_fall_back(document: ProjectDocument, raw: str) -> None:
    job = make_job("a")
    (document.project_root / "files" / job.label).mkdir(parents=True)
    _add_definition(document, parameters={"job_labels": [job.label], "output_directory": "files"})
    definition = _add_definition(
        document, parameters={"job_ids_by_label": {"a": str(job.id)}, "output_directory": raw}
    )
    assert definition_output_directory(document, definition) is None
    assert job_output_directory(document, job, quantum_seed_name=_no_quantum_seed) is None


@pytest.mark.skipif(os.name == "nt", reason="Windows separators are unambiguous on Windows")
@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_output_protects_both_roots_and_same_row_jobs(
    document: ProjectDocument, reverse: bool
) -> None:
    legacy, canonical = make_job("a"), make_job("a")
    raw = r"files\uep"
    nested = document.project_root / "files/uep"
    literal = document.project_root / raw
    entries = [(legacy, raw), (canonical, "files/uep")]
    for job, value in reversed(entries) if reverse else entries:
        _add_definition(
            document,
            parameters={"output_directory": value, "job_ids_by_label": {"a": str(job.id)}},
        )

    def lookup(job: Job) -> Path | None:
        return job_output_directory(document, job, quantum_seed_name=_no_quantum_seed)

    for job in (legacy, canonical):
        assert lookup(job) is None
    nested.mkdir(parents=True)
    assert lookup(legacy) == nested / "a"
    literal.mkdir()
    (nested / "a").mkdir()
    assert folder_seed_owners([legacy, canonical], lookup, lambda job: job.label) == {}
    assert lookup(make_job("a", workflow_stage=WorkflowStage.UEP)) is None


@pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")
def test_windows_drive_and_unc_are_native_but_posix_literals_are_not(
    document: ProjectDocument,
) -> None:
    for raw in (r"C:\work", r"\\host\share\uep"):
        definition = _add_definition(document, parameters={"output_directory": raw})
        assert definition_output_directory(document, definition) == Path(raw)
    for raw in (r"./files\uep", "/home/user/uep"):
        definition = _add_definition(document, parameters={"output_directory": raw})
        assert definition_output_directory(document, definition) is None


@pytest.mark.skipif(os.name == "nt", reason="Foreign Windows paths on POSIX")
def test_foreign_and_linked_outputs_are_not_rebased(document: ProjectDocument) -> None:
    root = document.project_root
    for raw in (r"C:\work", r"\\host\share\uep", "//host/share/uep"):
        (root / raw.lstrip("/")).mkdir(parents=True)
        definition = _add_definition(document, parameters={"output_directory": raw})
        assert definition_output_directory(document, definition) is None
    (root / r"files\uep").mkdir()
    (root / "files").symlink_to(root.parent, target_is_directory=True)
    definition = _add_definition(document, parameters={"output_directory": r"files\uep"})
    assert definition_output_directory(document, definition) is None


def test_cutoff_and_label_mappings_resolve_to_label_directories(document: ProjectDocument) -> None:
    cutoff_job = make_job("cutoff_300")
    label_job = make_job("relax_a", workflow_stage=WorkflowStage.PRISTINE_RELAXATION)
    _add_definition(
        document,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        parameters={
            "output_directory": "files/cutoff",
            "job_ids_by_cutoff": {"300": str(cutoff_job.id)},
        },
    )
    _add_definition(
        document,
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "output_directory": "files/relax",
            "job_ids_by_label": {"a": str(label_job.id)},
        },
    )

    root = document.project_root
    assert job_output_directory(document, cutoff_job, quantum_seed_name=_no_quantum_seed) == (
        root / "files" / "cutoff" / "cutoff_300"
    )
    assert job_output_directory(document, label_job, quantum_seed_name=_no_quantum_seed) == (
        root / "files" / "relax" / "relax_a"
    )


def test_kpoint_grid_mapping_resolves_before_directory_exists_and_under_custom_output_directory(
    document: ProjectDocument, tmp_path: Path
) -> None:
    relative_job = make_job("kpoint_2x2x2", workflow_stage=WorkflowStage.CONVERGENCE_KPOINT)
    custom_job = make_job("kpoint_4x4x4", workflow_stage=WorkflowStage.CONVERGENCE_KPOINT)
    custom_dir = tmp_path / "custom_kpoint_runs"
    _add_definition(
        document,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        parameters={
            "output_directory": "files/custom_kpoint",
            "job_ids_by_grid": {"2x2x2": str(relative_job.id)},
        },
    )
    _add_definition(
        document,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
        parameters={
            "output_directory": str(custom_dir),
            "job_ids_by_grid": {"4x4x4": str(custom_job.id)},
        },
    )

    relative_target = document.project_root / "files" / "custom_kpoint" / "kpoint_2x2x2"
    custom_target = custom_dir / "kpoint_4x4x4"
    assert not relative_target.exists()
    assert not custom_target.exists()

    assert (
        job_output_directory(document, relative_job, quantum_seed_name=_no_quantum_seed)
        == relative_target
    )
    assert (
        job_output_directory(document, custom_job, quantum_seed_name=_no_quantum_seed)
        == custom_target
    )


def test_muon_relaxation_job_uses_charge_state_subdirectory_and_seed(
    document: ProjectDocument,
) -> None:
    stored_seed = make_job("site_1", calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"])
    remote_seed = make_job(
        "site_2",
        calc_type=MUON_RELAXATION_CALC_TYPES["muonium"],
        remote_directory="/scratch/run/muonium_site_2_x/",
    )
    plain = make_job("site_3", calc_type=MUON_RELAXATION_CALC_TYPES["muonium"])
    _add_definition(
        document,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        parameters={
            "output_directory": "files/muon",
            "job_ids_by_label": {
                "s1": str(stored_seed.id),
                "s2": str(remote_seed.id),
                "s3": str(plain.id),
            },
            "job_seed_names_by_label": {"s1": " positivemuon_site_1_seed "},
        },
    )
    base = document.project_root / "files" / "muon"

    assert job_output_directory(document, stored_seed, quantum_seed_name=_no_quantum_seed) == (
        base / "positivemuon" / "positivemuon_site_1_seed"
    )
    assert job_output_directory(document, remote_seed, quantum_seed_name=_no_quantum_seed) == (
        base / "muonium" / "muonium_site_2_x"
    )
    assert (
        job_output_directory(document, plain, quantum_seed_name=_no_quantum_seed)
        == base / "muonium" / "site_3"
    )

    inferred = base / "muonium" / job_name("muonium", "site_3")
    inferred.mkdir(parents=True)
    assert job_output_directory(document, plain, quantum_seed_name=_no_quantum_seed) == inferred


def test_quantum_job_seed_comes_from_the_callback(document: ProjectDocument) -> None:
    job = make_job("phonon", workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS)
    definition = _add_definition(
        document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        parameters={
            "output_directory": "files/quantum",
            "phonon_job_ids_by_label": {"key_1": str(job.id)},
        },
    )
    calls: list[tuple[CalculationDefinition, str]] = []

    def seed(owner: CalculationDefinition, key: str) -> str:
        calls.append((owner, key))
        return "quantum_seed"

    assert job_output_directory(document, job, quantum_seed_name=seed) == (
        document.project_root / "files" / "quantum" / "quantum_seed"
    )
    assert calls == [(definition, "key_1")]


def test_legacy_quantum_singlepoint_keeps_its_own_recorded_seed(document: ProjectDocument) -> None:
    """A row given a fresh phonon seed records the seed its legacy singlepoint ran under."""

    singlepoint = make_job("singlepoint", workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS)
    phonon = make_job("phonon", workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS)
    _add_definition(
        document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        parameters={
            "output_directory": "files/quantum",
            "singlepoint_job_ids_by_label": {"key_1": str(singlepoint.id)},
            "phonon_job_ids_by_label": {"key_1": str(phonon.id)},
            "singlepoint_seed_names_by_label": {"key_1": "quantum_site"},
        },
    )
    base = document.project_root / "files" / "quantum"

    def seed(_owner: CalculationDefinition, _key: str) -> str:
        return "quantum_site_phonon"

    assert (
        job_output_directory(document, singlepoint, quantum_seed_name=seed) == base / "quantum_site"
    )
    assert (
        job_output_directory(document, phonon, quantum_seed_name=seed)
        == base / "quantum_site_phonon"
    )


def test_legacy_quantum_singlepoint_without_a_recorded_seed_shares_the_rows_seed(
    document: ProjectDocument,
) -> None:
    singlepoint = make_job("singlepoint", workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS)
    _add_definition(
        document,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        parameters={
            "output_directory": "files/quantum",
            "singlepoint_job_ids_by_label": {"key_1": str(singlepoint.id)},
            "singlepoint_seed_names_by_label": {"other": "quantum_other", "key_1": "  "},
        },
    )

    assert job_output_directory(
        document, singlepoint, quantum_seed_name=lambda _owner, _key: "quantum_site"
    ) == (document.project_root / "files" / "quantum" / "quantum_site")


def test_job_labels_and_fallbacks_require_an_existing_directory(document: ProjectDocument) -> None:
    listed = make_job("listed", workflow_stage=WorkflowStage.UEP)
    _add_definition(
        document,
        workflow_stage=WorkflowStage.UEP,
        parameters={"output_directory": "files/uep", "job_labels": ["listed"]},
    )
    orphan = make_job("orphan", workflow_stage=WorkflowStage.UEP)

    assert job_output_directory(document, listed, quantum_seed_name=_no_quantum_seed) is None
    assert job_output_directory(document, orphan, quantum_seed_name=_no_quantum_seed) is None

    listed_dir = document.project_root / "files" / "uep" / "listed"
    listed_dir.mkdir(parents=True)
    fallback = document.project_root / "files" / "orphan"
    fallback.mkdir(parents=True)

    assert job_output_directory(document, listed, quantum_seed_name=_no_quantum_seed) == listed_dir
    assert job_output_directory(document, orphan, quantum_seed_name=_no_quantum_seed) == fallback
    assert job_output_directory(None, orphan, quantum_seed_name=_no_quantum_seed) is None


@pytest.mark.parametrize(
    "locations",
    [
        ("muon_relaxation",),
        ("convergence_cutoff",),
        ("",),
        ("muon_relaxation", "convergence_cutoff", ""),
        ("convergence_cutoff", ""),
    ],
)
def test_unmapped_job_prefers_stage_then_legacy_cutoff_then_flat_directory(
    document: ProjectDocument, locations: tuple[str, ...]
) -> None:
    job = make_job(
        "job_path", workflow_stage=WorkflowStage.MUON_RELAXATION, calc_type="castep_geom_opt"
    )
    document.jobs[job.id] = job
    files = document.project_root / "files"
    for location in locations:
        (files / location / job.label).mkdir(parents=True)
    assert (
        job_output_directory(document, job, quantum_seed_name=_no_quantum_seed)
        == files / locations[0] / job.label
    )


def test_job_seed_name_prefers_remote_directory_then_output_directory() -> None:
    remote = make_job("label", remote_directory="/scratch/run/seed_remote")
    local = make_job("label")
    calls: list[str] = []

    def resolve(job) -> Path | None:
        calls.append(job.label)
        return Path("/project/files/seed_local")

    assert job_seed_name(remote, resolve) == "seed_remote"
    assert calls == []
    assert job_seed_name(local, resolve) == "seed_local"
    assert job_seed_name(local, lambda _job: None) == "label"
    assert remote_directory_seed_name(make_job("x", remote_directory="/")) == ""
    assert remote_directory_seed_name(make_job("x", remote_directory="  ")) == ""


def test_job_output_files_lists_present_files_in_order(tmp_path: Path) -> None:
    root = tmp_path / "project"
    output_dir = root / "files" / "job"
    output_dir.mkdir(parents=True)
    for name in ("seed.castep", "seed.cell", "seed_farm001.ts", "seed.magres", "other.castep"):
        (output_dir / name).write_text("")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "seed.param").write_text("")

    assert job_output_files(root, output_dir, "seed") == [
        str(Path("files") / "job" / "seed.cell"),
        str(Path("files") / "job" / "seed.castep"),
        str(Path("files") / "job" / "seed_farm001.ts"),
        str(Path("files") / "job" / "seed.magres"),
    ]
    assert job_output_files(root, outside, "seed") == [str(outside / "seed.param")]
    assert job_output_files(root, None, "seed") == []


def test_job_output_files_preserves_standard_suffix_order_and_reexports(tmp_path: Path) -> None:
    from mufinder.domain.workflows import (
        QUANTUM_SINGLEPOINT_JOB_MAPPING as DOMAIN_SINGLEPOINT_MAPPING,
        STANDARD_JOB_OUTPUT_SUFFIXES,
    )
    from mufinder.services.job_paths import QUANTUM_SINGLEPOINT_JOB_MAPPING

    assert QUANTUM_SINGLEPOINT_JOB_MAPPING == DOMAIN_SINGLEPOINT_MAPPING

    root = tmp_path / "project"
    output_dir = root / "files" / "job"
    output_dir.mkdir(parents=True)
    for suffix in STANDARD_JOB_OUTPUT_SUFFIXES:
        (output_dir / f"seed{suffix}").write_text("")
    assert job_output_files(root, output_dir, "seed") == [
        str(Path("files") / "job" / f"seed{suffix}") for suffix in STANDARD_JOB_OUTPUT_SUFFIXES
    ]


@pytest.mark.parametrize("on_disk", [False, True], ids=["missing", "distinct-folders"])
def test_a_seed_with_stray_spaces_names_the_folder_written_with_them(
    tmp_path: Path, request: pytest.FixtureRequest, on_disk: bool
) -> None:
    """Only when that folder exists; otherwise it is trimmed as it always was."""

    job = Job(
        label="site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    project = Project(name="T")
    document = ProjectDocument(project_root=tmp_path, project=project)
    document.jobs[job.id] = job
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="muon_relaxation",
        parameters={
            "output_directory": "files/muon",
            "job_ids_by_label": {"positivemuon:site": str(job.id)},
            "job_seed_names_by_label": {"positivemuon:site": "seed "},
        },
    )
    document.calculations[definition.id] = definition
    charge = tmp_path / "files" / "muon" / "positivemuon"

    resolve = lambda: job_output_directory(document, job, quantum_seed_name=_no_quantum_seed)  # noqa: E731
    if not on_disk:
        assert resolve() == charge / "seed"
        return

    request.getfixturevalue("distinct_trailing_space_folders")
    (charge / "seed ").mkdir(parents=True)
    (charge / "seed").mkdir()

    assert resolve() == charge / "seed "


def test_a_seed_named_like_a_charge_folder_is_still_its_own_folder(tmp_path: Path) -> None:
    from mufinder.services.job_paths import job_directory_refusal

    job = Job(
        label="site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    charge = tmp_path / "files" / "muon_relaxation" / "positivemuon"
    (charge / "muonium").mkdir(parents=True)

    assert job_directory_refusal(tmp_path, job, charge / "muonium") is None
    assert job_directory_refusal(tmp_path, job, charge) is not None
    assert job_directory_refusal(tmp_path, job, charge.parent) is not None
    assert job_directory_refusal(tmp_path, job, charge / "..") is not None


def test_a_folder_outside_the_projects_job_tree_is_refused(tmp_path: Path) -> None:
    from mufinder.services.job_paths import job_directory_refusal

    job = Job(
        label="site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    project = tmp_path / "project"
    (project / "files" / "muon_relaxation" / "positivemuon" / "site").mkdir(parents=True)
    outside = tmp_path / "elsewhere" / "positivemuon" / "site"
    outside.mkdir(parents=True)
    sibling = project / "notes" / "positivemuon" / "site"
    sibling.mkdir(parents=True)

    charge = project / "files" / "muon_relaxation" / "positivemuon"
    assert job_directory_refusal(project, job, charge / "site") is None
    assert "outside" in job_directory_refusal(project, job, outside)
    assert "outside" in job_directory_refusal(project, job, sibling)
    assert job_directory_refusal(project, None, outside) is not None


@pytest.mark.usefixtures("folder_symlinks")
def test_a_link_is_refused_wherever_it_points(tmp_path: Path) -> None:
    from mufinder.services.job_paths import job_directory_refusal

    job = Job(
        label="site",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    charge = tmp_path / "files" / "muon_relaxation" / "positivemuon"
    (charge / "real").mkdir(parents=True)
    (charge / "link").symlink_to(charge / "real", target_is_directory=True)

    assert "link" in job_directory_refusal(tmp_path, job, charge / "link")


class TestLinksBelowFiles:
    def _charge(self, tmp_path: Path) -> tuple[Path, Path]:
        root = tmp_path / "project"
        charge = root / "files" / "muon_relaxation" / "positivemuon"
        charge.mkdir(parents=True)
        return root, charge

    def test_a_real_path_has_no_link(self, tmp_path: Path) -> None:
        root, charge = self._charge(tmp_path)
        (charge / "job").mkdir()

        assert job_directory_on_disk(root, charge / "never_written") is False
        assert job_directory_link(root, charge / "job") is None
        assert job_directory_refusal(root, None, charge / "job") is None

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_link_in_a_parent_that_stays_inside_the_project_is_found(
        self, tmp_path: Path
    ) -> None:
        root, charge = self._charge(tmp_path)
        (charge / "real" / "job").mkdir(parents=True)
        (charge / "alias").symlink_to(charge / "real", target_is_directory=True)

        assert job_directory_link(root, charge / "alias" / "job") == charge / "alias"
        reason = job_directory_refusal(root, None, charge / "alias" / "job")
        assert reason is not None and "link" in reason

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_link_above_the_files_folder_does_not_count(self, tmp_path: Path) -> None:
        real, _charge = self._charge(tmp_path)
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        directory = alias / "files" / "muon_relaxation" / "positivemuon" / "job"
        directory.mkdir()

        assert job_directory_link(alias, directory) is None
        assert job_directory_refusal(alias, None, directory) is None

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_path_spelled_from_outside_that_lands_inside_came_through_a_link(
        self, tmp_path: Path
    ) -> None:
        root, charge = self._charge(tmp_path)
        (charge / "job").mkdir()
        outside = tmp_path / "outside"
        outside.symlink_to(charge, target_is_directory=True)

        assert job_directory_link(root, outside / "job") == outside

    def test_a_name_leading_out_is_refused_but_is_no_link_refusal(self, tmp_path: Path) -> None:
        root, charge = self._charge(tmp_path)

        assert job_directory_link_refusal(root, charge / "..") is None
        assert job_directory_refusal(root, None, charge / "..") is not None

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_saved_path_by_another_spelling_of_the_project_has_no_link(
        self, tmp_path: Path
    ) -> None:
        """A healthy folder, reached by a link above files/: nothing below it to remove."""

        root, charge = self._charge(tmp_path)
        (charge / "job").mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        saved = alias / "files" / "muon_relaxation" / "positivemuon" / "job"

        assert job_directory_link(root, saved) is None
        assert job_directory_refusal(root, None, saved) is None

    def test_a_path_wholly_outside_is_not_a_links_business(self, tmp_path: Path) -> None:
        root, _charge = self._charge(tmp_path)
        elsewhere = tmp_path / "elsewhere" / "job"

        assert job_directory_link(root, elsewhere) is None
        assert job_directory_on_disk(root, elsewhere) is False

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_dangling_link_counts_as_on_disk(self, tmp_path: Path) -> None:
        root, charge = self._charge(tmp_path)
        (charge / "dangling").symlink_to(charge / "gone", target_is_directory=True)

        assert job_directory_on_disk(root, charge / "dangling") is True
        assert job_directory_on_disk(root, charge / "dangling" / "inner") is True


class TestAMuonRelaxationsPlace:
    def _job(self, charge: str = "positive_muon") -> Job:
        return make_job(
            label="native",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_CALC_TYPES[charge],
        )

    @pytest.mark.parametrize(
        "place",
        ["muon_relaxation/positivemuon/job", "muon_relaxation/job"],
    )
    def test_its_own_charge_folder_and_the_fallback_are_its_place(
        self, tmp_path: Path, place: str
    ) -> None:
        directory = tmp_path / "files" / place

        assert job_directory_foreign(tmp_path, self._job(), directory) is None

    @pytest.mark.parametrize(
        ("place", "words"),
        [
            ("uep/job", "another workflow"),
            ("muon_relaxation/muonium/job", "charge folder"),
            ("muon_relaxation/positivemuon/job/inner", "charge folder"),
        ],
    )
    def test_anywhere_else_is_not(self, tmp_path: Path, place: str, words: str) -> None:
        reason = job_directory_foreign(tmp_path, self._job(), tmp_path / "files" / place)

        assert reason is not None and words in reason

    def test_another_kind_of_job_is_not_asked(self, tmp_path: Path) -> None:
        job = make_job(label="job", workflow_stage=WorkflowStage.UEP, calc_type="castep_uep")

        assert job_directory_foreign(tmp_path, job, tmp_path / "files" / "other" / "job") is None


class TestALinkCycle:
    def test_a_python_that_raises_on_one_gets_the_path_as_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Python 3.12 raises on a cycle; later versions return a path."""

        def _raise(_self: Path, strict: bool = False) -> Path:
            raise RuntimeError("Symlink loop")

        monkeypatch.setattr(Path, "resolve", _raise)

        assert resolved_path(tmp_path / "loop") == tmp_path / "loop"

    @pytest.mark.usefixtures("folder_symlinks")
    def test_it_is_refused_rather_than_raising(self, tmp_path: Path) -> None:
        charge = tmp_path / "files" / "muon_relaxation" / "positivemuon"
        charge.mkdir(parents=True)
        loop = charge / "loop"
        loop.symlink_to(loop, target_is_directory=True)

        assert resolved_path(loop).name == "loop"
        assert job_directory_on_disk(tmp_path, loop) is True
        reason = job_directory_refusal(tmp_path, None, loop)
        assert reason is not None and "link" in reason


def test_overlong_directory_name_does_not_raise_on_disk_or_link_checks(tmp_path: Path) -> None:
    overlong = tmp_path / "files" / "pristine_relaxation" / ("a" * 300)
    assert job_directory_link(tmp_path, overlong) is None
    assert job_directory_link_refusal(tmp_path, overlong) is None
    assert job_directory_on_disk(tmp_path, overlong) is False


class TestAFoldersLabel:
    def test_it_is_relative_to_the_project_and_tells_folders_apart(self, tmp_path: Path) -> None:
        charge = tmp_path / "files" / "muon_relaxation"

        assert job_directory_label(tmp_path, charge / "muonium" / "x") == (
            "files/muon_relaxation/muonium/x"
        )
        assert job_directory_label(tmp_path, charge / "positivemuon" / "x") == (
            "files/muon_relaxation/positivemuon/x"
        )
        assert job_directory_label(tmp_path, charge / "positivemuon" / "..") == (
            "files/muon_relaxation"
        )
        assert job_directory_label(tmp_path, tmp_path / ".." / "x") == "../x"


class TestAMisplacedFolder:
    def _job(self) -> Job:
        return make_job(
            label="native",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
        )

    def test_a_name_leading_out_is_misplaced_and_its_own_folder_is_not(
        self, tmp_path: Path
    ) -> None:
        charge = tmp_path / "files" / "muon_relaxation" / "positivemuon"
        charge.mkdir(parents=True)
        job = self._job()

        assert job_directory_misplaced(tmp_path, job, charge / "job") is False
        assert job_directory_misplaced(tmp_path, job, charge / "..") is True
        assert job_directory_misplaced(tmp_path, job, tmp_path.parent / "elsewhere") is True
        assert job_directory_misplaced(tmp_path, job, tmp_path / "files" / "uep" / "job") is True

    @pytest.mark.usefixtures("folder_symlinks")
    def test_a_link_is_not_misplaced(self, tmp_path: Path) -> None:
        charge = tmp_path / "files" / "muon_relaxation" / "positivemuon"
        charge.mkdir(parents=True)
        (charge / "linked").symlink_to(charge, target_is_directory=True)

        assert job_directory_misplaced(tmp_path, self._job(), charge / "linked") is False


def test_free_job_seed_skips_names_on_disk_and_reserved_names(tmp_path: Path) -> None:
    (tmp_path / "seed").mkdir()

    assert free_job_seed("seed", tmp_path) == "seed_2"
    assert free_job_seed("seed", tmp_path, reserved={"seed_2"}) == "seed_3"
    assert free_job_seed("other", tmp_path, reserved={"other"}) == "other_2"


def test_free_job_seed_bounds_overlong_collision_suffixes(long_tmp_path: Path) -> None:
    from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, validate_job_folder_name

    long_seed = "hyperfine_" + "s" * (MAX_JOB_NAME_LENGTH - len("hyperfine_"))
    (long_tmp_path / long_seed).mkdir()

    second = free_job_seed(long_seed, long_tmp_path)
    third = free_job_seed(long_seed, long_tmp_path, reserved={second})

    assert second != long_seed
    assert third not in {long_seed, second}
    assert second.endswith("_2")
    assert third.endswith("_3")
    assert len(second) <= MAX_JOB_NAME_LENGTH
    assert len(third) <= MAX_JOB_NAME_LENGTH
    validate_job_folder_name(second)
    validate_job_folder_name(third)


def test_job_output_files_returns_empty_for_overlong_seed_name(tmp_path: Path) -> None:
    assert job_output_files(tmp_path, tmp_path, "x" * 300) == []


def test_job_input_owners_resolves_every_job_only_once(
    document: ProjectDocument, tmp_path: Path
) -> None:
    older = make_job("older")
    newer = make_job("newer", created_at=older.created_at + timedelta(days=1))
    alone, homeless, bystander = make_job("alone"), make_job("homeless"), make_job("bystander")
    folders = {older.id: "shared", newer.id: "shared", alone.id: "alone", bystander.id: "other"}
    for job in (older, newer, alone, homeless, bystander):
        document.jobs[job.id] = job
    looked_up: list[str] = []

    def folder(job: Job) -> Path | None:
        looked_up.append(job.label)
        return tmp_path / folders[job.id] if job.id in folders else None

    owners = JobInputOwners(document, folder)
    assert not looked_up
    assert [owners.owns(job) for job in (older, newer, alone, homeless)] == [
        False,
        True,
        True,
        False,
    ]
    once = looked_up.count("bystander")
    assert owners.owns(newer)
    assert looked_up.count("bystander") == once > 0
