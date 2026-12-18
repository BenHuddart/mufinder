"""Workflows create their jobs only once a submission is accepted.

A Run, or the Job Dashboard's ``Resubmit…``, plans the new rows' jobs without
adding them to the project or writing their folders. A submission cancelled at
its dialog, or refused at any later point before the batch starts, leaves the
project folder byte for byte, the in-memory project and the Journal as they
were. An accepted submission writes the same files, project, journal and
cluster targets as creating the jobs before the dialog did (pinned in
``tests/data/accepted_submissions.json``), saves what it changed, and a write
that fails once accepted creates nothing and keeps a start-again job's previous
output.
"""

from __future__ import annotations

import errno
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mufinder.app.jobs_controller as jobs_controller_module
import mufinder.app.main_window as main_window_module
import mufinder.app.workflow_controllers.pristine_relaxation as pristine_module
from mufinder.app.main_window import MainWindow
from mufinder.app.workflow_controllers import QuantumCorrectionsController
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.services.project_service import ProjectService, UnsavedChanges
from mufinder.workflow import StructureBridgeError
from tests.support.energy_barriers import seed_energy_barriers_document
from tests.support.jobs import set_job_state
from tests.support.main_window import (
    fake_local_submission,
    open_project_with_host,
    stage_muon_relaxation_row,
    stage_quantum_row,
)
from tests.support.structures import host_structure
from tests.support.submission_snapshot import (
    ProjectSnapshot,
    accepted_summary,
    assert_unchanged,
    cancel_submission,
    expected_accepted,
    project_files,
    quiet_messages,
    reach_the_remote_check,
    refuse_cluster_submission,
    reopen_saved,
    submission_rows,
)

_STAGES = {
    "pristine": WorkflowStage.PRISTINE_RELAXATION,
    "muon": WorkflowStage.MUON_RELAXATION,
    "quantum": WorkflowStage.QUANTUM_CORRECTIONS,
    "hyperfine": WorkflowStage.HYPERFINE_COUPLING,
    "barriers": WorkflowStage.ENERGY_BARRIERS,
    "cutoff": WorkflowStage.CONVERGENCE_CUTOFF,
    "kpoint": WorkflowStage.CONVERGENCE_KPOINT,
    "uep": WorkflowStage.UEP,
}

#: Every ``(workflow, target)`` pair pinned in ``tests/data/accepted_submissions.json``
#: for the standard accepted-run check (``hyperfine-renamed-*`` has its own check below).
_ACCEPTED_CASES: tuple[tuple[str, str], ...] = (
    ("pristine", "local"),
    ("muon", "local"),
    ("muon", "alpha"),
    ("quantum", "local"),
    ("quantum", "alpha"),
    ("hyperfine", "local"),
    ("hyperfine", "alpha"),
    ("barriers", "local"),
    ("barriers", "alpha"),
    ("cutoff", "local"),
    ("cutoff", "alpha"),
    ("kpoint", "local"),
    ("kpoint", "alpha"),
    ("uep", "local"),
    ("uep", "alpha"),
)

#: Workflows whose golden expectation starts from two unsubmitted ready rows.
_TWO_NEW_ROW_GOLDENS = frozenset({"pristine", "muon", "quantum"})


def _controller(window: MainWindow, workflow: str):
    return {
        "pristine": window._pristine_relaxation_controller,
        "muon": window._muon_relaxation_controller,
        "quantum": window._quantum_corrections_controller,
        "hyperfine": window._hyperfine_coupling_controller,
        "barriers": window._energy_barriers_controller,
        "cutoff": window._convergence_controller,
        "kpoint": window._kpoint_convergence_controller,
        "uep": window._uep_controller,
    }[workflow]


def _jobs(window: MainWindow, workflow: str) -> list:
    return [
        job for job in window._document.jobs.values() if job.workflow_stage == _STAGES[workflow]
    ]


def _run(window: MainWindow, workflow: str, keys: list, target: str) -> None:
    """Press Run on this computer or on a cluster for ``keys``, as the page does."""

    if workflow == "barriers":
        view = window._ensure_energy_barriers_view()
        signal = (
            view.submit_neb_local_requested
            if target == "local"
            else view.submit_neb_cluster_requested
        )
    else:
        view = {
            "pristine": window._pristine_relaxation_view,
            "muon": window._muon_relaxation_view,
            "quantum": window._quantum_corrections_view,
            "hyperfine": window._hyperfine_coupling_view,
            "cutoff": window._convergence_view,
            "kpoint": window._kpoint_convergence_view,
            "uep": window._uep_view,
        }[workflow]
        signal = view.submit_local_requested if target == "local" else view.submit_cluster_requested
    signal.emit(list(keys))


def _staged(window: MainWindow, tmp_path: Path, workflow: str, *, rows: int = 2) -> list:
    """Stage ``rows`` ready rows of ``workflow`` on a new project in ``window``; return keys."""

    if workflow == "muon":
        service = ProjectService()
        document = service.create_project(tmp_path / "muon.mufinder", "muon")
        window._document = document
        labels = [f"Site {index + 1}" for index in range(rows)]
        stage_muon_relaxation_row(
            window, service, document, rows=[(label, "positive_muon") for label in labels]
        )
        window._refresh_ui_after_project_change()
        return [f"positivemuon:{label}" for label in labels]
    if workflow == "quantum":
        service = ProjectService()
        document = service.create_project(tmp_path / "quantum.mufinder", "quantum")
        window._document = document
        keys = [
            stage_quantum_row(window, service, document, label=f"site{chr(65 + index)}")[1].key
            for index in range(rows)
        ]
        window._refresh_ui_after_project_change()
        return keys
    if workflow == "hyperfine":
        service = ProjectService()
        document = service.create_project(tmp_path / "hyperfine.mufinder", "Hyperfine")
        window._document = document
        keys = [
            stage_quantum_row(window, service, document, label=f"site{chr(65 + index)}")[1].key
            for index in range(rows)
        ]
        window._refresh_ui_after_project_change()
        return keys
    if workflow == "barriers":
        document, _definition, _source, _root = seed_energy_barriers_document(
            ProjectService(), tmp_path, paths=rows
        )
        window._document = document
        window._refresh_ui_after_project_change()
        window._ensure_energy_barriers_view()
        return ["source-key", *(f"source-key-{index}" for index in range(2, rows + 1))][:rows]
    open_project_with_host(window, tmp_path)
    if workflow == "pristine":
        view = window._pristine_relaxation_view
        for _ in range(rows):
            view._add_row()
        with pytest.MonkeyPatch.context() as patch:
            cancel_submission(window, patch, "local")
            view._run_local_button.click()
        return [f"relax_{index + 1}" for index in range(rows)]
    view, keys = {
        "cutoff": (window._convergence_view, [300.0, 360.0]),
        "kpoint": (window._kpoint_convergence_view, [(2, 2, 2), (3, 3, 3)]),
        "uep": (window._uep_view, None),
    }[workflow]
    if keys is None:
        for _ in range(rows):
            view._add_row()
    else:
        for key in keys[:rows]:
            view._add_row(key)
    # A Run cancelled at its dialog stores the page's configuration.
    with pytest.MonkeyPatch.context() as patch:
        cancel_submission(window, patch, "local")
        view._run_local_button.click()
    if keys is None:
        stored = _controller(window, workflow).active_definition().parameters["configuration"]
        keys = [row["label"] for row in stored["rows"]]
    return keys


def _project(window: MainWindow, tmp_path: Path, workflow: str, *, ended_target: str = "local"):
    """A saved, reopened project: the first row ready, the second's job failed."""

    ready, ended = _staged(window, tmp_path, workflow)
    (job,) = _controller(window, workflow).materialize([ended])
    set_job_state(job, "failed")
    job.execution_target = ended_target
    reopen_saved(window, window._document)
    return ready, ended


def _select_pristine(view, keys: list[str]) -> None:
    """Select the rows ``keys`` names; both rows is no selection, which runs them all."""

    view._table.clearSelection()
    if len(keys) == 1:
        view._table.selectRow(["relax_1", "relax_2"].index(keys[0]))


# ---------------------------------------------------------------------------
# Shared JobsController refusal and cancellation branches (tested once)
# ---------------------------------------------------------------------------


def test_cancelled_and_refused_submissions_leave_the_project_unchanged(
    main_window, tmp_path: Path, subtests
) -> None:
    """Every JobsController cancel/refusal branch leaves project files, state and journal intact."""

    window = main_window
    keys = _project(window, tmp_path, "pristine", ended_target="beta")
    view = window._pristine_relaxation_view
    (ended_job,) = _jobs(window, "pristine")
    before = ProjectSnapshot.take(window)

    # 1. Run cancelled at local and cluster dialogs across ready, ended and mixed selections.
    for target in ("local", "alpha"):
        for rows, selected in submission_rows(keys).items():
            with subtests.test(branch=f"run_cancelled:{target}:{rows}"):
                with pytest.MonkeyPatch.context() as patch:
                    _select_pristine(view, selected)
                    opened = cancel_submission(window, patch, target)

                    (
                        view._run_local_button if target == "local" else view._run_cluster_button
                    ).click()

                    assert opened == ["local" if target == "local" else "cluster"]
                    assert_unchanged(before, window)
                    assert window._pristine_relaxation_controller.planned_jobs() == ()

    # 2. Dashboard Resubmit cancelled at cluster dialog.
    with subtests.test(branch="resubmit_cancelled:cluster"):
        with pytest.MonkeyPatch.context() as patch:
            opened = cancel_submission(window, patch, "beta")

            window._jobs._on_resubmit_from_dashboard([ended_job.id])

            assert opened == ["cluster"]
            assert_unchanged(before, window)

    # 3. Cluster run refused before batch (missing credentials / connection failed).
    for refusal in ("no credentials", "connection failed"):
        for rows, selected in submission_rows(keys).items():
            with subtests.test(branch=f"cluster_refused:{refusal}:{rows}"):
                with pytest.MonkeyPatch.context() as patch:
                    _select_pristine(view, selected)
                    shown = refuse_cluster_submission(window, patch, refusal)

                    view._run_cluster_button.click()

                    expected_title = (
                        "Missing credentials"
                        if refusal == "no credentials"
                        else "Cluster connection failed"
                    )
                    assert expected_title in shown
                    assert_unchanged(before, window)

    # 4. Cluster overwrite prompts declined ("no" and "no_to_all").
    for answer in ("no", "no_to_all"):
        for rows, selected in submission_rows(keys).items():
            with subtests.test(branch=f"overwrite_declined:{answer}:{rows}"):
                with pytest.MonkeyPatch.context() as patch:
                    _select_pristine(view, selected)
                    quiet_messages(patch)
                    batches = reach_the_remote_check(window, patch, answer=answer)

                    view._run_cluster_button.click()

                    assert batches == []
                    assert_unchanged(before, window)

    # 5. Cluster run with missing output directory.
    for rows_label, selected in (("ready", [keys[0]]), ("mixed", list(keys))):
        with subtests.test(branch=f"no_output_dir:{rows_label}"):
            with pytest.MonkeyPatch.context() as patch:
                _select_pristine(view, selected)
                shown = quiet_messages(patch)
                batches = reach_the_remote_check(window, patch, answer="yes")
                planner = jobs_controller_module.plan_cluster_submission
                patch.setattr(
                    jobs_controller_module,
                    "plan_cluster_submission",
                    lambda jobs, **kw: planner(jobs, **{**kw, "output_directory": lambda _j: None}),
                )

                view._run_cluster_button.click()

                assert "Missing job directories" in shown
                assert batches == []
                assert_unchanged(before, window)


def test_local_resubmit_cancel_and_unclearable_output_leave_project_unchanged(
    main_window, tmp_path: Path, subtests
) -> None:
    """Local resubmit cancel and unclearable previous output leave the project unchanged."""

    window = main_window
    _project(window, tmp_path, "pristine", ended_target="local")
    (job,) = _jobs(window, "pristine")
    before = ProjectSnapshot.take(window)

    with subtests.test(branch="resubmit_cancelled:local"):
        with pytest.MonkeyPatch.context() as patch:
            opened = cancel_submission(window, patch, "local")

            window._jobs._on_resubmit_from_dashboard([job.id])

            assert opened == ["local"]
            assert_unchanged(before, window)

    with subtests.test(branch="previous_output_not_cleared"):
        with pytest.MonkeyPatch.context() as patch:
            shown = quiet_messages(patch)
            fake_local_submission(window, patch)
            patch.setattr(
                window._jobs,
                "_clear_outputs_for_fresh_start",
                lambda jobs: ([], [f"- {jobs[0].label}: could not clear its previous output"]),
            )

            window._jobs._on_resubmit_from_dashboard([job.id])

            assert "Previous output not cleared" in shown
            assert_unchanged(before, window)


def test_a_cancelled_resubmit_leaves_what_was_unsaved_before_it_unsaved(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled submission saves nothing, not even changes made before it."""

    window = main_window
    _project(window, tmp_path, "muon", ended_target="local")
    (job,) = _jobs(window, "muon")
    job.label = "Site 2 (renamed)"
    before = project_files(window._document.project_root)
    cancel_submission(window, monkeypatch, "local")

    window._jobs._on_resubmit_from_dashboard([job.id])

    assert project_files(window._document.project_root) == before
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.ROUTINE


def _without_id(name: str) -> str:
    stem = Path(name).stem
    return name.replace(stem, "<id>") if len(stem) == 36 and stem.count("-") == 4 else name


def _changed_files(before: dict[str, bytes], after: dict[str, bytes]) -> set[str]:
    """Return the files present before that differ or are gone after, ids shown as ``<id>``."""

    return {_without_id(name) for name, data in before.items() if after.get(name) != data}


#: What a new row's accepted Run rewrites before its dialog, besides the job and inputs it adds.
_NEW_JOB_CHANGES = {"entities/calculations/<id>.json", "project.json"}
#: What an accepted run-again of an ended job rewrites.
_RUN_AGAIN_CHANGES = {"entities/jobs/<id>.json", "project.json", "provenance.jsonl"}


def _assert_saved_as_defined(
    window: MainWindow,
    job_id,
    mapping_key: str,
    before: dict[str, bytes],
    *,
    changed: set[str],
    added: int,
) -> None:
    """The job is saved ``defined`` on its row, and the folder changed only as pinned."""

    after = project_files(window._document.project_root)
    assert _changed_files(before, after) == changed
    assert len(set(after) - set(before)) == added
    saved = ProjectService().load_project(window._document.project_root)
    assert saved.jobs[job_id].status == JobStatus.DEFINED
    definitions = [
        definition
        for definition in saved.calculations.values()
        if definition.parameters.get("job_ids_by_label", {}).get(mapping_key) == str(job_id)
    ]
    assert len(definitions) == 1
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE


@pytest.mark.parametrize("workflow", ["muon", "quantum"])
def test_an_accepted_submission_saves_its_changes_and_survives_closing_without_saving(
    main_window, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str
) -> None:
    """Accepted new-row runs and resubmits autosave so closing with Don't save keeps them."""

    window = main_window
    ready, ended = _project(window, tmp_path, workflow, ended_target="local")
    (ended_job,) = _jobs(window, workflow)
    submitted = fake_local_submission(window, monkeypatch)

    # 1. Accepted run of a ready row autosaves its new job and rewrites only expected files.
    before_new = project_files(window._document.project_root)
    _run(window, workflow, [ready], "local")
    (new_job,) = submitted[-1]
    _assert_saved_as_defined(
        window, new_job.id, ready, before_new, changed=_NEW_JOB_CHANGES, added=3
    )

    # 2. Accepted resubmit of the failed row autosaves its return to defined on disk.
    before_resubmit = project_files(window._document.project_root)
    window._jobs._on_resubmit_from_dashboard([ended_job.id])
    assert submitted[-1] == [ended_job]
    _assert_saved_as_defined(
        window, ended_job.id, ended, before_resubmit, changed=_RUN_AGAIN_CHANGES, added=0
    )

    # 3. Closing with Don't save leaves both autosaved jobs and row mappings intact on disk.
    monkeypatch.setattr(
        main_window_module.MainWindow,
        "_answer_for_saving_on_close",
        lambda _self: "discard",
    )
    project_root = window._document.project_root
    window.show()
    window.close()

    reopened = MainWindow()
    assert reopened.open_project(project_root)
    try:
        saved_new_job = reopened._document.jobs[new_job.id]
        saved_ended_job = reopened._document.jobs[ended_job.id]
        assert saved_new_job.status == JobStatus.DEFINED
        assert saved_ended_job.status == JobStatus.DEFINED
        if workflow == "muon":
            controller = reopened._muon_relaxation_controller
            definition = controller.active_definition()
            assert controller.job_for_label(definition, "Site 1", "positive_muon") is saved_new_job
            assert (
                controller.job_for_label(definition, "Site 2", "positive_muon") is saved_ended_job
            )
        else:
            controller = reopened._quantum_corrections_controller
            definition = controller.active_definition()
            assert controller.phonon_job_for_key(definition, ready) is saved_new_job
            assert controller.phonon_job_for_key(definition, ended) is saved_ended_job
        states = controller.build_states()
        assert states[ready].status == "ready"
        assert states[ended].status == "ready"
    finally:
        reopened.close()


# ---------------------------------------------------------------------------
# Accepted-submission golden round-trip checks (every key in accepted_submissions.json)
# ---------------------------------------------------------------------------


def _accepted_run(window: MainWindow, tmp_path: Path, monkeypatch, workflow: str, target: str):
    """Run ``workflow``'s rows on ``target``, accepted: what the project holds and sends then."""

    if workflow in _TWO_NEW_ROW_GOLDENS:
        if workflow == "pristine":
            open_project_with_host(window, tmp_path)
            view = window._pristine_relaxation_view
            view._add_row()
            view._add_row()
            fake_local_submission(window, monkeypatch)
            view._run_local_button.click()
            window._project_service.save_project(window._document)
            return accepted_summary(window)
        keys = _staged(window, tmp_path, workflow)
        reopen_saved(window, window._document)
    else:
        keys = _project(window, tmp_path, workflow)

    batches: list[list[dict]] = []
    if target == "local":
        fake_local_submission(window, monkeypatch)
    else:
        quiet_messages(monkeypatch)
        batches = reach_the_remote_check(window, monkeypatch, answer="yes", existing=False)
    _run(window, workflow, keys, target)
    window._project_service.save_project(window._document)
    return accepted_summary(window, batches)


@pytest.mark.parametrize(("workflow", "target"), _ACCEPTED_CASES)
def test_an_accepted_run_writes_its_jobs_files_journal_and_cluster_targets(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, target: str
) -> None:
    """Every workflow's accepted run matches ``tests/data/accepted_submissions.json``."""

    summary = _accepted_run(main_window, tmp_path, monkeypatch, workflow, target)

    assert summary == expected_accepted(f"{workflow}-{target}")
    assert len(summary["sent"]) == (0 if target == "local" else 2)


def _renamed_hyperfine_run(window: MainWindow, tmp_path: Path, monkeypatch, target: str):
    """A defined Hyperfine job whose source's label changed: Run it, accepted."""

    ready, _other = _staged(window, tmp_path, "hyperfine")
    (job,) = window._hyperfine_coupling_controller.materialize([ready])
    old = window._job_output_directory(job)
    stale = old.parent / "hyperfine_stale"
    old.rename(stale)
    for path in list(stale.iterdir()):
        path.rename(stale / f"hyperfine_stale{path.suffix}")
    job.label = "hyperfine_stale"
    reopen_saved(window, window._document)
    batches: list[list[dict]] = []
    submitted: list = []
    if target == "local":
        submitted = fake_local_submission(window, monkeypatch)
    else:
        quiet_messages(monkeypatch)
        batches = reach_the_remote_check(window, monkeypatch, answer="yes", existing=False)
    _run(window, "hyperfine", [ready], target)
    seeds = [window._job_seed_name(job) for jobs in submitted for job in jobs]
    return {**accepted_summary(window, batches), "local_seeds": seeds}


@pytest.mark.parametrize("target", ["local", "alpha"])
def test_a_defined_hyperfine_job_follows_its_sources_label_to_the_folder_it_runs_in(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """The dialogs and the cluster plan see the folder the job runs in (stored expectation)."""

    summary = _renamed_hyperfine_run(main_window, tmp_path, monkeypatch, target)

    assert summary == expected_accepted(f"hyperfine-renamed-{target}")
    assert "hyperfine_stale" not in {label for label, _status in summary["jobs"]}


def test_every_accepted_submissions_fixture_key_is_exercised() -> None:
    """Every entry in ``tests/data/accepted_submissions.json`` has an active test case above."""

    fixture_path = Path(__file__).parents[2] / "data" / "accepted_submissions.json"
    expected_keys = set(json.loads(fixture_path.read_text(encoding="utf-8")))
    covered_keys = {f"{workflow}-{target}" for workflow, target in _ACCEPTED_CASES} | {
        "hyperfine-renamed-local",
        "hyperfine-renamed-alpha",
    }
    assert covered_keys == expected_keys


# ---------------------------------------------------------------------------
# Workflow-specific planning, dialog-forwarding, rollback and host-isolation checks
# ---------------------------------------------------------------------------


def test_the_dialog_lists_the_planned_job_under_its_folder_name(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    keys = _project(window, tmp_path, "pristine")
    view = window._pristine_relaxation_view
    _select_pristine(view, [keys[0]])
    fake_local_submission(window, monkeypatch, accept=False)
    shown: list[dict] = []
    dialog = jobs_controller_module.LocalSubmissionDialog
    monkeypatch.setattr(
        jobs_controller_module,
        "LocalSubmissionDialog",
        lambda **kwargs: shown.append(kwargs) or dialog(**kwargs),
    )

    view._run_local_button.click()

    (kwargs,) = shown
    assert kwargs["job_labels"] == ["pristine_relax_relax_1"]


def test_two_new_rows_in_one_submission_get_folders_of_their_own(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    open_project_with_host(window, tmp_path)
    view = window._pristine_relaxation_view
    view._add_row()
    view._add_row()
    submitted = fake_local_submission(window, monkeypatch)

    view._run_local_button.click()

    (jobs,) = submitted
    folders = {window._job_output_directory(job) for job in jobs}
    assert len(folders) == 2
    assert all((folder / f"{folder.name}.cell").is_file() for folder in folders)
    assert {job.id for job in jobs} <= set(window._document.jobs)


def test_planned_rows_wanting_one_name_are_given_distinct_folders(
    main_window, tmp_path: Path
) -> None:
    """The planner reserves each folder it hands out, though none is on disk yet."""

    window = main_window
    keys = _project(window, tmp_path, "pristine")
    controller = window._pristine_relaxation_controller
    definition = controller.active_definition()
    spec = controller.describe_rows([keys[0]])[2][0][1]
    root = window._document.project_root / "files" / "pristine_relaxation"

    first = controller.plan_new_job(
        spec, root, "a", calc_type="castep_pristine_relaxation", definition=definition
    )
    second = controller.plan_new_job(
        spec, root, "b", calc_type="castep_pristine_relaxation", definition=definition
    )

    assert controller.planned_job(first.id).folder != controller.planned_job(second.id).folder
    assert window._job_output_directory(second) == root / second.label
    assert window._job_file_cleanup.folder_used_by_another_job(root / first.label)
    controller.clear_planned()
    assert not (root / first.label).exists()


def test_a_planned_move_reserves_the_folder_it_moves_to(main_window, tmp_path: Path) -> None:
    """A new row whose seed is a moving job's destination gets a folder of its own."""

    window = main_window
    keys = _staged(window, tmp_path, "hyperfine")
    controller = window._hyperfine_coupling_controller
    (job,) = controller.materialize([keys[0]])
    _definition, root, rows = controller.describe_rows([keys[1]])
    ((key, spec, _existing),) = rows

    controller.plan_move(job, root / spec.name)
    planned = controller.plan_new_job(
        spec, root, key, calc_type=controller.planned_calc_type, definition=None
    )

    assert controller.planned_job(planned.id).folder != root / spec.name
    assert window._job_output_directory(job) == root / spec.name
    controller.clear_planned()
    assert window._job_output_directory(job) != root / spec.name


def test_an_edited_row_is_recorded_in_the_journal_only_once_its_run_is_accepted(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    keys = _project(window, tmp_path, "pristine")
    view = window._pristine_relaxation_view
    host = window._document.structures[window._document.project.host_structure_id]
    view.set_host_lattice(host.lattice_vectors)
    view.set_row_supercell(view._row_id_at(0), ((2, 0, 0), (0, 1, 0), (0, 0, 1)))
    _select_pristine(view, [keys[0]])
    journal = ProjectSnapshot.take(window).journal
    cancel_submission(window, monkeypatch, "local")
    view._run_local_button.click()

    assert ProjectSnapshot.take(window).journal == journal
    assert window._project_service.unsaved_changes(window._document) is not UnsavedChanges.NONE

    # Changed again before any Run is accepted: the first configuration never ran.
    view.set_row_supercell(view._row_id_at(0), ((1, 0, 0), (0, 2, 0), (0, 0, 1)))
    view._run_local_button.click()
    fake_local_submission(window, monkeypatch)
    view._run_local_button.click()

    after = ProjectSnapshot.take(window)
    configured = [
        action for action, _text in after.journal[len(journal) :] if action.startswith("configure")
    ]
    assert configured == ["configure_pristine_relaxation"]
    active = window._pristine_relaxation_controller.active_definition()
    (record,) = [r for r in window._document.provenance if r.action.startswith("configure")][-1:]
    assert record.output_entity_ids == [active.id]


@pytest.mark.parametrize("failure", ["disk full", "unreadable structure"])
def test_a_write_that_fails_once_accepted_creates_nothing(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    window = main_window
    _project(window, tmp_path, "pristine")
    view = window._pristine_relaxation_view
    view._add_row()
    with monkeypatch.context() as patch:
        cancel_submission(window, patch, "local")
        view._run_local_button.click()
    reopen_saved(window, window._document)
    view._table.clearSelection()
    before = ProjectSnapshot.take(window)
    shown = quiet_messages(monkeypatch)
    submitted = fake_local_submission(window, monkeypatch)
    dialog = jobs_controller_module.LocalSubmissionDialog

    def fail_after_planning(**kwargs):
        if failure == "disk full":
            write_text = Path.write_text

            def full(path, *args, **kw):
                if path.name.startswith("pristine_relax_relax_3"):
                    raise OSError(errno.ENOSPC, "No space left on device")
                return write_text(path, *args, **kw)

            monkeypatch.setattr(Path, "write_text", full)
        else:

            def unreadable(**_kw):
                raise StructureBridgeError("the host structure cannot be read")

            monkeypatch.setattr(pristine_module, "expand_pristine_relaxation_jobs", unreadable)
        return dialog(**kwargs)

    monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", fail_after_planning)

    view._run_local_button.click()

    assert submitted == []
    assert "Jobs not started" in shown
    assert_unchanged(before, window)
    assert {job.status for job in _jobs(window, "pristine")} == {JobStatus.ENDED}


def test_an_edited_ended_row_runs_in_its_earlier_jobs_folder(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planned job of a reconfigured row shares its earlier job's folder, as before."""

    window = main_window
    keys = _project(window, tmp_path, "pristine")
    view = window._pristine_relaxation_view
    (ended,) = _jobs(window, "pristine")
    host = window._document.structures[window._document.project.host_structure_id]
    view.set_host_lattice(host.lattice_vectors)
    view.set_row_supercell(view._row_id_at(1), ((2, 0, 0), (0, 1, 0), (0, 0, 1)))
    _select_pristine(view, [keys[1]])
    shown = quiet_messages(monkeypatch)
    submitted = fake_local_submission(window, monkeypatch)

    view._run_local_button.click()

    assert "Jobs not started" not in shown
    (jobs,) = submitted
    (job,) = jobs
    assert job.id != ended.id and job.id in window._document.jobs
    assert window._job_output_directory(job) == window._job_output_directory(ended)


def test_a_configuration_stored_before_a_reopen_is_recorded_when_its_run_is_accepted(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The held record goes with the session; the accepted Run after a reopen rebuilds it."""

    first = MainWindow()
    _project(first, tmp_path, "pristine")
    root = first._document.project_root
    assert not any(r.action.startswith("configure") for r in first._document.provenance)

    second = MainWindow()
    assert second.open_project(root)
    fake_local_submission(second, monkeypatch)
    second._pristine_relaxation_view._run_local_button.click()

    configured = [r for r in second._document.provenance if r.action.startswith("configure")]
    active = second._pristine_relaxation_controller.active_definition()
    assert [record.output_entity_ids for record in configured] == [[active.id]]


def test_the_record_written_on_acceptance_describes_the_rows_as_they_are_then(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row removed after the Run that held the record is not in the record written."""

    window = main_window
    open_project_with_host(window, tmp_path)
    view = window._pristine_relaxation_view
    view._add_row()
    view._add_row()
    with monkeypatch.context() as patch:
        cancel_submission(window, patch, "local")
        view._run_local_button.click()
    # Removing a row edits the active definition in place.
    window._pristine_relaxation_controller.remove_rows(["relax_2"])
    fake_local_submission(window, monkeypatch)

    window._pristine_relaxation_controller.submit(["relax_1"], target="local")

    (record,) = [r for r in window._document.provenance if r.action.startswith("configure")]
    assert record.description == "Configured pristine relaxation with 1 job row"


def test_an_edited_quantum_corrections_row_cancelled_at_its_dialog_changes_nothing(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests
) -> None:
    """A completed row whose parameters changed runs again through the run-again plan."""

    window = main_window
    ready, completed_key = _project(window, tmp_path, "quantum")
    controller = window._quantum_corrections_controller
    (job,) = _jobs(window, "quantum")
    set_job_state(job, "completed")
    reopen_saved(window, window._document)
    monkeypatch.setattr(
        QuantumCorrectionsController,
        "completed_row_is_edited",
        lambda _self, _definition, key, _job: key == completed_key,
    )
    assert controller.build_states()[completed_key].status == "edited"
    before = ProjectSnapshot.take(window)

    for target in ("local", "alpha"):
        with subtests.test(target=target), pytest.MonkeyPatch.context() as patch:
            opened = cancel_submission(window, patch, target)

            _run(window, "quantum", [ready, completed_key], target)

            assert opened == ["local" if target == "local" else "cluster"]
            assert_unchanged(before, window)
            assert job.status == JobStatus.COMPLETED


@pytest.mark.parametrize("answers", [(True, False), (False, True)], ids=["second", "first"])
def test_a_cancelled_charge_state_group_creates_nothing(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers
) -> None:
    """Each charge state is its own submission; only the accepted one creates its job."""

    window = main_window
    service = ProjectService()
    document = service.create_project(tmp_path / "groups.mufinder", "Groups")
    window._document = document
    stage_muon_relaxation_row(
        window, service, document, rows=[("Site 1", "positive_muon"), ("Site 2", "muonium")]
    )
    window._refresh_ui_after_project_change()
    reopen_saved(window, document)
    fake_local_submission(window, monkeypatch)
    pending = list(answers)

    class _Dialog:
        DialogCode = SimpleNamespace(Accepted=1)

        def __init__(self, **_kwargs) -> None:
            pass

        def exec(self) -> int:
            return 1 if pending.pop(0) else 0

        def config(self):
            return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

    monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _Dialog)
    root = window._document.project_root / "files" / "muon_relaxation"

    _run(window, "muon", ["positivemuon:Site 1", "muonium:Site 2"], "local")

    assert pending == []
    created = {job.label for job in _jobs(window, "muon")}
    assert created == ({"Site 1"} if answers[0] else {"Site 2"})
    assert (root / "positivemuon").exists() is answers[0]
    assert (root / "muonium").exists() is answers[1]


def test_a_new_quantum_corrections_rows_farm_count_reaches_the_dialog(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    (key,) = _staged(window, tmp_path, "quantum", rows=1)
    definition = window._quantum_corrections_controller.active_definition()
    definition.parameters["configuration"].setdefault("row_settings", {})[key] = {"num_farms": 2}
    fake_local_submission(window, monkeypatch, accept=False)
    shown: list[dict] = []
    dialog = jobs_controller_module.LocalSubmissionDialog
    monkeypatch.setattr(
        jobs_controller_module,
        "LocalSubmissionDialog",
        lambda **kwargs: shown.append(kwargs) or dialog(**kwargs),
    )

    _run(window, "quantum", [key], "local")

    ((label,),) = [kwargs["job_labels"] for kwargs in shown]
    assert shown[0]["farm_counts"] == {label: 2}
    assert _jobs(window, "quantum") == []


def test_a_new_energy_barriers_paths_farm_count_reaches_the_dialog(
    main_window, tmp_path: Path, subtests
) -> None:
    window = main_window
    keys = _staged(window, tmp_path, "barriers")
    definition = window._energy_barriers_controller.active_definition()
    definition.parameters["configuration"]["row_settings"] = {keys[0]: {"num_farms": 3}}
    reopen_saved(window, window._document)

    for target in ("local", "alpha"):
        with subtests.test(target=target), pytest.MonkeyPatch.context() as patch:
            shown: list[dict] = []
            if target == "local":
                fake_local_submission(window, patch, accept=False)
                dialog = jobs_controller_module.LocalSubmissionDialog
                patch.setattr(
                    jobs_controller_module,
                    "LocalSubmissionDialog",
                    lambda **kwargs: shown.append(kwargs) or dialog(**kwargs),
                )
            else:
                cancel_submission(window, patch, "alpha")
                dialog = jobs_controller_module.ClusterSubmissionDialog
                patch.setattr(
                    jobs_controller_module,
                    "ClusterSubmissionDialog",
                    lambda **kwargs: shown.append(kwargs) or dialog(**kwargs),
                )

            _run(window, "barriers", [keys[0]], target)

            ((label,),) = [kwargs["job_labels"] for kwargs in shown]
            assert shown[0]["farm_counts"] == {label: 3}
            assert _jobs(window, "barriers") == []


def test_a_write_that_fails_once_accepted_keeps_the_previous_output(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    keys = _project(window, tmp_path, "muon")
    (ended,) = _jobs(window, "muon")
    folder = window._job_output_directory(ended)
    output = folder / f"{folder.name}.castep"
    output.write_text("the previous run's output\n", encoding="utf-8")
    window._project_service.save_project(window._document)
    before = ProjectSnapshot.take(window)
    shown = quiet_messages(monkeypatch)
    submitted = fake_local_submission(window, monkeypatch)
    write_text = Path.write_text

    def full_disk(path: Path, *args, **kwargs):
        if path.suffix == ".param" and path.parent != folder:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)

    _run(window, "muon", keys, "local")

    assert submitted == []
    assert "Jobs not started" in shown
    assert output.read_text(encoding="utf-8") == "the previous run's output\n"
    assert_unchanged(before, window)


def test_an_accepted_start_again_clears_the_previous_output_after_the_new_inputs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _project(window, tmp_path, "muon")
    (ended,) = _jobs(window, "muon")
    folder = window._job_output_directory(ended)
    (folder / f"{folder.name}.castep").write_text("old\n", encoding="utf-8")
    submitted = fake_local_submission(window, monkeypatch)

    window._jobs._on_resubmit_from_dashboard([ended.id])

    assert submitted == [[ended]]
    assert sorted(path.name for path in folder.iterdir()) == [
        f"{folder.name}.cell",
        f"{folder.name}.param",
    ]
    assert ended.status == JobStatus.DEFINED


def test_a_start_again_job_left_out_for_its_output_keeps_its_row_as_it_was(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its inputs go back, and so does its label: the row's bookkeeping waits for the job to go."""

    window = main_window
    _project(window, tmp_path, "quantum")
    (job,) = _jobs(window, "quantum")
    job.label = "an earlier name"
    reopen_saved(window, window._document)
    (job,) = _jobs(window, "quantum")
    before = ProjectSnapshot.take(window)
    quiet_messages(monkeypatch)
    fake_local_submission(window, monkeypatch)
    monkeypatch.setattr(
        window._jobs,
        "_clear_outputs_for_fresh_start",
        lambda jobs: ([], [f"- {jobs[0].label}: could not clear its previous output"]),
    )

    window._jobs._on_resubmit_from_dashboard([job.id])

    assert job.label == "an earlier name"
    assert_unchanged(before, window)


def test_a_failure_after_the_inputs_are_written_takes_them_back(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A submission whose definition cannot take its sources writes nothing."""

    window = main_window
    keys = _staged(window, tmp_path, "quantum")
    reopen_saved(window, window._document)
    before = ProjectSnapshot.take(window)
    shown = quiet_messages(monkeypatch)
    submitted = fake_local_submission(window, monkeypatch)

    def refuse(*_args, **_kwargs):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(QuantumCorrectionsController, "ensure_definition", refuse)

    _run(window, "quantum", keys, "local")

    assert submitted == []
    assert "Jobs not started" in shown
    assert_unchanged(before, window)


def test_switching_host_away_and_back_preserves_completed_pristine_row_with_adopted_default(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host A completed at explicit 500 eV -> adopt 500 eV -> switch to Host B -> switch back."""

    window = main_window
    open_project_with_host(window, tmp_path)
    document = window._document
    assert document is not None
    host_a_id = document.project.host_structure_id
    assert host_a_id is not None

    host_b = host_structure(label="Host B")
    window._project_service.add_structure(document, host_b)
    view = window._pristine_relaxation_view
    view.set_form_state(
        {
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "relax_1",
                    "fix_all_cell": False,
                    "params": {"cut_off_energy": ValueWithUnit(500.0, "eV")},
                }
            ],
        }
    )
    fake_local_submission(window, monkeypatch)
    view._run_local_button.click()
    (job_a,) = window._pristine_relaxation_controller.jobs_for_keys(["relax_1"])
    set_job_state(job_a, "completed")
    window._pristine_relaxation_controller.refresh_view()
    assert view._row_status(0) == "completed"

    # Adopt 500 eV as the new project default, then switch Host A -> Host B -> Host A.
    document.project.recommended_cutoff_energy = 500.0
    window._refresh_project_defaults_views()
    assert view._row_status(0) == "completed"

    monkeypatch.setattr(main_window_module, "confirm_host_switch", lambda *_a, **_kw: True)
    window._on_active_host_change_requested(str(host_b.id))
    assert view._table.rowCount() == 0

    window._on_active_host_change_requested(str(host_a_id))
    assert view._row_status(0) == "completed"
    collected = view.collect_state()["rows"][0]["params"]
    assert collected["cut_off_energy"] == ValueWithUnit(500.0, "eV")


def test_switching_hosts_isolates_pristine_relaxation_drafts_and_restores_from_definition(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host B edits do not mutate Host A's completed row, and Host A restores after reopen."""

    window = main_window
    open_project_with_host(window, tmp_path)
    document = window._document
    assert document is not None
    host_a_id = document.project.host_structure_id
    assert host_a_id is not None

    host_b = host_structure(label="Host B")
    window._project_service.add_structure(document, host_b)
    view = window._pristine_relaxation_view
    view._add_row()
    assert view._fix_all_cell_at_row(0) is False

    fake_local_submission(window, monkeypatch)
    view._run_local_button.click()
    (job_a,) = window._pristine_relaxation_controller.jobs_for_keys(["relax_1"])
    set_job_state(job_a, "completed")
    window._pristine_relaxation_controller.refresh_view()
    assert view._row_status(0) == "completed"

    monkeypatch.setattr(main_window_module, "confirm_host_switch", lambda *_a, **_kw: True)

    # Switch to Host B: starts with a fresh table; add a row and toggle Fix cell on it.
    window._on_active_host_change_requested(str(host_b.id))
    assert view._table.rowCount() == 0
    view._add_row()
    assert view._label_at_row(0) == "relax_1"
    fix_b = view._table.cellWidget(0, view._FIX_CELL_COLUMN)
    fix_b.setChecked(True)
    assert view._fix_all_cell_at_row(0) is True

    # Switch back to Host A: completed relax_1 stays completed with its original fix_all_cell=False.
    window._on_active_host_change_requested(str(host_a_id))
    assert view._table.rowCount() == 1
    assert view._row_status(0) == "completed"
    assert view._fix_all_cell_at_row(0) is False

    # Switch back to Host B: Host B's draft edit (fix_all_cell=True) is preserved.
    window._on_active_host_change_requested(str(host_b.id))
    assert view._table.rowCount() == 1
    assert view._row_status(0) == "ready"
    assert view._fix_all_cell_at_row(0) is True

    # Save and reopen while viewing Host B (no in-memory draft for Host A):
    # switching back to Host A restores its rows from Host A's active definition.
    reopen_saved(window, window._document)
    window._on_active_host_change_requested(str(host_a_id))
    assert view._table.rowCount() == 1
    assert view._row_status(0) == "completed"
    assert view._fix_all_cell_at_row(0) is False
