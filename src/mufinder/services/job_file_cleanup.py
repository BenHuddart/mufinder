"""Plan and run the clean-up of jobs' files and records.

Removing a workflow row, removing a convergence cutoff and deleting finished
jobs from the dashboard all run one sequence: check that a job directory
belongs only to the jobs being removed, delete or archive it, then delete the
job records.
:class:`JobFileCleanup` owns that sequence.

- :meth:`JobFileCleanup.plan_item` turns a group of jobs into a
  :class:`JobCleanupItem`: the directory on disk, where an archived copy goes and,
  when asked, why the directory may not be deleted.
- :meth:`JobFileCleanup.execute` runs a plan. A ``choose_disposition`` callable
  says, per item with files, whether to delete or archive them; an
  ``*_all`` answer applies to every later item. A folder that is not the item's
  alone is not offered: its records go and the folder stays. The outcome lists the
  items cleaned, what happened to each folder and the failures as data.
- :meth:`JobFileCleanup.file_update_error` is the permission check ``execute`` makes
  on a folder before a running job's removal stops that job, so a folder that cannot
  go is found before anything changes.
- :meth:`JobFileCleanup.directory_ownership_refusals` says why deleting a job's
  directories would be unsafe; starting a job again uses it with
  :meth:`JobFileCleanup.clear_directory_contents`.
- :meth:`JobFileCleanup.delete_job_records` deletes a job with its runs and
  results and unbinds it from every definition mapping.
- A queued or running job whose row goes keeps its record until its
  cancellation is confirmed: :meth:`JobFileCleanup.awaits_removal` names such a
  waiting removal and :meth:`JobFileCleanup.settle_removal` deletes it once it is.
- :meth:`JobFileCleanup.folder_used_by_another_job` is the check behind a kept folder,
  which a submission makes as well before writing into one.

The service never shows a dialog: the window asks the questions and reports the
outcome. Filesystem operations run through ``run_file_op`` so the window can run
them off the GUI thread.

Layering: this lives in ``mufinder.services`` and imports ``domain`` and
``job_paths``, whose ``job_directory_refusal`` is the last check before any
folder goes.

Two answers to "this folder may not go", because they leave the user in different
places. A link is *refused*: the item stays, since the user can remove the link and
try again. Any other folder that is not the item's alone or not its own (another
job's, or one a saved name leads out to) is *kept*: the item's records go and the
folder stays, because nothing in the app can correct a saved name, and waiting for the
other job to go first could wait for ever (an imported batch waits for any native job
in its folder).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
import contextlib
import errno
from functools import partial
import logging
import os
from pathlib import Path
import posixpath
import shutil
import stat
import sys
import time
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import Job
from mufinder.domain.text import KeptFolder, plain_error
from mufinder.services.job_monitoring import cancellation_confirmed
from mufinder.services.job_paths import (
    OutputDirectories,
    job_directory_foreign,
    job_directory_label,
    job_directory_link_refusal,
    job_directory_on_disk,
    job_directory_refusal,
    remote_directory_seed_name,
    resolved_path,
)
from mufinder.services.project_document import DEFINITION_JOB_MAPPINGS

if TYPE_CHECKING:
    from mufinder.services.project_service import ProjectDocument

LOGGER = logging.getLogger(__name__)

#: What to do with an item's files: ``delete`` or ``archive`` them, or the
#: ``*_all`` form, which also applies to every later item of the plan.
FileDisposition = Literal["delete", "archive", "delete_all", "archive_all"]

#: Runs one blocking filesystem operation, given the operation and a short
#: description of it, and returns its result or raises its exception.
FileOpRunner = Callable[[Callable[[], object], str], object]

#: The folder, inside an item's archive root, that archived job directories move into.
ARCHIVE_FOLDER_NAME = "removed_from_workflow"

#: Why a folder stays, for one folder and for several.
KEPT_FOR_ANOTHER_JOB = ("another job uses it", "other jobs use them")
KEPT_AS_NOT_ITS_OWN = (
    "its saved location is not this job's own folder",
    "their saved locations are not these jobs' own folders",
)
KEPT_FOR_AN_ARCHIVE = (
    "it holds a folder you chose to move",
    "they hold folders you chose to move",
)
KEPT_IN_ANOTHER_PLACE = (
    "it belongs to another workflow or charge state",
    "they belong to other workflows or charge states",
)

#: Why an item stays whose files were not on disk when the questions were asked.
FILES_APPEARED = "its files appeared after you were asked about files; remove it again"

_DELETE_DISPOSITIONS = frozenset({"delete", "delete_all"})
_APPLY_TO_ALL_DISPOSITIONS = frozenset({"delete_all", "archive_all"})


def _reconcile_stopping_sites(document: ProjectDocument, jobs: Sequence[Job]) -> None:
    """Keep the analyses and the stopping sites in step when muon relaxations' records go.

    Each analysis workspace holding one of the relaxations loses it as
    ``Remove from analysis`` would take it out: its grouping is cleared and a
    summary pin taken from it removed
    (:func:`~mufinder.services.analysis_workspaces.release_and_reconcile_relaxations`).
    A failure there is logged and never undoes the removal.
    """

    # Deferred: both modules reach this one through the project service.
    from mufinder.services.analysis_workspaces import release_and_reconcile_relaxations
    from mufinder.services.stopping_sites import reconcile_stopping_sites

    has_muon_relaxation = any(job.workflow_stage == WorkflowStage.MUON_RELAXATION for job in jobs)
    if has_muon_relaxation:
        release_and_reconcile_relaxations(document, jobs)
        return
    if any(job.workflow_stage == WorkflowStage.UEP for job in jobs):
        try:
            reconcile_stopping_sites(document)
        except Exception:  # noqa: BLE001 - the job change stands; the records catch up on next reconcile.
            LOGGER.exception("Could not reconcile stopping sites after UEP job change")


def job_runs_and_results(document: ProjectDocument, job_id: UUID) -> tuple[list[UUID], set[UUID]]:
    """Return the ids of ``job_id``'s runs and of every result they hold or produced.

    A result belongs to the job when one of its runs points at it, or when it
    names one of those runs as its own.
    """

    run_ids = [run.id for run in document.runs.values() if run.job_id == job_id]
    run_id_set = set(run_ids)
    result_ids = {
        result.id for result in document.results.values() if result.calculation_run_id in run_id_set
    }
    result_ids.update(
        run.result_id
        for run in document.runs.values()
        if run.job_id == job_id and run.result_id is not None
    )
    return run_ids, result_ids


def _run_directly(op: Callable[[], object], _description: str) -> object:
    return op()


@dataclass(frozen=True, slots=True)
class JobCleanupItem:
    """One unit of a clean-up plan: a directory and the job records removed with it.

    ``directory`` is ``None`` when there are no files on disk to deal with.
    Archived files move into ``<archive_root>/removed_from_workflow``, or next to
    ``directory`` when ``archive_root`` is ``None``. An item with a ``refusal``
    is never cleaned: its files and records are kept. ``label`` names the item
    in messages and ``key`` is the caller's handle on it (a row key or a cutoff).
    ``releases`` names jobs that stay in the project but stop using the folder when
    the item goes, so they do not keep it.
    """

    label: str
    jobs: tuple[Job, ...] = ()
    directory: Path | None = None
    archive_root: Path | None = None
    refusal: str | None = None
    key: object = None
    releases: frozenset[UUID] = frozenset()


@dataclass(frozen=True, slots=True)
class JobCleanupFailure:
    """Why an item was not cleaned: an ownership ``refusal`` or a filesystem ``error``."""

    item: JobCleanupItem
    refusal: str | None = None
    error: OSError | None = None

    @property
    def reason(self) -> str:
        """Return why, in words, whichever of the two it was."""

        if self.refusal is not None:
            return self.refusal.removeprefix(f"- {self.item.label}: ")
        return plain_error(self.error) if self.error is not None else "it was not cleaned"


@dataclass(frozen=True, slots=True)
class JobCleanupKept:
    """A folder left in place while its item's records went, and why, for one and for several."""

    item: JobCleanupItem
    directory: Path
    because: tuple[str, str]
    label: str


@dataclass(frozen=True, slots=True)
class JobCleanupOutcome:
    """What :meth:`JobFileCleanup.execute` did, in the order it did it.

    ``cleaned`` holds every item whose records went, ``kept`` those of them whose
    folder stayed. ``cancelled`` means ``choose_disposition`` returned ``None``
    to one of the questions, all asked before anything changed: nothing in the
    plan changed, and ``cleaned`` is empty.
    """

    cleaned: tuple[JobCleanupItem, ...] = ()
    failures: tuple[JobCleanupFailure, ...] = ()
    cancelled: bool = False
    deleted: tuple[Path, ...] = ()
    archived: tuple[Path, ...] = ()
    kept: tuple[JobCleanupKept, ...] = ()

    @property
    def kept_folders(self) -> tuple[KeptFolder, ...]:
        """Return each folder that stayed, with why."""

        folders = {entry.directory: entry for entry in self.kept}
        return tuple(KeptFolder(entry.label, entry.because) for entry in folders.values())

    @property
    def completed(self) -> bool:
        """Whether every item of the plan was cleaned."""

        return not self.cancelled and not self.failures


def _is_detached_cutoff_job(job: Job, bound: Collection[UUID]) -> bool:
    """Return whether ``job`` is an unbound ``defined`` cutoff job.

    Such a job finds by name whichever folder later ran that cutoff, with
    nothing there of its own, so it does not claim or block that exact folder.
    """

    return (
        job.workflow_stage == WorkflowStage.CONVERGENCE_CUTOFF
        and job.status == JobStatus.DEFINED
        and job.id not in bound
        and IMPORTED_JOB_TAG not in (job.tags or ())
    )


class _FolderOverlapIndex:
    """Path-prefix index answering folder-overlap queries in O(path depth).

    Two resolved ``Path`` objects overlap iff they are equal or one is an
    ancestor of the other (``other in folder.parents`` or
    ``folder in other.parents``). Keying dictionaries by ``Path`` reuses
    ``pathlib``'s platform-native equality and hashing (case-insensitive on
    Windows, exact on POSIX), matching ``Path.is_relative_to`` without an
    O(N × M) pair scan.
    """

    __slots__ = ("_bound", "_exact_all", "_exact_blocking", "_strict_descendants")

    def __init__(
        self,
        folders_in_use: Iterable[tuple[Job, Path]],
        bound: Collection[UUID],
    ) -> None:
        self._bound = bound if isinstance(bound, (set, frozenset)) else frozenset(bound)
        self._exact_all: dict[Path, set[UUID]] = {}
        self._exact_blocking: dict[Path, set[UUID]] = {}
        self._strict_descendants: dict[Path, set[UUID]] = {}
        for job, resolved in folders_in_use:
            self.add(job, resolved)

    def add(self, job: Job, resolved: Path) -> None:
        """Index ``job`` at its resolved folder ``resolved``."""

        job_id = job.id
        self._exact_all.setdefault(resolved, set()).add(job_id)
        if not _is_detached_cutoff_job(job, self._bound):
            self._exact_blocking.setdefault(resolved, set()).add(job_id)
        for ancestor in resolved.parents:
            self._strict_descendants.setdefault(ancestor, set()).add(job_id)

    def another_job_uses(
        self,
        folder: Path,
        *,
        together: Collection[UUID] = (),
        extra_together: Callable[[], Collection[UUID]] | None = None,
    ) -> bool:
        """Return whether an indexed job outside ``together`` overlaps ``folder``.

        ``extra_together`` is evaluated at most once and only when a job outside
        ``together`` actually overlaps ``folder``.
        """

        base = together if isinstance(together, (set, frozenset)) else set(together)
        resolved_together: set[UUID] | frozenset[UUID] | None = None

        def has_outsider(owners: set[UUID] | None) -> bool:
            nonlocal resolved_together
            if not owners or owners.issubset(base):
                return False
            if extra_together is None:
                return True
            if resolved_together is None:
                resolved_together = base | set(extra_together())
            return not owners.issubset(resolved_together)

        if has_outsider(self._exact_blocking.get(folder)):
            return True
        if has_outsider(self._strict_descendants.get(folder)):
            return True
        for ancestor in folder.parents:
            if has_outsider(self._exact_all.get(ancestor)):
                return True
        return False


@dataclass(slots=True)
class FolderOwnershipSnapshot:
    """Snapshot of job folder claims taken once for a batch submission."""

    _folders_in_use: list[tuple[Job, Path]]
    _bound: frozenset[UUID]
    _outputs: OutputDirectories | None = None
    _children_by_parent: dict[Path, dict[str, set[UUID]]] = field(default_factory=dict)
    _overlap_index: _FolderOverlapIndex | None = field(default=None, init=False, repr=False)

    @property
    def bound(self) -> frozenset[UUID]:
        """Return the job IDs bound by any definition in this snapshot."""

        return self._bound

    def _index(self) -> _FolderOverlapIndex:
        if self._overlap_index is None:
            self._overlap_index = _FolderOverlapIndex(self._folders_in_use, self._bound)
        return self._overlap_index

    def _child_owners(self, parent: Path) -> dict[str, set[UUID]]:
        parent_resolved = resolved_path(parent)
        cached = self._children_by_parent.get(parent_resolved)
        if cached is not None:
            return cached
        owners: dict[str, set[UUID]] = {}
        for other, resolved in self._folders_in_use:
            if _is_detached_cutoff_job(other, self._bound):
                continue
            if resolved != parent_resolved and resolved.is_relative_to(parent_resolved):
                child = resolved.relative_to(parent_resolved).parts[0]
                owners.setdefault(child, set()).add(other.id)
        self._children_by_parent[parent_resolved] = owners
        return owners

    def record_claim(self, job: Job, directory: Path) -> None:
        """Record a job planned during the current submission in this snapshot.

        Resolving ``directory`` catches symlink aliases whose target folder a
        later row in the same batch would otherwise claim under its real name.
        """

        resolved = resolved_path(directory)
        self._folders_in_use.append((job, resolved))
        if self._overlap_index is not None:
            self._overlap_index.add(job, resolved)
        for parent_resolved, owners in self._children_by_parent.items():
            if resolved != parent_resolved and resolved.is_relative_to(parent_resolved):
                child = resolved.relative_to(parent_resolved).parts[0]
                owners.setdefault(child, set()).add(job.id)

    def claimed_names(self, parent: Path, *, together: Collection[UUID] = ()) -> set[str]:
        """Return child folder names under ``parent`` claimed by jobs outside ``together``."""

        child_owners = self._child_owners(parent)
        if not together:
            return set(child_owners)
        together_set = together if isinstance(together, (set, frozenset)) else set(together)
        return {name for name, owners in child_owners.items() if not owners.issubset(together_set)}

    def folder_used_by_another_job(
        self, directory: Path, *, together: Collection[UUID] = ()
    ) -> bool:
        """Return whether a job outside ``together`` uses ``directory`` in this snapshot."""

        if self._outputs is not None and self._outputs.overlaps(directory):
            return True
        return self._index().another_job_uses(resolved_path(directory), together=together)


class JobFileCleanup:
    """Plans and runs job-file clean-up for the current project document."""

    #: Back-off, in seconds, between retries of a filesystem operation that
    #: another process holds a transient lock on.
    FILESYSTEM_RETRY_DELAYS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)

    def __init__(
        self,
        *,
        document_getter: Callable[[], ProjectDocument | None],
        job_output_directory: Callable[[Job], Path | None],
        job_seed_name: Callable[[Job], str],
        active_run_by_job: MutableMapping[UUID, UUID] | None = None,
        run_file_op: FileOpRunner = _run_directly,
        planned_jobs: Callable[[], Iterable[Job]] = tuple,
    ) -> None:
        self._document_getter = document_getter
        # Jobs a submission has planned but not created yet: their folders count as in use.
        self._planned_jobs = planned_jobs
        self._job_output_directory = job_output_directory
        self._job_seed_name = job_seed_name
        self._active_run_by_job = active_run_by_job if active_run_by_job is not None else {}
        self._run_file_op = run_file_op
        # Waiting removals: jobs whose row went while their cancel was unconfirmed,
        # each with the very record held, so a project opened again holds none.
        self._waiting_removals: dict[UUID, Job] = {}
        # The folder name each waiting removal's row gave it, before it was unbound.
        self._waiting_folders: dict[UUID, str] = {}

    # --- planning ---

    def plan_item(
        self,
        jobs: Sequence[Job],
        *,
        label: str | None = None,
        archive_root: Path | None = None,
        check_ownership: bool = False,
        key: object = None,
    ) -> JobCleanupItem:
        """Return the clean-up item for ``jobs``, whose directory is that of the first job.

        The directory is kept only when it exists. With ``check_ownership``, the
        item is refused when another job still uses the directory; the jobs
        given are cleaned together, so they may share it.
        """

        jobs = tuple(jobs)
        owner = jobs[0] if jobs else None
        directory = self._job_output_directory(owner) if owner is not None else None
        refusal = None
        if check_ownership and owner is not None:
            refusal = self.directory_ownership_refusals(
                [owner],
                shared_with={job.id for job in jobs},
                check_remote=False,
            ).get(owner.id)
        return JobCleanupItem(
            label=label if label is not None else (owner.label if owner is not None else ""),
            jobs=jobs,
            directory=directory if self.directory_on_disk(directory) else None,
            archive_root=archive_root,
            refusal=refusal,
            key=key,
        )

    def directory_on_disk(self, directory: Path | None) -> bool:
        """Return whether a clean-up has anything to deal with at ``directory``.

        True for a folder that exists, and for a dangling link or a missing folder
        behind a link, which have to reach the refusal instead of reading as absent.
        """

        document = self._document_getter()
        if directory is None or document is None:
            return directory is not None and directory.exists()
        return job_directory_on_disk(document.project_root, directory)

    def directory_ownership_refusals(
        self,
        jobs: Sequence[Job],
        *,
        shared_with: Collection[UUID] = (),
        check_remote: bool = True,
    ) -> dict[UUID, str]:
        """Return, per job id, why deleting that job's directories would be unsafe.

        A job is refused when its local directory is not strictly inside
        ``<project>/files/<stage>/``, is reached through a link, is not where a
        job of its workflow belongs, is not named after the job's seed, or is
        used by another job (the same directory, or one inside it); and, with
        ``check_remote``, when its remote directory is not named after the seed
        or another job on the same cluster uses it or a directory inside it.
        Jobs in ``shared_with`` may share a directory without causing a
        refusal: they are being cleaned together, or the caller knows they
        share it by design (a Quantum Corrections phonon job with the legacy
        singlepoint an older project ran in its directory).
        """

        document = self._document_getter()
        if document is None or not jobs:
            return {}
        files_root = (document.project_root / "files").resolve()
        outputs = OutputDirectories(document)

        def local_directory(job: Job) -> Path | None:
            directory = self._job_output_directory(job)
            return resolved_path(directory) if directory is not None else None

        def remote_directory(job: Job) -> tuple[str, str] | None:
            target = (job.execution_target or "").strip().casefold()
            directory = (job.remote_directory or "").strip()
            if not target or target == "local" or not directory:
                return None
            return target, posixpath.normpath(directory)

        shared_set = (
            shared_with if isinstance(shared_with, (set, frozenset)) else frozenset(shared_with)
        )
        local_by_id: dict[UUID, Path | None] = {}
        local_at_or_below: dict[Path, set[UUID]] = {}
        remote_others: list[tuple[UUID, tuple[str, str]]] = []
        for other in document.jobs.values():
            other_local = local_directory(other)
            local_by_id[other.id] = other_local
            if other_local is not None:
                local_at_or_below.setdefault(other_local, set()).add(other.id)
                for ancestor in other_local.parents:
                    local_at_or_below.setdefault(ancestor, set()).add(other.id)
            if check_remote and (other_remote := remote_directory(other)) is not None:
                remote_others.append((other.id, other_remote))
        refusals: dict[UUID, str] = {}
        for job in jobs:
            seed = self._job_seed_name(job)
            raw_local = self._job_output_directory(job)
            local = (
                local_by_id[job.id]
                if job.id in local_by_id
                else (resolved_path(raw_local) if raw_local is not None else None)
            )
            remote = remote_directory(job)
            reason = ""
            if outputs.blocks_job(job) or (raw_local is not None and outputs.overlaps(raw_local)):
                reason = "its saved output folder is unsafe or ambiguous"
            elif local is not None:
                if (
                    not local.is_relative_to(files_root)
                    or len(local.relative_to(files_root).parts) < 2
                ):
                    reason = f"its output folder is outside the project's job folders ({local})"
                elif unsafe := job_directory_refusal(document.project_root, job, raw_local):
                    reason = unsafe
                elif foreign := job_directory_foreign(document.project_root, job, raw_local):
                    reason = foreign
                elif local.name != seed:
                    reason = f"its output folder is not named after the job ({local})"
                elif (owners := local_at_or_below.get(local)) and any(
                    owner_id != job.id and owner_id not in shared_set for owner_id in owners
                ):
                    reason = f"another job uses the same output folder ({local})"
            if not reason and check_remote and remote is not None:
                cluster, path = remote
                if posixpath.basename(path) != seed:
                    reason = f"its cluster directory is not named after the job ({path})"
                elif any(
                    other_id != job.id
                    and other_id not in shared_set
                    and other_remote[0] == cluster
                    and (
                        other_remote[1] == path
                        or other_remote[1].startswith(path.rstrip("/") + "/")
                    )
                    for other_id, other_remote in remote_others
                ):
                    reason = f"another job uses the same cluster directory ({path})"
            if reason:
                refusals[job.id] = f"- {job.label}: {reason}"
        return refusals

    # --- execution ---

    def execute(
        self,
        plan: Sequence[JobCleanupItem],
        *,
        choose_disposition: Callable[[JobCleanupItem], FileDisposition | None],
        stop_on_error: bool,
        before_going: Callable[[list[JobCleanupItem]], None] | None = None,
        check_first: Callable[[JobCleanupItem], bool] | None = None,
        wait_for: Collection[UUID] = (),
    ) -> JobCleanupOutcome:
        """Clean each item of ``plan`` and return what happened.

        Every question is asked before anything changes. First, for each item
        whose files are on disk, ``choose_disposition`` says whether to delete
        or archive them, until it answers with an ``*_all`` disposition, which
        applies to every later item (:meth:`_ask_dispositions`). ``None``
        cancels: nothing in the plan changes, and the outcome is ``cancelled``
        with nothing cleaned. Then the items are cleaned with those answers, in
        order, except that items whose folders overlap are taken one after
        another. An item whose folder goes with an earlier item's (the same
        folder, or one inside it) is not asked about and goes the same way.

        A refused item, or one whose files cannot be updated, keeps its files
        and records and is reported; with ``stop_on_error`` the plan stops there,
        and no question is asked about the items after a refused one. An item
        whose files were not on disk when the questions were asked but are when
        its turn comes is never asked about then: it keeps its files and records
        and is reported, so the user can remove it again.
        An item whose folder is not its alone is not offered to
        ``choose_disposition``: the folder stays and is reported as kept, and
        jobs of other items in ``plan`` do not count unless they are refused,
        since the rest go together. Every other item's job records are deleted.

        ``before_going`` is given each item going ahead once, before that
        item's files or job records change, so a caller can stop a
        still-running job only once its removal is certain. Each item answered
        for which ``check_first`` is true (one whose ``before_going`` stops a
        job) has its folder checked with :meth:`file_update_error` once every
        question is answered and before any item changes: one that fails is
        reported with that error and keeps its files and records, and so does
        every other item with its ``key`` (another folder of its row),
        unreported. Then, without ``stop_on_error``, ``before_going`` is given
        in one call, before any item changes, every item going ahead that has
        no folder, or whose folder was answered for or kept (another job uses
        it, or it is not the item's own): with nothing between their calls, a
        job it stops cannot free a place for another job it is about to stop.
        Every other item going ahead (one whose folder was not on disk when
        the questions were asked, or that holds an archive folder an earlier
        answer moves files into), and every item with ``stop_on_error``, is
        given to it alone at its turn, just before it changes. An item that
        stays for a reason found only then (a file operation that fails
        anyway, such as a file another program holds) keeps what
        ``before_going`` did.

        ``wait_for`` names the jobs whose cancellation ``before_going`` asked
        for. When such a job's item goes and the cancellation is not yet
        confirmed (:func:`~mufinder.services.job_monitoring.cancellation_confirmed`),
        its record is held instead of deleted (:meth:`awaits_removal`), bound to
        no row, until :meth:`settle_removal` deletes it.
        """

        ordered = _overlapping_folders_together(plan)
        kept_when_asked: set[int] = set()
        answers = self._ask_dispositions(
            ordered, choose_disposition, stop_on_error=stop_on_error, kept=kept_when_asked
        )
        if answers is None:
            return JobCleanupOutcome(cancelled=True)

        cleaned: list[JobCleanupItem] = []
        failures: list[JobCleanupFailure] = []
        deleted: list[Path] = []
        archived: list[Path] = []
        archive_destinations: list[Path] = []
        kept: list[JobCleanupKept] = []
        together = {
            job_id
            for item in plan
            if item.refusal is None and self._folder_refusal(item) is None
            for job_id in ({job.id for job in item.jobs} | item.releases)
        }
        bound = self._bound_job_ids()
        gone_ahead: set[int] = set()

        def go_ahead(*items: JobCleanupItem) -> None:
            fresh: list[JobCleanupItem] = []
            for item in items:
                if id(item) not in gone_ahead:
                    gone_ahead.add(id(item))
                    fresh.append(item)
            if before_going is not None and fresh:
                before_going(fresh)

        # The jobs whose records went: the stopping sites follow them once, at the end.
        removed_jobs: list[Job] = []

        def outcome(*, cancelled: bool = False) -> JobCleanupOutcome:
            document = self._document_getter()
            if document is not None and removed_jobs:
                _reconcile_stopping_sites(document, removed_jobs)
            return JobCleanupOutcome(
                tuple(cleaned),
                tuple(failures),
                cancelled,
                tuple(deleted),
                tuple(archived),
                # A later item of the plan may have taken a folder an earlier one left.
                tuple(entry for entry in kept if entry.directory.exists()),
            )

        # Every check before anything changes: an item that fails it is reported,
        # and the other items with its key (its row's other folders) stay with it.
        refused_by_check: dict[int, OSError] = {}
        held_keys: list[object] = []
        for item in ordered:
            disposition = answers.get(id(item))
            if (
                check_first is None
                or disposition is None
                or item.refusal is not None
                or item.directory is None
                or not check_first(item)
            ):
                continue
            try:
                error = self.file_update_error(item, disposition)
            except OSError as exc:
                error = exc
            if error is not None:
                refused_by_check[id(item)] = error
                if item.key is not None and item.key not in held_keys:
                    held_keys.append(item.key)

        if not stop_on_error:
            # The items with no folder, or whose folder was answered for or kept, together.
            go_ahead(
                *(
                    item
                    for item in ordered
                    if item.refusal is None
                    and (
                        item.directory is None or id(item) in answers or id(item) in kept_when_asked
                    )
                    and id(item) not in refused_by_check
                    and (item.key is None or item.key not in held_keys)
                    and self._folder_refusal(item) is None
                )
            )

        for item in ordered:
            if item.refusal is not None:
                failures.append(JobCleanupFailure(item, refusal=item.refusal))
                if stop_on_error:
                    break
                continue
            if (error := refused_by_check.get(id(item))) is not None:
                failures.append(JobCleanupFailure(item, error=error))
                together -= {job.id for job in item.jobs} | item.releases
                if stop_on_error:
                    break
                continue
            if item.key is not None and item.key in held_keys:
                # Another folder of its row failed the check: it stays, untouched, unreported.
                together -= {job.id for job in item.jobs} | item.releases
                continue
            # Checked again here: an earlier item may already have deleted or
            # archived a directory this one shares (a reconfigured relaxation
            # row's old and replacement jobs use one folder).
            if item.directory is not None and self.directory_on_disk(item.directory):
                refusal = self._folder_refusal(item)
                if refusal is not None:
                    failures.append(JobCleanupFailure(item, refusal=refusal))
                    together -= {job.id for job in item.jobs} | item.releases
                    if stop_on_error:
                        break
                    continue
                because = self._folder_kept_because(item, together, bound)
                if because is None and any(
                    destination.is_relative_to(resolved_path(item.directory))
                    for destination in archive_destinations
                ):
                    because = KEPT_FOR_AN_ARCHIVE
                if because is not None:
                    document = self._document_getter()
                    label = (
                        job_directory_label(document.project_root, item.directory)
                        if document is not None
                        else item.directory.name
                    )
                    kept.append(JobCleanupKept(item, item.directory, because, label))
                else:
                    disposition = answers.get(id(item))
                    if disposition is None:
                        # Its files appeared after the questions were asked: no question
                        # now, once things have started to change; the item stays.
                        failures.append(
                            JobCleanupFailure(item, refusal=f"- {item.label}: {FILES_APPEARED}")
                        )
                        together -= {job.id for job in item.jobs} | item.releases
                        if stop_on_error:
                            break
                        continue
                    go_ahead(item)
                    try:
                        if disposition in _DELETE_DISPOSITIONS:
                            self.delete_path(item.directory)
                            deleted.append(item.directory)
                        else:
                            destination = self.archive_directory(item.directory, item.archive_root)
                            archive_destinations.append(resolved_path(destination))
                            archived.append(item.directory)
                    except OSError as exc:
                        failures.append(JobCleanupFailure(item, error=exc))
                        # Staying now, so a later item must not delete what holds it.
                        together -= {job.id for job in item.jobs} | item.releases
                        if stop_on_error:
                            break
                        continue
            go_ahead(item)
            for job in item.jobs:
                if job.id in wait_for and not cancellation_confirmed(job):
                    self._hold_for_removal(job)
                else:
                    self.delete_job_records(job.id, reconcile=False)
                removed_jobs.append(job)
            cleaned.append(item)
        return outcome()

    def _ask_dispositions(
        self,
        plan: Sequence[JobCleanupItem],
        choose_disposition: Callable[[JobCleanupItem], FileDisposition | None],
        *,
        stop_on_error: bool,
        kept: set[int] | None = None,
    ) -> dict[int, FileDisposition] | None:
        """Ask what to do with the files of each item of ``plan``; ``None`` when one was cancelled.

        Returns each answer by the item's ``id``. Nothing changes. An item is asked
        about as :meth:`execute` would deal with it: not when it is refused, has
        no files on disk, or keeps a folder that is not its own or that holds a
        folder an earlier answer moves; and not when an earlier answer deletes or
        moves a folder holding its own, whose answer it takes. Once an answer is
        an ``*_all`` one, it is every later item's. With ``stop_on_error`` no
        item after a refused one is asked about, since the plan stops there.
        The ``id`` of each item not asked about because its folder stays (it is
        not its own, or another job uses it) is added to ``kept``.
        """

        together = {
            job_id
            for item in plan
            if item.refusal is None and self._folder_refusal(item) is None
            for job_id in ({job.id for job in item.jobs} | item.releases)
        }
        bound = self._bound_job_ids()
        answers: dict[int, FileDisposition] = {}
        going: list[tuple[Path, FileDisposition]] = []
        archive_folders: list[Path] = []
        shared: FileDisposition | None = None
        for item in plan:
            refused = item.refusal is not None or self._folder_refusal(item) is not None
            if refused and stop_on_error:
                break
            if refused or item.directory is None or not self.directory_on_disk(item.directory):
                continue
            folder = resolved_path(item.directory)
            covering = next(
                (answer for going_folder, answer in going if folder.is_relative_to(going_folder)),
                None,
            )
            if covering is not None:
                answers[id(item)] = covering
                continue
            if self._folder_kept_because(item, together, bound) is not None:
                if kept is not None:
                    kept.add(id(item))
                continue
            if any(archive_folder.is_relative_to(folder) for archive_folder in archive_folders):
                continue
            answer = shared or choose_disposition(item)
            if answer is None:
                return None
            if answer in _APPLY_TO_ALL_DISPOSITIONS:
                shared = answer
            answers[id(item)] = answer
            going.append((folder, answer))
            if answer not in _DELETE_DISPOSITIONS:
                root = item.archive_root if item.archive_root is not None else item.directory.parent
                archive_folders.append(resolved_path(root / ARCHIVE_FOLDER_NAME))
        return answers

    def _folder_refusal(self, item: JobCleanupItem) -> str | None:
        """Return why ``item``'s folder has to stay with the item, whichever route planned it."""

        document = self._document_getter()
        if document is None or item.directory is None:
            return None
        reason = job_directory_link_refusal(document.project_root, item.directory)
        return f"- {item.label}: {reason}" if reason is not None else None

    def _folder_kept_because(
        self, item: JobCleanupItem, together: Collection[UUID], bound: Collection[UUID]
    ) -> tuple[str, str] | None:
        """Return why ``item``'s sound folder is not its to delete, or ``None``.

        Checked on every item, since not every route asks for the ownership check.
        Another job shares it when their folders are the same or one holds the other.
        The one job that does not count is a detached cutoff job in this very folder: a
        project may hold one, unbound and ``defined``, finding by its name the folder of
        whichever job later ran that cutoff, with nothing there of its own.
        """

        document = self._document_getter()
        if document is None or item.directory is None:
            return None
        owner = item.jobs[0] if item.jobs else None
        if OutputDirectories(document).overlaps(item.directory):
            return KEPT_FOR_ANOTHER_JOB
        if job_directory_refusal(document.project_root, owner, item.directory):
            return KEPT_AS_NOT_ITS_OWN
        if self._another_job_uses(
            resolved_path(item.directory), self._folders_in_use(), together, bound
        ):
            return KEPT_FOR_ANOTHER_JOB
        if job_directory_foreign(document.project_root, owner, item.directory):
            return KEPT_IN_ANOTHER_PLACE
        return None

    def _folders_in_use(self) -> list[tuple[Job, Path]]:
        """Return each job with the folder it uses, resolved, planned jobs included.

        A saved name leading out of its place (``..`` reads as a whole workflow's folder)
        says nothing about who uses what, so that job is left out. A link or a
        trailing-space alias still counts as use of the resolved folder.
        """

        document = self._document_getter()
        if document is None:
            return []
        folders: list[tuple[Job, Path]] = []
        for job in (*document.jobs.values(), *self._planned_jobs()):
            directory = self._job_output_directory(job)
            if directory is None:
                continue
            if job_directory_refusal(
                document.project_root, job, directory, checking_claim=True
            ) and not job_directory_link_refusal(document.project_root, directory):
                continue
            folders.append((job, resolved_path(directory)))
        return folders

    @staticmethod
    def _another_job_uses(
        folder: Path,
        folders_in_use: Sequence[tuple[Job, Path]],
        together: Collection[UUID],
        bound: Collection[UUID],
    ) -> bool:
        """Return whether a job outside ``together`` uses ``folder``, or one holding or inside it.

        The one job that does not count is a detached cutoff job in this very folder: see
        :meth:`_folder_kept_because`.
        """

        for other, resolved in folders_in_use:
            if other.id in together:
                continue
            if resolved == folder and _is_detached_cutoff_job(other, bound):
                continue
            if resolved.is_relative_to(folder) or folder.is_relative_to(resolved):
                return True
        return False

    def folder_used_by_another_job(
        self, directory: Path, *, together: Collection[UUID] = ()
    ) -> bool:
        """Return whether a job outside ``together`` uses ``directory``.

        The check a removal makes before a folder goes and a submission makes before writing
        into one.
        """

        document = self._document_getter()
        if document is not None and OutputDirectories(document).overlaps(directory):
            return True
        return self._another_job_uses(
            resolved_path(directory), self._folders_in_use(), together, self._bound_job_ids()
        )

    def snapshot_folder_ownership(self) -> FolderOwnershipSnapshot:
        """Capture every job's resolved folder and bound IDs once for batch planning."""

        document = self._document_getter()
        return FolderOwnershipSnapshot(
            list(self._folders_in_use()),
            frozenset(self._bound_job_ids()),
            OutputDirectories(document) if document is not None else None,
        )

    def claimed_folder_names(self, parent: Path, *, together: Collection[UUID] = ()) -> set[str]:
        """Return child folder names under ``parent`` claimed by jobs outside ``together``.

        Uses :meth:`_folders_in_use` whether or not a folder is currently on
        disk, so planning a new job under ``parent`` avoids every seed name
        that :meth:`jobs_in_another_jobs_folder` would refuse.
        """

        return self.snapshot_folder_ownership().claimed_names(parent, together=together)

    def jobs_in_another_jobs_folder(
        self, jobs: Sequence[Job], *, together: Callable[[Job], Collection[UUID]]
    ) -> list[Job]:
        """Return those of ``jobs`` whose folder a job outside ``together(job)`` uses."""

        if not jobs:
            return []
        folders_in_use = self._folders_in_use()
        index = _FolderOverlapIndex(folders_in_use, self._bound_job_ids())
        resolved_by_job = {job.id: resolved for job, resolved in folders_in_use}
        document = self._document_getter()
        outputs = OutputDirectories(document) if document is not None else None
        refused: list[Job] = []
        for job in jobs:
            if outputs is not None and outputs.blocks_job(job):
                refused.append(job)
                continue
            folder = resolved_by_job.get(job.id)
            if folder is None:
                directory = self._job_output_directory(job)
                if directory is None:
                    continue
                folder = resolved_path(directory)
            if (outputs is not None and outputs.overlaps(folder)) or index.another_job_uses(
                folder,
                together=(job.id,),
                extra_together=partial(together, job),
            ):
                refused.append(job)
        return refused

    def unbound_job_names(
        self, stage: WorkflowStage, *, bound: Collection[UUID] | None = None
    ) -> set[str]:
        """Return the folder names ``stage``'s active or ended jobs no definition binds may use.

        Such a job (a removed row's job whose record was kept) finds its folder by
        its label once one of that name exists, may still run in its remote
        folder (named after its seed) and, while it is a waiting removal, ran in
        the folder its row gave it, so a new job must take none of these names.
        A ``defined`` job no definition binds (one a reset detached) has nothing
        there and leaves its name free.
        """

        document = self._document_getter()
        if document is None:
            return set()
        bound_ids = self._bound_job_ids() if bound is None else bound
        names: set[str] = set()
        for job in document.jobs.values():
            if (
                job.workflow_stage != stage
                or job.status not in {JobStatus.ACTIVE, JobStatus.ENDED}
                or job.id in bound_ids
            ):
                continue
            names.add(job.label)
            if seed := remote_directory_seed_name(job):
                names.add(seed)
            if self.awaits_removal(job.id) and (folder := self._waiting_folders.get(job.id)):
                names.add(folder)
        return names

    def _bound_job_ids(self) -> set[UUID]:
        """Return the jobs some definition's mappings bind."""

        document = self._document_getter()
        if document is None:
            return set()
        return {
            document_job.id
            for definition in document.calculations.values()
            for mapping_name in DEFINITION_JOB_MAPPINGS
            if isinstance(mapping := definition.parameters.get(mapping_name, {}), dict)
            for value in mapping.values()
            if (document_job := _job_by_text_id(document.jobs, value)) is not None
        }

    def delete_job_records(self, job_id: UUID, *, reconcile: bool = True) -> None:
        """Delete a job with its runs and results, and unbind it from every definition.

        A site relaxed by one of the job's runs loses that relaxation. The
        stopping sites follow a removed muon relaxation unless ``reconcile`` is
        false, for a caller that removes several jobs and reconciles once.
        """

        document = self._document_getter()
        if document is None:
            return

        run_ids, result_ids = job_runs_and_results(document, job_id)
        self._release_job(document, job_id, run_ids)
        for result_id in result_ids:
            document.results.pop(result_id, None)
        for run_id in run_ids:
            document.runs.pop(run_id, None)

        self._active_run_by_job.pop(job_id, None)
        self._waiting_removals.pop(job_id, None)
        self._waiting_folders.pop(job_id, None)
        job = document.jobs.pop(job_id, None)
        if reconcile and job is not None:
            _reconcile_stopping_sites(document, [job])

    @staticmethod
    def _release_job(document: ProjectDocument, job_id: UUID, run_ids: Sequence[UUID]) -> None:
        """Unbind ``job_id`` from every definition and take its runs' relaxations off their sites."""

        run_id_set = set(run_ids)
        for site in document.sites.values():
            if site.relaxation_run_id in run_id_set:
                site.clear_relaxation()
        target = str(job_id)
        for definition in document.calculations.values():
            for mapping_name in DEFINITION_JOB_MAPPINGS:
                mapping = definition.parameters.get(mapping_name, {})
                if not isinstance(mapping, dict):
                    continue
                stale_keys = [key for key, value in mapping.items() if str(value) == target]
                for key in stale_keys:
                    mapping.pop(key, None)

    # --- waiting removals ---

    def _hold_for_removal(self, job: Job) -> None:
        """Keep ``job``'s record, bound to no row, until its cancellation is confirmed.

        Its row is going: the job is unbound from every definition, its runs'
        relaxations leave their sites and its results go, as when its records are
        deleted, while the job and its runs stay until :meth:`settle_removal`
        deletes them. Its caller reconciles the stopping sites once it is done.
        """

        document = self._document_getter()
        if document is None:
            return
        # The folder its row gave it, read while a definition still binds it.
        if (folder := self._job_output_directory(job)) is not None:
            self._waiting_folders[job.id] = folder.name
        run_ids, result_ids = job_runs_and_results(document, job.id)
        self._release_job(document, job.id, run_ids)
        # Its results go with its row; its runs stay with the record (one is still active).
        for result_id in result_ids:
            document.results.pop(result_id, None)
        for run_id in run_ids:
            if (run := document.runs.get(run_id)) is not None and run.result_id in result_ids:
                run.result_id = None
        # Entries of another project's jobs (one opened since) can never match again.
        for job_id in [job_id for job_id in self._waiting_removals if job_id not in document.jobs]:
            del self._waiting_removals[job_id]
            self._waiting_folders.pop(job_id, None)
        self._waiting_removals[job.id] = job

    def awaits_removal(self, job_id: UUID) -> bool:
        """Return whether ``job_id`` is a waiting removal: its row went, its cancel is unconfirmed.

        Held in memory only, so a project opened again, even this one, holds none:
        its records are then ordinary jobs bound to no row.
        """

        document = self._document_getter()
        held = self._waiting_removals.get(job_id)
        return held is not None and document is not None and document.jobs.get(job_id) is held

    def settle_removal(self, job_id: UUID, *, output_complete: bool = False) -> bool:
        """Delete a waiting removal's records once its cancellation is confirmed; say whether.

        It is confirmed when the job is neither active nor awaiting a cluster's
        answer (:func:`~mufinder.services.job_monitoring.cancellation_confirmed`),
        or when ``output_complete``: its run has finished, so nothing is left to
        cancel. Any other job is left alone.
        """

        document = self._document_getter()
        if document is None or not self.awaits_removal(job_id):
            return False
        if not output_complete and not cancellation_confirmed(document.jobs[job_id]):
            return False
        self.delete_job_records(job_id)
        return True

    # --- filesystem operations ---

    def file_update_error(
        self, item: JobCleanupItem, disposition: FileDisposition
    ) -> OSError | None:
        """Return the error deleting or moving ``item``'s folder would meet, or ``None``.

        A permission check, made before anything changes, through the file-op
        runner: deleting needs write access to the folder holding it and to
        it and every folder inside it; moving needs write access to the folder
        holding it and to the archive folder (or the nearest folder that exists
        on its way), on the same file system, and, on Linux, to the folder itself. A folder that holds
        nothing needs no write access of its own. It changes nothing,
        so it cannot foresee a file another program holds or a disk that fills
        up meanwhile; :meth:`delete_path` and :meth:`archive_directory` still
        raise those.
        """

        directory = item.directory
        if directory is None:
            return None
        if disposition in _DELETE_DISPOSITIONS:
            check = partial(_delete_permission_error, directory)
        else:
            check = partial(
                _move_permission_error, directory, _archive_folder(directory, item.archive_root)
            )
        return self._run_file_op(check, f"Checking {directory.name}…")  # type: ignore[return-value]

    def delete_path(self, path: Path) -> None:
        """Delete a file or directory tree, retrying through transient locks.

        Raises ``OSError`` when it still cannot be deleted.
        """

        if path.is_dir():
            op = lambda: self.retry_filesystem_op(  # noqa: E731
                lambda: shutil.rmtree(path, onexc=_force_writable_and_retry)
            )
        else:
            op = lambda: self.retry_filesystem_op(path.unlink)  # noqa: E731
        self._run_file_op(op, f"Deleting {path.name}…")

    def archive_directory(self, source: Path, archive_root: Path | None) -> Path:
        """Move ``source`` into ``<archive_root>/removed_from_workflow`` and return where it went.

        ``archive_root`` defaults to the folder holding ``source``. A name
        already taken there gets a numeric suffix.
        """

        archive_folder = _archive_folder(source, archive_root)
        archive_folder.mkdir(parents=True, exist_ok=True)
        destination = _unique_destination(archive_folder / source.name)
        self._run_file_op(
            lambda: self.retry_filesystem_op(lambda: source.rename(destination)),
            f"Archiving {source.name}…",
        )
        return destination

    @classmethod
    def retry_filesystem_op(cls, op: Callable[[], object]) -> None:
        """Run ``op``, retrying with short back-off while it raises ``PermissionError``.

        OneDrive sync, antivirus scanners and the Windows search indexer hold
        transient handles that produce ``PermissionError`` ([WinError 5]); the
        retries (about 2 s in all) clear the common case. A missing path counts
        as done. The last attempt's error propagates.
        """

        for delay in cls.FILESYSTEM_RETRY_DELAYS:
            try:
                op()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                time.sleep(delay)
        try:
            op()
        except FileNotFoundError:
            pass

    @staticmethod
    def clear_directory_contents(directory: Path) -> None:
        """Delete a job directory's contents except its ``.cell``/``.param`` inputs.

        A job directory is named after the job's seed, so CASTEP's relaxed
        ``{seed}-out.cell`` is recognised by exact name and deleted with the
        rest of the run's output; every other ``.cell``/``.param`` is kept, so a
        seed that itself ends in ``-out`` keeps its input. A symlink is removed
        as a link, never followed into what it points at.
        """

        output_cell = f"{directory.name}-out.cell".casefold()
        for child in directory.iterdir():
            if (
                child.is_file()
                and child.suffix.lower() in {".cell", ".param"}
                and child.name.casefold() != output_cell
            ):
                continue
            if child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()


def _job_by_text_id(jobs: Mapping[UUID, Job], value: object) -> Job | None:
    try:
        return jobs.get(UUID(str(value)))
    except ValueError:
        return None


def _overlapping_folders_together(plan: Sequence[JobCleanupItem]) -> list[JobCleanupItem]:
    """Return ``plan`` with each item followed by all those linked to it by overlapping folders.

    Followed through: ``outer/a`` brings ``outer``, and ``outer`` brings ``outer/b``.
    """

    folders = [
        resolved_path(item.directory) if item.directory is not None else None for item in plan
    ]
    ordered: list[JobCleanupItem] = []
    placed: set[int] = set()
    for first in range(len(plan)):
        waiting = [first] if first not in placed else []
        placed.update(waiting)
        while waiting:
            index = waiting.pop(0)
            ordered.append(plan[index])
            folder = folders[index]
            if folder is None:
                continue
            for other_index, other in enumerate(folders):
                if (
                    other_index not in placed
                    and other is not None
                    and (other.is_relative_to(folder) or folder.is_relative_to(other))
                ):
                    placed.add(other_index)
                    waiting.append(other_index)
    return ordered


#: The ``shutil.rmtree`` primitives that take a path alone, so a failed one can be
#: run again on that path: deleting a file or an empty folder.
_RETRYABLE_REMOVALS = frozenset({os.unlink, os.remove, os.rmdir})


def _force_writable_and_retry(func, path, exc_info) -> None:
    # shutil.rmtree onexc handler: Windows refuses to delete read-only files
    # (CASTEP often marks output read-only) and raises PermissionError. Add the
    # write bit, keeping the others, and retry a failed delete once; if that
    # fails too, the old mode is put back and the retry's error propagates.
    # Anything else (opening or listing a folder, which needs more than a path,
    # or a link, whose mode change would reach its target) propagates as the
    # original error to the retry loop.
    exc = exc_info[1] if isinstance(exc_info, tuple) else exc_info
    if not isinstance(exc, PermissionError) or func not in _RETRYABLE_REMOVALS:
        raise exc
    try:
        mode = os.lstat(path).st_mode
        if stat.S_ISLNK(mode):
            raise exc
        os.chmod(path, stat.S_IMODE(mode) | stat.S_IWRITE)
    except OSError:
        raise exc from None
    try:
        func(path)
    except OSError:
        with contextlib.suppress(OSError):
            os.chmod(path, stat.S_IMODE(mode))
        raise


def _archive_folder(source: Path, archive_root: Path | None) -> Path:
    """Return the folder ``source`` moves into, inside ``archive_root`` or beside ``source``."""

    return (archive_root if archive_root is not None else source.parent) / ARCHIVE_FOLDER_NAME


#: Adding, deleting or renaming an entry of a folder needs both.
_WRITE_IN_FOLDER = os.W_OK | os.X_OK


def _permission_error(path: Path) -> PermissionError:
    return PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))


def _delete_permission_error(directory: Path) -> PermissionError | None:
    """Return the error deleting ``directory`` would meet for want of permission, or ``None``.

    ``shutil.rmtree`` lists every folder of the tree and deletes its entries (an
    empty folder needs no write access of its own), then the folder holding
    ``directory`` loses its entry. A link is deleted as a link and
    never followed. On Windows ``os.access`` counts every folder writable, as deleting
    there needs: a read-only file is made writable as it is deleted.
    """

    if not os.access(directory.parent, _WRITE_IN_FOLDER):
        return _permission_error(directory.parent)
    if directory.is_symlink() or not directory.is_dir():
        return None
    unlisted: list[OSError] = []
    for folder, folders, files in os.walk(directory, onerror=unlisted.append):
        # Listed; passed through and written to only when it has entries to delete.
        needed = os.R_OK | (_WRITE_IN_FOLDER if folders or files else 0)
        if not os.access(folder, needed):
            return _permission_error(Path(folder))
    for error in unlisted:
        if isinstance(error, PermissionError):
            return _permission_error(Path(error.filename or directory))
    return None


def _move_permission_error(directory: Path, archive_folder: Path) -> OSError | None:
    """Return the error moving ``directory`` into ``archive_folder`` would meet, or ``None``.

    For want of permission, because a file stands where the archive folder would
    be made, or because the two are on different file systems: the move is a rename, which takes the entry out of the folder holding
    ``directory`` and adds one to ``archive_folder``, created first when it is
    missing. On Linux a folder moved to another folder has its ``..`` entry
    rewritten, which needs write access to the folder itself.
    """

    if not os.access(directory.parent, _WRITE_IN_FOLDER):
        return _permission_error(directory.parent)
    if (
        sys.platform.startswith("linux")
        and directory.is_dir()
        and not directory.is_symlink()
        and not os.access(directory, os.W_OK)
    ):
        return _permission_error(directory)
    existing = archive_folder
    while not existing.exists() and existing.parent != existing:
        existing = existing.parent
    if not existing.is_dir():
        # A file where the archive folder, or a folder on its way, would be made.
        return OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(existing))
    if not os.access(existing, _WRITE_IN_FOLDER):
        return _permission_error(existing)
    if os.stat(existing).st_dev != os.stat(directory).st_dev:
        # A rename cannot cross to another file system.
        return OSError(errno.EXDEV, os.strerror(errno.EXDEV), str(existing))
    return None


def _unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    suffix = 1
    while True:
        candidate = path.parent / f"{path.name}_{suffix}"
        if not candidate.exists():
            return candidate
        suffix += 1
