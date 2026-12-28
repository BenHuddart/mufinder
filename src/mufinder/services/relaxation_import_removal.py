"""Remove an imported CASTEP relaxation, or refuse because something needs it.

An imported relaxation owns the only copy of its results: the ``.castep``, the
relaxed cell, and the archive of the originals all live in its job directory and
exist nowhere else in the project. Removing one is therefore irreversible in a
way that removing a natively-run relaxation is not — that one can be re-run.

So removal is refused while anything still points at the site, run, job or
structure. The scan behind that refusal is the substance of this module, and it
has to be **wider than the two obvious workflows**: a reference it misses does
not become a warning, it becomes a dangling id in a saved project.

Referrers checked, and where each keeps its ids:

===============================  =========================================
Referrer                         Stored as
===============================  =========================================
Quantum Corrections, TS, NEB     ``CalculationDefinition.input_site_ids``
Any definition's inputs          ``CalculationDefinition.input_structure_ids``
Comparison tables                ``ComparisonTable.dft_structure_ids`` and
                                 ``experimental_structure_id``
Energy-barrier path sources      ``ui_state["energy_barriers_form"]``,
                                 ``generated_sources`` entries
===============================  =========================================

Relaxation-analysis workspaces do not block removal: removing an imported
relaxation takes it out of every workspace holding it via
:func:`~mufinder.services.analysis_workspaces.release_removed_relaxations`,
clearing any applied grouping and unpinning any Muon Sites summary pin taken
from that workspace.

The muon-relaxation definition that *owns* the imported rows is deliberately not
treated as a referrer: it is the thing being removed from, not a dependant.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import errno
import os
from pathlib import Path
import shutil
from typing import Any, Sequence
from uuid import UUID

from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.text import plain_error, plural
from mufinder.persistence.codec import uuid_or_none
from mufinder.services.analysis_workspaces import release_and_reconcile_relaxation_ids
from mufinder.services.job_paths import (
    OutputDirectories,
    job_directory_label,
    job_directory_misplaced,
    job_directory_refusal,
    resolved_path,
)
from mufinder.services.relaxation_import import seed_is_usable
from mufinder.services.relaxation_import_commit import IMPORT_ACTIONS

#: Provenance action for one removal. ``services.journal`` renders nothing for
#: an action it does not know, so a matching journal builder is required.
REMOVAL_ACTION = "remove_imported_relaxations"

_ENERGY_BARRIER_FORM_KEY = "energy_barriers_form"


@dataclass(frozen=True, slots=True)
class ImportedRelaxationRef:
    """The entities one imported relaxation owns."""

    site_id: UUID
    job_id: UUID
    run_id: UUID | None = None
    result_id: UUID | None = None
    structure_id: UUID | None = None
    label: str = ""

    def entity_ids(self) -> set[UUID]:
        """Return every id another entity could point at."""

        return {
            value
            for value in (self.site_id, self.job_id, self.run_id, self.result_id, self.structure_id)
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class RemovalPlan:
    """What removing a set of imported relaxations would do."""

    targets: tuple[ImportedRelaxationRef, ...] = ()
    #: User-facing descriptions of what still needs these entities. Non-empty
    #: means the removal must be refused.
    blockers: tuple[str, ...] = ()
    #: Each target job's folder, as the project resolves it.
    job_directories: Mapping[UUID, Path] = field(default_factory=dict)
    #: Target jobs whose folder another import also uses: their records go and
    #: the folder stays, until the last import using it goes.
    kept_job_ids: frozenset[UUID] = frozenset()
    #: Target jobs whose saved name leads out of their place: their records go and
    #: nothing on disk is touched.
    misplaced_job_ids: frozenset[UUID] = frozenset()
    #: The folders of every other job, none of which a removal may touch.
    other_job_directories: Mapping[UUID, Path] = field(default_factory=dict)
    #: Why a target's folder is not one this removal may delete. Non-empty means
    #: the removal must be refused and nothing goes.
    unsafe: tuple[str, ...] = ()
    #: Target jobs the project no longer held when the plan was made: their
    #: site, run, result and structure records go and nothing on disk is
    #: touched, because without the job nothing says which folder is theirs.
    orphaned_job_ids: frozenset[UUID] = frozenset()

    @property
    def directories(self) -> tuple[Path, ...]:
        """Return the folders the removal deletes."""

        return _folders_to_delete(self.job_directories, self.kept_job_ids | self.misplaced_job_ids)

    @property
    def kept_directories(self) -> tuple[Path, ...]:
        """Return the folders that stay because another import also uses them."""

        return tuple(dict.fromkeys(self.job_directories[job_id] for job_id in self.kept_job_ids))

    @property
    def allowed(self) -> bool:
        """Return whether the removal may proceed."""

        return bool(self.targets) and not self.blockers and not self.unsafe


@dataclass(frozen=True, slots=True)
class RemovalOutcome:
    """What one removal actually did."""

    removed: int = 0
    errors: list[str] = field(default_factory=list)
    #: The removal's provenance record, for the caller to persist. Returned
    #: rather than appended to the document, because appending only reaches
    #: memory: ``provenance.jsonl`` is append-only through
    #: ``ProjectService.append_provenance`` and ``save_project`` never rewrites
    #: it, so a record appended here would vanish on reload. ``None`` when
    #: nothing was removed.
    provenance: ProvenanceRecord | None = None
    #: The folders that actually went, and those that stayed because another
    #: import also uses them.
    deleted_directories: tuple[Path, ...] = ()
    kept_directories: tuple[Path, ...] = ()
    #: The folders left alone because a saved name led to them.
    misplaced_directories: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class BatchContents:
    """What removing one import batch would take, and what it would leave.

    ``targets`` are the relaxations a removal takes. One whose job the project
    no longer holds is among them, but only its records go: without the job
    nothing says which folder is its own, so its files stay where they are
    (:attr:`RemovalPlan.orphaned_job_ids`). ``left`` holds the batch's sites a
    removal leaves exactly as they are, with why: those with no run or job id,
    and those whose job is no longer an imported job.
    """

    targets: tuple[ImportedRelaxationRef, ...] = ()
    left: tuple[LeftSite, ...] = ()


@dataclass(frozen=True, slots=True)
class LeftSite:
    """A site of an import batch that removing the batch leaves, and why."""

    site_id: UUID
    label: str
    #: :data:`NO_JOB` or :data:`NOT_IMPORTED`.
    reason: str


#: The site has no relaxation run, or its run names no job.
NO_JOB = "no_job"
#: The site's job is in the project but no longer carries the imported tag.
NOT_IMPORTED = "not_imported"


def import_batches(document: Any) -> list[tuple[str, int, UUID]]:
    """Return ``(label, count, batch_id)`` for every import batch, oldest first.

    A label names the source folder and when it was imported, since one folder
    can be imported more than once. A batch whose record is missing comes last.
    ``count`` is how many relaxations removing the batch would remove, the
    :attr:`BatchContents.targets`, so it matches the removal's confirmation; a
    batch none of whose relaxations can be removed is still listed, with 0.
    """

    counts: dict[str, int] = {}
    for site in document.sites.values():
        raw = site.properties.get("import_batch_id")
        if raw:
            removable = _batch_ref(document, site) is not None
            counts[str(raw)] = counts.get(str(raw), 0) + int(removable)

    labels: dict[str, str] = {}
    order: dict[str, float] = {}
    for record in document.provenance:
        if record.action not in IMPORT_ACTIONS:
            continue
        raw_batch = record.parameters.get("batch_id")
        source = record.parameters.get("source_folder")
        if raw_batch:
            folder = Path(str(source)).name if source else "imported batch"
            when = record.timestamp.astimezone()
            labels[str(raw_batch)] = f"{folder}, imported {when:%d %b %Y at %H:%M:%S}"
            order[str(raw_batch)] = when.timestamp()

    batches: list[tuple[float, str, int, UUID]] = []
    for raw_batch, count in counts.items():
        try:
            batch_id = UUID(raw_batch)
        except ValueError:
            continue
        batches.append(
            (
                order.get(raw_batch, float("inf")),
                labels.get(raw_batch, "imported batch"),
                count,
                batch_id,
            )
        )
    batches.sort(key=lambda item: item[:2])
    return [(label, count, batch_id) for _when, label, count, batch_id in batches]


def _site_ref(document: Any, site: Any) -> ImportedRelaxationRef | None:
    """Return the entities an imported site's run owns, or ``None`` when it has no run or job."""

    run = document.runs.get(site.relaxation_run_id) if site.relaxation_run_id else None
    if run is None or run.job_id is None:
        return None
    result = document.results.get(run.result_id) if run.result_id else None
    structure_id = (
        result.derived_structure_ids[0]
        if result is not None and result.derived_structure_ids
        else None
    )
    return ImportedRelaxationRef(
        site_id=site.id,
        job_id=run.job_id,
        run_id=run.id,
        result_id=result.id if result is not None else None,
        structure_id=structure_id,
        label=site.label,
    )


def _batch_ref(document: Any, site: Any) -> ImportedRelaxationRef | None:
    """Return the site's relaxation when removing its batch would remove it, else ``None``.

    The same test :func:`remove_imported_relaxations` applies at the deletion:
    the run's job is an imported job, or the project no longer holds it at all.
    A job that is there but no longer imported is left, because removing it
    could take a job MuFinder ran.
    """

    ref = _site_ref(document, site)
    if ref is None:
        return None
    job = document.jobs.get(ref.job_id)
    if job is not None and IMPORTED_JOB_TAG not in (job.tags or ()):
        return None
    return ref


def _in_batch(site: Any, batch_id: UUID) -> bool:
    return str(site.properties.get("import_batch_id", "")) == str(batch_id)


def imported_relaxations_in_batch(document: Any, batch_id: UUID) -> list[ImportedRelaxationRef]:
    """Return the imported relaxations belonging to one import batch.

    Every site of the batch with a run and a job id, whether or not the project
    still holds that job; :func:`batch_contents` says which of them a removal
    would take.
    """

    return [
        ref
        for site in document.sites.values()
        if _in_batch(site, batch_id) and (ref := _site_ref(document, site)) is not None
    ]


def batch_contents(document: Any, batch_id: UUID) -> BatchContents:
    """Split one import batch into the relaxations a removal takes and the sites it leaves."""

    targets: list[ImportedRelaxationRef] = []
    left: list[LeftSite] = []
    for site in document.sites.values():
        if not _in_batch(site, batch_id):
            continue
        ref = _batch_ref(document, site)
        if ref is not None:
            targets.append(ref)
            continue
        reason = NOT_IMPORTED if _site_ref(document, site) is not None else NO_JOB
        left.append(LeftSite(site.id, site.label, reason))
    return BatchContents(targets=tuple(targets), left=tuple(left))


def _definition_owns_targets(definition: Any, targets: set[UUID]) -> bool:
    """Return whether ``definition`` is the muon-relaxation owner, not a referrer."""

    return definition.workflow_stage == WorkflowStage.MUON_RELAXATION


def find_references(document: Any, targets: Sequence[ImportedRelaxationRef]) -> list[str]:
    """Return user-facing descriptions of everything still needing ``targets``.

    An empty list means removal is safe.
    """

    site_ids = {ref.site_id for ref in targets}
    structure_ids = {ref.structure_id for ref in targets if ref.structure_id is not None}
    job_ids = {ref.job_id for ref in targets}
    run_ids = {ref.run_id for ref in targets if ref.run_id is not None}
    all_ids = set().union(*(ref.entity_ids() for ref in targets)) if targets else set()

    references: list[str] = []

    for definition in document.calculations.values():
        if _definition_owns_targets(definition, all_ids):
            continue
        if site_ids.intersection(definition.input_site_ids) or structure_ids.intersection(
            definition.input_structure_ids
        ):
            references.append(
                f"{definition.workflow_stage.value} calculation '{definition.calc_type}'"
            )

    for table in document.comparison_tables.values():
        if structure_ids.intersection(table.dft_structure_ids) or (
            table.experimental_structure_id in structure_ids
        ):
            references.append(f"comparison table '{table.label}'")

    form = document.ui_state.get(_ENERGY_BARRIER_FORM_KEY)
    if isinstance(form, dict):
        sources = form.get("generated_sources")
        if isinstance(sources, list):
            for entry in sources:
                if not isinstance(entry, dict):
                    continue
                referenced = {
                    uuid_or_none(entry.get(key))
                    for key in (
                        "reactant_site_id",
                        "product_site_id",
                        "reactant_run_id",
                        "product_run_id",
                        "reactant_job_id",
                        "product_job_id",
                        "reactant_structure_id",
                        "product_structure_id",
                    )
                }
                if referenced.intersection(site_ids | run_ids | job_ids | structure_ids):
                    references.append(
                        f"energy-barrier path '{entry.get('label', entry.get('key', 'path'))}'"
                    )

    # Stable, de-duplicated: one referrer can reference several targets.
    return list(dict.fromkeys(references))


def _folder_refusal(
    document: Any,
    ref: ImportedRelaxationRef,
    directory: Path,
    other_job_directories: Mapping[UUID, Path],
) -> str | None:
    """Return why ``directory`` is not this relaxation's own folder to delete, or ``None``.

    It has to be strictly inside the job's charge folder, be the folder the import
    recorded writing to, and be no other job's. An imported folder holds the only
    copy of its results, and of any other job's it might turn out to be. A saved name
    that leads out of its place is not refused: :func:`jobs_with_misplaced_folders`
    leaves that folder alone, and nothing in the app could correct the name.
    """

    job = document.jobs.get(ref.job_id)
    if job is None:
        return None
    if job_directory_misplaced(document.project_root, job, directory):
        return None
    reason = job_directory_refusal(document.project_root, job, directory)
    if reason is not None:
        return reason
    resolved = resolved_path(directory)
    # An import always has its charge folder: <files>/<workflow>/<charge>/<job>.
    if len(resolved.relative_to(document.project_root.resolve() / "files").parts) != 3:
        return f"its folder is not inside its charge folder ({directory.name!r})"
    if not _folder_recorded(document, ref.job_id, directory):
        return f"its folder is not the one its files were written to ({directory.name!r})"
    for other_id, other in other_job_directories.items():
        if other_id == ref.job_id:
            continue
        # A saved name leading out of its place (``..`` reads as a whole workflow's
        # folder) says nothing about who uses what.
        if job_directory_misplaced(
            document.project_root, document.jobs.get(other_id), other, checking_claim=True
        ):
            continue
        other_resolved = resolved_path(other)
        if other_resolved == resolved and _is_import_of(document, other_id, other):
            continue  # Another import of the same files: its records can go separately.
        if other_resolved.is_relative_to(resolved) or resolved.is_relative_to(other_resolved):
            return f"another job uses its folder ({directory.name!r})"
    return None


def _backslash_import_file(project_root: Path, directory: Path, raw: str) -> bool:
    """Distinguish a literal POSIX seed from Windows seed-relative evidence."""

    seed = directory.name
    if not seed_is_usable(seed):
        return False
    filenames = {f"{seed}{suffix}" for suffix in (".castep", "-out.cell", ".cell", ".param")}
    if "\\" in seed:
        return any(raw == f"{seed}/{filename}" for filename in filenames)
    if ":" in seed or raw not in {f"{seed}\\{filename}" for filename in filenames}:
        return False
    if os.path.lexists(project_root / raw) or os.path.lexists(directory.parent / raw):
        return False
    path = directory / raw.split("\\")[1]
    return path.is_file() and not path.is_symlink()


def _folder_recorded(document: Any, job_id: UUID, directory: Path) -> bool:
    """Return whether a job's results record its files being written to this folder."""

    for run in document.runs.values():
        if run.job_id != job_id or run.result_id is None:
            continue
        result = document.results.get(run.result_id)
        if result is None:
            continue
        for name in result.output_files:
            if not name:
                continue
            if os.name != "nt" and "\\" in name:
                if _backslash_import_file(document.project_root, directory, name):
                    return True
            elif Path(name).parts[:1] == (directory.name,):
                return True
    return False


def _is_import_of(document: Any, job_id: UUID, folder: Path) -> bool:
    """Return whether a job is an imported one that recorded writing to ``folder``."""

    job = document.jobs.get(job_id)
    return (
        job is not None
        and IMPORTED_JOB_TAG in (job.tags or ())
        and _folder_recorded(document, job_id, folder)
    )


def _folders_to_delete(
    job_directories: Mapping[UUID, Path], kept_job_ids: frozenset[UUID]
) -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            path for job_id, path in job_directories.items() if job_id not in kept_job_ids
        )
    )


def jobs_with_misplaced_folders(
    document: Any, job_directories: Mapping[UUID, Path]
) -> frozenset[UUID]:
    """Return the target jobs whose saved name leads out of their place."""

    return frozenset(
        job_id
        for job_id, path in job_directories.items()
        if job_directory_misplaced(document.project_root, document.jobs.get(job_id), path)
    )


def jobs_keeping_their_folder(
    job_directories: Mapping[UUID, Path], other_job_directories: Mapping[UUID, Path]
) -> frozenset[UUID]:
    """Return the target jobs whose folder a job outside the removal also uses.

    Read after :func:`unsafe_directories` has passed, so such a job is an import.
    """

    others = {resolved_path(path) for path in other_job_directories.values()}
    return frozenset(
        job_id for job_id, path in job_directories.items() if resolved_path(path) in others
    )


def unsafe_directories(
    document: Any,
    targets: Sequence[ImportedRelaxationRef],
    job_directories: Mapping[UUID, Path],
    other_job_directories: Mapping[UUID, Path],
) -> tuple[str, ...]:
    """Return a line per target whose folder may not be deleted."""

    lines: list[str] = []
    target_directories = dict(job_directories)
    outputs = OutputDirectories(document)
    for ref in targets:
        directory = job_directories.get(ref.job_id)
        job = document.jobs.get(ref.job_id)
        if (job is not None and outputs.blocks_job(job)) or (
            directory is not None and outputs.overlaps(directory)
        ):
            lines.append(f"{ref.label}: its saved output folder is unsafe or ambiguous")
            continue
        if directory is None:
            continue
        others = {
            **other_job_directories,
            **{key: value for key, value in target_directories.items() if key != ref.job_id},
        }
        reason = _folder_refusal(document, ref, directory, others)
        if reason is not None:
            lines.append(f"{ref.label}: {reason}")
    return tuple(lines)


def plan_removal(
    document: Any,
    targets: Sequence[ImportedRelaxationRef],
    *,
    job_directories: Mapping[UUID, Path] | None = None,
    other_job_directories: Mapping[UUID, Path] | None = None,
) -> RemovalPlan:
    """Describe what removing ``targets`` would do, or why it cannot happen."""

    directories = {
        ref.job_id: path
        for ref in targets
        if (path := (job_directories or {}).get(ref.job_id)) is not None
    }
    others = dict(other_job_directories or {})
    unsafe = unsafe_directories(document, targets, directories, others)
    misplaced = jobs_with_misplaced_folders(document, directories)
    return RemovalPlan(
        targets=tuple(targets),
        blockers=tuple(find_references(document, targets)),
        job_directories=directories,
        kept_job_ids=(
            frozenset() if unsafe else jobs_keeping_their_folder(directories, others) - misplaced
        ),
        misplaced_job_ids=misplaced,
        other_job_directories=others,
        unsafe=unsafe,
        orphaned_job_ids=frozenset(
            ref.job_id
            for ref in targets
            if ref.job_id not in document.jobs and ref.job_id not in directories
        ),
    )


def remove_imported_relaxations(
    document: Any,
    plan: RemovalPlan,
    *,
    batch_id: UUID | None = None,
    delete_files: bool = True,
    delete_folder: Callable[[Path], object] | None = None,
    on_records_removed: Callable[[], None] | None = None,
) -> RemovalOutcome:
    """Delete the entities and files in ``plan``.

    Refuses outright when the plan is not :attr:`~RemovalPlan.allowed`, so a
    caller cannot skip the reference check by constructing a plan by hand.

    Only jobs still carrying the imported tag are removed. That guard matters
    because the ids in a plan are resolved before any confirmation dialog: if
    something has changed underneath in the meantime, the honest outcome is to
    remove nothing rather than to delete a job MuFinder itself ran.

    ``delete_folder`` deletes one job folder, raising ``OSError`` when it cannot;
    without it the folder is deleted directly. A window passes
    ``JobFileCleanup.delete_path``, which keeps its event loop running, so an
    autosave can happen while a folder is deleted. ``on_records_removed`` is
    called once the records are gone and before any folder is touched, for the
    caller to drop what still points at them. It is not called when nothing was
    removed.
    """

    if not plan.allowed:
        return RemovalOutcome(
            removed=0,
            errors=["Removal was refused because something still references these relaxations."],
        )
    # Checked again at the deletion, not only at planning: a confirmation dialog
    # sits between the two, and a plan can be built by hand.
    unsafe = unsafe_directories(
        document, plan.targets, plan.job_directories, plan.other_job_directories
    )
    if unsafe:
        return RemovalOutcome(removed=0, errors=list(unsafe))
    misplaced = jobs_with_misplaced_folders(document, plan.job_directories)
    kept = jobs_keeping_their_folder(plan.job_directories, plan.other_job_directories) - misplaced

    errors: list[str] = []
    removed = 0
    removed_labels: list[str] = []
    removed_job_ids: set[UUID] = set()

    for ref in plan.targets:
        job = document.jobs.get(ref.job_id)
        if ref.job_id in plan.orphaned_job_ids:
            # Its job was already gone when planned: the records go, no folder is touched.
            if job is not None:
                errors.append(f"'{ref.label}' was not removed: its job changed after the check.")
                continue
        elif job is None or IMPORTED_JOB_TAG not in (job.tags or ()):
            errors.append(f"'{ref.label}' was not removed: its job is no longer an imported job.")
            continue

        document.jobs.pop(ref.job_id, None)
        document.sites.pop(ref.site_id, None)
        if ref.run_id is not None:
            document.runs.pop(ref.run_id, None)
        if ref.result_id is not None:
            document.results.pop(ref.result_id, None)
        if ref.structure_id is not None:
            document.structures.pop(ref.structure_id, None)
        removed += 1
        removed_labels.append(ref.label)
        removed_job_ids.add(ref.job_id)

    if removed_job_ids:
        release_and_reconcile_relaxation_ids(document, removed_job_ids)
        if on_records_removed is not None:
            on_records_removed()

    deleted: list[Path] = []
    undeleted: list[Path] = []
    if delete_files:
        # A target that was not removed keeps its folder, whoever else it shares it with.
        staying = {
            resolved_path(path)
            for job_id, path in plan.job_directories.items()
            if job_id not in removed_job_ids
        }
        for directory in _folders_to_delete(plan.job_directories, kept | misplaced):
            if not directory.exists() or resolved_path(directory) in staying:
                continue
            try:
                if not directory.is_dir():
                    # A file in the folder's place is not the import's to delete.
                    raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR))
                (delete_folder or shutil.rmtree)(directory)
            except OSError as exc:
                undeleted.append(directory)
                errors.append(f"Could not delete {directory.name}: {plain_error(exc)}.")
            else:
                deleted.append(directory)
    kept_directories = tuple(dict.fromkeys(plan.job_directories[job] for job in kept))
    misplaced_directories = tuple(dict.fromkeys(plan.job_directories[job] for job in misplaced))

    record: ProvenanceRecord | None = None
    if removed:
        record = ProvenanceRecord(
            action=REMOVAL_ACTION,
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            actor="user",
            description=f"Removed {plural(removed, 'imported muon relaxation')}",
            parameters={
                "batch_id": str(batch_id) if batch_id is not None else None,
                "labels": removed_labels,
                "deleted_files": bool(delete_files),
                "directories": [str(path) for path in deleted],
                "kept_directories": [str(path) for path in kept_directories],
                "undeleted_directories": [str(path) for path in undeleted],
                "misplaced_directories": [
                    job_directory_label(document.project_root, path)
                    for path in misplaced_directories
                ],
            },
            input_entity_ids=[ref.site_id for ref in plan.targets],
        )

    return RemovalOutcome(
        removed=removed,
        errors=errors,
        provenance=record,
        deleted_directories=tuple(deleted),
        kept_directories=kept_directories,
        misplaced_directories=misplaced_directories,
    )


def detach_rows_from_definition(definition: Any, targets: Sequence[ImportedRelaxationRef]) -> int:
    """Drop removed rows and their job bindings from a muon-relaxation definition.

    Rows are matched on ``site_id`` rather than label: a label can be edited or
    suffixed for uniqueness, but the site id is the row's stable identity.
    """

    configuration = definition.parameters.get("configuration")
    if not isinstance(configuration, dict):
        return 0
    rows = configuration.get("rows")
    if not isinstance(rows, list):
        return 0

    site_ids = {str(ref.site_id) for ref in targets}
    keep = [row for row in rows if str(row.get("site_id", "")) not in site_ids]
    dropped_labels = {
        str(row.get("label", "")) for row in rows if str(row.get("site_id", "")) in site_ids
    }
    configuration["rows"] = keep

    job_ids = {str(ref.job_id) for ref in targets}
    for mapping_name in ("job_ids_by_label", "job_seed_names_by_label"):
        mapping = definition.parameters.get(mapping_name)
        if not isinstance(mapping, dict):
            continue
        for key in [
            key
            for key, value in mapping.items()
            if (mapping_name == "job_ids_by_label" and str(value) in job_ids)
            or (str(key).partition(":")[2] in dropped_labels)
        ]:
            mapping.pop(key, None)

    site_uuids = {ref.site_id for ref in targets}
    definition.input_site_ids = [
        site_id for site_id in definition.input_site_ids if site_id not in site_uuids
    ]
    return len(rows) - len(keep)


__all__ = [
    "unsafe_directories",
    "REMOVAL_ACTION",
    "BatchContents",
    "ImportedRelaxationRef",
    "LeftSite",
    "NOT_IMPORTED",
    "NO_JOB",
    "RemovalOutcome",
    "RemovalPlan",
    "batch_contents",
    "detach_rows_from_definition",
    "find_references",
    "import_batches",
    "imported_relaxations_in_batch",
    "plan_removal",
    "remove_imported_relaxations",
]
