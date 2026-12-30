"""Where a job's input and output files live on disk.

A job's directory is recorded on the calculation definition that owns it, in
one of several label or sweep-value mappings, so resolving it walks the
project's definitions. :func:`job_output_directory` returns that directory,
:func:`job_seed_name` the CASTEP seed inside it and :func:`job_output_files`
the standard output files present there.

Only the latest run of each job can claim an output in
:func:`conflicting_relaxation_outputs`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
import errno
import os
from pathlib import Path, PureWindowsPath
import posixpath
import stat
from typing import TYPE_CHECKING
from uuid import UUID

from mufinder.domain.charge_states import (
    MUON_RELAXATION_CALC_TYPES,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    is_muon_relaxation_calc_type,
    muon_charge_state_prefix,
    muon_relaxation_charge_state,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, as_aware_utc
from mufinder.domain.workflows import (
    DEFINITION_JOB_MAPPINGS,
    JOB_IDS_BY_LABEL,
    QUANTUM_SINGLEPOINT_JOB_MAPPING as QUANTUM_SINGLEPOINT_JOB_MAPPING,
    STANDARD_JOB_OUTPUT_SUFFIXES,
    SWEEP_JOB_MAPPING_KEYS,
    stage_spec,
)
from mufinder.services.job_results import latest_runs_by_job
from mufinder.workflow.naming import MAX_JOB_NAME_LENGTH, compact_suffixed_job_name, job_name

if TYPE_CHECKING:
    from mufinder.services.project_service import ProjectDocument

#: Resolves the seed name a quantum-corrections row's phonon job uses from its
#: definition and source key.
QuantumSeedName = Callable[[CalculationDefinition, str], str]

#: Definition mapping recording the seed a row's legacy singlepoint ran under,
#: written when the row's phonon job is given a fresh seed of its own. A legacy
#: singlepoint without an entry shares the row's seed from
#: ``job_seed_names_by_label``.
QUANTUM_SINGLEPOINT_SEED_MAPPING = "singlepoint_seed_names_by_label"

_QUANTUM_JOB_MAPPINGS = stage_spec(WorkflowStage.QUANTUM_CORRECTIONS).all_job_mapping_keys

#: Standard output file suffixes, in the order :func:`job_output_files` lists them.
#: MuFinder looks for a farmed NEB band under ``<seed>_farm001.ts``.
_OUTPUT_FILE_SUFFIXES = STANDARD_JOB_OUTPUT_SUFFIXES


def stored_output_directory(path: Path, project_root: Path) -> str:
    """Use portable separators inside the project and native paths outside it."""

    try:
        relative = path.relative_to(project_root)
    except ValueError:
        if path.anchor:
            return str(path)
        relative = path
    value = relative.as_posix()
    # relative_to never emits a leading "./". Reserve it for literal POSIX backslashes.
    return "./" + value if "\\" in value else value


def has_output_directory(definition: CalculationDefinition) -> bool:
    """Distinguish missing legacy metadata from an unusable saved path."""

    if not isinstance(definition.parameters, dict):
        return False
    raw = definition.parameters.get("output_directory")
    return raw is not None and (not isinstance(raw, str) or bool(raw.strip()))


def _existing_directory(root: Path, candidate: Path) -> bool:
    """Check each component without following links, including dangling links."""

    path = root
    for part in candidate.relative_to(root).parts:
        path /= part
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(path)
    return True


class OutputDirectories:
    """One snapshot of disputed roots, independent of job and row ownership."""

    def __init__(self, document: ProjectDocument) -> None:
        self.root = document.project_root
        self._disputed: set[Path] = set()
        self._paths: dict[str, Path | None] = {}
        self._unusable: list[CalculationDefinition] = []
        by_name: dict[str, list[CalculationDefinition]] = {}
        for definition in document.calculations.values():
            if not isinstance(definition.parameters, dict):
                continue
            raw = definition.parameters.get("output_directory")
            if isinstance(raw, str) and raw.strip():
                by_name.setdefault(raw, []).append(definition)
            elif has_output_directory(definition):
                self._unusable.append(definition)
        # Check each distinct spelling once, regardless of how many rows use it.
        for raw in by_name:
            self._paths[raw] = self._resolve(raw)
        if self._disputed:
            self._disputed.update({resolved_path(path) for path in self._disputed})
        for raw, path in self._paths.items():
            if path is None or self.overlaps(path):
                self._paths[raw] = None
                self._unusable.extend(by_name[raw])

    def blocks_job(self, job: Job) -> bool:
        """An unusable claim overrides earlier matches and label fallbacks."""

        for definition in self._unusable:
            params = definition.parameters
            labels = params.get("job_labels")
            if isinstance(labels, list) and job.label in labels:
                return True
            for name in DEFINITION_JOB_MAPPINGS:
                mapping = params.get(name)
                if isinstance(mapping, dict) and any(
                    str(value) == str(job.id) for value in mapping.values()
                ):
                    return True
        return False

    def _resolve(self, raw: str) -> Path | None:
        if "\0" in raw:
            return None
        if not raw.startswith("/") and "\\" not in raw and ":" not in raw and ".." not in raw:
            return self.root / raw
        native = Path(raw)
        if os.name != "nt" and raw.startswith("//"):
            return None
        if native.is_absolute():
            return native
        if raw.startswith("./") and "\\" in raw:
            return self.root / native if os.name != "nt" and ".." not in native.parts else None
        windows = PureWindowsPath(raw)
        if windows.anchor or ".." in windows.parts:
            return None
        literal = self.root / native
        if os.name == "nt" or "\\" not in raw:
            return literal
        nested = self.root.joinpath(*windows.parts)
        candidates = {literal, nested}
        try:
            existing = [path for path in candidates if _existing_directory(self.root, path)]
        except OSError:
            existing = []
        if len(existing) == 1:
            # Creating the missing spelling would make the established one ambiguous.
            self._disputed.update(candidates.difference(existing))
            return existing[0]
        self._disputed.update(candidates)
        return None

    def overlaps(self, directory: Path) -> bool:
        """Protect the possible roots, their children and folders containing them."""

        if not self._disputed:
            return False
        resolved = resolved_path(directory)
        return any(
            candidate.is_relative_to(root) or root.is_relative_to(candidate)
            for root in self._disputed
            for candidate in (directory, resolved)
        )

    def directory(self, definition: CalculationDefinition) -> Path | None:
        if not isinstance(definition.parameters, dict):
            return None
        raw = definition.parameters.get("output_directory")
        if not isinstance(raw, str) or not raw.strip():
            return None
        if raw in self._paths:
            return self._paths[raw]
        path = self._resolve(raw)
        return path if path is not None and not self.overlaps(path) else None


def definition_output_directory(
    document: ProjectDocument | None,
    definition: CalculationDefinition,
) -> Path | None:
    """Return the output directory ``definition`` records, resolved against the project root.

    Return None for absent, unsafe or ambiguous directories.
    """

    if document is None:
        return None
    return OutputDirectories(document).directory(definition)


def remote_directory_seed_name(job: Job) -> str:
    """Return the last component of the job's remote directory, or ``""``."""

    remote_directory = (job.remote_directory or "").strip()
    if not remote_directory:
        return ""
    seed_name = posixpath.basename(posixpath.normpath(remote_directory)).strip()
    return seed_name if seed_name not in {"", ".", "/"} else ""


def _key_for_job(mapping: Mapping[object, object], job: Job) -> str:
    return next((str(key) for key, value in mapping.items() if str(value) == str(job.id)), "")


def _path_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return False
        raise


def _path_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return False
        raise


def _path_is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return False
        raise


def _muon_relaxation_job_directory(base: Path, params: Mapping[str, object], job: Job) -> Path:
    job_ids_by_label = params.get("job_ids_by_label", {})
    matching_key = _key_for_job(job_ids_by_label, job) if isinstance(job_ids_by_label, dict) else ""
    prefix = (
        "positivemuon"
        if job.calc_type == MUON_RELAXATION_CALC_TYPES["positive_muon"]
        else "muonium"
    )
    seed_mapping = params.get("job_seed_names_by_label", {})
    seed_name = job.label
    if isinstance(seed_mapping, dict):
        raw_seed = seed_mapping.get(matching_key)
        if isinstance(raw_seed, str) and raw_seed.strip():
            # The folder that was written, if one has exactly this name: the trimmed
            # name is a different folder, possibly another job's. Otherwise trimmed,
            # as a saved seed with stray spaces has always been read.
            exact = _path_is_dir(base / prefix / raw_seed)
            seed_name = raw_seed if exact else raw_seed.strip()
    if seed_name == job.label:
        remote_seed = remote_directory_seed_name(job)
        if remote_seed:
            seed_name = remote_seed
    if seed_name == job.label:
        inferred_seed = job_name(prefix, job.label)
        inferred_path = base / prefix / inferred_seed
        if _path_exists(inferred_path) and _path_is_dir(inferred_path):
            seed_name = inferred_seed
    return base / prefix / seed_name


def job_output_directory(
    document: ProjectDocument | None,
    job: Job,
    *,
    quantum_seed_name: QuantumSeedName,
) -> Path | None:
    """Return the directory holding ``job``'s input and output files, or ``None``.

    The definitions are searched in project order. A definition claims the job
    through ``job_ids_by_cutoff`` or ``job_ids_by_grid`` (``<output>/<label>``),
    a quantum-corrections
    job mapping (``<output>/<seed>``, the seed from ``quantum_seed_name``; a
    legacy singlepoint job uses its own seed from
    ``singlepoint_seed_names_by_label`` when the row records one),
    ``job_ids_by_label`` (``<output>/<label>``, or
    ``<output>/<positivemuon|muonium>/<seed>`` for a muon relaxation) or
    ``job_labels`` when ``<output>/<label>`` exists. A job no definition claims
    falls back to the first existing directory among
    ``files/<stage>/<label>``, ``files/convergence_cutoff/<label>`` and
    ``files/<label>`` under the project root.
    """

    if document is None:
        return None

    outputs = OutputDirectories(document)
    if outputs.blocks_job(job):
        return None
    directory = _job_directory(document, job, quantum_seed_name, outputs)
    return directory if directory is not None and not outputs.overlaps(directory) else None


def _job_directory(
    document: ProjectDocument,
    job: Job,
    quantum_seed_name: QuantumSeedName | None,
    outputs: OutputDirectories,
) -> Path | None:
    for definition in document.calculations.values():
        params = definition.parameters
        if not isinstance(params, dict):
            continue
        for sweep_mapping_name in SWEEP_JOB_MAPPING_KEYS:
            sweep_job_ids = params.get(sweep_mapping_name, {})
            if isinstance(sweep_job_ids, dict) and str(job.id) in {
                str(value) for value in sweep_job_ids.values()
            }:
                base = outputs.directory(definition)
                if base is not None:
                    return base / job.label

        if definition.workflow_stage == WorkflowStage.QUANTUM_CORRECTIONS:
            base = outputs.directory(definition)
            if base is None:
                continue
            for mapping_name in _QUANTUM_JOB_MAPPINGS:
                mapping = params.get(mapping_name, {})
                if not isinstance(mapping, dict):
                    continue
                matching_key = _key_for_job(mapping, job)
                if not matching_key:
                    continue
                if quantum_seed_name is None:
                    return None
                if mapping_name == QUANTUM_SINGLEPOINT_JOB_MAPPING:
                    legacy_seeds = params.get(QUANTUM_SINGLEPOINT_SEED_MAPPING, {})
                    legacy_seed = (
                        legacy_seeds.get(matching_key) if isinstance(legacy_seeds, dict) else None
                    )
                    if isinstance(legacy_seed, str) and legacy_seed.strip():
                        return base / legacy_seed.strip()
                return base / quantum_seed_name(definition, matching_key)

        job_ids_by_label = params.get(JOB_IDS_BY_LABEL, {})
        if isinstance(job_ids_by_label, dict) and str(job.id) in {
            str(value) for value in job_ids_by_label.values()
        }:
            base = outputs.directory(definition)
            if base is not None:
                if (
                    definition.workflow_stage == WorkflowStage.MUON_RELAXATION
                    and is_muon_relaxation_calc_type(job.calc_type)
                ):
                    return _muon_relaxation_job_directory(base, params, job)
                return base / job.label

        labels = params.get("job_labels", [])
        if not isinstance(labels, list) or job.label not in labels:
            continue

        base = outputs.directory(definition)
        if base is None:
            continue
        candidate = base / job.label
        if _path_exists(candidate) and _path_is_dir(candidate):
            return candidate

    fallback_candidates = (
        document.project_root / "files" / job.workflow_stage.value / job.label,
        document.project_root / "files" / "convergence_cutoff" / job.label,
        document.project_root / "files" / job.label,
    )
    for fallback in fallback_candidates:
        if _path_exists(fallback) and _path_is_dir(fallback):
            return fallback
    return None


def resolved_path(path: Path) -> Path:
    """Return ``path`` resolved, or as written when it cannot be: a link cycle raises."""

    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path


def job_directory_link(project_root: Path, directory: Path) -> Path | None:
    """Return the first link on the way to ``directory`` below ``files/``, or ``None``.

    Read from the path as written, since resolving would look through the link. A path
    spelled from elsewhere that lands inside ``files/`` is walked back up to it. Links above
    ``files/``, such as a project opened by another spelling of its path, are the user's own
    arrangement of their disk and do not count.
    """

    files_root = project_root.resolve() / "files"
    for root in (project_root / "files", files_root):
        if directory.is_relative_to(root):
            current = root
            for part in directory.relative_to(root).parts:
                current = current / part
                if _path_is_symlink(current):
                    return current
            return None
    if not resolved_path(directory).is_relative_to(files_root):
        return None
    for path in (directory, *directory.parents):
        if resolved_path(path) == files_root:
            return None
        if _path_is_symlink(path):
            return path
    return None


def job_directory_on_disk(project_root: Path, directory: Path) -> bool:
    """Return whether there is anything at ``directory`` for a clean-up to deal with.

    A dangling link counts, and so does a missing folder reached through one: neither
    exists, and both have to be refused rather than read as nothing being there.
    """

    return _path_exists(directory) or job_directory_link(project_root, directory) is not None


def job_directory_link_refusal(project_root: Path, directory: Path) -> str | None:
    """Return why ``directory`` is a link or reached through one, or ``None``.

    Checked before resolving, which would look through it: a link is not the job's folder,
    whatever it points at, and deleting one neither removes nor refuses.
    """

    if _path_is_symlink(directory):
        return f"its folder is a link to somewhere else ({directory.name!r})"
    if (link := job_directory_link(project_root, directory)) is not None:
        return f"its folder is reached through a link ({link.name!r})"
    return None


def job_directory_refusal(
    project_root: Path, job: Job | None, directory: Path, *, checking_claim: bool = False
) -> str | None:
    """Return why ``directory`` must not be deleted as a job's own folder, or ``None``.

    The last check before any job folder goes, on every route. A job's folder comes
    from names saved in the project: ``.`` or ``..`` resolves to a folder holding every
    other job, an absolute name to a folder that is not the project's at all, and a link
    below ``files/`` to anywhere at all. So links are looked for before resolving, the
    place is checked once resolved, and a name alone is never enough.

    When checking another job's claim, a trailing-space alias still protects
    the resolved folder. Only the exact spelling may be used for deletion.
    """

    if ".." in directory.parts:
        return f"its folder name leads out of its own folder ({directory.name!r})"
    if (link_refusal := job_directory_link_refusal(project_root, directory)) is not None:
        return link_refusal
    resolved = resolved_path(directory)
    if not checking_claim and directory.name.endswith(" ") and not resolved.name.endswith(" "):
        return f"its folder name loses a trailing space on this file system ({directory.name!r})"
    files_root = project_root.resolve() / "files"
    if not resolved.is_relative_to(files_root):
        return f"its folder is outside this project's job folders ({resolved})"
    if len(resolved.relative_to(files_root).parts) < 2:
        return f"its folder is the folder of a whole workflow ({resolved.name!r})"
    charge_folders = {
        muon_charge_state_prefix(POSITIVE_MUON_CHARGE_STATE),
        muon_charge_state_prefix(MUONIUM_CHARGE_STATE),
    }
    # By place, not name alone: a job inside a charge folder may have a seed of that name.
    if (
        job is not None
        and is_muon_relaxation_calc_type(job.calc_type)
        and resolved.name in charge_folders
        and resolved.parent.name not in charge_folders
    ):
        return f"its folder is the one shared by a whole charge state ({resolved.name!r})"
    return None


def job_directory_foreign(project_root: Path, job: Job | None, directory: Path) -> str | None:
    """Return why ``directory`` is not where this muon relaxation's folder belongs, or ``None``.

    A muon relaxation's folder is ``<workflow>/<its charge>/<name>``, or the
    ``<workflow>/<name>`` the fallback for an unclaimed job finds. Its seed is saved in the
    project, so it can name a folder elsewhere, which is then some other work's even when no
    job record says so. Call after :func:`job_directory_refusal` has passed.
    """

    if job is None or not is_muon_relaxation_calc_type(job.calc_type):
        return None
    place = resolved_path(directory).relative_to(project_root.resolve() / "files").parts
    charge_state = muon_relaxation_charge_state(job.calc_type)
    charge_folder = muon_charge_state_prefix(charge_state) if charge_state else None
    if place[0] != job.workflow_stage.value:
        return f"its folder is in another workflow's job folders ({directory.name!r})"
    if len(place) > 2 and (len(place) != 3 or place[1] != charge_folder):
        return f"its folder is not inside its charge folder ({directory.name!r})"
    return None


def job_directory_misplaced(
    project_root: Path, job: Job | None, directory: Path, *, checking_claim: bool = False
) -> bool:
    """Return whether a saved name leads ``directory`` out of the job's place, a link aside.

    Nothing in the app can correct a saved name, so a removal leaves that folder alone and
    lets the job's records go. A link can be removed, and is refused instead.
    """

    if job_directory_link_refusal(project_root, directory) is not None:
        return False
    return bool(
        job_directory_refusal(project_root, job, directory, checking_claim=checking_claim)
        or job_directory_foreign(project_root, job, directory)
    )


def job_directory_label(project_root: Path, directory: Path) -> str:
    """Return ``directory`` relative to the project, enough to tell any two folders apart."""

    try:
        return Path(os.path.relpath(directory, project_root)).as_posix()
    except ValueError:  # On another drive.
        return str(directory)


def free_job_seed(seed: str, parent: Path, reserved: Collection[str] = ()) -> str:
    """Return ``seed``, suffixed until nothing in ``parent`` has its name.

    A job's folder is named for its seed, so this is the name a job takes when the one it
    would have had is in use. ``reserved`` names count as in use too: the folders of
    planned jobs, which are not on disk yet. Suffixed names that would exceed
    :data:`~mufinder.workflow.naming.MAX_JOB_NAME_LENGTH` are deterministically compacted
    so collision suffixes stay within the CASTEP seed limit.
    """

    def in_use(name: str) -> bool:
        return name in reserved or os.path.lexists(parent / name)

    if not in_use(seed):
        return seed
    index = 2
    while True:
        candidate = f"{seed}_{index}"
        if len(candidate.encode("utf-8")) > MAX_JOB_NAME_LENGTH:
            candidate = compact_suffixed_job_name(seed, str(index))
        if not in_use(candidate):
            return candidate
        index += 1


def job_seed_name(job: Job, output_directory: Callable[[Job], Path | None]) -> str:
    """Return the CASTEP seed name ``job`` runs under.

    The remote directory's last component wins; otherwise the name of the
    directory ``output_directory`` resolves; otherwise the job label.
    ``output_directory`` is called only when the remote directory gives no seed.
    """

    remote_seed = remote_directory_seed_name(job)
    if remote_seed:
        return remote_seed
    output_dir = output_directory(job)
    if output_dir is not None:
        return output_dir.name
    return job.label


def unique_input_owner(jobs: Iterable[Job]) -> UUID | None:
    """Identify the last submission, falling back to creation for unsubmitted jobs.

    Timestamps without a time zone are read as UTC.
    A check can stamp both start and completion long after another job wrote
    the inputs. Neither event is evidence that the files changed hands.
    """

    latest = None
    owner = None
    for job in jobs:
        stamp = as_aware_utc(job.submitted_at or job.created_at)
        if latest is None or stamp > latest:
            latest, owner = stamp, job.id
        elif stamp == latest:
            owner = None
    return owner


def normalized_dir_key(path: Path) -> str:
    """Return ``path`` as a folder-ownership key: absolute and case-normalized."""

    return os.path.normcase(os.path.abspath(str(path)))


def job_path_bindings(document: ProjectDocument) -> tuple[tuple[object, ...], ...]:
    """Return the definition fields that can change the seed associated with a job."""

    names = (
        *DEFINITION_JOB_MAPPINGS,
        "job_seed_names_by_label",
        QUANTUM_SINGLEPOINT_SEED_MAPPING,
        "job_labels",
        "output_directory",
    )
    return tuple(
        (definition.id, *(definition.parameters.get(name) for name in names))
        for definition in document.calculations.values()
        if isinstance(definition.parameters, dict)
    )


def folder_seed_owners(
    jobs: Iterable[Job],
    output_directory: Callable[[Job], Path | None],
    seed_name: Callable[[Job], str],
) -> dict[tuple[str, str], UUID | None]:
    """Map ``(normalized_dir, seed)`` to its uniquely newest job id, or ``None`` on a tie.

    The newest job to use a folder and seed wrote the ``.cell`` and ``.param``
    there, so those inputs are that job's; with two equally new jobs they are
    no one's.
    """

    groups: dict[tuple[str, str], list[Job]] = {}
    for candidate in jobs:
        candidate_dir = output_directory(candidate)
        if candidate_dir is not None:
            key = (normalized_dir_key(candidate_dir), seed_name(candidate))
            groups.setdefault(key, []).append(candidate)
    return {key: unique_input_owner(group) for key, group in groups.items()}


class JobInputOwners:
    """Which jobs' folders still hold their own inputs, looked up at most once.

    A job's inputs are its own unless it has no folder or a job at least as new
    used its folder and seed (:func:`folder_seed_owners`). The lookup resolves
    every job's folder, so one instance serves one synchronous read of the
    project, such as a table rebuild, and is never kept beyond it.
    """

    def __init__(
        self, document: ProjectDocument, output_directory: Callable[[Job], Path | None]
    ) -> None:
        self._document = document
        self._output_directory = output_directory
        self._owners: dict[tuple[str, str], UUID | None] | None = None

    def _seed(self, job: Job) -> str:
        return job_seed_name(job, self._output_directory)

    def owns(self, job: Job) -> bool:
        """Whether ``job``'s folder still holds its own inputs."""

        directory = self._output_directory(job)
        if directory is None:
            return False
        if self._owners is None:
            self._owners = folder_seed_owners(
                self._document.jobs.values(), self._output_directory, self._seed
            )
        return self._owners.get((normalized_dir_key(directory), self._seed(job))) == job.id


def _matches_relaxation_output(
    document: ProjectDocument, outputs: OutputDirectories, job: Job, path: Path
) -> bool:
    """Confirm the mapped charge folder and seed before combining cross-platform claims."""

    if outputs.blocks_job(job):
        return False
    directory = _job_directory(document, job, None, outputs)
    return (
        directory == path.parent
        and not outputs.overlaps(directory)
        and not job_directory_refusal(document.project_root, job, directory)
        and not job_directory_foreign(document.project_root, job, directory)
        and job_seed_name(job, lambda _: directory) == directory.name
    )


def conflicting_relaxation_outputs(
    document: ProjectDocument,
    *,
    latest_runs: Mapping[UUID, CalculationRun] | None = None,
) -> dict[str, set[UUID]]:
    """Map each multiply claimed CASTEP output to the jobs excluded from analysis.

    Only current runs compete. An earlier attempt of a job that now has a
    separate output must not disqualify the current result. Callers that
    already indexed :func:`~mufinder.services.job_results.latest_runs_by_job`
    may pass ``latest_runs`` to avoid scanning ``document.runs`` again.
    """

    claims: dict[str, dict[UUID, Job]] = {}
    windows_claims: dict[str, list[Job]] = {}
    runs = latest_runs_by_job(document) if latest_runs is None else latest_runs
    for job_id, run in runs.items():
        job = document.jobs.get(job_id)
        if job is None or not is_muon_relaxation_calc_type(job.calc_type) or run.result_id is None:
            continue
        result = document.results.get(run.result_id)
        if result is None:
            continue
        for filename in result.output_files:
            if filename.endswith(".castep"):
                path = normalized_dir_key(document.project_root / filename)
                claims.setdefault(path, {})[job.id] = job
                if os.name != "nt" and "\\" in filename:
                    windows_claims.setdefault(filename, []).append(job)

    # Keep the raw claims above, even if an older spelling cannot be resolved.
    # Only mixed claims need a definition lookup or any disk checks.
    outputs = None
    for raw, windows_jobs in windows_claims.items():
        parts = raw.split("\\")
        if (
            len(parts) != 5
            or parts[:2] != ["files", WorkflowStage.MUON_RELAXATION.value]
            or parts[-1] != f"{parts[-2]}.castep"
            or any(part in {"", ".", ".."} for part in parts)
            or "/" in raw
            or ":" in raw
            or "\0" in raw
        ):
            continue
        path = document.project_root.joinpath(*parts)
        native = claims.get(normalized_dir_key(path))
        if not native or os.path.lexists(document.project_root / raw):
            continue
        try:
            if not _existing_directory(document.project_root, path.parent) or _path_is_symlink(
                path
            ):
                continue
        except OSError:
            continue
        outputs = outputs or OutputDirectories(document)
        if any(_matches_relaxation_output(document, outputs, job, path) for job in native.values()):
            for job in windows_jobs:
                if _matches_relaxation_output(document, outputs, job, path):
                    native[job.id] = job

    conflicts: dict[str, set[UUID]] = {}
    for path, jobs in claims.items():
        if len(jobs) > 1:
            owner = unique_input_owner(jobs.values())
            conflicts[path] = {key for key in jobs if key != owner}
    return conflicts


def job_output_files(project_root: Path, output_dir: Path | None, seed_name: str) -> list[str]:
    """Return the standard CASTEP files for ``seed_name`` present in ``output_dir``.

    Paths inside ``project_root`` are returned relative to it; others are
    returned absolute. An absent ``output_dir`` yields no files.
    """

    if output_dir is None:
        return []
    files: list[str] = []
    for suffix in _OUTPUT_FILE_SUFFIXES:
        path = output_dir / f"{seed_name}{suffix}"
        if not _path_exists(path):
            continue
        try:
            files.append(str(path.relative_to(project_root)))
        except ValueError:
            files.append(str(path))
    return files
