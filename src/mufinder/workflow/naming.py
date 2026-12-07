"""Deterministic, filesystem-safe job naming helpers.

:func:`job_name` names a job from a prefix and suffix,
:func:`job_name_length_problem` / :func:`validate_job_folder_name` guard
against names that would exceed file-system filename limits (leaving room for
CASTEP output suffixes and collision suffixes), and
:func:`normalized_seed_label` / :func:`labels_share_seed_name` compare row
labels by the CASTEP seed suffix :func:`job_name` produces. The remote helpers
name the cluster side of a submission:
:func:`cluster_workflow_directory_fragment` is the working-directory fragment
for a batch of jobs (and the key the last-used cluster submission settings are
stored under), and :func:`sanitize_remote_path_component` /
:func:`sanitize_remote_path_fragment` keep it to remote-safe characters.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import re

from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES, is_muon_relaxation_calc_type
from mufinder.domain.models import Job

#: Longest CASTEP seed / job name accepted from user-entered prefixes and labels.
#: Leaves headroom below the 255-byte single-component file-system limit for
#: CASTEP suffixes (such as ``_farm001-out.cell`` and ``.castep_bin``), numeric
#: collision suffixes from ``free_job_seed``, archive suffixes, and Windows
#: path-length budgets.
MAX_JOB_NAME_LENGTH = 128

#: Hard ceiling for a suffixed job folder name (for example a 128-character seed
#: with ``_2`` or ``_phonon_2`` appended), leaving 55 bytes below the 255-byte
#: file-system component limit for CASTEP's own file suffixes.
MAX_JOB_FOLDER_NAME_LENGTH = 200


class JobNameTooLongError(ValueError):
    """Raised when a planned job folder or CASTEP seed name exceeds safe length limits."""


def _sanitize(token: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", token)
    sanitized = re.sub(r"_+", "_", sanitized)
    return sanitized.strip("_")


def job_name(prefix: str, suffix: str = "") -> str:
    """Create a deterministic filesystem-safe job name."""

    raw = f"{prefix}_{suffix}" if suffix else prefix
    normalized = _sanitize(raw)
    if not normalized:
        raise ValueError("Job name must contain at least one valid character.")
    return normalized


def compact_job_name(
    prefix: str,
    suffix: str = "",
    *,
    max_length: int = MAX_JOB_NAME_LENGTH,
) -> str:
    """Return :func:`job_name`, compacting with a short digest if it exceeds ``max_length``.

    Used for machine-composed job names (such as NEB paths combining two
    endpoint site labels, or follow-on Hyperfine Coupling and Quantum
    Corrections jobs derived from read-only source site labels) where valid
    upstream labels can exceed :data:`MAX_JOB_NAME_LENGTH`. Short names are
    returned unchanged; longer ones keep a readable truncated head plus an
    8-character SHA-256 hex digest of the full normalised name so distinct
    inputs stay unique and within ``max_length``.
    """

    if max_length < 10:
        raise ValueError("max_length must be at least 10 to fit a prefix and 8-character digest.")
    full = job_name(prefix, suffix)
    if len(full) <= max_length:
        return full
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
    head_limit = max_length - len(digest) - 1
    head = full[:head_limit].rstrip("_") or full[:head_limit]
    return f"{head}_{digest}"


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Return the longest prefix of ``text`` fitting within ``max_bytes`` chars and UTF-8 bytes."""

    if max_bytes <= 0:
        return ""
    trimmed = text[:max_bytes]
    while len(trimmed.encode("utf-8")) > max_bytes:
        trimmed = trimmed[:-1]
    return trimmed


def compact_suffixed_job_name(
    base: str,
    suffix: str,
    *,
    max_length: int = MAX_JOB_NAME_LENGTH,
) -> str:
    """Return ``base`` with ``suffix`` appended, compacting with a digest if it exceeds ``max_length``.

    Used when a fresh-directory or collision-disambiguation suffix (such as
    ``_phonon``, ``_phonon_2``, or ``_2``) is appended to an existing CASTEP
    seed name. ``base`` is preserved verbatim (so leading underscores guarding
    Windows-reserved names such as ``_CON.abc`` stay intact) and only ``suffix``
    is normalised. Names that already fit within ``max_length`` (both character
    count and UTF-8 byte length) are returned unchanged; longer ones keep a
    right-truncated head of ``base``, an 8-character SHA-256 hex digest of the
    full suffixed name, and the normalised suffix so distinct seeds stay
    collision-free and within ``max_length``.
    """

    if max_length < 10:
        raise ValueError("max_length must be at least 10 to fit a prefix and 8-character digest.")
    if not base.strip():
        return compact_job_name(base, suffix, max_length=max_length)
    clean_suffix = normalized_seed_label(suffix)
    full = f"{base}_{clean_suffix}" if clean_suffix else base
    if len(full) <= max_length and len(full.encode("utf-8")) <= max_length:
        return full
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
    if clean_suffix:
        tail = f"_{digest}_{clean_suffix}"
        head_budget = max_length - len(tail)
        if head_budget >= 1:
            head = _truncate_utf8(base, head_budget)
            head = head.rstrip("_") or head
            if head:
                return f"{head}{tail}"
    tail = f"_{digest}"
    head_budget = max_length - len(tail)
    head = _truncate_utf8(base, head_budget)
    head = head.rstrip("_") or head
    if head:
        return f"{head}{tail}"
    return compact_job_name(base, suffix, max_length=max_length)


def job_name_length_problem(
    prefix: str,
    suffix: str = "",
    *,
    max_length: int = MAX_JOB_NAME_LENGTH,
) -> str | None:
    """Return why the CASTEP job name for ``prefix`` and ``suffix`` is too long, or ``None``.

    Measures the normalised seed name :func:`job_name` produces, so collapsed
    punctuation and trimmed outer underscores are judged as CASTEP will see
    them.
    """

    raw = f"{prefix}_{suffix}" if suffix else prefix
    normalized = _sanitize(raw)
    if len(normalized) <= max_length:
        return None
    return (
        f"The CASTEP job name would be {len(normalized)} characters long, "
        f"above the {max_length}-character limit."
    )


def validate_job_folder_name(name: str, *, allow_suffix_headroom: bool = False) -> None:
    """Raise :class:`JobNameTooLongError` when ``name`` exceeds the allowed job folder length.

    ``allow_suffix_headroom`` raises the limit from :data:`MAX_JOB_NAME_LENGTH`
    to :data:`MAX_JOB_FOLDER_NAME_LENGTH` for a name that already passed user
    entry and gained a collision suffix (such as ``_2``). Both character and
    UTF-8 byte lengths are checked so non-ASCII saved seeds cannot exceed
    file-system byte limits.
    """

    limit = MAX_JOB_FOLDER_NAME_LENGTH if allow_suffix_headroom else MAX_JOB_NAME_LENGTH
    effective_length = max(len(name), len(name.encode("utf-8")))
    if effective_length <= limit:
        return
    preview = f"{name[:40]}…" if len(name) > 40 else name
    raise JobNameTooLongError(
        f"The job folder name '{preview}' is {effective_length} characters long, above the "
        f"{limit}-character limit. Shorten the row label or job name prefix so its "
        "folder and CASTEP files stay within file-system limits."
    )


def normalized_seed_label(label: str) -> str:
    """Return ``label`` normalised as the suffix of :func:`job_name`.

    Characters outside ASCII letters, digits, ``.``, ``_`` and ``-`` become
    ``_``, runs of ``_`` collapse to one, and leading or trailing ``_`` are
    stripped. Two non-empty row labels under the same job-name prefix produce
    the same CASTEP seed name via :func:`job_name` if and only if they share
    this normalised form.
    """

    return _sanitize(label)


def labels_share_seed_name(first: str, second: str) -> bool:
    """Return whether two non-empty row labels normalise to the same CASTEP seed name.

    Matches :func:`job_name`'s rule for two labels sharing a prefix: punctuation
    and whitespace normalise to ``_``, runs collapse and outer ``_`` are
    stripped, while case is preserved. Blank labels never collide.
    """

    return bool(first.strip()) and bool(second.strip()) and _sanitize(first) == _sanitize(second)


def sanitize_remote_path_component(value: str) -> str:
    """Return ``value`` as one remote path component.

    Whitespace runs become ``_``, every other character outside letters,
    digits, dot, underscore and hyphen becomes ``_``, and leading or trailing
    ``_`` are stripped. An empty result falls back to ``"workflow"``.
    """

    cleaned = re.sub(r"\s+", "_", value.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cleaned)
    return cleaned.strip("_") or "workflow"


def sanitize_remote_path_fragment(value: str) -> str:
    """Sanitize each ``/``-separated component of ``value``, dropping empty ones.

    An empty result falls back to ``"workflow"``.
    """

    parts = [
        sanitize_remote_path_component(part) for part in value.strip().split("/") if part.strip()
    ]
    return "/".join(parts) or "workflow"


def cluster_workflow_directory_fragment(jobs: Sequence[Job]) -> str:
    """Return the remote workflow fragment for a batch of ``jobs``.

    Muon relaxations of one charge state give ``muon_relaxation/positivemuon``
    or ``muon_relaxation/muonium``, and of both charge states
    ``muon_relaxation_mixed_charge_states``. Otherwise jobs sharing one
    workflow stage give that stage's sanitized value, and a mixed batch gives
    ``mixed_workflows``.
    """

    muon_calc_types = {job.calc_type for job in jobs if is_muon_relaxation_calc_type(job.calc_type)}
    if muon_calc_types and len(muon_calc_types) == len({job.calc_type for job in jobs}):
        if len(muon_calc_types) == 1:
            calc_type = next(iter(muon_calc_types))
            prefix = (
                "positivemuon"
                if calc_type == MUON_RELAXATION_CALC_TYPES["positive_muon"]
                else "muonium"
            )
            return sanitize_remote_path_fragment(f"muon_relaxation/{prefix}")
        return "muon_relaxation_mixed_charge_states"
    workflow_values = {job.workflow_stage.value for job in jobs}
    if len(workflow_values) == 1:
        return sanitize_remote_path_component(next(iter(workflow_values)))
    return "mixed_workflows"
