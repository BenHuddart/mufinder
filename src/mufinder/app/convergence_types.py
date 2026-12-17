"""Types used by the convergence configuration UI and adapter."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any, Generic, TypeAlias, TypeVar
from uuid import UUID

from mufinder.app.workflow_parameters import shared_parameter_values
from mufinder.castep_io.gui_metadata import infer_task
from mufinder.science.kpoint_grids import format_kpoint_grid, kpoint_count


KPointGrid: TypeAlias = tuple[int, int, int]
SweepValue: TypeAlias = float | KPointGrid

SweepKeyT = TypeVar("SweepKeyT", bound=Hashable)

#: The cutoffs, in eV, a sweep accepts; the cutoff generator dialog allows the same.
CUTOFF_RANGE_EV: tuple[float, float] = (1.0, 10_000.0)
#: The significant figures a sweep's cutoff is shown, keyed and saved to: those its
#: CASTEP input and job name write.
CUTOFF_SIGNIFICANT_FIGURES = 12
#: The values each axis of a sweep's k-point grid may take; the grid dialog allows the same.
KPOINT_GRID_AXIS_RANGE: tuple[int, int] = (1, 9999)

#: The field of a sweep page's saved form state that holds the rows of each of
#: its sweeps, by sweep id: ``{id: {<keys field>: [...], <rows field>: [...]}}``.
SWEEP_FORMS_FIELD = "sweep_forms"
#: Set in the rows a sweep's definition gives for a sweep whose form state saved
#: none. The definition lists every value with parameters, configured or not,
#: so there a row equal to the page's defaults reads as using them. It is never
#: saved.
ROWS_FROM_DEFINITION_FIELD = "rows_from_definition"


@dataclass(frozen=True, slots=True)
class SweepKeyCodec(Generic[SweepKeyT]):
    """How one convergence sweep spells the key of a sweep point.

    A cutoff sweep is keyed by a float energy in eV and a k-point sweep by a
    Monkhorst-Pack grid triplet. The sweep widget and controller handle both
    through this codec, so neither repeats the conversions.
    """

    #: Turn a raw value (persisted state, a runtime-state key, a signal
    #: payload) into the key. Raises ``TypeError`` or ``ValueError``.
    normalize: Callable[[object], SweepKeyT]
    #: Parse the key column's text into the key as the column shows it, so a
    #: value typed in a longer form is the value :attr:`format` shows.
    #: Raises ``ValueError``.
    parse: Callable[[str], SweepKeyT]
    #: The key column's text for a key.
    format: Callable[[SweepKeyT], str]
    #: How dialogs and warnings name a key (with its unit).
    describe: Callable[[SweepKeyT], str]
    #: The key's JSON form in the persisted form state.
    to_state: Callable[[SweepKeyT], object]
    #: The value the table's rows are kept in order of, ascending.
    order: Callable[[SweepKeyT], Any]
    #: Whether a sweep accepts the key: a typed key outside the range the
    #: generator dialog allows is an invalid value, like text.
    in_range: Callable[[SweepKeyT], bool]

    def coerce(self, raw: object) -> SweepKeyT | None:
        """Return the key for ``raw``, or ``None`` when it is not one."""

        try:
            return self.normalize(raw)
        except (TypeError, ValueError):
            return None

    def coerce_shown(self, raw: object) -> SweepKeyT | None:
        """Return the key for ``raw`` as the key column shows it, or ``None``.

        A row is keyed by its value as shown, so a value saved in a longer form
        reads back as the row it reopens as.
        """

        key = self.coerce(raw)
        return None if key is None else self.parse(self.format(key))


def normalize_kpoint_grid(raw: object) -> KPointGrid:
    """Return ``raw`` (a three-item list or tuple) as a positive integer grid."""

    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError("K-point grid must contain exactly three integers.")
    grid = (int(raw[0]), int(raw[1]), int(raw[2]))
    if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
        raise ValueError("K-point grid values must be positive integers.")
    return grid


def parse_kpoint_grid(text: str) -> KPointGrid:
    """Parse a grid typed as three integers with any separators (``2 x 2 x 1``)."""

    parts = [part for part in re.split(r"[^0-9]+", text.strip()) if part]
    if len(parts) != 3:
        raise ValueError("K-point grid must contain exactly three integers.")
    return normalize_kpoint_grid(parts)


def parse_grid_mapping_key(value: str) -> KPointGrid | None:
    """Return the grid a ``job_ids_by_grid`` key such as ``"2x2x1"`` spells.

    ``None`` when the key is not three ``x``-separated positive integers.
    """

    parts = value.strip().split("x")
    if len(parts) != 3:
        return None
    try:
        grid = (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None
    if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
        return None
    return grid


def format_cutoff(cutoff: float) -> str:
    """The cutoff column's text for ``cutoff`` (eV), to :data:`CUTOFF_SIGNIFICANT_FIGURES`."""

    return f"{float(cutoff):.{CUTOFF_SIGNIFICANT_FIGURES}g}"


def normalize_cutoff(raw: object) -> float:
    """Return ``raw`` as a finite cutoff in eV; ``nan`` and ``inf`` are not cutoffs."""

    value = float(raw)  # type: ignore[arg-type]
    if not math.isfinite(value):
        raise ValueError("Cutoff energy must be a finite number.")
    return value


def parse_cutoff(raw: object) -> float:
    """Return the cutoff ``raw`` spells, to the figures :func:`format_cutoff` shows."""

    return float(format_cutoff(normalize_cutoff(raw)))


def cutoff_in_range(cutoff: float) -> bool:
    """Whether ``cutoff`` (eV) is in :data:`CUTOFF_RANGE_EV`."""

    low, high = CUTOFF_RANGE_EV
    return low <= cutoff <= high


def kpoint_grid_in_range(grid: KPointGrid) -> bool:
    """Whether every axis of ``grid`` is in :data:`KPOINT_GRID_AXIS_RANGE`."""

    low, high = KPOINT_GRID_AXIS_RANGE
    return all(low <= axis <= high for axis in grid)


CUTOFF_KEY_CODEC: SweepKeyCodec[float] = SweepKeyCodec(
    normalize=normalize_cutoff,
    parse=parse_cutoff,
    format=format_cutoff,
    describe=lambda cutoff: f"{format_cutoff(cutoff)} eV",
    to_state=float,
    order=float,
    in_range=cutoff_in_range,
)

KPOINT_GRID_CODEC: SweepKeyCodec[KPointGrid] = SweepKeyCodec(
    normalize=normalize_kpoint_grid,
    parse=parse_kpoint_grid,
    format=format_kpoint_grid,
    describe=format_kpoint_grid,
    to_state=list,
    # By the number of k-points, then by the grid itself.
    order=lambda grid: (kpoint_count(grid), grid),
    in_range=kpoint_grid_in_range,
)


@dataclass(frozen=True, slots=True)
class ConvergenceConfig:
    """Structured convergence UI payload."""

    sweep_parameter: str = "cut_off_energy"
    sweep_values: tuple[SweepValue, ...] = ()
    shared_params: dict[str, object] = field(default_factory=dict)
    overrides: dict[frozenset[SweepValue], dict[str, object]] = field(default_factory=dict)
    name_prefix: str = "convergence"

    def __post_init__(self) -> None:
        if self.sweep_parameter not in {"cut_off_energy", "kpoint_mp_grid"}:
            raise ValueError(
                "Convergence sweep_parameter must be 'cut_off_energy' or 'kpoint_mp_grid'."
            )


def shared_sweep_params(
    maps: Sequence[Mapping[str, Any]],
    *,
    defaults: Mapping[str, Any],
    workflow_stage: str,
) -> dict[str, Any]:
    """Return the values every sweep point's ``maps`` share, with the workflow's task.

    With no points, ``defaults`` (the page's default parameters) are returned.
    """

    if not maps:
        return dict(defaults)
    common = shared_parameter_values(maps)
    if "task" not in common:
        common["task"] = infer_task(workflow_stage)
    return common


def group_sweep_overrides(
    keys: Sequence[Any],
    effective: Mapping[Any, Mapping[str, Any]],
    shared: Mapping[str, Any],
) -> dict[frozenset[Any], dict[str, object]]:
    """Group the keys whose ``effective`` values differ from ``shared`` in the same way.

    Each group maps to the values its keys hold that differ from ``shared``; a
    key that differs in nothing is in no group. This is the ``overrides`` of a
    :class:`ConvergenceConfig`.
    """

    grouped: list[tuple[set[Any], dict[str, object]]] = []
    for key in keys:
        diff = {name: value for name, value in effective[key].items() if shared.get(name) != value}
        if not diff:
            continue
        for members, payload in grouped:
            if payload == diff:
                members.add(key)
                break
        else:
            grouped.append(({key}, diff))
    return {frozenset(members): payload for members, payload in grouped}


def sweep_point_params(config: ConvergenceConfig, key: SweepValue) -> dict[str, object]:
    """Return the parameters sweep point ``key`` of ``config`` runs with.

    The shared parameters, updated by every override group listing ``key``.
    """

    params = dict(config.shared_params)
    for members, override in config.overrides.items():
        if key in members:
            params.update(override)
    return params


def convergence_config_xc_functional(config: ConvergenceConfig) -> str | None:
    """Return the single XC functional every sweep point in ``config`` uses.

    ``None`` means the sweep has no single answer: the functional is unset, or
    per-point overrides give different points different functionals. Callers
    use this to record which functional a convergence default was established
    with, so an ambiguous sweep must not be reported as any one functional.
    """

    functionals: set[str | None] = set()
    for sweep_value in config.sweep_values:
        value = config.shared_params.get("xc_functional")
        for members, override in config.overrides.items():
            if sweep_value in members and "xc_functional" in override:
                value = override["xc_functional"]
        text = str(value).strip().upper() if value is not None else ""
        functionals.add(text or None)
    if len(functionals) != 1:
        return None
    return next(iter(functionals))


@dataclass(frozen=True, slots=True)
class SweepPointRunState:
    """Runtime job/result information shown alongside each convergence row."""

    status: str = ""
    total_energy: float | None = None
    max_force: float | None = None
    max_stress: float | None = None
    job_id: UUID | None = None
    job_label: str | None = None
    #: The parameters a running or completed row's job ran with, from the sweep's
    #: stored configuration; ``None`` for any other row, which takes the page's.
    parameters: Mapping[str, object] | None = None
    #: Whether the row's job was found by its name alone, in a sweep written before
    #: job mappings; removing the row leaves such a job in the project.
    found_by_name: bool = False
    #: Whether another listed sweep also shows the row's job; removing the row
    #: leaves the job, its records and its files to that sweep.
    shown_by_another_sweep: bool = False


@dataclass(frozen=True, slots=True)
class SweepTab:
    """One sweep of a convergence page, as its tab shows it.

    ``sweep_id`` is the sweep's definition id; ``None`` for the page's sweep
    before the project stores one. ``renamable`` is false once a row of the
    sweep has a job (a job just defined counts). ``job_count`` is how many
    jobs the sweep holds and ``active_job_count`` how many of them are queued
    or running, which removing the sweep cancels. ``jobs_found_by_name`` is
    true for a sweep written before job mappings, whose jobs are found by name
    and stay in the project when the sweep is removed.
    """

    sweep_id: UUID | None
    name: str
    renamable: bool = True
    job_count: int = 0
    active_job_count: int = 0
    jobs_found_by_name: bool = False
    #: How many of its jobs another listed sweep also shows; removing the sweep
    #: leaves them to that sweep.
    shared_job_count: int = 0
    #: The warning removing the sweep gives for the jobs it takes that may still
    #: have output on a cluster
    #: (:func:`~mufinder.services.job_monitoring.removal_unretrieved_note`).
    unretrieved_note: str = ""
