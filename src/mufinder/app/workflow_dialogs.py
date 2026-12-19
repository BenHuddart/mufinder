"""Workflow-specific configuration and inspection dialogs."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QWidget,
)

from mufinder.app.adapter_common import build_workflow_settings_template
from mufinder.app.param_dialog import MIXED_VALUE_TOOLTIP, ParameterDialog, WorkflowTableRow
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.workflow_config_codecs import MAX_FARM_COUNT
from mufinder.app.workflow_parameters import (
    kpoint_exclusive_hint,
    merge_batch_advanced,
    merge_batch_values,
    mixed_parameter_names,
    shared_parameter_values,
)
from mufinder.app.workflow_table_utils import blank_row_name
from mufinder.castep_io.schema import KeywordSpec
from mufinder.domain.text import plural
from mufinder.science.energy_barriers import NebFarmDistribution, neb_farm_distribution
from mufinder.services.quantum_results import PHONON_SCOPE_FULL_CELL, PHONON_SCOPE_MUON_ONLY
from mufinder.workflow.quantum import muon_only_override_errors

#: Row key of a workflow table: a row id, a cutoff energy or a k-point grid.
RowKeyT = TypeVar("RowKeyT", bound=Hashable)

#: How many rows a parameter dialog's first line names before it counts the rest.
INCLUDED_ROWS_NAMED = 3


def included_rows_text(noun: str, names: Sequence[str], *, every: bool = False) -> str:
    """Return the line a parameter dialog opens with, naming the rows it applies to.

    ``noun`` is what the page calls its rows, in the plural (``"rows"``,
    ``"cutoffs"``, ``"sources"``), and ``names`` names them as the table does,
    a name the user chose in single quotes and a value as the app writes it:
    ``Included rows: 'relax_1', 'relax_2'``, ``Included cutoffs: 300 eV``. Past
    the third name the rest are counted:
    ``Included rows: 'relax_1', 'relax_2', 'relax_3' and 27 more``, with
    no-break spaces in ``and 27 more`` so the count never wraps apart. With
    ``every`` it names them all, for the line's tooltip and accessible name. With
    no names there is no line (``""``). Callers that know each row's table
    position pre-resolve blank labels through ``row_display_name`` /
    ``blank_row_name``; any blank entry passed directly falls back to its
    1-based position in ``names``. Every Configure or Inspect dialog opened
    from a job table's rows starts with this line.
    """

    if not names:
        return ""
    resolved = [name if name.strip() else blank_row_name(index) for index, name in enumerate(names)]
    named = len(resolved) if every else INCLUDED_ROWS_NAMED
    shown = ", ".join(resolved[:named])
    hidden = len(resolved) - named
    return f"Included {noun}: {shown}" + (f" and\u00a0{hidden}\u00a0more" if hidden > 0 else "")


#: A source table's Configure dialog.
DialogT = TypeVar("DialogT", bound=ParameterDialog)

#: The label of the farm-count control (``NUM_FARMS``) on every dialog that sets it.
FARM_COUNT_LABEL = "Farms"

#: The label and choices of the Quantum Corrections phonon-mode control.
PHONON_SCOPE_LABEL = "Mode"
PHONON_SCOPE_FULL_CELL_LABEL = "Full cell"
PHONON_SCOPE_MUON_ONLY_LABEL = "Muon only"
PHONON_SCOPE_MIXED_LABEL = "Mixed"
UNRELAXED_FULL_CELL_TOOLTIP = "A full-cell phonon calculation requires a relaxed structure."


#: The most farms the NEB farm hint lists one by one; past it the hint counts them.
_FARM_SPLIT_LISTED = 8
#: The most images a farm may take for the hint to list the farms one by one.
_FARM_LOAD_LISTED = 999


def _farm_split_text(distribution: NebFarmDistribution) -> str:
    """Return how a NEB band's images split over its farms, for the farm hint.

    Up to :data:`_FARM_SPLIT_LISTED` farms, each with at most
    :data:`_FARM_LOAD_LISTED` images, it lists each farm's images,
    ``3/3/3/2 per farm``. Otherwise it counts the farms by load, which keeps
    every word of the hint short enough to wrap at any farm or image count:
    ``1 farm with 2 images, 9 with 1 image``, ``11 farms with 1 image, 988 with
    none``, or ``1 image per farm`` when every farm takes the same.
    """

    counts = distribution.steady_counts
    if len(counts) <= _FARM_SPLIT_LISTED and max(counts) <= _FARM_LOAD_LISTED:
        return "/".join(str(count) for count in counts) + " per farm"
    most, fewest = max(counts), min(counts)
    if most == fewest:
        return f"{plural(most, 'image')} per farm"
    busier = sum(1 for count in counts if count == most)
    lighter = len(counts) - busier
    lighter_load = plural(fewest, "image") if fewest else "none"
    return f"{plural(busier, 'farm')} with {plural(most, 'image')}, {lighter} with {lighter_load}"


def label_farm_count(spin: QSpinBox, parent: QWidget) -> QLabel:
    """Label ``spin`` as the farm count: return its label, and name and bound ``spin``.

    Quantum Corrections and Energy Barriers place the control differently, so
    each builds its own spin box; the label, its buddy, the spin box's
    accessible name and its range (1, which turns farming off, to
    ``MAX_FARM_COUNT``) come from here so the two dialogs read and behave the
    same.
    """

    spin.setRange(1, MAX_FARM_COUNT)
    label = QLabel(FARM_COUNT_LABEL, parent)
    label.setBuddy(spin)
    spin.setAccessibleName(FARM_COUNT_LABEL)
    return label


@dataclass(frozen=True)
class RowParameterRequest(Generic[RowKeyT]):
    """What a workflow widget asks of the row parameter dialog.

    ``row_values`` and ``row_advanced`` hold, for every targeted row, its
    effective parameters and its shown advanced names; ``values`` is the dialog
    seed (the parameters the rows share, plus any widget-specific pre-fill).
    ``subject`` names the dialog: the title reads ``Configure <subject>``, or
    ``Inspect <subject>`` when ``read_only`` is set. ``intro_full_text`` is
    ``intro_text`` with every row named, when that is cut short.
    ``row_defaults`` holds, for every targeted row, the values it takes with
    none of its own: Reset puts a parameter back to them on each row.
    """

    specs: Sequence[KeywordSpec]
    workflow_stage: str
    subject: str
    values: Mapping[str, object]
    row_values: Mapping[RowKeyT, Mapping[str, object]]
    row_advanced: Mapping[RowKeyT, Iterable[str]]
    sanitize: Callable[[Mapping[str, object]], dict[str, object]]
    locked_values: Mapping[str, str] = field(default_factory=dict)
    read_only: bool = False
    intro_text: str | None = None
    intro_full_text: str | None = None
    species_options: Sequence[str] = ()
    row_defaults: Mapping[RowKeyT, Mapping[str, object]] = field(default_factory=dict)
    attach_extras: Callable[[ParameterDialog], Any] | None = None
    snapshot_extras: Callable[[Any], Any] | None = None


@dataclass(frozen=True)
class RowParameterResult(Generic[RowKeyT]):
    """The accepted dialog, resolved for every targeted row.

    ``values`` and ``advanced_names`` are what the dialog returned, sanitised.
    ``row_values`` and ``row_advanced`` apply them to each row: a parameter that
    differed between the rows and was left untouched keeps each row's own value
    and advanced-name visibility. ``extras`` carries the snapshot returned by
    ``RowParameterRequest.snapshot_extras`` (or ``attach_extras``), or ``None``
    when the request attached no extra workflow controls. ``reset_names`` are
    the parameters the user reset, which each row now holds at its default.
    """

    values: dict[str, object]
    advanced_names: frozenset[str]
    row_values: dict[RowKeyT, dict[str, object]]
    row_advanced: dict[RowKeyT, set[str]]
    extras: Any = None
    reset_names: frozenset[str] = frozenset()


def _dialog_reset_names(dialog: object) -> frozenset[str]:
    reset_names = getattr(dialog, "reset_names", None)
    return frozenset(reset_names()) if callable(reset_names) else frozenset()


def run_row_parameter_dialog(
    request: RowParameterRequest[RowKeyT],
    *,
    parent: QWidget | None = None,
) -> RowParameterResult[RowKeyT] | None:
    """Open the parameter dialog for one or more workflow rows.

    Returns ``None`` when there are no rows, when the dialog is cancelled, and
    when it opened read-only to inspect locked rows.
    """

    if not request.row_values:
        return None
    seed_advanced: set[str] = set()
    for names in request.row_advanced.values():
        seed_advanced.update(names)
    dialog = ParameterDialog(
        specs=list(request.specs),
        workflow_stage=request.workflow_stage,
        locked_values=dict(request.locked_values),
        intro_text=request.intro_text,
        read_only=request.read_only,
        species_options=request.species_options,
        values=dict(request.values),
        preferred_exclusive=kpoint_exclusive_hint(request.row_values.values()),
        advanced_names=seed_advanced,
        mixed_names=mixed_parameter_names(request.row_values.values()),
        defaults=shared_parameter_values(request.row_defaults.values()),
        mixed_defaults=mixed_parameter_names(request.row_defaults.values()),
        parent=parent,
    )
    try:
        dialog.setWindowTitle(
            f"{'Inspect' if request.read_only else 'Configure'} {request.subject}"
        )
        if request.intro_full_text not in (None, request.intro_text):
            dialog.set_intro_full_text(request.intro_full_text)
        extras_handle: Any = None
        if request.attach_extras is not None:
            extras_handle = request.attach_extras(dialog)
            set_screen_tab_order(dialog)
        if dialog.exec() != QDialog.DialogCode.Accepted or request.read_only:
            return None
        values = request.sanitize(dialog.collect_values())
        advanced = frozenset(dialog.advanced_names())
        untouched = dialog.untouched_mixed_names()
        reset = _dialog_reset_names(dialog)
        extras = (
            request.snapshot_extras(extras_handle)
            if request.snapshot_extras is not None
            else extras_handle
        )
    finally:
        # The dialog is a child of ``parent``; without this every open would
        # stay alive under it, editors and all.
        dialog.deleteLater()

    resolved_row_values: dict[RowKeyT, dict[str, object]] = {}
    for key, row_values in request.row_values.items():
        merged = merge_batch_values(values, row_values, untouched)
        row_defaults = request.row_defaults.get(key, {})
        for name in reset:
            # Each row goes back to its own default, or to none; a parameter
            # with no default of the row keeps the keyword's, as the dialog shows.
            if row_defaults.get(name) is not None:
                merged[name] = row_defaults[name]
            elif name in row_defaults or name in untouched:
                merged.pop(name, None)
        resolved_row_values[key] = merged

    return RowParameterResult(
        values=values,
        advanced_names=advanced,
        row_values=resolved_row_values,
        row_advanced={
            key: merge_batch_advanced(
                advanced, request.row_advanced.get(key, ()), untouched - reset
            )
            for key in request.row_values
        },
        extras=extras,
        reset_names=frozenset(reset),
    )


@dataclass(frozen=True)
class SourceConfigureRequest:
    """What a source table's Configure dialog opens with.

    ``keys`` are the targeted source rows and ``row_values`` their effective
    parameters, in the same order; ``advanced_names`` is every advanced name
    any of them shows. The dialog opens on the values the rows share and marks
    the rest as mixed. ``num_farms`` is the farm count every row agrees on, else
    1 (with ``num_farms_mixed=True`` when the rows disagree). ``intro_full_text``
    is ``intro_text`` with every row named, for the line's tooltip and accessible
    name. ``row_defaults`` are the rows' values with none of their own, in the
    same order, which Reset puts back.
    """

    keys: tuple[str, ...]
    row_values: tuple[Mapping[str, object], ...]
    advanced_names: frozenset[str]
    title: str
    intro_text: str
    read_only: bool
    num_farms: int
    species_options: tuple[str, ...]
    intro_full_text: str | None = field(default=None, kw_only=True)
    default_overrides: Mapping[str, object] = field(default_factory=dict, kw_only=True)
    row_defaults: tuple[Mapping[str, object], ...] = field(default=(), kw_only=True)
    num_farms_mixed: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class SourceConfigureResult:
    """An accepted source Configure dialog: what to store for every targeted row.

    ``untouched_mixed`` names the mixed parameters the user left alone, which
    each row keeps from its own stored configuration. ``extras`` holds the
    workflow's own controls (the farm count), read before the dialog is deleted.
    ``opening_values`` are the values the dialog showed when it opened, defaults
    it filled in included, so a caller can tell a value the user set from one
    the dialog supplied.
    """

    values: dict[str, object]
    advanced_names: frozenset[str]
    untouched_mixed: frozenset[str]
    extras: dict[str, object] = field(default_factory=dict)
    opening_values: dict[str, object] = field(default_factory=dict)
    reset_names: frozenset[str] = frozenset()


def run_source_configure_dialog(
    build: Callable[..., DialogT],
    request: SourceConfigureRequest,
    *,
    extras: Callable[[DialogT], Mapping[str, object]] | None = None,
) -> SourceConfigureResult | None:
    """Build a source Configure dialog seeded from ``request``, run it, and delete it.

    ``build`` makes the workflow's dialog; it receives the seed as the
    ``values``, ``preferred_exclusive``, ``advanced_names`` and ``mixed_names``
    keyword arguments, so the rows are built once. ``extras`` reads the
    workflow's own controls from an accepted dialog into the result.

    Returns ``None`` when the dialog is cancelled, and when it opened read-only
    to inspect rows that can no longer change.
    """

    dialog = build(
        values=shared_parameter_values(request.row_values),
        preferred_exclusive=kpoint_exclusive_hint(request.row_values),
        advanced_names=tuple(sorted(request.advanced_names)),
        mixed_names=mixed_parameter_names(request.row_values),
        defaults=shared_parameter_values(request.row_defaults),
        mixed_defaults=mixed_parameter_names(request.row_defaults),
    )
    try:
        dialog.setWindowTitle(request.title)
        if request.intro_full_text not in (None, request.intro_text):
            dialog.set_intro_full_text(request.intro_full_text)
        opening_values = dict(dialog.collect_values())
        if dialog.exec() != QDialog.DialogCode.Accepted or request.read_only:
            return None
        return SourceConfigureResult(
            values=dict(dialog.collect_values()),
            advanced_names=frozenset(dialog.advanced_names()),
            untouched_mixed=frozenset(dialog.untouched_mixed_names()),
            extras={} if extras is None else dict(extras(dialog)),
            opening_values=opening_values,
            reset_names=_dialog_reset_names(dialog),
        )
    finally:
        # The dialog is a child of the window; without this every open would
        # stay alive under it, editors and all.
        dialog.deleteLater()


class QuantumCorrectionsConfigDialog(ParameterDialog):
    """Parameter dialog for Quantum Corrections rows: task locked to PHONON, Mode and farm count."""

    def __init__(
        self,
        *,
        specs: list[KeywordSpec],
        num_farms: int = 1,
        phonon_scope: str = PHONON_SCOPE_FULL_CELL,
        phonon_scope_mixed: bool = False,
        phonon_scope_locked: bool = False,
        phonon_scope_lock_reason: str = "",
        row_validator: Callable[[QuantumCorrectionsConfigDialog], list[str]] | None = None,
        intro_text: str | None = None,
        read_only: bool = False,
        species_options: Sequence[str] = (),
        values: dict[str, object] | None = None,
        preferred_exclusive: str | None = None,
        advanced_names: Iterable[str] | None = None,
        mixed_names: Iterable[str] | None = None,
        defaults: Mapping[str, object] | None = None,
        mixed_defaults: Iterable[str] = (),
        parent=None,
    ) -> None:
        self._initial_phonon_scope = (
            PHONON_SCOPE_MUON_ONLY
            if phonon_scope == PHONON_SCOPE_MUON_ONLY
            else PHONON_SCOPE_FULL_CELL
        )
        self._phonon_scope_locked = bool(phonon_scope_locked)
        self._phonon_scope_lock_reason = phonon_scope_lock_reason.strip()
        self._phonon_scope_mixed = bool(phonon_scope_mixed)
        self._phonon_scope_edited = False
        self._row_validator = row_validator
        super().__init__(
            specs=specs,
            workflow_stage="quantum_corrections",
            locked_values={"task": "PHONON"},
            blocked_names=("num_farms",),
            intro_text=intro_text,
            read_only=read_only,
            species_options=species_options,
            values=values,
            preferred_exclusive=preferred_exclusive,
            advanced_names=advanced_names,
            mixed_names=mixed_names,
            defaults=defaults,
            mixed_defaults=mixed_defaults,
            parent=parent,
        )
        self._num_farms_spin = QSpinBox(self)
        farms_label = label_farm_count(self._num_farms_spin, self)
        self._num_farms_spin.setValue(max(1, int(num_farms)))
        self._num_farms_spin.setEnabled(not read_only)
        self._num_farms_edited = False
        self._num_farms_spin.valueChanged.connect(self._mark_num_farms_edited)
        # Typing the value already shown changes nothing, but it is still a choice.
        self._num_farms_spin.lineEdit().textEdited.connect(self._mark_num_farms_edited)

        farms_row = QHBoxLayout()
        farms_row.addWidget(farms_label)
        farms_row.addWidget(self._num_farms_spin)
        farms_row.addWidget(QLabel("A value of 1 disables task farming.", self), 1)

        root = self.layout()
        assert root is not None
        root.insertLayout(2, farms_row)

        self._phonon_scope_combo.setEnabled(not read_only and not self._phonon_scope_locked)
        if self._phonon_scope_locked:
            lock_tooltip = self._phonon_scope_lock_reason or UNRELAXED_FULL_CELL_TOOLTIP
            self._phonon_scope_combo.setToolTip(lock_tooltip)
            self._phonon_scope_label.setToolTip(lock_tooltip)
            self._phonon_scope_value.setToolTip(lock_tooltip)
        self._phonon_scope_combo.currentIndexChanged.connect(self._on_phonon_scope_changed)
        self._refresh_phonon_scope_hint()

    def _build_workflow_rows(self) -> tuple[WorkflowTableRow, ...]:
        mode_value = QWidget(self._table_widget)
        self._phonon_scope_value = mode_value
        self._phonon_scope_combo = QComboBox(mode_value)
        self._phonon_scope_combo.setAccessibleName(PHONON_SCOPE_LABEL)
        if self._phonon_scope_mixed:
            self._phonon_scope_combo.addItem(PHONON_SCOPE_MIXED_LABEL, None)
        self._phonon_scope_combo.addItem(PHONON_SCOPE_FULL_CELL_LABEL, PHONON_SCOPE_FULL_CELL)
        self._phonon_scope_combo.addItem(PHONON_SCOPE_MUON_ONLY_LABEL, PHONON_SCOPE_MUON_ONLY)
        if self._phonon_scope_mixed:
            self._phonon_scope_combo.setCurrentIndex(0)
        else:
            index = self._phonon_scope_combo.findData(self._initial_phonon_scope)
            self._phonon_scope_combo.setCurrentIndex(max(0, index))

        mode_label = QLabel(PHONON_SCOPE_LABEL, self._table_widget)
        mode_label.setBuddy(self._phonon_scope_combo)
        self._phonon_scope_label = mode_label

        self._phonon_scope_hint = QLabel("", mode_value)
        self._phonon_scope_hint.setWordWrap(True)
        mode_layout = QHBoxLayout(mode_value)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.addWidget(self._phonon_scope_combo)
        mode_layout.addWidget(self._phonon_scope_hint, 1)

        return (
            WorkflowTableRow(
                after="",
                label=mode_label,
                value=mode_value,
                search_text=(
                    f"{PHONON_SCOPE_LABEL} {PHONON_SCOPE_FULL_CELL_LABEL} "
                    f"{PHONON_SCOPE_MUON_ONLY_LABEL} phonon scope partial hessian"
                ),
            ),
        )

    def num_farms(self) -> int:
        return max(1, int(self._num_farms_spin.value()))

    def num_farms_edited(self) -> bool:
        """Return whether the user changed the farm count since the dialog opened."""

        return self._num_farms_edited

    def _mark_num_farms_edited(self) -> None:
        self._num_farms_edited = True

    def phonon_scope(self) -> str | None:
        """Return the selected phonon mode (``full_cell`` or ``muon_only``), or ``None`` if mixed."""

        data = self._phonon_scope_combo.currentData()
        return data if isinstance(data, str) else None

    def phonon_scope_edited(self) -> bool:
        """Return whether the user picked a mode since the dialog opened."""

        return self._phonon_scope_edited and self.phonon_scope() is not None

    def _on_phonon_scope_changed(self) -> None:
        self._phonon_scope_edited = True
        self._refresh_phonon_scope_hint()

    def _refresh_phonon_scope_hint(self) -> None:
        if self._phonon_scope_locked:
            self._phonon_scope_hint.setText(
                self._phonon_scope_lock_reason or UNRELAXED_FULL_CELL_TOOLTIP
            )
            return
        scope = self.phonon_scope()
        if scope == PHONON_SCOPE_MUON_ONLY:
            self._phonon_scope_hint.setText(
                "Displaces the muon only (3 displacements, host ions held fixed)."
            )
        elif scope == PHONON_SCOPE_FULL_CELL:
            self._phonon_scope_hint.setText(
                "Displaces every ion in the supercell for full-cell phonons and host coupling."
            )
        else:
            self._phonon_scope_hint.setText(
                "Selected sites use different modes; choose one to apply to all."
            )

    def validate(self) -> list[str]:
        """Validate parameter values, refusing overrides controlled by Muon only mode."""

        errors = super().validate()
        if self._row_validator is not None:
            errors.extend(self._row_validator(self))
            return errors
        if self.phonon_scope() == PHONON_SCOPE_MUON_ONLY:
            try:
                overrides = build_workflow_settings_template(self.collect_values())
            except ValueError as exc:
                errors.append(str(exc))
            else:
                errors.extend(
                    muon_only_override_errors(
                        overrides.cell,
                        overrides.param,
                        owner="Muon only mode",
                    )
                )
        return errors


class HyperfineCouplingConfigDialog(ParameterDialog):
    """Parameter dialog for Hyperfine Coupling rows: one magres job each, task locked to MAGRES."""

    def __init__(
        self,
        *,
        specs: list[KeywordSpec],
        intro_text: str | None = None,
        read_only: bool = False,
        species_options: Sequence[str] = (),
        values: dict[str, object] | None = None,
        preferred_exclusive: str | None = None,
        advanced_names: Iterable[str] | None = None,
        mixed_names: Iterable[str] | None = None,
        defaults: Mapping[str, object] | None = None,
        mixed_defaults: Iterable[str] = (),
        parent=None,
    ) -> None:
        super().__init__(
            specs=specs,
            workflow_stage="hyperfine_coupling",
            locked_values={"task": "MAGRES"},
            intro_text=intro_text,
            read_only=read_only,
            species_options=species_options,
            values=values,
            preferred_exclusive=preferred_exclusive,
            advanced_names=advanced_names,
            mixed_names=mixed_names,
            defaults=defaults,
            mixed_defaults=mixed_defaults,
            parent=parent,
        )


class NudgedElasticBandConfigDialog(ParameterDialog):
    """NEB parameter dialog with a CASTEP task-farm control.

    Task farming splits the band's images across independent CASTEP farms, so a
    sweep costs ``ceil(images / farms)`` SCFs instead of ``images``. The farm
    count is a per-path setting rather than a submission-time one because it is
    written into the job's ``.param`` as ``NUM_FARMS`` when the job directory is
    materialized, before any runtime is chosen.

    The hint below the spin box is derived live from the dialog's *current*
    image count, so an unbalanced pairing (11 images over 5 farms wastes a
    quarter of the allocation) is visible before the job is ever submitted.
    """

    def __init__(
        self,
        *,
        specs: list[KeywordSpec],
        num_farms: int = 1,
        num_farms_mixed: bool = False,
        intro_text: str | None = None,
        read_only: bool = False,
        num_farms_editable: bool = True,
        species_options: Sequence[str] = (),
        values: dict[str, object] | None = None,
        preferred_exclusive: str | None = None,
        advanced_names: Iterable[str] | None = None,
        mixed_names: Iterable[str] | None = None,
        defaults: Mapping[str, object] | None = None,
        mixed_defaults: Iterable[str] = (),
        parent=None,
    ) -> None:
        self._num_farms_mixed = bool(num_farms_mixed)
        self._num_farms_edited = False
        super().__init__(
            specs=specs,
            workflow_stage="energy_barriers",
            locked_values={
                "task": "TRANSITIONSTATESEARCH",
                "tssearch_method": "NEB",
                "tssearch_neb_climbing": "TRUE",
            },
            # NUM_FARMS is owned by the dedicated Farms control and stored in
            # the row's extras, which also drives output filenames and MPI rank
            # checks; block any keyword-row copy so the control is the only source.
            blocked_names=("num_farms",),
            intro_text=intro_text,
            read_only=read_only,
            species_options=species_options,
            values=values,
            preferred_exclusive=preferred_exclusive,
            advanced_names=advanced_names,
            mixed_names=mixed_names,
            defaults=defaults,
            mixed_defaults=mixed_defaults,
            parent=parent,
        )
        if self._num_farms_mixed:
            # Sentinel 0 renders as blank via specialValueText so a mixed field
            # never shows a misleading "1", and choosing 1 (via setValue, stepUp
            # or typing) emits valueChanged(1) like any other edit.
            self._num_farms_spin.setRange(0, MAX_FARM_COUNT)
            self._num_farms_spin.setSpecialValueText(" ")
            self._num_farms_spin.setValue(0)
        else:
            self._num_farms_spin.setValue(max(1, int(num_farms)))
        self._num_farms_spin.setEnabled(bool(num_farms_editable and not read_only))
        self._num_farms_spin.valueChanged.connect(self._on_num_farms_value_changed)
        # Typing the value already shown changes nothing, but it is still a choice.
        self._num_farms_spin.lineEdit().textEdited.connect(self._on_num_farms_text_edited)
        self._refresh_farm_hint()

    def _has_mixed_values(self) -> bool:
        return super()._has_mixed_values() or self._num_farms_mixed

    def _build_workflow_rows(self) -> tuple[WorkflowTableRow, ...]:
        images_note = QLabel(
            "Intermediate images only: the finished band holds two more, the reactant and "
            "the product. An even count is rounded up to the next odd one, because climbing "
            "image is locked on.",
            self._table_widget,
        )
        images_note.setWordWrap(True)
        images_note.setObjectName("hintText")

        farms_value = QWidget(self._table_widget)
        self._num_farms_spin = QSpinBox(farms_value)
        farms_label = label_farm_count(self._num_farms_spin, self._table_widget)
        self._num_farms_mixed_marker = QLabel("mixed", farms_value)
        self._num_farms_mixed_marker.setObjectName("mixedValueMarker")
        self._num_farms_mixed_marker.setToolTip(MIXED_VALUE_TOOLTIP)
        self._num_farms_mixed_marker.setVisible(self._num_farms_mixed)
        self._farm_hint = QLabel("", farms_value)
        self._farm_hint.setWordWrap(True)
        farms_layout = QHBoxLayout(farms_value)
        farms_layout.setContentsMargins(0, 0, 0, 0)
        farms_layout.addWidget(self._num_farms_spin)
        farms_layout.addWidget(self._num_farms_mixed_marker)
        farms_layout.addWidget(self._farm_hint, 1)

        return (
            WorkflowTableRow(
                after="tssearch_max_path_points",
                label=QLabel("", self._table_widget),
                value=images_note,
            ),
            WorkflowTableRow(
                after="tssearch_force_tol",
                label=farms_label,
                value=farms_value,
                search_text=f"{FARM_COUNT_LABEL} task farms num_farms",
            ),
        )

    def num_farms(self) -> int:
        """Return the selected farm count (1 when farming is disabled)."""

        return max(1, int(self._num_farms_spin.value()))

    def num_farms_edited(self) -> bool:
        """Return whether the user changed the farm count since the dialog opened."""

        return self._num_farms_edited

    def num_farms_mixed(self) -> bool:
        """Return whether the farm count opened mixed and has not been edited yet."""

        return self._num_farms_mixed and not self._num_farms_edited

    def _mark_num_farms_edited(self) -> None:
        self._num_farms_edited = True
        self._num_farms_mixed_marker.setVisible(False)
        if self._num_farms_spin.minimum() < 1:
            self._num_farms_spin.setMinimum(1)
            self._num_farms_spin.setSpecialValueText("")

    def _on_num_farms_value_changed(self, value: int) -> None:
        if value >= 1:
            self._mark_num_farms_edited()
        self._refresh_farm_hint()

    def _on_num_farms_text_edited(self, _text: str) -> None:
        if self._num_farms_spin.value() >= 1:
            self._mark_num_farms_edited()
            self._refresh_farm_hint()

    def _on_editor_changed(self) -> None:
        super()._on_editor_changed()
        self._refresh_farm_hint()

    def set_values(self, values, *, preferred_exclusive=None) -> None:
        # Seeding values rebuilds rows rather than firing editor signals, so the
        # hint would otherwise keep describing the previous image count.
        super().set_values(values, preferred_exclusive=preferred_exclusive)
        self._refresh_farm_hint()

    def _current_image_count(self) -> int | None:
        raw = self.collect_values().get("tssearch_max_path_points")
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return None

    def _refresh_farm_hint(self) -> None:
        hint = self._farm_hint
        if self.num_farms_mixed():
            hint.setText(
                "Selected paths use different farm counts; each keeps its own unless changed."
                if self._num_farms_spin.isEnabled()
                else "Selected paths use different farm counts."
            )
            return
        farms = self.num_farms()
        if farms <= 1:
            hint.setText("Task farming disabled: every image runs on the full set of MPI ranks.")
            return
        images = self._current_image_count()
        if images is None:
            hint.setText(f"Needs at least {farms} MPI ranks, ideally a multiple of {farms}.")
            return
        distribution = neb_farm_distribution(images=images, farms=farms)
        text = (
            f"{plural(images, 'image')} over {farms} farms → {_farm_split_text(distribution)} "
            f"({distribution.efficiency:.0%} balance). "
            f"Needs at least {farms} MPI ranks, ideally a multiple of {farms}."
        )
        if distribution.idle_farms:
            text += f" {plural(distribution.idle_farms, 'farm')} would sit idle."
        hint.setText(text)
