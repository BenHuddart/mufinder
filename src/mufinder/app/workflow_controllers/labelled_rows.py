"""Row removal for a workflow whose rows are labels on a row table.

Pristine Relaxation, Muon Relaxations and UEP list one labelled row per job on
a :class:`~mufinder.app.workflow_row_widget.RowTableWidget`. Their rows leave
through the base's one row-removal procedure
(:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`);
:class:`LabelledRowController` supplies its hooks once for all three:

- ``removal_items``: one clean-up item per job folder of a row (a row bound to
  jobs in several definitions has one per job), all keyed by the row's key; a
  row with no job has one item with no jobs;
- ``drop_removed_rows``: the rows leave their definitions, the form saved in
  ``ui_state`` and the table, and the project is saved again when the saved
  copy held them (:meth:`LabelledRowController.removal_touches_saved_project`),
  so reopening without saving does not bring a removed row back;
- ``rows_kept_partly``: a row that stays after losing some of its jobs saves
  the project the same way.

A renamed row keeps its jobs: :meth:`LabelledRowController.rename_row` moves
their bindings and the row to its new key in every row definition; of two rows
a saved form gives one label, each job stays with the one that has the
settings it ran with (:meth:`LabelledRowController.row_takes_jobs`).

A workflow adds what is its own by overriding a hook and calling it on
``super()``: Muon Relaxations returns the sites no row lists any more to
``generated`` and refreshes the Generation page when one changed
(``drop_labelled_rows``), and refreshes the Relaxation Analysis page after any
clean-up (``clean_up_removed_rows``); UEP, whose row is one row on every source
structure, closes the analysis window and drops the stored search of each job
that went, and rebuilds the Generation page (``drop_removed_rows``,
``rows_kept_partly``).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Protocol
from uuid import UUID

from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationDefinition, Job
from mufinder.services.definition_mappings import (
    LABEL_MAPPING,
    moving_mapping_keys,
    rename_row_in_definition,
)
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.workflow.naming import labels_share_seed_name, normalized_seed_label

from mufinder.app.workflow_config_codecs import stored_row_keys
from mufinder.app.workflow_controllers.base import (
    LazyView,
    WorkflowJobController,
    current_view,
    require_view,
)


class LabelledRowView(Protocol):
    """What row removal and runtime state clearing need from a row table."""

    def remove_rows_for_keys(self, keys: Collection[str]) -> None: ...

    def set_runtime_states(self, states: Mapping[str, Any]) -> None: ...

    def submission_config(self, keys: Sequence[object]) -> object | None: ...


class LabelledRowController(WorkflowJobController):
    """A workflow whose rows are labels on a row table; removes them with their jobs.

    A subclass sets :attr:`form_state_key` and keeps its row table in
    ``self._view``.
    """

    row_noun = "relaxation"
    removed_entry_noun = ("relaxation", "relaxations")
    #: The ``ui_state`` key the page's form is saved under.
    form_state_key: str = ""
    #: The page's configuration codec and the signature of one of its rows
    #: (two rows with equal signatures run the same job), for renaming rows.
    deserialize_config: ClassVar[Callable[[object], Any]]
    serialize_config: ClassVar[Callable[[Any], dict[str, object]]]
    row_signature: ClassVar[Callable[[Any], tuple[object, ...]]]
    #: The mappings a row's key binds in: its jobs, and on Muon its seed names.
    row_mapping_names: tuple[str, ...] = (LABEL_MAPPING,)
    _view_handle: LabelledRowView | LazyView[Any]

    def _current_view(self) -> Any:
        return current_view(self._view_handle)

    @property
    def _view(self) -> Any:
        return require_view(self._view_handle)

    @_view.setter
    def _view(self, value: Any) -> None:
        self._view_handle = value

    def clear_runtime_state(self) -> None:
        if (view := self._current_view()) is not None:
            view.set_runtime_states({})

    def configure(self, config: Any) -> object:
        """Store ``config``, the page's rows, as the active definition (each page's own)."""

        raise NotImplementedError

    def store_shown_configuration(self, keys: Sequence[object]) -> bool:
        """Store the page's rows, as its ``Run`` does: the page's checks, then :meth:`configure`.

        ``False`` when a check failed (it warned) or :meth:`configure` refused.
        """

        config = self._view.submission_config(keys)
        return config is not None and self.configure(config) is not False

    def removed_row_label(self, key: str) -> str:
        """Return how a removal's questions and warnings name the row of ``key``."""

        return key

    def binds_job(self, key: str) -> bool:
        """Return whether a row definition still binds the row key ``key`` to a job.

        The same lookup a removal makes (:meth:`jobs_for_removed_rows`), so a
        row given that key would take the job's state and its removal the job;
        the row table gives no new or renamed row such a key. No row need
        show it: a renamed row takes its jobs with it (:meth:`rename_row`), but
        a project saved by an older build can keep a binding under a renamed
        row's old label, and a row of a saved repeat leaves its label's job with
        the other row.
        """

        return bool(self.jobs_for_removed_rows({key}))

    def has_locked_job(self, key: str) -> bool:
        """Return whether any row definition binds ``key`` to an active or completed job."""

        return any(
            job.status in (JobStatus.ACTIVE, JobStatus.COMPLETED)
            for job in self.jobs_for_removed_rows({key})
        )

    def locked_job_keys(self, keys: Collection[str]) -> set[str]:
        """Return the subset of ``keys`` bound to an active or completed job in any row definition.

        Scans :meth:`row_definitions` once for the whole batch, matching
        :meth:`has_locked_job` per key.
        """

        key_set = set(keys)
        if not key_set or self._context.document() is None:
            return set()
        matches = self.row_key_matcher(key_set)
        locked_bindings: list[tuple[object, object]] = []
        for definition in self.row_definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict):
                continue
            for bound_key, raw_job_id in mapping.items():
                if not matches(bound_key):
                    continue
                job = self._bound_job(raw_job_id)
                if job is not None and job.status in (JobStatus.ACTIVE, JobStatus.COMPLETED):
                    locked_bindings.append((bound_key, raw_job_id))
        if not locked_bindings:
            return set()
        by_label: dict[str, list[str]] = {}
        for key in key_set:
            by_label.setdefault(self.label_for_key(key), []).append(key)
        locked: set[str] = set()
        for bound_key, raw_job_id in locked_bindings:
            for candidate in by_label.get(self.label_for_key(str(bound_key)), ()):
                if (
                    candidate not in locked
                    and self.row_key_matcher({candidate})(bound_key)
                    and self.binding_fits(candidate, raw_job_id)
                ):
                    locked.add(candidate)
        return locked

    def key_shares_scope(self, key: str, other_key: str) -> bool:
        """Return whether ``key`` and ``other_key`` share one CASTEP seed-name space.

        Default: every row of the workflow shares one space. Multi-tab pages
        whose tabs write into separate folders (Muon Relaxations) override this
        so positive-muon and muonium labels do not block each other.
        """

        del key, other_key
        return True

    def _moving_bindings(
        self, old_key: str, row: Any, kept: Sequence[Any] = ()
    ) -> set[tuple[UUID, str]]:
        """Return the ``(definition.id, bound_key)`` bindings that move when ``row`` renames off ``old_key``."""

        moving: set[tuple[UUID, str]] = set()
        for definition in self.row_definitions():
            keys, _stored = self._bindings_going_with(definition, old_key, row, kept)
            if not keys:
                continue
            mapping = definition.parameters.get(self.mapping_name, {})
            if isinstance(mapping, dict):
                for bound_key in moving_mapping_keys(mapping, old_key, keys):
                    moving.add((definition.id, bound_key))
        return moving

    def colliding_bound_label(
        self,
        key: str,
        *,
        ignore_key: str | None = None,
        moving_from: tuple[str, Any, Sequence[Any]] | None = None,
    ) -> str | None:
        """Return a bound job's label whose key or CASTEP seed name collides with ``key``, or ``None``.

        Walks every row definition's job mapping. An exact key match
        (:meth:`row_key_matcher`) against any live job always blocks (so a bare
        legacy binding that ``job_for_label`` falls back to can never be
        silently claimed by a new or renamed row in another charge state). A
        punctuation/whitespace seed-name collision
        (:func:`~mufinder.workflow.naming.labels_share_seed_name`) blocks when
        the binding shares ``key``'s scope (:meth:`key_shares_scope`) and its
        job fits ``key`` (:meth:`binding_fits`).

        When ``moving_from`` is given as ``(old_key, row, kept)``, only the
        specific ``(definition.id, bound_key)`` bindings that actually move
        with that rename (:meth:`_moving_bindings`) are exempt; otherwise
        ``ignore_key`` skips bindings matching that key.
        """

        target_label = self.label_for_key(key)
        if not target_label.strip():
            return None
        exact_matches = self.row_key_matcher({key})
        if moving_from is not None:
            old_key, row, kept = moving_from
            ignored_bindings = self._moving_bindings(old_key, row, kept)
            ignore_matches = lambda _candidate: False  # noqa: E731
        else:
            ignored_bindings = set()
            ignore_matches = (
                self.row_key_matcher({ignore_key}) if ignore_key else (lambda _candidate: False)
            )
        normalized_match: str | None = None
        for definition in self.row_definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict):
                continue
            for bound_key, raw_job_id in mapping.items():
                if (
                    not isinstance(bound_key, str)
                    or ignore_matches(bound_key)
                    or (definition.id, bound_key) in ignored_bindings
                ):
                    continue
                if exact_matches(bound_key):
                    if self._bound_job(raw_job_id) is not None:
                        return self.label_for_key(bound_key)
                    continue
                if not self.key_shares_scope(key, bound_key):
                    continue
                if not self.binding_fits(key, raw_job_id):
                    continue
                bound_label = self.label_for_key(bound_key)
                if normalized_match is None and labels_share_seed_name(target_label, bound_label):
                    normalized_match = bound_label
        return normalized_match

    def first_colliding_bound_label(self, keys: Sequence[str]) -> tuple[str, str] | None:
        """Return ``(key, bound_label)`` for the first key in ``keys`` colliding with another bound job.

        Walks :meth:`row_definitions` once for the whole batch and matches
        calling :meth:`colliding_bound_label` per key with ``ignore_key=key``.
        """

        if not keys:
            return None
        by_seed: dict[str, list[tuple[str, str, object]]] = {}
        for definition in self.row_definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict):
                continue
            for bound_key, raw_job_id in mapping.items():
                if not isinstance(bound_key, str):
                    continue
                bound_label = self.label_for_key(bound_key)
                if not bound_label.strip():
                    continue
                by_seed.setdefault(normalized_seed_label(bound_label), []).append(
                    (bound_key, bound_label, raw_job_id)
                )
        if not by_seed:
            return None
        for key in keys:
            target_label = self.label_for_key(key)
            if not target_label.strip():
                continue
            candidates = by_seed.get(normalized_seed_label(target_label))
            if not candidates:
                continue
            ignore_matches = self.row_key_matcher({key})
            for bound_key, bound_label, raw_job_id in candidates:
                if ignore_matches(bound_key):
                    continue
                if not self.key_shares_scope(key, bound_key):
                    continue
                if not self.binding_fits(key, raw_job_id):
                    continue
                return key, bound_label
        return None

    def config_row_key(self, row: Any) -> str:
        """Return the row key of a configuration row: its label."""

        return str(row.label)

    def label_for_key(self, key: str) -> str:
        """Return the label a row of row key ``key`` shows: the key."""

        return key

    def binding_fits(self, key: str, raw_job_id: object) -> bool:
        """Return whether a binding of row key ``key`` to ``raw_job_id`` names a job of the project."""

        return self._bound_job(raw_job_id) is not None

    def _bound_job(self, raw_job_id: object) -> Job | None:
        document = self._context.document()
        if document is None:
            return None
        try:
            return document.jobs.get(UUID(str(raw_job_id)))
        except ValueError:
            return None

    def _bindings_going_with(
        self, definition: CalculationDefinition, key: str, row: Any, kept: Sequence[Any]
    ) -> tuple[list[str], Any | None]:
        """Return the bindings of row key ``key`` in ``definition`` that go with ``row``.

        With them, the definition's row for ``key`` that goes too (``None``:
        the first). The bindings are the mapping keys by which ``definition``
        binds ``key`` to a job of that key (:meth:`row_key_matcher`,
        :meth:`binding_fits`). The definition's row for ``key`` is its only one;
        a definition an older build saved can list the key twice, and then it is
        the one with ``row``'s settings (:attr:`row_signature`), or none goes.
        When the rows ``kept`` keep the label (a repeat in a saved form), the
        jobs go with ``row`` only when it, and none of ``kept``, has the
        settings of a row that ``definition`` stored under ``key``: the job
        stays with the label whenever another row keeping that label also
        matches.
        """

        mapping = definition.parameters.get(self.mapping_name, {})
        if not isinstance(mapping, dict):
            return [], None
        key_matches = self.row_key_matcher({key})
        keys = [
            mapping_key
            for mapping_key, raw_job_id in mapping.items()
            if key_matches(mapping_key) and self.binding_fits(key, raw_job_id)
        ]
        if not keys:
            return [], None
        config = self.deserialize_config(definition.parameters.get("configuration", {}))
        stored = [
            stored for stored in getattr(config, "rows", ()) if self.config_row_key(stored) == key
        ]
        signature = self.row_signature(row)
        stored_signatures = [self.row_signature(other) for other in stored]
        if len(stored) > 1:
            stored = [other for other in stored if self.row_signature(other) == signature][:1]
            if not stored:
                return [], None
        if not kept:
            return keys, stored[0] if stored else None
        if not stored or self.row_signature(stored[0]) != signature:
            return [], None
        if any(self.row_signature(other) in stored_signatures for other in kept):
            return [], None
        return keys, stored[0]

    def row_takes_jobs(self, key: str, row: Any, kept: Sequence[Any] = ()) -> bool:
        """Return whether renaming ``row``, keyed ``key``, would take jobs with it.

        ``row`` is a configuration row of the page (``config_for_rows``) and
        ``kept`` the rows that keep its label, for a repeat in a saved form.
        See :meth:`rename_row`.
        """

        return any(
            self._bindings_going_with(definition, key, row, kept)[0]
            for definition in self.row_definitions()
        )

    def rename_row(self, old_key: str, new_key: str, row: Any, kept: Sequence[Any] = ()) -> None:
        """Move the jobs of the renamed row ``row`` from row key ``old_key`` to ``new_key``.

        A renamed row keeps its jobs. In each of :meth:`row_definitions` that
        binds ``old_key`` to a job (on UEP, every source structure's; on Muon
        Relaxations, by the charge-qualified key or a bare legacy one whose job
        fits the tab), the binding moves to ``new_key`` with its seed name, and
        the configuration row keyed ``old_key`` takes the new label
        (:func:`~mufinder.services.definition_mappings.rename_row_in_definition`);
        when that drops a row left under the new label, the definition's input
        sites follow its rows (:meth:`configured_site_ids`). The old label is
        then free, and the renamed row shows the job and goes with it when
        removed. The jobs, their labels and folders stay as they are.

        ``row`` is the renamed row as a configuration row, under its old label,
        and ``kept`` the rows that still have that label: a saved form may
        repeat a label. Then each definition's job stays with the label unless
        only ``row`` has the settings it ran with
        (:meth:`_bindings_going_with`). Nothing moves to a blank key or label,
        or to a key whose label or normalised CASTEP seed name collides with
        another bound job (:meth:`colliding_bound_label`), which the row table
        refuses anyway. The page's rows are refreshed when a job moved. The
        change is kept in memory with the page's form; a save writes both.
        """

        new_label = self.label_for_key(new_key)
        if not new_key or not new_label.strip() or new_key == old_key:
            return
        if self.colliding_bound_label(new_key, moving_from=(old_key, row, kept)) is not None:
            return
        moved = False
        for definition in self.row_definitions():
            keys, stored = self._bindings_going_with(definition, old_key, row, kept)
            if not keys:
                continue
            dropped = rename_row_in_definition(
                definition,
                old_key,
                new_key,
                new_label,
                mapping_keys=keys,
                deserialize=self.deserialize_config,
                serialize=self.serialize_config,
                row_key=self.config_row_key,
                relabels=None if stored is None else (lambda candidate: candidate == stored),
                collides_with_new=lambda candidate: (
                    self.key_shares_scope(new_key, self.config_row_key(candidate))
                    and (
                        self.config_row_key(candidate) == new_key
                        or labels_share_seed_name(new_label, str(candidate.label))
                    )
                ),
                mapping_names=self.row_mapping_names,
            )
            if dropped:
                definition.input_site_ids = self.configured_site_ids(
                    definition.parameters.get("configuration", {})
                )
            moved = True
        if moved:
            self.refresh_view()

    def removal_archive_root(self, job: Job, job_dir: Path) -> Path:
        """Return where a removed row's moved files go: ``<root>/removed_from_workflow``.

        The output folder of the row definition that binds ``job``, else the
        folder ``job_dir`` is in.
        """

        for definition in self.row_definitions():
            mapping = definition.parameters.get(self.mapping_name, {})
            if not isinstance(mapping, dict) or str(job.id) not in {
                str(value) for value in mapping.values()
            }:
                continue
            root = self._context.definition_output_directory(definition)
            if root is not None:
                return root
        return job_dir.parent

    def removal_items(self, keys: Sequence[object]) -> list[JobCleanupItem]:
        """Return one item per job folder of each row of ``keys``, in the order given.

        A row's jobs are those its key binds in every row definition
        (:meth:`jobs_for_removed_rows`); a job two rows share goes with the
        first. A row with no job has one item with no jobs.
        """

        def row_jobs(key: str) -> list[tuple[Job, Path | None]]:
            jobs = []
            for job in self.jobs_for_removed_rows({key}):
                job_dir = self._context.job_output_directory(job)
                root = self.removal_archive_root(job, job_dir) if job_dir is not None else None
                jobs.append((job, root))
            return jobs

        return self.row_removal_items(keys, row_jobs, row_name=self.removed_row_label)

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        """Save when a row that stays lost some of its jobs and the saved project held them.

        The jobs that went are gone from disk: the saved project must not bring
        them back.
        """

        if self.removal_touches_saved_project(cleaned):
            self.autosave_after_removal()

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop the rows ``removed`` from their definitions, the saved form and the table.

        Then saves the project when its saved copy held them.
        """

        autosave = self.removal_touches_saved_project(removed)
        if self.drop_labelled_rows(removed_row_keys(removed)) or autosave:
            self.autosave_after_removal()

    def drop_labelled_rows(self, keys: Collection[str]) -> bool:
        """Drop the rows ``keys`` name from the definitions, the saved form and the table.

        Returns whether something else the saved project holds changed with
        them (nothing here); a workflow that changes more extends this.
        """

        self.remove_rows(keys)
        self.remove_labels_from_form_state(keys)
        if (view := self._current_view()) is not None:
            view.remove_rows_for_keys(keys)
        return False

    def remove_labels_from_form_state(self, labels: Collection[str]) -> None:
        """Drop the rows ``labels`` name from the form saved in ``ui_state``.

        Rows are matched by :meth:`row_key_matcher` on their stored keys.
        """

        document = self._context.document()
        if document is None:
            return
        state = document.ui_state.get(self.form_state_key, {})
        if not isinstance(state, dict):
            return
        rows = state.get("rows", [])
        if not isinstance(rows, list):
            return
        key_matches = self.row_key_matcher(labels)
        kept = [
            row
            for row in rows
            if not (isinstance(row, dict) and any(key_matches(key) for key in stored_row_keys(row)))
        ]
        document.ui_state[self.form_state_key] = {**state, "rows": kept}

    def removal_touches_saved_project(self, removed: Sequence[JobCleanupItem]) -> bool:
        """Return whether removing the rows of ``removed`` changes the saved project.

        True when one of them had files on disk, when the saved project holds
        one of their jobs, or when a saved definition lists one of the rows.
        Read before the rows leave their definitions.
        """

        document = self._context.document()
        if document is None:
            return False
        service = self._context.project_service
        if any(item.directory is not None for item in removed):
            return True
        if any(service.is_saved(document, "jobs", job.id) for item in removed for job in item.jobs):
            return True
        key_matches = self.row_key_matcher(removed_row_keys(removed))
        for definition in self.definitions():
            if not service.is_saved(document, "calculations", definition.id):
                continue
            config = definition.parameters.get("configuration", {})
            rows = config.get("rows", []) if isinstance(config, dict) else []
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and any(key_matches(key) for key in stored_row_keys(row)):
                    return True
        return False


def removed_row_keys(removed: Sequence[JobCleanupItem]) -> list[str]:
    """Return the distinct row keys of ``removed``, in order."""

    return list(dict.fromkeys(str(item.key) for item in removed))


__all__ = ["LabelledRowController", "LabelledRowView", "removed_row_keys"]
