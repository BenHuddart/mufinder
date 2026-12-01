"""Row removal for a workflow whose rows are labels on a row table.

Pristine Relaxation and Muon Relaxations list one labelled row per job on a
:class:`~mufinder.app.workflow_row_widget.RowTableWidget`. Their rows leave
through the base's one row-removal procedure
(:meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`);
:class:`LabelledRowController` supplies its hooks once for both:

- ``removal_items``: one clean-up item per job folder of a row (a row bound to
  jobs in several definitions has one per job), all keyed by the row's key; a
  row with no job has one item with no jobs, and so has a row repeating the
  key of a row left on the page (:meth:`LabelledRowController.keys_still_shown`):
  that row goes alone, and the jobs stay with the row left;
- ``drop_removed_rows``: the rows leave their definitions, the form saved in
  ``ui_state`` and the table, and the project is saved again when the saved
  copy held them (:meth:`LabelledRowController.removal_touches_saved_project`),
  so reopening without saving does not bring a removed row back.

A workflow adds what is its own by overriding a hook and calling it on
``super()``: Muon Relaxations returns the sites no row lists any more to
``generated`` (``drop_labelled_rows``) and refreshes the Relaxation Analysis
page after any clean-up (``clean_up_removed_rows``).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Protocol
from uuid import UUID

from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Job
from mufinder.services.job_file_cleanup import JobCleanupItem, JobCleanupOutcome

from mufinder.app.workflow_config_codecs import stored_row_keys
from mufinder.app.workflow_controllers.base import WorkflowJobController


class LabelledRowView(Protocol):
    """What row removal needs from a row table."""

    def remove_rows_for_keys(self, keys: Collection[str]) -> None: ...

    def keys_left_listed(self, keys: Collection[str]) -> Collection[str]: ...


class LabelledRowController(WorkflowJobController):
    """A workflow whose rows are labels on a row table; removes them with their jobs.

    A subclass sets :attr:`form_state_key` and keeps its row table in
    ``self._view``.
    """

    row_noun = "relaxation"
    removed_entry_noun = ("relaxation", "relaxations")
    #: The ``ui_state`` key the page's form is saved under.
    form_state_key: str = ""
    #: The status shown when the save after a removal fails.
    removal_autosave_failure: str = "Rows were removed, but autosave failed."
    _view: LabelledRowView

    def removed_row_label(self, key: str) -> str:
        """Return how a removal's questions and warnings name the row of ``key``."""

        return key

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
        first. A row with no job has one item with no jobs, and so has a row
        whose key a row left on the page still shows (:meth:`keys_still_shown`):
        that row keeps the jobs.
        """

        cleanup = self._context.job_file_cleanup
        shown = self.keys_still_shown(keys)
        items: list[JobCleanupItem] = []
        seen: set[UUID] = set()
        for raw_key in keys:
            key = str(raw_key)
            label = self.removed_row_label(key)
            if key in shown:
                items.append(JobCleanupItem(label=label, key=key))
                continue
            jobs = [job for job in self.jobs_for_removed_rows({key}) if job.id not in seen]
            seen.update(job.id for job in jobs)
            if not jobs:
                items.append(JobCleanupItem(label=label, key=key))
            for job in jobs:
                job_dir = self._context.job_output_directory(job)
                items.append(
                    cleanup.plan_item(
                        [job],
                        label=label,
                        key=key,
                        archive_root=(
                            self.removal_archive_root(job, job_dir) if job_dir is not None else None
                        ),
                    )
                )
        return items

    def clean_up_removed_rows(self, items: Sequence[JobCleanupItem]) -> JobCleanupOutcome:
        """Clean up as the base does; save when a row that stays lost some of its jobs.

        A row whose other folder could not be updated stays, but the jobs that
        went are gone from disk: the saved project must not bring them back.
        """

        outcome = super().clean_up_removed_rows(items)
        failed = {str(failure.item.key) for failure in outcome.failures}
        kept_partly = [item for item in outcome.cleaned if str(item.key) in failed]
        if kept_partly and self.removal_touches_saved_project(kept_partly):
            self.autosave_after_removal()
        return outcome

    def cancelled_job_count(self, keys: Collection[str]) -> int:
        """Return how many queued or running jobs removing the rows of ``keys`` cancels.

        For the table's confirmation, which passes the keys whose every row
        goes: their jobs in every row definition (:meth:`jobs_for_removed_rows`),
        each once, whether or not a row shows it.
        """

        return sum(job.status == JobStatus.ACTIVE for job in self.jobs_for_removed_rows(set(keys)))

    def keys_still_shown(self, keys: Iterable[object]) -> set[str]:
        """Return those of ``keys`` a row the removal leaves on the page still shows.

        Such a key's jobs stay with that row, and so does its place in the
        definitions: removing a row that repeats another row's key removes
        that row alone.
        """

        return set(self._view.keys_left_listed({str(key) for key in keys}))

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop the rows ``removed`` from their definitions, the saved form and the table.

        Then saves the project when its saved copy held them. A row that
        repeats the key of a row left on the page leaves the table and the
        form only (:meth:`drop_labelled_rows`).
        """

        autosave = self.removal_touches_saved_project(removed)
        if self.drop_labelled_rows(removed_row_keys(removed)) or autosave:
            self.autosave_after_removal()

    def drop_labelled_rows(self, keys: Collection[str]) -> bool:
        """Drop the rows ``keys`` name from the definitions, the saved form and the table.

        A key a row left on the page still shows (:meth:`keys_still_shown`)
        stays in the definitions and the saved form; the removed row leaves
        the form when the table, saved as it changes, drops it. Returns whether
        something else the saved project holds changed with them (nothing
        here); a workflow that changes more extends this.
        """

        shown = self.keys_still_shown(keys)
        going = [key for key in keys if key not in shown]
        if going:
            # A removal of repeats alone leaves every definition as it was.
            self.remove_rows(going)
            self.remove_labels_from_form_state(going)
        self._view.remove_rows_for_keys(keys)
        return False

    def autosave_after_removal(self) -> None:
        """Save the project, saying so when the save fails."""

        self._context.persist_ui_state(failure_message=self.removal_autosave_failure)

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
