"""Workflows whose rows are relaxed muon sites.

:class:`RelaxedSiteSourceController` is the shared home of the source rows of
Quantum Corrections and Hyperfine Coupling: one row, and one job, per relaxed
muon site chosen for the page.

- **Listing.** :meth:`RelaxedSiteSourceController.listed_rows` returns the rows
  a page lists (:func:`~mufinder.services.stopping_sites.relaxed_site_rows`):
  the sites chosen for it with ``Add sites…`` (the definition's
  ``selected_sources``) and every site it has a job for. A chosen site that went
  stale before it ran stays, greyed, with the reason.
- **Choosing.** :meth:`RelaxedSiteSourceController.add_sites` opens the Site
  catalogue to choose sites (:func:`~mufinder.app.muon_sites_dialog.choose_sites`);
  :meth:`RelaxedSiteSourceController.remove_sources` takes chosen sites with no
  job off the page.
- **Storing.** :meth:`RelaxedSiteSourceController.ensure_definition` adds the
  rows' sources to the active definition, registering one when there is none;
  :meth:`RelaxedSiteSourceController.store_sources` is where an existing
  definition's ``sources`` and ``selected_sources`` lists are written.
- **Naming.** :meth:`RelaxedSiteSourceController.site_title`,
  :meth:`RelaxedSiteSourceController.site_names` and
  :meth:`RelaxedSiteSourceController.row_phrase` name a row by its site's
  record name and charge state. The site is renamed in the Site catalogue only.
- **Rows and jobs.** A row's state, the jobs of a set of rows, what a run
  would write for a row, the active-host check before a submission, job-to-row
  lookup (including read-only historical/orphaned ``result:<id>`` rows), and
  row removal via :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.remove_keys`.

It subclasses
:class:`~mufinder.app.workflow_controllers.completed_row_edits.CompletedRowEditsController`,
which runs a completed row again with other parameters. A workflow names its
page title, the prompt it chooses sites with, its row's job, how a row's job
config is built and expanded, how its definition is registered, and (when it
shows read-only ``result:<id>`` rows or removes companion jobs) the narrow
hooks :meth:`RelaxedSiteSourceController.result_for_id`,
:meth:`RelaxedSiteSourceController.newest_results`,
:meth:`RelaxedSiteSourceController.removal_jobs_for_key`, and
:meth:`RelaxedSiteSourceController.drop_job_mappings_for_keys`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from mufinder.castep_io.input_diff import JobInputTexts
from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import CalculationDefinition, Job, Result
from mufinder.domain.text import plural
from mufinder.services.job_file_cleanup import JobCleanupItem
from mufinder.services.project_service import ProjectDocument
from mufinder.services.source_candidates import (
    JOB_ROW_PREFIX,
    RESULT_ROW_PREFIX,
    SELECTED_SOURCES_KEY,
    PhononSourceCandidate,
    UnrelaxedTransitionStateSource,
    eligible_phonon_source_candidates,
    eligible_quantum_source_candidates,
    orphan_result_site_label,
    phonon_source_candidate_by_key,
    phonon_source_charge_state,
    quantum_source_candidate_by_key,
    relaxed_site_job_keys,
    remove_selected_sources,
    result_row_key,
    run_for_result,
    selected_source_keys,
    serialize_quantum_sources,
)
from mufinder.services.stopping_sites import (
    RelaxedSiteRow,
    SiteSelectionAcceptedKinds,
    SiteSelectionRequest,
    keys_leaving_catalogue_for_rows,
    reconcile_stopping_sites,
    relaxed_site_rows,
    relaxed_site_selection_reason,
    site_record_names,
    site_relaxed_with_text,
    stopping_sites_by_key,
)
from mufinder.workflow import StructureBridgeError, render_job
from mufinder.workflow.types import JobSpec

from mufinder.app import muon_sites_dialog, workflow_table_utils
from mufinder.app.relaxation_types import RelaxationRunState
from mufinder.app.workflow_config_codecs import store_workflow_row_configuration
from mufinder.app.workflow_controllers.base import (
    LazyView,
    WorkflowControllerContext,
    confirm_active_host,
    current_view,
    dedupe_jobs,
    require_view,
)
from mufinder.app.workflow_controllers.completed_row_edits import CompletedRowEditsController
from mufinder.app.workflow_controllers.labelled_rows import removed_row_keys
from mufinder.app.workflow_dialogs import SourceConfigureResult
from mufinder.app.workflow_submission import (
    EDITED_ROW_STATUS,
    effective_row_status,
    workflow_row_state_is_ready,
)


#: The state of a chosen site with no job that went stale: it cannot run.
STALE_ROW_STATUS = "stale"


class RelaxedSiteSourceDeps(Protocol):
    """The window-side handles every relaxed-site source workflow needs.

    The host-mismatch handlers ask whether to switch the active host before a
    submission; ``show_page`` opens a navigator route, for the Site
    catalogue's ``Go to Muon Sites →``.
    """

    handle_structure_host_mismatch: Callable[[object], bool]
    handle_site_host_mismatch: Callable[[object], bool]
    show_page: Callable[[str], object]


class RelaxedSiteSourceView(Protocol):
    """What the controller asks of a relaxed-site source page."""

    def window(self) -> object: ...


#: The title of the notice that refuses a Run over sites on more than one host.
MIXED_HOSTS_TITLE = "Sites on more than one host"


def mixed_hosts_message(host_labels: Sequence[str]) -> str:
    """Say that the sites of a Run belong to the hosts ``host_labels`` and must run apart."""

    quoted = [f"'{label}'" for label in host_labels]
    names = quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"
    return (
        f"These sites belong to {plural(len(host_labels), 'host structure')}, {names}, so "
        "they cannot run together. Run each host's sites separately."
    )


def _candidate_charge_label(candidate: PhononSourceCandidate) -> str:
    charge_state = phonon_source_charge_state(candidate)
    return muon_charge_state_label(charge_state) if charge_state is not None else ""


def _candidate_input_structure_id(
    document: ProjectDocument, candidate: PhononSourceCandidate
) -> UUID | None:
    if isinstance(candidate, UnrelaxedTransitionStateSource):
        seed_id = candidate.seed_structure_id
        return seed_id if seed_id is not None and seed_id in document.structures else None
    return candidate.structure.id


@dataclass
class _ListedRowIndex:
    """One read of a relaxed-site page's listed rows for an ``answering_rows_once`` block."""

    #: First listed row key holding each job in the active definition.
    bound: dict[UUID, str]
    #: Eligible source candidates by key, for ``orphan_job_row_key`` lookups.
    candidates_by_key: dict[str, PhononSourceCandidate] | None = None
    #: Newest result per job id, built lazily on the first completed unlisted job.
    newest_by_job: dict[UUID, Result] | None = None
    #: First ``(definition, key)`` binding each job across ``definitions()`` and ``job_mapping_names``.
    def_and_key_by_job: dict[str, tuple[CalculationDefinition, str]] | None = None


class RelaxedSiteSourceController(CompletedRowEditsController):
    """A workflow with one row, and one job, per eligible relaxed muon site."""

    completed_row_noun = "site"
    row_noun = "site"
    removed_entry_noun = ("site", "sites")
    #: The page's name in its status and autosave failure messages (``Quantum Corrections``).
    page_title: str = ""
    #: The Site catalogue's title when it opens to choose sites for the page.
    site_selection_prompt: str = ""
    #: Whether the workflow opts into unrelaxed transition states (for muon-only
    #: Hessian pre-screening); stays ``False`` for Hyperfine Coupling.
    include_unrelaxed_transition_states: bool = False
    #: Which site kinds ``Add sites…`` accepts in the Site catalogue.
    site_selection_accepted_kinds: SiteSelectionAcceptedKinds = "stopping_sites"
    #: Whether ``Add sites…`` allows selecting unrelaxed transition-state rows.
    site_selection_allow_unrelaxed: bool = False
    #: Whether the page lists read-only historical/orphaned ``result:<id>`` rows.
    #: When ``False``, :meth:`jobs_for_keys` and :meth:`key_for_job` keep the
    #: cross-definition lookup over all workflow definitions.
    supports_orphan_result_rows: bool = False
    #: Whether orphan-result labels also consult the owning definition's stored
    #: ``configuration["sources"]`` entries when ``Result.data`` carries no source fields.
    orphan_labels_from_definition: bool = False
    #: Final fallback display label for an orphaned result whose site and job have no label.
    orphan_result_fallback_label: str = ""

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: RelaxedSiteSourceDeps,
        view: RelaxedSiteSourceView | LazyView[Any],
    ) -> None:
        super().__init__(context)
        self._deps = deps
        self._view_handle = view
        self._orphan_removal_bindings: dict[str, tuple[UUID, str]] = {}
        self._scoped_candidates_by_key: dict[str, PhononSourceCandidate] | None = None
        self._listed_row_index: _ListedRowIndex | None = None

    def _clear_row_index(self) -> None:
        super()._clear_row_index()
        self._listed_row_index = None

    def _open_listed_row_index(self) -> _ListedRowIndex | None:
        """Return the open ``answering_rows_once`` block's listed-row index, or ``None`` outside one."""

        if self._row_lookup_depth == 0:
            return None
        if self._listed_row_index is None:
            bound: dict[UUID, str] = {}
            candidates_by_key: dict[str, PhononSourceCandidate] | None = None
            active_def = self.active_definition()
            if active_def is not None:
                all_candidates = list(self.candidates())
                candidates_by_key = {candidate.key: candidate for candidate in all_candidates}
                for row in self.listed_rows(candidates=all_candidates, definition=active_def):
                    listed_job = self.row_job(active_def, row.key)
                    if listed_job is not None:
                        bound.setdefault(listed_job.id, row.key)
            self._listed_row_index = _ListedRowIndex(
                bound=bound,
                candidates_by_key=candidates_by_key,
            )
        return self._listed_row_index

    def definition_and_key_for_job(
        self, job: Job
    ) -> tuple[CalculationDefinition, str] | tuple[None, None]:
        """Return the definition and row key binding ``job``, reusing the open row index when active."""

        index = self._listed_row_index
        if index is None:
            return super().definition_and_key_for_job(job)
        if index.def_and_key_by_job is None:
            lookup: dict[str, tuple[CalculationDefinition, str]] = {}
            for definition in self.definitions():
                for mapping_name in self.job_mapping_names:
                    mapping = definition.parameters.get(mapping_name, {})
                    if not isinstance(mapping, dict):
                        continue
                    for key, value in mapping.items():
                        lookup.setdefault(str(value), (definition, str(key)))
            index.def_and_key_by_job = lookup
        return index.def_and_key_by_job.get(str(job.id), (None, None))

    def _current_view(self) -> Any:
        return current_view(self._view_handle)

    @property
    def _view(self) -> Any:
        return require_view(self._view_handle)

    @_view.setter
    def _view(self, value: Any) -> None:
        self._view_handle = value

    @contextmanager
    def _using_candidates(
        self, candidates: Sequence[PhononSourceCandidate]
    ) -> Iterator[dict[str, PhononSourceCandidate]]:
        """Reuse ``candidates`` for key lookups within a single refresh or batch pass."""

        previous = self._scoped_candidates_by_key
        mapping = {candidate.key: candidate for candidate in candidates}
        self._scoped_candidates_by_key = mapping
        try:
            yield mapping
        finally:
            self._scoped_candidates_by_key = previous

    # --- workflow hooks ---

    def register_definition(
        self, document: ProjectDocument, **kwargs: object
    ) -> CalculationDefinition:
        """Register the workflow's first definition with ``kwargs`` and return it."""

        raise NotImplementedError

    def new_definition_parameters(self) -> dict[str, object]:
        """Return the parameters a new definition starts with besides its ``sources``.

        Default: none.
        """

        return {}

    def ensure_job_mappings(self, definition: CalculationDefinition) -> None:
        """Make sure ``definition`` holds the job mappings the workflow binds rows through."""

        raise NotImplementedError

    def stored_source_keys(
        self, config: Mapping[str, object], definition: CalculationDefinition
    ) -> list[str]:
        """Return the source keys ``definition``'s stored ``sources`` already select."""

        raise NotImplementedError

    def row_job_config(self, definition: CalculationDefinition | None, key: str) -> object | None:
        """Return the job config row ``key`` builds from its settings, ``None`` when it does not build."""

        raise NotImplementedError

    def expand_row_jobs(self, configs: list[object]) -> Sequence[JobSpec]:
        """Expand job configs into the specs the workflow writes, one per config."""

        raise NotImplementedError

    def result_for_id(self, result_id: str) -> Result | None:
        """Return the completed workflow result ``result_id`` names, if any.

        Default: ``None`` (no read-only ``result:<id>`` orphan rows).
        """

        del result_id
        return None

    def newest_results(self, document: ProjectDocument) -> tuple[dict[UUID, Result], list[Result]]:
        """Return ``(newest result per job_id, standalone results)`` for this workflow.

        Default: ``({}, [])`` (no read-only ``result:<id>`` orphan rows).
        """

        del document
        return {}, []

    def removal_jobs_for_key(self, definition: CalculationDefinition | None, key: str) -> list[Job]:
        """Return the jobs owned by row ``key`` in ``definition`` for row removal.

        Default: ``[row_job]`` when :meth:`row_job` returns a job, else ``[]``.
        Subclasses whose rows may also own companion jobs (such as a legacy
        singlepoint alongside a phonon job) override this to include every job
        removed with the row.
        """

        if definition is None:
            return []
        job = self.row_job(definition, key)
        return [job] if job is not None else []

    def orphan_companion_jobs_for_key(
        self, definition: CalculationDefinition, key: str, orphan_job: Job
    ) -> Sequence[Job]:
        """Return any companion jobs removed alongside ``orphan_job`` on ``(definition, key)``.

        Default: ``()``. Subclasses override this narrowly (for example,
        Quantum Corrections includes a legacy singlepoint companion only when
        ``orphan_job`` is the row's canonical phonon job, never pulling in a
        second phonon job).
        """

        del definition, key, orphan_job
        return ()

    def drop_job_mappings_for_keys(
        self, definition: CalculationDefinition, keys: Collection[str]
    ) -> None:
        """Remove ``keys`` from ``definition``'s job mappings.

        Default: pops ``keys`` from :attr:`mapping_name`. Subclasses that store
        additional per-row mappings (seed names, source runs, legacy companion
        mappings) override this to drop them too.
        """

        mapping = definition.parameters.get(self.mapping_name)
        if isinstance(mapping, dict):
            for key in keys:
                mapping.pop(key, None)

    # --- listing the sources ---

    def candidates(self) -> list[PhononSourceCandidate]:
        """Return the eligible muon sources, in table order."""

        document = self._context.document()
        if self.include_unrelaxed_transition_states:
            return eligible_phonon_source_candidates(
                document, include_unrelaxed_transition_states=True
            )
        return list(eligible_quantum_source_candidates(document))

    def candidate_by_key(self, key: str) -> PhononSourceCandidate | None:
        """Return the eligible source row ``key`` names, if any."""

        if self._scoped_candidates_by_key is not None:
            return self._scoped_candidates_by_key.get(key)
        document = self._context.document()
        if self.include_unrelaxed_transition_states:
            return phonon_source_candidate_by_key(
                document, key, include_unrelaxed_transition_states=True
            )
        return quantum_source_candidate_by_key(document, key)

    def row_exists(self, key: str) -> bool:
        """Return whether ``key`` names an eligible source."""

        return self.candidate_by_key(key) is not None

    def _resolve_candidate(self, key: str) -> PhononSourceCandidate | None:
        """Return candidate ``key`` from the active batch scope if set, else look it up."""

        if self._scoped_candidates_by_key is not None:
            return self._scoped_candidates_by_key.get(key)
        return self.candidate_by_key(key)

    def row_source_stamp(self, key: str) -> object:
        """Return the run or geometry stamp of row ``key``'s source, ``None`` without one."""

        candidate = self._resolve_candidate(key)
        if candidate is None:
            return None
        if isinstance(candidate, UnrelaxedTransitionStateSource):
            return (None, candidate.geometry_fingerprint)
        return candidate.run.id

    def listed_rows(
        self,
        candidates: Sequence[PhononSourceCandidate] | None = None,
        definition: CalculationDefinition | None = None,
    ) -> list[RelaxedSiteRow]:
        """Return the rows the page lists, in table order: the one listing method.

        The sites chosen for the page and those it has a job for
        (:func:`~mufinder.services.stopping_sites.relaxed_site_rows`), each named
        by its stopping-site record; a chosen site that went stale before it
        ran carries the reason.
        """

        all_candidates = list(self.candidates()) if candidates is None else list(candidates)
        active = self.active_definition() if definition is None else definition
        return relaxed_site_rows(self._context.document(), active, all_candidates)

    # --- choosing the sites ---

    def add_sites(self) -> None:
        """Choose sites for the page in the Site catalogue and add them as rows.

        The catalogue opens in select mode with every pinned site the page can
        use and does not list yet already ticked. ``Cancel`` changes nothing.
        The chosen sites are stored (:meth:`ensure_definition`; a new
        definition's "Configured …" record waits for the first accepted run)
        and saved.
        """

        document = self._context.document()
        if document is None:
            return
        request = SiteSelectionRequest(
            prompt=self.site_selection_prompt,
            reason=relaxed_site_selection_reason(
                document,
                include_unrelaxed_transition_states=self.include_unrelaxed_transition_states,
            ),
            on_page=frozenset(row.key for row in self.listed_rows()),
            accepted_kinds=self.site_selection_accepted_kinds,
            allow_unrelaxed=self.site_selection_allow_unrelaxed,
        )
        choice = muon_sites_dialog.choose_sites(
            document,
            request,
            relaxed_with=lambda row: site_relaxed_with_text(
                document, row, self._context.job_output_directory
            ),
            parent=self.dialog_parent(),
        )
        if choice.requested_route:
            self._deps.show_page(choice.requested_route)
            return
        if not choice.keys or self.ensure_definition(choice.keys, hold_record=True) is None:
            return
        self.refresh_view()
        self._context.status_message(
            f"Added {plural(len(choice.keys), 'site')} to {self.page_title}"
        )
        self._context.persist_ui_state(
            failure_message=f"Sites were added to {self.page_title}, but autosave failed."
        )

    def drop_sources_from_definition(
        self,
        document: ProjectDocument,
        definition: CalculationDefinition,
        removed: Sequence[str],
        *,
        drop_job_mappings: bool = False,
    ) -> None:
        """Drop ``removed`` source keys, their row settings and unused inputs from ``definition``."""

        gone = set(removed)
        if not gone:
            return
        if drop_job_mappings:
            self.drop_job_mappings_for_keys(definition, gone)
        with_job = relaxed_site_job_keys(document, definition) - (
            gone if drop_job_mappings else set()
        )
        remove_selected_sources(definition, list(removed), with_job)
        for key in removed:
            store_workflow_row_configuration(definition, key, None)

    def remove_sources(self, keys: Sequence[object]) -> None:
        """Take the chosen sites ``keys`` name off the page; a row with a job stays.

        The page has confirmed the removal. Each row leaves the definition's
        ``selected_sources`` and ``sources`` with its stored parameters, and
        its site and structure leave the definition's inputs unless another
        row still uses them
        (:func:`~mufinder.services.source_candidates.remove_selected_sources`);
        the stopping-site records are reconciled, so a stale record kept only
        for the row goes at once. The project is saved.
        """

        document = self._context.document()
        definition = self.active_definition()
        if document is None or definition is None:
            return
        with_job = relaxed_site_job_keys(document, definition)
        chosen = selected_source_keys(definition)
        removed = [
            key
            for key in dict.fromkeys(str(key) for key in keys)
            if key not in with_job and key in chosen
        ]
        if not removed:
            return
        self.drop_sources_from_definition(document, definition, removed)
        reconcile_stopping_sites(document)
        self.refresh_view()
        self._context.status_message(
            f"Removed {plural(len(removed), 'site')} from {self.page_title}"
        )
        self._context.persist_ui_state(
            failure_message=f"Sites were removed from {self.page_title}, but autosave failed."
        )

    # --- storing the sources on the definition ---

    def _serialize_sources(
        self, document: ProjectDocument, keys: Sequence[str]
    ) -> list[dict[str, object]]:
        """Serialize ``keys`` for ``definition.parameters['configuration']['sources']``."""

        return serialize_quantum_sources(
            document,
            keys,
            include_unrelaxed_transition_states=self.include_unrelaxed_transition_states,
        )

    def ensure_definition(
        self, source_keys: Sequence[str], *, hold_record: bool = False
    ) -> CalculationDefinition | None:
        """Return the active definition with the selected sources added, creating one if needed.

        Returns ``None`` when there is no document or none of ``source_keys`` is
        an eligible source. With ``hold_record`` a new definition's "Configured …"
        record is held until the submission is accepted, as a Run's is.
        """

        document = self._context.document()
        if document is None:
            return None
        by_key = {candidate.key: candidate for candidate in self.candidates()}
        candidates = [by_key[key] for key in dict.fromkeys(source_keys) if key in by_key]
        if not candidates:
            return None
        definition = self.active_definition()
        if definition is None:
            input_structure_ids = list(
                dict.fromkeys(
                    struct_id
                    for candidate in candidates
                    if (struct_id := _candidate_input_structure_id(document, candidate)) is not None
                )
            )
            return self.register_definition(
                document,
                input_structure_ids=input_structure_ids,
                input_site_ids=list(dict.fromkeys(candidate.site.id for candidate in candidates)),
                parameters={
                    "sources": self._serialize_sources(
                        document, [candidate.key for candidate in candidates]
                    ),
                    SELECTED_SOURCES_KEY: [candidate.key for candidate in candidates],
                    **self.new_definition_parameters(),
                },
                output_directory=document.project_root / "files" / self.output_folder,
                **({"hold_record": self._held_records.append} if hold_record else {}),
            )
        self.store_sources(document, definition, candidates)
        self.ensure_job_mappings(definition)
        return definition

    def store_sources(
        self,
        document: ProjectDocument,
        definition: CalculationDefinition,
        candidates: Sequence[PhononSourceCandidate],
    ) -> None:
        """Add ``candidates``' structures, sites and sources to ``definition``.

        The stored ``sources`` keep the ones already there
        (:meth:`stored_source_keys`), followed by ``candidates``; so do the
        ``selected_sources``, the sites the page lists.
        """

        for candidate in candidates:
            struct_id = _candidate_input_structure_id(document, candidate)
            if struct_id is not None and struct_id not in definition.input_structure_ids:
                definition.input_structure_ids.append(struct_id)
            if candidate.site.id not in definition.input_site_ids:
                definition.input_site_ids.append(candidate.site.id)
        config = definition.parameters.setdefault("configuration", {})
        if isinstance(config, dict):
            previous = config.get("sources")
            sources = self._serialize_sources(
                document,
                [
                    *self.stored_source_keys(config, definition),
                    *(candidate.key for candidate in candidates),
                ],
            )
            # A chosen site that went stale keeps its stored entry until it is
            # removed, so removal still knows the inputs it used.
            fresh = {str(entry.get("key")) for entry in sources}
            chosen = set(selected_source_keys(definition))
            sources.extend(
                entry
                for entry in (previous if isinstance(previous, list) else [])
                if isinstance(entry, dict)
                and str(entry.get("key")) in chosen
                and str(entry.get("key")) not in fresh
            )
            config["sources"] = sources
            config[SELECTED_SOURCES_KEY] = list(
                dict.fromkeys(
                    [
                        *selected_source_keys(definition),
                        *(candidate.key for candidate in candidates),
                    ]
                )
            )

    def apply_configuration(
        self,
        keys: Sequence[str],
        result: SourceConfigureResult,
        extras: Mapping[str, object],
    ) -> None:
        """Store an accepted Configure dialog on every row ``keys`` name.

        ``extras`` are the dialog's workflow values. A mixed parameter the user
        left alone keeps each row's own stored value. A completed row the dialog
        leaves as it was stores nothing; when no row changes, nothing is saved
        either.
        """

        unchanged = self.rows_unchanged_by(keys, result, extras)
        if unchanged >= set(keys):
            # Nothing to store, so nothing is written: the project stays byte for byte.
            return
        definition = self.ensure_definition(keys)
        if definition is None:
            return
        for key in keys:
            if key in unchanged:
                continue
            store_workflow_row_configuration(
                definition, key, self._row_payload(definition, key, result, extras)
            )
        self.refresh_view()
        self._context.persist_ui_state(
            failure_message=f"{self.page_title} configuration was updated, but autosave failed."
        )

    # --- naming a row's site ---

    def site_title(self, key: str) -> str:
        """Return how the row ``key`` names its site and charge state, ``""`` for no such row.

        The site's record name (:meth:`listed_rows`), or its 1-based table place
        (``row N``) when blank and listed in the visible table. An unlisted
        source with no name returns ``""`` so callers fall back to its job label
        rather than inventing a row number.
        """

        candidate = self.candidate_by_key(key)
        if candidate is None:
            return ""
        ((row_index, label, charge),) = self._sites_and_charges([candidate])
        if label.strip():
            name = label.strip()
        elif row_index is not None:
            name = workflow_table_utils.blank_row_name(row_index)
        else:
            return ""
        return f"{name}, {charge}" if charge else name

    def row_phrase(self, key: str, *, capitalize: bool = False) -> str:
        """Name one row for a confirmation or notice without exposing its internal key."""

        candidate = self.candidate_by_key(key)
        if candidate is None:
            return "This site" if capitalize else "this site"
        ((row_index, label, charge),) = self._sites_and_charges([candidate])
        if label.strip():
            titled = f"{label}, {charge}" if charge else label
            return f"'{titled}'"
        if row_index is None:
            return "This site" if capitalize else "this site"
        placeholder = workflow_table_utils.blank_row_name(row_index)
        if capitalize:
            placeholder = placeholder.capitalize()
        return f"{placeholder} ({charge})" if charge else placeholder

    def site_names(self, candidates: Sequence[PhononSourceCandidate]) -> list[str]:
        """Return how a list names each of ``candidates``' rows: its site, then its charge state.

        ``'8g · site 1' (positive muon)``, as the Site and Charge columns give
        it, so one site's two charge states read apart; the site's name is in
        single quotes, and a blank name falls back to its 1-based place in the
        visible table (``row 2 (positive muon)``).
        """

        names: list[str] = []
        for index, (row_index, label, charge) in enumerate(self._sites_and_charges(candidates)):
            place = index if row_index is None else row_index
            name = workflow_table_utils.row_display_name(label, place, quoted=True)
            names.append(f"{name} ({charge})" if charge else name)
        return names

    def _sites_and_charges(
        self, candidates: Sequence[PhononSourceCandidate]
    ) -> list[tuple[int | None, str, str]]:
        """Return each candidate's visible table index (or ``None``), site name and charge label."""

        rows = self.listed_rows()
        row_by_key = {row.key: index for index, row in enumerate(rows)}
        names = {row.key: row.name for row in rows}
        other_names = site_record_names(
            self._context.document(),
            [candidate for candidate in candidates if candidate.key not in names],
        )
        return [
            (
                row_by_key.get(candidate.key),
                names.get(candidate.key) or other_names.get(candidate.key, ""),
                _candidate_charge_label(candidate),
            )
            for candidate in candidates
        ]

    def dialog_parent(self) -> object:
        """Return the window the Configure dialog and its question open over."""

        view = self._current_view()
        if view is not None:
            return view.window()
        provider = getattr(self._deps, "dialog_parent", None)
        if callable(provider):
            return provider()
        return self._view.window()

    # --- rows and their jobs ---

    def pre_submit_check(self, keys: list[object]) -> bool:
        """Validate the selection before anything is materialized.

        A selection of only ``completed`` rows has nothing to run, and one
        notice says how to run such a row again (:meth:`nothing_to_run`).
        Otherwise the sites of the rows in this Run, and their relaxed
        structures, must belong to one host
        (:meth:`~mufinder.services.project_service.ProjectService.hosts_of_relaxed_sites`):
        sites on more than one host are refused with one notice that names
        the hosts (:func:`mixed_hosts_message`), and no host switch is
        offered. Sites on one host other than the active one ask to switch
        (``confirm_active_host``), and after a switch the Run is checked again
        against the active host; a mismatch the user does not resolve refuses
        silently. Sites chosen for the page but not in this Run, and rows in
        it that cannot start (an unchanged completed row, an active or a
        stale one), are not checked: a page may list sites from more than one
        host.
        """

        if self.nothing_to_run(keys):
            return False
        document = self._context.document()
        if document is None:
            return True
        # Only the rows that can start are checked: an unchanged completed row,
        # an active one or a stale one is left out of the Run, as the submit
        # filter leaves it out.
        states = self.build_states()
        candidates = [
            candidate
            for key in dict.fromkeys(str(key) for key in keys)
            if (key not in states or workflow_row_state_is_ready(states, key))
            and (candidate := self.candidate_by_key(key)) is not None
        ]
        if not candidates:
            return True
        service = self._context.project_service
        hosts = service.hosts_of_relaxed_sites(
            document,
            [
                (
                    _candidate_input_structure_id(document, candidate) or candidate.structure.id,
                    candidate.site.id,
                )
                for candidate in candidates
            ],
        )
        if len(hosts) > 1:
            self._context.show_info(
                MIXED_HOSTS_TITLE, mixed_hosts_message([host.label for host in hosts])
            )
            return False
        structure_ids = list(
            dict.fromkeys(
                struct_id
                for candidate in candidates
                if (struct_id := _candidate_input_structure_id(document, candidate)) is not None
            )
        )
        site_ids = list(dict.fromkeys(candidate.site.id for candidate in candidates))
        if not confirm_active_host(
            service,
            document,
            structure_ids=structure_ids,
            site_ids=site_ids,
            handle_structure_mismatch=self._deps.handle_structure_host_mismatch,
            handle_site_mismatch=self._deps.handle_site_host_mismatch,
        ):
            return False
        # A switch answers the first mismatch only: the whole Run must now match.
        return (
            service.validate_structures_match_active_host(document, structure_ids) is None
            and service.validate_sites_match_active_host(document, site_ids) is None
        )

    def build_states(self) -> dict[str, RelaxationRunState]:
        """Return each eligible row's state: its job's projected status, else ``ready``.

        A completed row whose parameters changed since its run
        (:meth:`completed_row_is_edited`) reads ``edited``; a chosen site with no
        job that went stale reads ``stale``, with the reason as its message.
        """

        states: dict[str, RelaxationRunState] = {}
        definition = self.active_definition()
        candidates = self.candidates()
        stale = {
            row.key: row.stale_reason
            for row in self.listed_rows(candidates, definition)
            if row.stale_reason
        }
        for candidate in candidates:
            job = self.row_job(definition, candidate.key)
            if job is None:
                # A chosen site that went stale before it ran cannot run.
                states[candidate.key] = (
                    RelaxationRunState(status=STALE_ROW_STATUS, error_message=stale[candidate.key])
                    if candidate.key in stale
                    else RelaxationRunState(status="ready")
                )
                continue
            edited = self.completed_row_is_edited(definition, candidate.key, job)
            states[candidate.key] = RelaxationRunState(
                status=EDITED_ROW_STATUS if edited else effective_row_status(job),
                job_id=job.id,
                job_label=job.label,
                error_message=job.error_message,
            )
        return states

    def jobs_for_keys(self, keys: list[object]) -> list[Job]:
        """Return each row's job: active definition + result rows when opted in, else all definitions."""

        document = self._context.document()
        if document is None:
            return []
        if not self.supports_orphan_result_rows:
            selected: list[Job] = []
            seen: set[UUID] = set()
            str_keys = [str(key) for key in keys]
            for definition in self.definitions():
                for key in str_keys:
                    job = self.row_job(definition, key)
                    if job is None or job.id in seen:
                        continue
                    selected.append(job)
                    seen.add(job.id)
            return selected
        active_def = self.active_definition()
        jobs: list[Job] = []
        seen = set()
        for raw_key in keys:
            key = str(raw_key)
            if key.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX)):
                row_jobs, _bound_def, _bound_key = self._orphan_removal_jobs(key)
                for job in row_jobs:
                    if job.id not in seen:
                        jobs.append(job)
                        seen.add(job.id)
                continue
            job = self.row_job(active_def, key) if active_def is not None else None
            if job is not None and job.id not in seen:
                jobs.append(job)
                seen.add(job.id)
        return jobs

    def key_for_job(self, job_id: UUID) -> object | None:
        """Return the table key of ``job_id``, including historical and orphaned results when opted in.

        Inside :meth:`answering_rows_once`, listed rows, eligible candidates,
        newest results and orphan-job bindings are each read at most once per
        block.
        """

        if not self.supports_orphan_result_rows:
            return super().key_for_job(job_id)
        document = self._context.document()
        if document is None or (job := document.jobs.get(job_id)) is None:
            return None
        if (index := self._open_listed_row_index()) is not None:
            if (row_key := index.bound.get(job_id)) is not None:
                return row_key
            if job.status == JobStatus.COMPLETED:
                if index.newest_by_job is None:
                    index.newest_by_job, _standalone = self.newest_results(document)
                result = index.newest_by_job.get(job_id)
                if result is not None:
                    return result_row_key(result.id)
            if index.candidates_by_key is None:
                index.candidates_by_key = {
                    candidate.key: candidate for candidate in self.candidates()
                }
            previous = self._scoped_candidates_by_key
            self._scoped_candidates_by_key = index.candidates_by_key
            try:
                return self.orphan_job_row_key(job)
            finally:
                self._scoped_candidates_by_key = previous
        active_def = self.active_definition()
        if active_def is not None:
            for row in self.listed_rows(definition=active_def):
                listed_job = self.row_job(active_def, row.key)
                if listed_job is not None and listed_job.id == job_id:
                    return row.key
        if job.status == JobStatus.COMPLETED:
            newest_by_job, _standalone = self.newest_results(document)
            result = newest_by_job.get(job_id)
            if result is not None:
                return result_row_key(result.id)
        return self.orphan_job_row_key(job)

    def orphan_job_row_key(self, job: Job) -> str | None:
        """Return ``job:<id>`` when ``job`` is rendered as a read-only orphaned job row, else ``None``."""

        del job
        return None

    def is_orphan_row_key(self, key: object) -> bool:
        """Return whether ``key`` names a read-only orphaned ``result:<id>`` or ``job:<id>`` row."""

        return self.supports_orphan_result_rows and str(key).startswith(
            (RESULT_ROW_PREFIX, JOB_ROW_PREFIX)
        )

    def _job_for_orphan_row_key(self, key: str) -> Job | None:
        document = self._context.document()
        if document is None:
            return None
        if key.startswith(RESULT_ROW_PREFIX):
            result = self.result_for_id(key.removeprefix(RESULT_ROW_PREFIX))
            run = run_for_result(document, result)
            if run is None or run.job_id is None:
                return None
            return document.jobs.get(run.job_id)
        if key.startswith(JOB_ROW_PREFIX):
            try:
                job_id = UUID(key.removeprefix(JOB_ROW_PREFIX))
            except ValueError:
                return None
            return document.jobs.get(job_id)
        return None

    def _orphan_removal_jobs(
        self, key: str
    ) -> tuple[list[Job], CalculationDefinition | None, str | None]:
        """Return ``(jobs, bound_def, bound_key)`` owned by an orphan ``result:<id>`` or ``job:<id>`` row.

        When the orphan job is bound to ``(bound_def, bound_key)``, any
        companion jobs returned by :meth:`orphan_companion_jobs_for_key` are
        included without pulling in unrelated jobs.
        """

        job = self._job_for_orphan_row_key(key)
        if job is None:
            return [], None, None
        bound_def, bound_key = self.definition_and_key_for_job(job)
        if bound_def is not None and bound_key:
            companions = self.orphan_companion_jobs_for_key(bound_def, bound_key, job)
            return dedupe_jobs([job, *companions]), bound_def, bound_key
        return [job], bound_def, bound_key

    def keys_leaving_catalogue_for_removal(self, keys: Sequence[object]) -> set[str]:
        """Return one table row key per stale site that leaves the Site catalogue when ``keys`` go together."""

        document = self._context.document()
        if document is None or not keys:
            return set()
        active_def = self.active_definition()
        row_to_pair: dict[str, tuple[UUID, str]] = {}
        for raw_key in keys:
            key = str(raw_key).strip()
            if not key:
                continue
            if key.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX)):
                orphan_jobs, bound_def, bound_key = self._orphan_removal_jobs(key)
                if bound_def is not None and bound_key:
                    removed_ids = {job.id for job in orphan_jobs}
                    if not any(
                        bound_job.id not in removed_ids
                        for bound_job in self.removal_jobs_for_key(bound_def, bound_key)
                    ):
                        row_to_pair[key] = (bound_def.id, bound_key)
            elif active_def is not None:
                row_to_pair[key] = (active_def.id, key)
        if not row_to_pair:
            return set()
        leaving_sources = keys_leaving_catalogue_for_rows(document, set(row_to_pair.values()))
        # Return one representative row key per leaving site (preferring a non-read-only row)
        # so bulk confirmation names each leaving catalogue site once.
        representative: dict[str, str] = {}
        for row_key, (_def_id, source_key) in row_to_pair.items():
            if source_key not in leaving_sources:
                continue
            current = representative.get(source_key)
            if current is None or (
                current.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX))
                and not row_key.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX))
            ):
                representative[source_key] = row_key
        return set(representative.values())

    # --- row removal: the hooks of the base's ``remove_keys`` ---

    def removal_items(self, keys: Sequence[object]) -> list[JobCleanupItem]:
        """Return one clean-up item per job of each row in ``keys``, in table order.

        A listed site row owns only the active definition's job(s)
        (:meth:`removal_jobs_for_key`); a read-only ``result:<id>`` row owns
        only that result and its own bound job. An unsubmitted row (or a
        standalone result with no job) produces an item with no jobs so it
        still flows through :meth:`drop_removed_rows`.
        """

        row_keys = [key for key in (str(raw).strip() for raw in keys) if key]
        document = self._context.document()
        if document is None:
            return self.row_removal_items(row_keys, lambda _key: ())
        active_def = self.active_definition()
        candidates = self.candidates()
        candidate_by_key = {candidate.key: candidate for candidate in candidates}
        listed = self.listed_rows(candidates, active_def)
        row_index_by_key = {row.key: index for index, row in enumerate(listed)}
        listed_names = {row.key: row.name for row in listed}
        names = site_record_names(document, candidates)
        records = stopping_sites_by_key(document)
        output_directory = self._context.definition_output_directory

        def row_jobs(key: str) -> list[tuple[Job, Path | None]]:
            if key.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX)):
                orphan_jobs, bound_def, bound_key = self._orphan_removal_jobs(key)
                if not orphan_jobs:
                    self._orphan_removal_bindings.pop(key, None)
                    return []
                if bound_def is not None and bound_key:
                    self._orphan_removal_bindings[key] = (bound_def.id, bound_key)
                else:
                    self._orphan_removal_bindings.pop(key, None)
                root = (
                    output_directory(bound_def)
                    if bound_def is not None
                    else self.planned_output_root(None)
                )
                return [(job, root) for job in orphan_jobs]
            if active_def is None:
                return []
            root = output_directory(active_def)
            return [(job, root) for job in self.removal_jobs_for_key(active_def, key)]

        def row_name(key: str) -> str:
            candidate = candidate_by_key.get(key)
            if candidate is not None:
                label = listed_names.get(key) or names.get(key, "")
                charge = _candidate_charge_label(candidate)
                row_index = row_index_by_key.get(key)
                if label.strip():
                    name = label.strip()
                elif row_index is not None:
                    name = workflow_table_utils.blank_row_name(row_index)
                else:
                    name = ""
                if name:
                    return f"{name}, {charge}" if charge else name
            if key in listed_names and listed_names[key]:
                return listed_names[key]
            if key.startswith(RESULT_ROW_PREFIX):
                result = self.result_for_id(key.removeprefix(RESULT_ROW_PREFIX))
                if result is not None:
                    job = self._job_for_orphan_row_key(key)
                    bound_def, bound_key = (
                        self.definition_and_key_for_job(job) if job is not None else (None, None)
                    )
                    return orphan_result_site_label(
                        document,
                        result,
                        job,
                        names,
                        records=records,
                        bound_def=bound_def if self.orphan_labels_from_definition else None,
                        bound_key=bound_key,
                        fallback=self.orphan_result_fallback_label or self.page_title or "Site",
                    )
            if key.startswith(JOB_ROW_PREFIX):
                job = self._job_for_orphan_row_key(key)
                if job is not None:
                    bound_def, bound_key = self.definition_and_key_for_job(job)
                    return orphan_result_site_label(
                        document,
                        None,
                        job,
                        names,
                        records=records,
                        bound_def=bound_def if self.orphan_labels_from_definition else None,
                        bound_key=bound_key,
                        fallback=self.orphan_result_fallback_label or self.page_title or "Site",
                    )
            if active_def is not None:
                for job in self.removal_jobs_for_key(active_def, key):
                    if job.label.strip():
                        return job.label.strip()
            return key

        return self.row_removal_items(row_keys, row_jobs, row_name=row_name)

    def rows_kept_partly(self, cleaned: Sequence[JobCleanupItem]) -> None:
        """Save when some jobs of a stayed row were deleted."""

        self.autosave_after_removal()

    def drop_removed_rows(self, removed: Sequence[JobCleanupItem]) -> None:
        """Drop ``removed`` rows from their owning definitions, reconcile sites and save."""

        document = self._context.document()
        if document is None:
            return
        keys = removed_row_keys(removed)
        source_keys: list[str] = []
        for key in keys:
            if key.startswith((RESULT_ROW_PREFIX, JOB_ROW_PREFIX)):
                if key.startswith(RESULT_ROW_PREFIX):
                    try:
                        result_id = UUID(key.removeprefix(RESULT_ROW_PREFIX))
                    except ValueError:
                        continue
                    result = document.results.pop(result_id, None)
                    if result is not None:
                        run = run_for_result(document, result)
                        if run is not None and (
                            run.job_id is None or run.job_id not in document.jobs
                        ):
                            document.runs.pop(run.id, None)
                binding = self._orphan_removal_bindings.pop(key, None)
                if binding is not None:
                    bound_def_id, bound_key = binding
                    bound_def = document.calculations.get(bound_def_id)
                    if bound_def is not None and not self.removal_jobs_for_key(
                        bound_def, bound_key
                    ):
                        self.drop_sources_from_definition(
                            document, bound_def, [bound_key], drop_job_mappings=True
                        )
            else:
                source_keys.append(key)
        if source_keys and (active_def := self.active_definition()) is not None:
            self.drop_sources_from_definition(
                document, active_def, source_keys, drop_job_mappings=True
            )
        reconcile_stopping_sites(document)
        self.autosave_after_removal()

    def describe_rows(
        self, keys: list[object], *, also: Collection[UUID] = ()
    ) -> tuple[CalculationDefinition | None, Path, list[tuple[str, JobSpec, Job | None]]] | None:
        """Return the active definition (``None`` before the first), the output folder and each row.

        Each row is ``(key, spec, result_job_for_key(...))`` for a selected row
        that is ready, or whose job ``also`` names (an ended or edited row
        running again), and whose :meth:`row_job_config` builds. Changes
        nothing: the definition gains the selected sources only once a
        submission is accepted. ``None`` when no selected row is an eligible
        source. A ``ValueError`` or ``StructureBridgeError`` from
        :meth:`expand_row_jobs` reaches the caller.
        """

        if self._context.document() is None:
            return None
        str_keys = [str(key) for key in keys]
        if not any(self.candidate_by_key(key) is not None for key in str_keys):
            return None
        definition = self.active_definition()
        output_root = self.planned_output_root(definition)
        if output_root is None:
            return None
        states = self.build_states()
        configs: list[object] = []
        config_keys: list[str] = []
        for key in str_keys:
            existing = self.result_job_for_key(definition, key)
            if not workflow_row_state_is_ready(states, key) and (
                existing is None or existing.id not in also
            ):
                continue
            config = self.row_job_config(definition, key)
            if config is None:
                continue
            configs.append(config)
            config_keys.append(key)
        if not configs:
            return definition, output_root, []
        specs = self.expand_row_jobs(configs)
        return (
            definition,
            output_root,
            [
                (key, spec, self.result_job_for_key(definition, key))
                for key, spec in zip(config_keys, specs, strict=True)
            ],
        )

    def row_inputs(
        self, definition: CalculationDefinition | None, key: str
    ) -> JobInputTexts | None:
        """Render the ``.cell`` and ``.param`` row ``key``'s job would be written with now.

        A pure preview of :meth:`materialize` for one row: nothing is stored or
        written. ``None`` without an eligible source or when the row's settings
        do not build.
        """

        config = self.row_job_config(definition, key)
        if config is None:
            return None
        try:
            (spec,) = self.expand_row_jobs([config])
        except (ValueError, StructureBridgeError):
            return None
        cell_text, param_text = render_job(spec)
        return JobInputTexts(cell=cell_text, param=param_text)


__all__ = [
    "STALE_ROW_STATUS",
    "RelaxedSiteSourceController",
    "RelaxedSiteSourceDeps",
    "RelaxedSiteSourceView",
]
