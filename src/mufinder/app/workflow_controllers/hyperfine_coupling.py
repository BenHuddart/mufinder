"""Hyperfine Coupling workflow controller.

Owns the hyperfine workflow: each relaxed muon source runs as one CASTEP
``TASK : MAGRES`` / ``MAGRES_TASK : HYPERFINE`` job.

- **Sources and rows.** Rows are the relaxed muon sites chosen for the page
  with ``Add sites…``, and those it has a job for, like Quantum Corrections. A
  row is bound to its job through the definition's ``job_ids_by_label``; its
  state is that job's projected status, or ``ready``. Listing, choosing,
  storing and naming the sources is the shared work of
  :class:`~mufinder.app.workflow_controllers.relaxed_site_sources.RelaxedSiteSourceController`.
- **Materialize.** :meth:`HyperfineCouplingController.materialize` builds a
  config per ready row, expands them through ``expand_hyperfine_jobs`` and
  writes each job into ``<output>/<job label>``.
- **Result.** :meth:`HyperfineCouplingController.validate_artifacts` fails a job
  whose ``.magres`` is missing or unreadable;
  :meth:`HyperfineCouplingController.build_result` stores the coupling and
  the contact-shell inputs Magnetic Fields needs, from the source relaxation's
  Mulliken spins.
- **Configure.** The Configure dialog edits the row's electronic settings; the
  workflow-controlled parameters (task, magres task, spin polarisation,
  formatted density output, charge) are not offered. It is editable unless a selected row's job is
  active, or is a completed job whose inputs are missing.
- **Changing a completed row.** A completed row runs again with other
  parameters through the shared route of
  :class:`~mufinder.app.workflow_controllers.completed_row_edits.CompletedRowEditsController`:
  changing it asks first, the row reads ``edited`` and keeps its hyperfine
  result until it runs again, and the result goes once that submission is
  accepted. A coupling already handed to a Magnetic Fields form is that form's
  input and stays as it is.
- **Magnetic Fields hand-off.** :meth:`HyperfineCouplingController.use_in_magnetic_fields`
  fills every active-host :class:`~mufinder.domain.models.MagneticFieldRow`
  targeting the result's site via
  :func:`~mufinder.services.hyperfine_results.plan_magnetic_field_handoff` and
  :func:`~mufinder.services.hyperfine_results.apply_magnetic_field_handoff`
  (or creates a new row for that stopping site if none exists yet), confirming
  before replacing a different nonzero coupling, refreshing the Magnetic Fields
  page, and persisting the project.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from uuid import UUID

from mufinder.castep_io.output_parser import CastepResult
from mufinder.castep_io.schema import KeywordSpec
from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result, StoppingSite
from mufinder.domain.text import natural_sort_key, plural
from mufinder.science.hyperfine import HyperfineError
from mufinder.services.hyperfine_results import (
    HANDOFF_COUPLING_UNIT,
    NO_MULLIKEN_SPINS_WARNING,
    apply_magnetic_field_handoff,
    compute_hyperfine_coupling_for_shell,
    contact_shell_inputs,
    find_stopping_site_for_hyperfine_result,
    format_coupling,
    handoff_unavailable_reason,
    hyperfine_result_payload,
    hyperfine_value_texts,
    mulliken_spins_in_structure_order,
    hyperfine_diagnostics,
    newest_hyperfine_results,
    plan_magnetic_field_handoff,
)
from mufinder.services.magnetic_field_rows import add_row_from_stopping_site
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.project_service import ProjectDocument
from mufinder.services.result_files import stored_result_file
from mufinder.services.source_candidates import (
    QuantumSourceCandidate,
    charge_state_for_job,
    orphan_result_charge_label,
    orphan_result_site_label,
    quantum_source_label,
    result_row_key,
    run_for_result,
    source_relaxation_parameter_values,
)
from mufinder.workflow import StructureBridgeError, structure_to_spec
from mufinder.services.stopping_sites import (
    keys_leaving_catalogue,
    site_record_names,
    stopping_sites_by_key,
)
from mufinder.workflow.hyperfine import (
    HYPERFINE_CALC_TYPE,
    HYPERFINE_CONTROLLED_PARAM_KEYWORDS,
    HYPERFINE_SET_CALC_TYPE,
    HyperfineJobConfig,
    expand_hyperfine_jobs,
)
from mufinder.workflow.quantum import QuantumPhononSource
from mufinder.workflow.types import JobSpec

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import run_guarded_action
from mufinder.app.adapter_common import build_workflow_settings_template
from mufinder.app.hyperfine_coupling_widget import (
    HyperfineCouplingWidget,
    HyperfineSourceRow,
)
from mufinder.app.workflow_config_codecs import (
    source_row_parameter_values,
    workflow_row_configuration,
    workflow_row_configuration_exists,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
    WorkflowControllerContext,
    dedupe_jobs,
    output_predates_run,
    locked_configuration_reason,
)
from mufinder.app.workflow_controllers.relaxed_site_sources import RelaxedSiteSourceController
from mufinder.app.workflow_dialogs import (
    HyperfineCouplingConfigDialog,
    SourceConfigureRequest,
    SourceConfigureResult,
    included_rows_text,
    run_source_configure_dialog,
)
from mufinder.app.workflow_parameters import (
    build_workflow_parameter_surface,
    merge_species_options,
    workflow_basic_parameter_names,
)
from mufinder.app.workflow_submission import EDITED_ROW_STATUS
from mufinder.app.workflow_table_utils import NO_VALUE_TEXT

_CONFIG_KEYWORD_NAMES = workflow_basic_parameter_names()
_DEFAULT_ELEC_ENERGY_TOL = ValueWithUnit(1e-9, "eV")
_JOB_MAPPING = "job_ids_by_label"
_JOB_NAME_PREFIX = "hyperfine"
_EDITED_ROW_NOTE = "Parameters changed since this result; running the row again replaces it."
_ORPHAN_ROW_NOTE = "No eligible site stands behind this result (read-only)."


@dataclass(frozen=True)
class HyperfineCouplingDeps:
    """The window-side handles the hyperfine controller needs.

    The host-mismatch handlers ask whether to switch the active host (shared
    with every host-guarded workflow); ``show_page`` opens a navigator route;
    ``refresh_magnetic_field_view`` refreshes the Magnetic Fields page and open
    results windows afterwards; ``select_magnetic_field_rows`` (optional)
    highlights target rows after navigating to Magnetic Fields; and
    ``shutting_down`` reports whether the window is closing.
    """

    handle_structure_host_mismatch: Callable[[object], bool]
    handle_site_host_mismatch: Callable[[object], bool]
    show_page: Callable[[str], object]
    refresh_magnetic_field_view: Callable[[], None]
    shutting_down: Callable[[], bool]
    select_magnetic_field_rows: Callable[[Sequence[object]], object] | None = None
    refresh_navigator: Callable[[], None] | None = None
    dialog_parent: Callable[[], object] | None = None


class HyperfineCouplingController(RelaxedSiteSourceController):
    """Controller for the Hyperfine Coupling workflow: one magres job per row."""

    calc_types = frozenset({HYPERFINE_CALC_TYPE})
    planned_calc_type = HYPERFINE_CALC_TYPE
    output_folder = "hyperfine_coupling"
    stage = WorkflowStage.HYPERFINE_COUPLING
    definition_calc_type = HYPERFINE_SET_CALC_TYPE
    no_ready_message = (
        "Only eligible muon sites that are ready, failed, stopped or cancelled can be submitted."
    )
    fixed_keyword_names = HYPERFINE_CONTROLLED_PARAM_KEYWORDS
    #: Completed hyperfine jobs from earlier builds wrote ``WRITE_FORMATTED_DENSITY``
    #: automatically; keep them ``completed`` rather than flipping them to ``edited``.
    not_user_removed_names = RelaxedSiteSourceController.not_user_removed_names | frozenset(
        {"write_formatted_density"}
    )
    page_title = "Hyperfine Coupling"
    site_selection_prompt = "Select sites for hyperfine coupling"
    supports_orphan_result_rows = True
    orphan_result_fallback_label = "Hyperfine"
    removal_autosave_failure = "Hyperfine Coupling sites were removed, but autosave failed."
    result_noun = "hyperfine result"
    result_noun_plural = "hyperfine results"
    replaced_result_detail = (
        "Running again deletes the hyperfine result and clears the job's folder. Until that "
        "run's submission is accepted, the row keeps its current result, and setting the "
        "parameters back keeps it for good. A coupling already used in Magnetic Fields stays "
        "as it is until 'Use in Magnetic Fields' is run again on the new result."
    )

    _deps: HyperfineCouplingDeps
    _view: HyperfineCouplingWidget

    def __init__(
        self,
        context: WorkflowControllerContext,
        deps: HyperfineCouplingDeps,
        view: HyperfineCouplingWidget,
    ) -> None:
        super().__init__(context, deps, view)

    # --- sources and jobs ---

    def row_job(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's magres job, if it has one."""

        return self.job_for_key(definition, key, calc_type=HYPERFINE_CALC_TYPE)

    def result_job_for_key(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's magres job: running the row again replaces its result."""

        return self.row_job(definition, key)

    def result_for_id(self, result_id: str) -> Result | None:
        """Return the completed hyperfine result ``result_id`` names, if any."""

        return self.hyperfine_result(result_id)

    def newest_results(self, document: ProjectDocument) -> tuple[dict[UUID, Result], list[Result]]:
        """Return ``(newest hyperfine result per job_id, standalone results)``."""

        return newest_hyperfine_results(document)

    # --- configuration ---

    @staticmethod
    def parameter_specs() -> list[KeywordSpec]:
        """Return the Configure dialog's surface, without the workflow-controlled parameters."""

        specs = build_workflow_parameter_surface(
            workflow_stage="hyperfine_coupling",
            basic_names=_CONFIG_KEYWORD_NAMES,
            excluded_names=HYPERFINE_CONTROLLED_PARAM_KEYWORDS,
        )
        return [
            replace(spec, default_value=_DEFAULT_ELEC_ENERGY_TOL)
            if spec.name == "elec_energy_tol"
            else spec
            for spec in specs
        ]

    def runtime_configuration(
        self, definition: CalculationDefinition | None, key: str
    ) -> dict[str, object]:
        """Return a row's effective parameter values.

        The row's stored values sit over its source relaxation's settings; the
        parameters the workflow sets itself are dropped from what it inherits.
        """

        candidate = self.candidate_by_key(key)
        return source_row_parameter_values(
            definition,
            key,
            source_relaxation_parameter_values(candidate.job, self._context.job_output_directory)
            if candidate is not None
            else {},
            dropped=HYPERFINE_CONTROLLED_PARAM_KEYWORDS,
            defaults={"elec_energy_tol": _DEFAULT_ELEC_ENERGY_TOL},
        )

    def register_definition(self, document, **kwargs: object) -> CalculationDefinition:
        """Register the first hyperfine definition."""

        return self._context.project_service.register_hyperfine_definition(document, **kwargs)

    def ensure_job_mappings(self, definition: CalculationDefinition) -> None:
        definition.parameters.setdefault(_JOB_MAPPING, {})

    def stored_source_keys(
        self, config: Mapping[str, object], definition: CalculationDefinition
    ) -> list[str]:
        """Return the keys of the stored ``sources`` entries that name one."""

        stored = config.get("sources")
        return [
            str(entry.get("key"))
            for entry in (stored if isinstance(stored, list) else [])
            if isinstance(entry, dict) and entry.get("key")
        ]

    def configure_request(self, keys: Sequence[str]) -> SourceConfigureRequest | None:
        """Return what the Configure dialog opens with for the rows ``keys`` name."""

        if self._context.document() is None:
            return None
        candidates = [
            candidate for key in keys if (candidate := self.candidate_by_key(key)) is not None
        ]
        if not candidates:
            return None
        definition = self.active_definition()
        states = self.build_states()
        values_by_key: list[dict[str, object]] = []
        advanced_names: set[str] = set()
        for candidate in candidates:
            values_by_key.append(self.runtime_configuration(definition, candidate.key))
            _params, row_advanced_names, _extras = workflow_row_configuration(
                definition, candidate.key
            )
            advanced_names.update(row_advanced_names)
        configurable = {
            candidate.key: self.row_is_configurable(states, definition, candidate.key)
            for candidate in candidates
        }
        read_only = not all(configurable.values())
        locked_reason = (
            locked_configuration_reason(
                [
                    None if configurable[candidate.key] else self.row_job(definition, candidate.key)
                    for candidate in candidates
                ],
                [
                    str(getattr(states.get(candidate.key), "status", "ready"))
                    for candidate in candidates
                ],
                job_noun="magres job",
            )
            if read_only
            else ""
        )
        names = self.site_names(candidates)
        details = (
            "\nEach runs as one spin-polarised TASK : MAGRES job with MAGRES_TASK : HYPERFINE."
            + (f"\n\n{locked_reason}" if locked_reason else "")
        )
        return SourceConfigureRequest(
            keys=tuple(candidate.key for candidate in candidates),
            row_values=tuple(values_by_key),
            advanced_names=frozenset(advanced_names),
            title=(
                "Inspect hyperfine coupling parameters"
                if read_only
                else "Configure hyperfine coupling parameters"
            ),
            intro_text=included_rows_text("sources", names) + details,
            intro_full_text=included_rows_text("sources", names, every=True) + details,
            read_only=read_only,
            num_farms=1,
            species_options=merge_species_options(candidate.structure for candidate in candidates),
            # The rows with no settings of their own, which Reset goes back to.
            row_defaults=tuple(
                self.runtime_configuration(None, candidate.key) for candidate in candidates
            ),
        )

    def run_configure_dialog(self, request: SourceConfigureRequest) -> SourceConfigureResult | None:
        """Run the Hyperfine Coupling Configure dialog on ``request``."""

        return run_source_configure_dialog(
            partial(
                HyperfineCouplingConfigDialog,
                specs=self.parameter_specs(),
                intro_text=request.intro_text,
                read_only=request.read_only,
                species_options=request.species_options,
                parent=self.dialog_parent(),
            ),
            request,
        )

    def hyperfine_result(self, result_id: str) -> Result | None:
        """Return the completed hyperfine result ``result_id`` names, if any."""

        document = self._context.document()
        if document is None:
            return None
        try:
            parsed = UUID(str(result_id))
        except ValueError:
            return None
        result = document.results.get(parsed)
        if result is None or result.result_type != HYPERFINE_CALC_TYPE:
            return None
        return result

    def use_in_magnetic_fields(self, result_id: str) -> None:
        """Fill the contact coupling of every Magnetic Fields row targeting the result's site.

        When no active-host row targets the site yet, a new row is created for
        the matching stopping site with the computed coupling and selected on
        the Magnetic Fields page. A row holding a different nonzero coupling is
        overwritten only after confirmation; a row whose contact shell cannot
        give a coupling is skipped and named.
        """

        run_guarded_action(
            "using hyperfine coupling in Magnetic Fields",
            self._use_in_magnetic_fields_impl,
            result_id,
            parent=self.dialog_parent,
        )

    def _use_in_magnetic_fields_impl(self, result_id: str) -> None:
        document = self._context.document()
        if document is None or self._deps.shutting_down():
            return
        result = self.hyperfine_result(result_id)
        if result is None:
            return
        title = "Use in Magnetic Fields"
        try:
            targets = plan_magnetic_field_handoff(document, result)
        except HyperfineError as exc:
            self._context.show_info(title, str(exc))
            return
        if not targets:
            site = find_stopping_site_for_hyperfine_result(document, result)
            if site is None:
                self._context.show_info(
                    title,
                    "No Magnetic Fields row or active-host stopping site matches this hyperfine "
                    "result. Add the site on Magnetic Fields first; nothing was changed.",
                )
                return
            try:
                coupling, warning = compute_hyperfine_coupling_for_shell(result)
            except HyperfineError as exc:
                self._context.show_info(title, str(exc))
                return
            row = add_row_from_stopping_site(
                document,
                site.id,
                contact_coupling=coupling,
                contact_coupling_unit=HANDOFF_COUPLING_UNIT,
                disambiguate_label=True,
            )
            self._deps.refresh_magnetic_field_view()
            if self._deps.refresh_navigator is not None:
                self._deps.refresh_navigator()
            self._context.persist_ui_state(
                failure_message=(
                    "The hyperfine coupling was handed to Magnetic Fields, but autosave failed."
                )
            )
            self._deps.show_page("magnetic_fields")
            if self._deps.select_magnetic_field_rows is not None:
                self._deps.select_magnetic_field_rows([str(row.id)])
            message = (
                f"Added '{row.label}' to Magnetic Fields with contact coupling "
                f"{format_coupling(coupling)} Å⁻³."
            )
            if warning:
                message += f"\n\nWarning:\n{row.label}: {warning}"
            self._context.show_info(title, message)
            return

        overwritten = [target for target in targets if target.overwrites]
        if overwritten:
            listing = "\n".join(
                f"  - {target.title}: {target.existing_display} → {target.new_text} Å⁻³"
                for target in overwritten
            )
            if not workflow_table_utils.confirm_destructive(
                self.dialog_parent(),
                "Replace hyperfine coupling",
                "These Magnetic Fields rows already hold a different hyperfine coupling:",
                detail=f"{listing}\n\nReplace it with the computed value?",
                accept_label="Replace",
            ):
                return
        changed = apply_magnetic_field_handoff(document, targets)
        self._deps.refresh_magnetic_field_view()
        self._context.persist_ui_state(
            failure_message=(
                "The hyperfine coupling was handed to Magnetic Fields, but autosave failed."
            )
        )
        updated_ids = [str(target.row_id) for target in targets if target.coupling is not None]
        if updated_ids and self._deps.select_magnetic_field_rows is not None:
            self._deps.select_magnetic_field_rows(updated_ids)
        lines = [
            f"{target.title}: {target.new_text} Å⁻³"
            for target in targets
            if target.coupling is not None
        ]
        skipped = [f"{target.title}: {target.error}" for target in targets if target.error]
        ambiguous = [f"{target.title}: {target.warning}" for target in targets if target.warning]
        message = f"Filled the hyperfine coupling of {plural(changed, 'Magnetic Fields row')}."
        if lines:
            message += "\n\n" + "\n".join(lines)
        if ambiguous:
            message += "\n\nWarning:\n" + "\n".join(ambiguous)
        if skipped:
            message += "\n\nSkipped:\n" + "\n".join(skipped)
        self._context.show_info(title, message)

    # --- submission contract ---

    def plan_existing(self, job: Job, spec: JobSpec | None, output_root: Path) -> None:
        """Plan where a defined job is rewritten: under its source's label when that is free.

        A source's label can change as others come and go; the job follows it
        unless another job has that name, and then stays where it is. The
        window reads the new folder until the submission ends, so the dialogs
        and the cluster plan use the one the job runs in.
        """

        if job.status != JobStatus.DEFINED or spec is None or spec.name == job.label:
            return
        if spec.name not in self.reserved_names(output_root) and self.job_may_write_folder(
            job, output_root / spec.name
        ):
            self.plan_move(job, output_root / spec.name)

    def write_jobs(
        self,
        keys: list[object],
        *,
        going: Collection[UUID],
        run_again_ids: Collection[UUID] = (),
    ) -> list[Job]:
        """Create the planned magres jobs and rewrite the defined ones, of the rows ``going`` names.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.write_source_rows`.
        A rewritten job follows its source's label unless another job has that
        name, and then stays where it is; its new name is taken once it goes
        ahead (:meth:`when_going`).
        """

        written = self.write_source_rows(
            keys,
            going=going,
            run_again_ids=run_again_ids,
            rewrite_names=lambda job, spec: (spec.name, job.label),
        )
        if written is None:
            return []
        _definition, collected = written
        for _key, _spec, existing, name in collected.rewritten:
            if name != existing.label:
                self.when_going(existing, partial(setattr, existing, "label", name))
        self.refresh_view()
        return dedupe_jobs(collected.jobs)

    def materialize(self, keys: list[object], *, save: bool = True) -> list[Job]:
        """Create the rows' magres jobs now and save when ``save`` is true.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.materialize`.
        """

        jobs = super().materialize(keys, save=save)
        if save:
            self.save_materialized(
                jobs, failure_message="Hyperfine Coupling jobs were generated, but autosave failed."
            )
        return jobs

    def row_job_config(
        self, definition: CalculationDefinition | None, key: str
    ) -> HyperfineJobConfig | None:
        """Return the magres job config row ``key`` builds from its settings, if it builds."""

        document = self._context.document()
        candidate = self.candidate_by_key(key)
        if document is None or candidate is None:
            return None
        try:
            structure = structure_to_spec(candidate.structure)
            overrides = build_workflow_settings_template(
                {
                    name: value
                    for name, value in self.runtime_configuration(definition, key).items()
                    if name != "task"
                },
                workflow_controlled=HYPERFINE_CONTROLLED_PARAM_KEYWORDS,
            )
        except (StructureBridgeError, ValueError):
            return None
        return HyperfineJobConfig(
            source=QuantumPhononSource(
                label=quantum_source_label(document, candidate),
                structure=structure,
                source_site_id=candidate.site.id,
                source_relaxation_run_id=candidate.run.id,
                source_relaxation_job_id=candidate.job.id,
                charge_state=charge_state_for_job(candidate.job),
                total_energy_eV=candidate.total_energy_eV,
            ),
            cell_overrides=overrides.cell,
            param_overrides=overrides.param,
        )

    def expand_row_jobs(self, configs: list[object]) -> list[JobSpec]:
        return expand_hyperfine_jobs(jobs=configs, name_prefix=_JOB_NAME_PREFIX)

    # --- result contract ---

    def validate_artifacts(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> str | None:
        """Fail a hyperfine job without a readable ``.magres`` from this run.

        When CASTEP stopped before writing one, its own error (for example an
        unconverged ground state) is the reason given. A ``.magres`` older than
        the run's start was left by an earlier run and fails the job too.
        """

        if job.calc_type != HYPERFINE_CALC_TYPE:
            return None
        seed_name = self._context.job_seed_name(job)
        if artifacts.magres_missing:
            if parsed.error_message:
                return parsed.error_message
            return f"Expected CASTEP magres output was not found: {seed_name}.magres"
        if artifacts.magres_error is not None or artifacts.magres is None:
            return f"Failed to read CASTEP magres output: {artifacts.magres_error}"
        if output_predates_run(artifacts.magres_path, run.started_at or job.started_at):
            return (
                f"{seed_name}.magres predates this run: CASTEP wrote no hyperfine "
                "tensors, so the previous run's are still in place."
            )
        return None

    def build_result(
        self,
        job: Job,
        parsed: CastepResult,
        run: CalculationRun,
        artifacts: ParsedJobArtifacts,
    ) -> ControllerResult:
        """Contribute the hyperfine payload for a completed magres job."""

        if job.calc_type != HYPERFINE_CALC_TYPE or artifacts.magres is None:
            return ControllerResult()
        warnings: list[str] = []
        candidate = self._source_candidate_for_job(job)
        shell = None
        source: dict[str, str | None] = {
            "source_site_id": None,
            "source_relaxation_job_id": None,
            "relaxed_structure_id": None,
            "charge_state": None,
        }
        if candidate is not None:
            source = {
                "source_site_id": str(candidate.site.id),
                "source_relaxation_job_id": str(candidate.job.id),
                "relaxed_structure_id": str(candidate.structure.id),
                "charge_state": charge_state_for_job(candidate.job),
            }
            output_dir = self._context.job_output_directory(candidate.job)
            castep_path = (
                None
                if output_dir is None
                else output_dir / f"{self._context.job_seed_name(candidate.job)}.castep"
            )
            shell = contact_shell_inputs(
                candidate.structure,
                mulliken_spins_in_structure_order(candidate.structure, castep_path),
            )
        if shell is None:
            warnings.append(NO_MULLIKEN_SPINS_WARNING)
        payload = hyperfine_result_payload(
            artifacts.magres,
            shell=shell,
            source=source,
        )
        if artifacts.magres_path is not None:
            payload["magres_file"] = stored_result_file(
                artifacts.magres_path, self._context.document().project_root
            )
        return ControllerResult(payload=payload, warnings=warnings)

    def _source_candidate_for_job(self, job: Job) -> QuantumSourceCandidate | None:
        _definition, key = self.definition_and_key_for_job(job)
        return None if key is None else self.candidate_by_key(key)

    # --- view contract ---

    def refresh_view(self) -> None:
        """Rebuild the unified hyperfine table: listed sites with inline results and read-only orphans."""

        view = self._current_view()
        if view is None:
            return
        document = self._context.document()
        if document is None:
            view.set_sources([])
            return

        states = self.build_states()
        candidates = self.candidates()
        definition = self.active_definition()
        newest_by_job, standalone_results = newest_hyperfine_results(document)
        listed_job_ids: set[UUID] = set()
        listed_result_ids: set[UUID] = set()
        source_rows: list[HyperfineSourceRow] = []

        for row in self.listed_rows(candidates, definition):
            status = row.stale_reason or getattr(states.get(row.key), "status", "ready") or "ready"
            job = self.row_job(definition, row.key)
            result: Result | None = None
            if job is not None:
                listed_job_ids.add(job.id)
                if job.status == JobStatus.COMPLETED:
                    result = newest_by_job.get(job.id)
                    if result is not None:
                        listed_result_ids.add(result.id)
            notes = (
                (_EDITED_ROW_NOTE,) if status == EDITED_ROW_STATUS and result is not None else ()
            )
            source_rows.append(
                HyperfineSourceRow(
                    key=row.key,
                    label=row.name,
                    charge_state=row.charge_label,
                    source_job=row.candidate.job.label if row.candidate is not None else "",
                    status=status,
                    **_result_fields(document, result, notes),
                    configured=workflow_row_configuration_exists(definition, row.key),
                    stale=bool(row.stale_reason),
                    removable=True,
                    leaves_catalogue=row.leaves_catalogue,
                    has_job=job is not None,
                )
            )

        names = site_record_names(document, candidates)
        records = stopping_sites_by_key(document)
        orphan_rows = self._rows_without_a_site(
            document,
            newest_by_job,
            standalone_results,
            listed_job_ids,
            listed_result_ids,
            names,
            records,
        )
        view.set_sources(source_rows + orphan_rows)

    def _rows_without_a_site(
        self,
        document,
        newest_by_job: Mapping[UUID, Result],
        standalone_results: Sequence[Result],
        listed_job_ids: set[UUID],
        listed_result_ids: set[UUID],
        names: Mapping[str, str],
        records: Mapping[str, StoppingSite],
    ) -> list[HyperfineSourceRow]:
        """Return read-only rows for completed hyperfine results without a listed site."""

        rows: list[tuple[tuple[object, ...], HyperfineSourceRow]] = []
        for job_id, result in newest_by_job.items():
            if job_id in listed_job_ids or result.id in listed_result_ids:
                continue
            job = document.jobs.get(job_id)
            if job is not None and job.status != JobStatus.COMPLETED:
                continue
            bound_def, bound_key = (
                self.definition_and_key_for_job(job) if job is not None else (None, None)
            )
            key = result_row_key(result.id)
            label = orphan_result_site_label(
                document,
                result,
                job,
                names,
                records=records,
                bound_key=bound_key,
                fallback=self.orphan_result_fallback_label,
            )
            charge_label = orphan_result_charge_label(
                document,
                result,
                fallback=NO_VALUE_TEXT,
            )
            leaves_catalogue = bool(
                bound_def is not None
                and bound_key
                and bound_key in keys_leaving_catalogue(document, bound_def, [bound_key])
            )
            rows.append(
                (
                    (job is None, natural_sort_key(label), str(result.id)),
                    _orphan_row(
                        document,
                        result,
                        key=key,
                        label=label,
                        charge_state=charge_label,
                        has_job=job is not None,
                        leaves_catalogue=leaves_catalogue,
                    ),
                )
            )
        for result in standalone_results:
            if result.id in listed_result_ids:
                continue
            label = orphan_result_site_label(
                document,
                result,
                None,
                names,
                records=records,
                fallback=self.orphan_result_fallback_label,
            )
            charge_label = orphan_result_charge_label(
                document,
                result,
                fallback=NO_VALUE_TEXT,
            )
            rows.append(
                (
                    (True, natural_sort_key(label), str(result.id)),
                    _orphan_row(
                        document,
                        result,
                        key=result_row_key(result.id),
                        label=label,
                        charge_state=charge_label,
                        has_job=False,
                        leaves_catalogue=False,
                    ),
                )
            )
        return [row for _order, row in sorted(rows, key=lambda pair: pair[0])]


def _result_warnings(document, result: Result, handoff_reason: str) -> tuple[str, ...]:
    """Return deduplicated warnings for ``result``: its run warnings plus any hand-off warning."""

    warnings: list[str] = []
    run = run_for_result(document, result)
    if run is not None and run.warnings:
        warnings.extend(str(warning).strip() for warning in run.warnings if str(warning).strip())
    if handoff_reason and handoff_reason not in warnings:
        warnings.append(handoff_reason)
    return tuple(dict.fromkeys(warnings))


def _result_fields(document, result: Result | None, notes: tuple[str, ...]) -> dict[str, object]:
    """Return the inline result fields for a table row (dashes when ``result`` is ``None``)."""

    if result is None:
        return {
            "isotropic": NO_VALUE_TEXT,
            "contact_field": NO_VALUE_TEXT,
            "dipolar": NO_VALUE_TEXT,
            "result_id": "",
            "handoff_reason": "",
            "warnings": (),
            "notes": notes,
        }
    texts = hyperfine_value_texts(result.data if isinstance(result.data, Mapping) else {})
    handoff_reason = handoff_unavailable_reason(result)
    warnings, information = hyperfine_diagnostics(
        _result_warnings(document, result, handoff_reason)
    )
    return {
        "isotropic": texts.isotropic_mhz or NO_VALUE_TEXT,
        "contact_field": texts.contact_field_T or NO_VALUE_TEXT,
        "dipolar": texts.dipolar_mhz or NO_VALUE_TEXT,
        "result_id": str(result.id),
        "handoff_reason": handoff_reason,
        "warnings": warnings,
        "notes": (*notes, *information),
    }


def _orphan_row(
    document,
    result: Result,
    *,
    key: str,
    label: str,
    charge_state: str,
    has_job: bool,
    leaves_catalogue: bool = False,
) -> HyperfineSourceRow:
    """Build a read-only table row for a completed hyperfine result with no eligible site."""

    return HyperfineSourceRow(
        key=key,
        label=label,
        charge_state=charge_state,
        source_job="",
        status="completed",
        **_result_fields(document, result, (_ORPHAN_ROW_NOTE,)),
        read_only=True,
        removable=True,
        leaves_catalogue=leaves_catalogue,
        has_job=has_job,
    )


__all__ = ["HyperfineCouplingController", "HyperfineCouplingDeps"]
