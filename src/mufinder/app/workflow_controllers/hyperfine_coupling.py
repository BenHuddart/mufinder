"""Hyperfine Coupling workflow controller.

Owns the hyperfine workflow: each relaxed muon source runs as one CASTEP
``TASK : MAGRES`` / ``MAGRES_TASK : HYPERFINE`` job.

- **Sources and rows.** Rows are the eligible relaxed muon sites from
  :mod:`mufinder.services.source_candidates`, scoped to the pinned sites like
  Quantum Corrections. A row is bound to its job through the definition's
  ``job_ids_by_label``; its state is that job's projected status, or ``ready``.
  Listing, storing, naming and renaming the sources is the shared work of
  :class:`~mufinder.app.workflow_controllers.relaxed_site_sources.RelaxedSiteSourceController`.
- **Materialize.** :meth:`HyperfineCouplingController.materialize` builds a
  config per ready row, expands them through ``expand_hyperfine_jobs`` and
  writes each job into ``<output>/<job label>``.
- **Result.** :meth:`HyperfineCouplingController.validate_artifacts` fails a job
  whose ``.magres`` is missing or unreadable;
  :meth:`HyperfineCouplingController.build_result` stores the coupling, the
  pseudo spin density (a warning when the ``.den_fmt`` could not be read) and
  the contact-shell inputs Magnetic Fields needs, from the source relaxation's
  Mulliken spins.
- **Configure.** The Configure dialog edits the row's electronic settings; the
  workflow-controlled parameters (task, magres task, spin polarisation, density
  output) are not offered. It is editable unless a selected row's job is
  active, or is a completed job whose inputs are missing.
- **Changing a completed row.** A completed row runs again with other
  parameters through the shared route of
  :class:`~mufinder.app.workflow_controllers.completed_row_edits.CompletedRowEditsController`:
  changing it asks first, the row reads ``edited`` and keeps its hyperfine
  result until it runs again, and the result goes once that submission is
  accepted. A coupling already handed to a Magnetic Fields form is that form's
  input and stays as it is.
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
from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result
from mufinder.services.hyperfine_results import (
    NO_MULLIKEN_SPINS_WARNING,
    contact_shell_inputs,
    handoff_unavailable_reason,
    hyperfine_result_payload,
    hyperfine_results,
    mulliken_spins_in_structure_order,
)
from mufinder.services.job_artifacts import ParsedJobArtifacts
from mufinder.services.job_results import parse_numeric
from mufinder.services.muon_sites_summary import (
    HYPERFINE_COUPLING_SCOPE,
    DownstreamSiteScope,
)
from mufinder.services.source_candidates import (
    QuantumSourceCandidate,
    charge_state_for_job,
    charge_state_label_for_job,
    quantum_source_key,
    quantum_source_label,
    source_relaxation_parameter_values,
)
from mufinder.workflow import StructureBridgeError, structure_to_spec
from mufinder.workflow.hyperfine import (
    HYPERFINE_CALC_TYPE,
    HYPERFINE_CONTROLLED_PARAM_KEYWORDS,
    HYPERFINE_SET_CALC_TYPE,
    HyperfineJobConfig,
    expand_hyperfine_jobs,
)
from mufinder.workflow.quantum import QuantumPhononSource
from mufinder.workflow.types import JobSpec

from mufinder.app.adapter_common import build_workflow_settings_template
from mufinder.app.hyperfine_coupling_widget import (
    HyperfineCouplingWidget,
    HyperfineResultRow,
    HyperfineSourceRow,
)
from mufinder.app.workflow_config_codecs import (
    source_row_parameter_values,
    workflow_row_configuration,
    workflow_row_configuration_exists,
)
from mufinder.app.workflow_controllers.base import (
    ControllerResult,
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

_CONFIG_KEYWORD_NAMES = workflow_basic_parameter_names()
_DEFAULT_ELEC_ENERGY_TOL = ValueWithUnit(1e-9, "eV")
_JOB_MAPPING = "job_ids_by_label"
_JOB_NAME_PREFIX = "hyperfine"


@dataclass(frozen=True)
class HyperfineCouplingDeps:
    """The window-side handles the hyperfine controller needs.

    The host-mismatch handlers ask whether to switch the active host (shared
    with every host-guarded workflow). ``refresh_site_label_views`` refreshes
    the other pages that list a renamed site, and ``shutting_down`` stops a
    rename saving during teardown.
    """

    handle_structure_host_mismatch: Callable[[object], bool]
    handle_site_host_mismatch: Callable[[object], bool]
    refresh_site_label_views: Callable[[], None]
    shutting_down: Callable[[], bool]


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
    site_scope = HYPERFINE_COUPLING_SCOPE
    page_title = "Hyperfine Coupling"
    site_label_job_prefix = _JOB_NAME_PREFIX
    result_noun = "hyperfine result"
    result_noun_plural = "hyperfine results"
    replaced_result_detail = (
        "Running again deletes the hyperfine result and its row in Completed Results, and "
        "clears the job's folder. Until that run's submission is accepted, the row keeps its "
        "current result, and setting the parameters back keeps it for good. A coupling already "
        "used in Magnetic Fields stays as it is until 'Use in Magnetic Fields' is run again on "
        "the new result."
    )

    _deps: HyperfineCouplingDeps
    _view: HyperfineCouplingWidget

    # --- sources and jobs ---

    def row_job(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's magres job, if it has one."""

        return self.job_for_key(definition, key, calc_type=HYPERFINE_CALC_TYPE)

    def result_job_for_key(self, definition: CalculationDefinition | None, key: str) -> Job | None:
        """Return the row's magres job: running the row again replaces its result."""

        return self.row_job(definition, key)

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

    def materialize(self, keys: list[object]) -> list[Job]:
        """Create the rows' magres jobs now and save.

        See :meth:`~mufinder.app.workflow_controllers.base.WorkflowJobController.materialize`.
        """

        jobs = super().materialize(keys)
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
        pseudo_spin_density = artifacts.pseudo_spin_density_angstrom3
        if artifacts.spin_density_error is not None:
            warnings.append(
                "The pseudo spin density at the muon could not be read: "
                f"{artifacts.spin_density_error}"
            )
        density_path = (
            None if artifacts.magres_path is None else artifacts.magres_path.with_suffix(".den_fmt")
        )
        if pseudo_spin_density is not None and output_predates_run(
            density_path, run.started_at or job.started_at
        ):
            # A density left by an earlier run would not match this run's tensor.
            pseudo_spin_density = None
            warnings.append(
                f"{density_path.name} predates this run, so the pseudo spin density "
                "cross-check is left empty."
            )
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
            pseudo_spin_density_angstrom3=pseudo_spin_density,
            shell=shell,
            source=source,
        )
        if artifacts.magres_path is not None:
            payload["magres_file"] = str(artifacts.magres_path)
        return ControllerResult(payload=payload, warnings=warnings)

    def _source_candidate_for_job(self, job: Job) -> QuantumSourceCandidate | None:
        _definition, key = self.definition_and_key_for_job(job)
        return None if key is None else self.candidate_by_key(key)

    # --- view contract ---

    def refresh_view(self) -> None:
        """Rebuild the hyperfine source and result tables."""

        document = self._context.document()
        if document is None:
            self._view.set_site_scope(show_every_site=False)
            self._view.set_sources([])
            self._view.set_results([])
            return

        states = self.build_states()
        candidates = self.candidates()
        definition = self.active_definition()
        scope, listed = self.listed_candidates_and_scope(candidates, definition)
        self._view.set_site_scope(show_every_site=scope.show_every_site, notice=scope.notice)
        source_rows = [
            HyperfineSourceRow(
                key=candidate.key,
                label=candidate.site.label or candidate.job.label,
                charge_state=charge_state_label_for_job(candidate.job),
                source_job=candidate.job.label,
                status=getattr(states.get(candidate.key), "status", "ready") or "ready",
                configured=workflow_row_configuration_exists(definition, candidate.key),
                pinned_label=scope.pinned_label(candidate.key),
            )
            for candidate in listed
        ]
        self._view.set_sources(source_rows)
        self._view.set_results(
            [_result_row(document, result, scope) for result in hyperfine_results(document)]
        )


def _document_entity(entities: Mapping[UUID, object], raw_id: object):
    """Return the entity ``raw_id`` names in ``entities``, or ``None``."""

    if not raw_id:
        return None
    try:
        return entities.get(UUID(str(raw_id)))
    except ValueError:
        return None


def _result_row(document, result: Result, scope: DownstreamSiteScope) -> HyperfineResultRow:
    """Return ``result``'s row, naming its site as the jobs table names the source."""

    data = result.data if isinstance(result.data, Mapping) else {}
    site_label = ""
    site = _document_entity(document.sites, data.get("source_site_id"))
    if site is not None:
        source_job = _document_entity(document.jobs, data.get("source_relaxation_job_id"))
        site_label = (
            scope.pinned_label(quantum_source_key(document, site, source_job)) or site.label
        )
    if not site_label:
        run = (
            document.runs.get(result.calculation_run_id)
            if result.calculation_run_id is not None
            else None
        )
        job = document.jobs.get(run.job_id) if run is not None and run.job_id else None
        site_label = job.label if job is not None else "Hyperfine"
    charge_state = data.get("charge_state")
    contact = parse_numeric(data.get("contact_field_T"))
    pseudo = parse_numeric(data.get("pseudo_contact_field_T"))
    dipolar = data.get("dipolar_principal_mhz")
    return HyperfineResultRow(
        key=str(result.id),
        site=site_label,
        charge_state=(
            muon_charge_state_label(charge_state) if isinstance(charge_state, str) else ""
        ),
        isotropic=_number(data.get("isotropic_mhz"), "{:.2f}"),
        contact_field=_number(contact, "{:.4f}"),
        pseudo_contact_field=_number(pseudo, "{:.4f}"),
        ratio=(
            ""
            if contact is None or pseudo is None or abs(pseudo) < 1e-12
            else f"{contact / pseudo:.3f}"
        ),
        dipolar=(
            ", ".join(_number(value, "{:.2f}") for value in dipolar)
            if isinstance(dipolar, list)
            else ""
        ),
        handoff_reason=handoff_unavailable_reason(result),
    )


def _number(value: object, template: str) -> str:
    number = parse_numeric(value)
    return "" if number is None else template.format(number)


__all__ = ["HyperfineCouplingController", "HyperfineCouplingDeps"]
