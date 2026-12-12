"""Static metadata registry for workflow stages and CASTEP calculation types.

This module is the single source of truth for static facts about each
:class:`~mufinder.domain.enums.WorkflowStage` (navigator route, display title and
navigator section, provenance configure action, definition/job calc types,
definition job-mapping keys, row-key encoding, geometry-progress reporting,
and checkpoint-resume policy) and each job ``calc_type`` (owning stage,
secondary output retrieval flags and file suffixes, checkpoint resume, and
geometry progress).

Layering: lives in ``mufinder.domain`` and imports only standard library and
sibling ``mufinder.domain`` modules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mufinder.domain.charge_states import (
    MUON_RELAXATION_CALC_TYPES,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
)
from mufinder.domain.enums import WorkflowStage

# --- Canonical calc_type identifiers -----------------------------------------

CONVERGENCE_CUTOFF_CALC_TYPE = "castep_convergence_cutoff"
CONVERGENCE_KPOINT_CALC_TYPE = "castep_convergence_kpoint"
PRISTINE_RELAXATION_CALC_TYPE = "castep_pristine_relaxation"
UEP_SOURCE_CALC_TYPE = "castep_uep_source"

#: Calc type of the definition that holds a host's muon-relaxation rows.
MUON_RELAXATION_DEFINITION_CALC_TYPE = "castep_muon_relaxation"
POSITIVE_MUON_RELAXATION_CALC_TYPE = MUON_RELAXATION_CALC_TYPES[POSITIVE_MUON_CHARGE_STATE]
MUONIUM_RELAXATION_CALC_TYPE = MUON_RELAXATION_CALC_TYPES[MUONIUM_CHARGE_STATE]

HYPERFINE_CALC_TYPE = "castep_hyperfine"
HYPERFINE_SET_CALC_TYPE = "castep_hyperfine_set"

#: Calc type of the singlepoint job older projects ran before the phonon job.
#: MuFinder no longer creates such jobs; the name is kept so a stored job or
#: result of that type is still recognised (see ``docs/compatibility_policy.rst``).
QUANTUM_SINGLEPOINT_CALC_TYPE = "castep_quantum_singlepoint"
QUANTUM_PHONON_CALC_TYPE = "castep_quantum_phonon"
QUANTUM_PHONON_SET_CALC_TYPE = "castep_quantum_phonon_set"

#: Read-only calc types of the retired LST/QST transition-state search. Nothing
#: creates them; they remain so the jobs, results and path definitions an older
#: project stored still load (see ``docs/compatibility_policy.rst``).
TRANSITION_STATE_SEARCH_CALC_TYPE = "castep_transition_state_search"
TRANSITION_STATE_SEARCH_SET_CALC_TYPE = "castep_transition_state_search_set"
NUDGED_ELASTIC_BAND_CALC_TYPE = "castep_nudged_elastic_band"
NUDGED_ELASTIC_BAND_SET_CALC_TYPE = "castep_nudged_elastic_band_set"

# --- Canonical definition job-mapping parameter keys -------------------------

JOB_IDS_BY_CUTOFF = "job_ids_by_cutoff"
JOB_IDS_BY_GRID = "job_ids_by_grid"
JOB_IDS_BY_LABEL = "job_ids_by_label"

#: Definition mapping binding a row to the singlepoint job older projects ran
#: before the phonon job. MuFinder no longer writes it; it is read so that job
#: keeps its directory.
QUANTUM_SINGLEPOINT_JOB_MAPPING = "singlepoint_job_ids_by_label"
QUANTUM_PHONON_JOB_MAPPING = "phonon_job_ids_by_label"

#: Base CASTEP input and primary output suffixes present across job types.
BASE_JOB_OUTPUT_SUFFIXES: tuple[str, ...] = (
    ".cell",
    ".param",
    ".castep",
    "_farm001.castep",
)


@dataclass(frozen=True, slots=True)
class NavigatorSection:
    """A navigator section that holds several stage pages, such as Convergence Testing.

    ``key`` is also the route of the section's own overview page.
    """

    key: str
    title: str


CONVERGENCE_SECTION = NavigatorSection("convergence", "Convergence Testing")
MUON_SITES_SECTION = NavigatorSection("muon_sites", "Muon Sites")

#: The navigator's sections, in workflow order.
NAVIGATOR_SECTIONS: tuple[NavigatorSection, ...] = (CONVERGENCE_SECTION, MUON_SITES_SECTION)

_SECTIONS_BY_KEY: Mapping[str, NavigatorSection] = MappingProxyType(
    {section.key: section for section in NAVIGATOR_SECTIONS}
)


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Static domain metadata for one :class:`WorkflowStage`."""

    stage: WorkflowStage
    #: Navigator route key for this stage's page.
    route_key: str
    #: Display title shown in the navigator and project summary.
    title: str
    #: Key of the navigator section that holds this stage's page (see
    #: :data:`NAVIGATOR_SECTIONS`), or ``None`` for a top-level page.
    section: str | None = None
    #: Title used for a batch of jobs (e.g. ``"Run 6 Cutoff Energy jobs"``), or
    #: ``None`` for stages whose page does not host jobs.
    batch_job_title: str | None = None
    #: Noun used in the Journal before a job's row label (e.g. ``"pristine relaxation"``).
    job_noun: str | None = None
    #: Provenance action recorded when this stage's definition is configured.
    configure_action: str | None = None
    #: Active ``CalculationDefinition.calc_type`` for this stage, if any.
    definition_calc_type: str | None = None
    #: Legacy read-only ``CalculationDefinition.calc_type`` values still recognised.
    legacy_definition_calc_types: tuple[str, ...] = ()
    #: Job ``calc_type`` values belonging to this stage (active and legacy).
    job_calc_types: tuple[str, ...] = ()
    #: Active definition parameter keys that bind jobs for this stage, in lookup order.
    job_mapping_keys: tuple[str, ...] = ()
    #: Legacy read-only definition parameter keys that bind jobs for this stage.
    legacy_job_mapping_keys: tuple[str, ...] = ()
    #: Whether definitions bind jobs to named workflow rows (for row-label lookup).
    labelled_rows: bool = False
    #: Whether row keys encode a charge state or site UUID rather than a plain typed label.
    encoded_row_keys: bool = False
    #: Whether running jobs of this stage report CASTEP geometry-optimisation progress.
    reports_geometry_progress: bool = False
    #: Whether running a job of this stage again in its own folder resumes from its checkpoint
    #: regardless of ``calc_type`` (relaxations always carry ``CONTINUATION : DEFAULT``).
    resumes_from_checkpoint: bool = False

    @property
    def all_definition_calc_types(self) -> tuple[str, ...]:
        """Return active and legacy definition ``calc_type`` strings for this stage."""

        if self.definition_calc_type is None:
            return self.legacy_definition_calc_types
        return (self.definition_calc_type, *self.legacy_definition_calc_types)

    @property
    def all_job_mapping_keys(self) -> tuple[str, ...]:
        """Return legacy then active definition job-mapping keys for this stage."""

        return (*self.legacy_job_mapping_keys, *self.job_mapping_keys)


@dataclass(frozen=True, slots=True)
class CalcTypeSpec:
    """Static domain metadata for one job ``calc_type``."""

    calc_type: str
    workflow_stage: WorkflowStage
    retrieve_den_fmt: bool = False
    retrieve_out_cell: bool = False
    retrieve_phonon: bool = False
    retrieve_ts: bool = False
    retrieve_magres: bool = False
    secondary_output_suffixes: tuple[str, ...] = ()
    resumes_from_checkpoint: bool = False
    reports_geometry_progress: bool = False
    legacy: bool = False


_STAGE_SPEC_LIST: tuple[StageSpec, ...] = (
    StageSpec(
        stage=WorkflowStage.CONVERGENCE_CUTOFF,
        route_key="convergence_cutoff",
        title="Cutoff Energy",
        section=CONVERGENCE_SECTION.key,
        batch_job_title="Cutoff Energy",
        configure_action="configure_convergence_cutoff",
        definition_calc_type=CONVERGENCE_CUTOFF_CALC_TYPE,
        job_calc_types=(CONVERGENCE_CUTOFF_CALC_TYPE,),
        job_mapping_keys=(JOB_IDS_BY_CUTOFF,),
    ),
    StageSpec(
        stage=WorkflowStage.CONVERGENCE_KPOINT,
        route_key="convergence_kpoint",
        title="K-Point Grid",
        section=CONVERGENCE_SECTION.key,
        batch_job_title="K-Point Grid",
        configure_action="configure_convergence_kpoint",
        definition_calc_type=CONVERGENCE_KPOINT_CALC_TYPE,
        job_calc_types=(CONVERGENCE_KPOINT_CALC_TYPE,),
        job_mapping_keys=(JOB_IDS_BY_GRID,),
    ),
    StageSpec(
        stage=WorkflowStage.PRISTINE_RELAXATION,
        route_key="pristine_relaxation",
        title="Pristine Relaxation",
        batch_job_title="Pristine Relaxation",
        job_noun="pristine relaxation",
        configure_action="configure_pristine_relaxation",
        definition_calc_type=PRISTINE_RELAXATION_CALC_TYPE,
        job_calc_types=(PRISTINE_RELAXATION_CALC_TYPE,),
        job_mapping_keys=(JOB_IDS_BY_LABEL,),
        labelled_rows=True,
        reports_geometry_progress=True,
        resumes_from_checkpoint=True,
    ),
    StageSpec(
        stage=WorkflowStage.UEP,
        route_key="uep",
        title="UEP",
        batch_job_title="UEP",
        job_noun="UEP calculation",
        configure_action="configure_uep",
        definition_calc_type=UEP_SOURCE_CALC_TYPE,
        job_calc_types=(UEP_SOURCE_CALC_TYPE,),
        job_mapping_keys=(JOB_IDS_BY_LABEL,),
        labelled_rows=True,
    ),
    StageSpec(
        stage=WorkflowStage.MUON_GENERATION,
        route_key="muon_candidates",
        title="Generation",
        section=MUON_SITES_SECTION.key,
    ),
    StageSpec(
        stage=WorkflowStage.MUON_RELAXATION,
        route_key="muon_relaxations",
        title="Relaxations",
        section=MUON_SITES_SECTION.key,
        batch_job_title="Muon Relaxation",
        job_noun="muon relaxation",
        configure_action="configure_muon_relaxation",
        definition_calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
        job_calc_types=(POSITIVE_MUON_RELAXATION_CALC_TYPE, MUONIUM_RELAXATION_CALC_TYPE),
        job_mapping_keys=(JOB_IDS_BY_LABEL,),
        labelled_rows=True,
        encoded_row_keys=True,
        reports_geometry_progress=True,
        resumes_from_checkpoint=True,
    ),
    StageSpec(
        stage=WorkflowStage.SITE_ANALYSIS,
        route_key="muon_analysis",
        title="Analysis",
        section=MUON_SITES_SECTION.key,
    ),
    StageSpec(
        stage=WorkflowStage.HYPERFINE_COUPLING,
        route_key="hyperfine_coupling",
        title="Hyperfine Coupling",
        batch_job_title="Hyperfine Coupling",
        job_noun="hyperfine calculation for",
        configure_action="configure_hyperfine_coupling",
        definition_calc_type=HYPERFINE_SET_CALC_TYPE,
        job_calc_types=(HYPERFINE_CALC_TYPE,),
        job_mapping_keys=(JOB_IDS_BY_LABEL,),
        labelled_rows=True,
        encoded_row_keys=True,
    ),
    StageSpec(
        stage=WorkflowStage.MAGNETIC_FIELD,
        route_key="magnetic_fields",
        title="Magnetic Fields",
        batch_job_title="Magnetic Fields",
    ),
    StageSpec(
        stage=WorkflowStage.QUANTUM_CORRECTIONS,
        route_key="quantum_corrections",
        title="Quantum Corrections",
        batch_job_title="Quantum Corrections",
        job_noun="phonon calculation for",
        configure_action="configure_quantum_corrections",
        definition_calc_type=QUANTUM_PHONON_SET_CALC_TYPE,
        job_calc_types=(QUANTUM_PHONON_CALC_TYPE, QUANTUM_SINGLEPOINT_CALC_TYPE),
        job_mapping_keys=(QUANTUM_PHONON_JOB_MAPPING, JOB_IDS_BY_LABEL),
        legacy_job_mapping_keys=(QUANTUM_SINGLEPOINT_JOB_MAPPING,),
        labelled_rows=True,
        encoded_row_keys=True,
    ),
    StageSpec(
        stage=WorkflowStage.ENERGY_BARRIERS,
        route_key="energy_barriers",
        title="Energy Barriers",
        batch_job_title="Energy Barriers",
        configure_action="configure_energy_barriers",
        definition_calc_type=NUDGED_ELASTIC_BAND_SET_CALC_TYPE,
        legacy_definition_calc_types=(TRANSITION_STATE_SEARCH_SET_CALC_TYPE,),
        job_calc_types=(NUDGED_ELASTIC_BAND_CALC_TYPE, TRANSITION_STATE_SEARCH_CALC_TYPE),
        job_mapping_keys=(JOB_IDS_BY_LABEL,),
    ),
)

_CALC_TYPE_SPEC_LIST: tuple[CalcTypeSpec, ...] = (
    CalcTypeSpec(
        calc_type=CONVERGENCE_CUTOFF_CALC_TYPE,
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
    ),
    CalcTypeSpec(
        calc_type=CONVERGENCE_KPOINT_CALC_TYPE,
        workflow_stage=WorkflowStage.CONVERGENCE_KPOINT,
    ),
    CalcTypeSpec(
        calc_type=PRISTINE_RELAXATION_CALC_TYPE,
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        retrieve_out_cell=True,
        secondary_output_suffixes=("-out.cell",),
        resumes_from_checkpoint=True,
        reports_geometry_progress=True,
    ),
    CalcTypeSpec(
        calc_type=UEP_SOURCE_CALC_TYPE,
        workflow_stage=WorkflowStage.UEP,
        retrieve_den_fmt=True,
        secondary_output_suffixes=(".den_fmt",),
    ),
    CalcTypeSpec(
        calc_type=POSITIVE_MUON_RELAXATION_CALC_TYPE,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        retrieve_out_cell=True,
        secondary_output_suffixes=("-out.cell",),
        resumes_from_checkpoint=True,
        reports_geometry_progress=True,
    ),
    CalcTypeSpec(
        calc_type=MUONIUM_RELAXATION_CALC_TYPE,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        retrieve_out_cell=True,
        secondary_output_suffixes=("-out.cell",),
        resumes_from_checkpoint=True,
        reports_geometry_progress=True,
    ),
    CalcTypeSpec(
        calc_type=HYPERFINE_CALC_TYPE,
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        retrieve_magres=True,
        secondary_output_suffixes=(".magres",),
    ),
    CalcTypeSpec(
        calc_type=QUANTUM_PHONON_CALC_TYPE,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        retrieve_phonon=True,
        secondary_output_suffixes=(".phonon",),
        resumes_from_checkpoint=True,
    ),
    CalcTypeSpec(
        calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        legacy=True,
    ),
    CalcTypeSpec(
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        retrieve_ts=True,
        secondary_output_suffixes=(".ts", "_farm001.ts"),
    ),
    CalcTypeSpec(
        calc_type=TRANSITION_STATE_SEARCH_CALC_TYPE,
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        retrieve_ts=True,
        secondary_output_suffixes=(".ts", "_farm001.ts"),
        legacy=True,
    ),
)

#: Immutable registry of static metadata by :class:`WorkflowStage`.
STAGE_SPECS: Mapping[WorkflowStage, StageSpec] = MappingProxyType(
    {spec.stage: spec for spec in _STAGE_SPEC_LIST}
)

#: Immutable registry of static metadata by job ``calc_type``.
CALC_TYPE_SPECS: Mapping[str, CalcTypeSpec] = MappingProxyType(
    {spec.calc_type: spec for spec in _CALC_TYPE_SPEC_LIST}
)

_STAGE_SPECS_BY_ROUTE: Mapping[str, StageSpec] = MappingProxyType(
    {spec.route_key: spec for spec in _STAGE_SPEC_LIST}
)

_DEFINITION_CALC_TYPES: frozenset[str] = frozenset(
    calc_type for spec in _STAGE_SPEC_LIST for calc_type in spec.all_definition_calc_types
)

#: Canonical ordering of secondary output suffixes paired with retrieval flags.
#: Task farming writes the band to ``<seed>_farm001.ts``; there is no unfarmed
#: ``.ts`` at all for a farmed NEB run.
_FLAG_SECONDARY_SUFFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("retrieve_den_fmt", (".den_fmt",)),
    ("retrieve_out_cell", ("-out.cell",)),
    ("retrieve_phonon", (".phonon",)),
    ("retrieve_ts", (".ts", "_farm001.ts")),
    ("retrieve_magres", (".magres",)),
)

#: Standard CASTEP input/output suffixes across every registered job calc type,
#: in the order :func:`~mufinder.services.job_paths.job_output_files` lists them.
STANDARD_JOB_OUTPUT_SUFFIXES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *BASE_JOB_OUTPUT_SUFFIXES,
            *(
                suffix
                for flag_name, suffixes in _FLAG_SECONDARY_SUFFIXES
                if any(getattr(spec, flag_name) for spec in _CALC_TYPE_SPEC_LIST)
                for suffix in suffixes
            ),
            *(suffix for spec in _CALC_TYPE_SPEC_LIST for suffix in spec.secondary_output_suffixes),
        )
    )
)

#: Sweep definition job-mapping parameter keys (cutoff, k-point grid).
SWEEP_JOB_MAPPING_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        key
        for spec in _STAGE_SPEC_LIST
        if not spec.labelled_rows
        for key in spec.job_mapping_keys
        if key != JOB_IDS_BY_LABEL
    )
)

#: Active row job-mapping parameter keys, most specific first.
ROW_JOB_MAPPING_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *(
                key
                for spec in _STAGE_SPEC_LIST
                if spec.labelled_rows
                for key in spec.job_mapping_keys
                if key != JOB_IDS_BY_LABEL
            ),
            JOB_IDS_BY_LABEL,
        )
    )
)

#: Every job-mapping parameter a definition binds jobs through: sweep mappings,
#: the generic label mapping, and stage-specific or legacy mappings.
DEFINITION_JOB_MAPPINGS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *SWEEP_JOB_MAPPING_KEYS,
            JOB_IDS_BY_LABEL,
            *(key for spec in _STAGE_SPEC_LIST for key in spec.all_job_mapping_keys),
        )
    )
)

#: Workflows whose definitions bind jobs to named rows.
LABELLED_ROW_STAGES: frozenset[WorkflowStage] = frozenset(
    spec.stage for spec in _STAGE_SPEC_LIST if spec.labelled_rows
)

#: Workflows whose row keys encode a charge state or site UUID rather than a plain label.
ENCODED_ROW_KEY_STAGES: frozenset[WorkflowStage] = frozenset(
    spec.stage for spec in _STAGE_SPEC_LIST if spec.encoded_row_keys
)

#: Provenance actions recorded when a workflow definition is configured.
CONFIGURE_ACTIONS: frozenset[str] = frozenset(
    spec.configure_action for spec in _STAGE_SPEC_LIST if spec.configure_action is not None
)


def stage_spec(stage: WorkflowStage) -> StageSpec:
    """Return the static :class:`StageSpec` for ``stage``."""

    return STAGE_SPECS[stage]


def stage_page_name(stage: WorkflowStage, *, with_section: bool = True) -> str:
    """Name ``stage``'s page as the navigator does, after its section when it has one.

    ``Convergence Testing > Cutoff Energy``, ``Muon Sites > Relaxations``; a
    top-level page is its title alone (``Energy Barriers``). With
    ``with_section=False`` a page in a section is its title alone too
    (``Cutoff Energy``, ``Relaxations``), for a narrow list where the section
    would crowd the name out.
    """

    spec = STAGE_SPECS[stage]
    if spec.section is None or not with_section:
        return spec.title
    return f"{_SECTIONS_BY_KEY[spec.section].title} > {spec.title}"


def stage_spec_for_route(route_key: str) -> StageSpec | None:
    """Return the :class:`StageSpec` whose navigator route is ``route_key``, or ``None``."""

    return _STAGE_SPECS_BY_ROUTE.get(route_key)


def calc_type_spec(calc_type: str) -> CalcTypeSpec | None:
    """Return the static :class:`CalcTypeSpec` for job ``calc_type``, or ``None``."""

    return CALC_TYPE_SPECS.get(calc_type)


def is_known_definition_calc_type(calc_type: str) -> bool:
    """Return whether ``calc_type`` is a registered active or legacy definition calc type."""

    return calc_type in _DEFINITION_CALC_TYPES


__all__ = [
    "BASE_JOB_OUTPUT_SUFFIXES",
    "CALC_TYPE_SPECS",
    "CONFIGURE_ACTIONS",
    "CONVERGENCE_CUTOFF_CALC_TYPE",
    "CONVERGENCE_SECTION",
    "CONVERGENCE_KPOINT_CALC_TYPE",
    "DEFINITION_JOB_MAPPINGS",
    "ENCODED_ROW_KEY_STAGES",
    "HYPERFINE_CALC_TYPE",
    "HYPERFINE_SET_CALC_TYPE",
    "JOB_IDS_BY_CUTOFF",
    "JOB_IDS_BY_GRID",
    "JOB_IDS_BY_LABEL",
    "LABELLED_ROW_STAGES",
    "NAVIGATOR_SECTIONS",
    "MUONIUM_RELAXATION_CALC_TYPE",
    "MUON_SITES_SECTION",
    "MUON_RELAXATION_DEFINITION_CALC_TYPE",
    "NUDGED_ELASTIC_BAND_CALC_TYPE",
    "NUDGED_ELASTIC_BAND_SET_CALC_TYPE",
    "POSITIVE_MUON_RELAXATION_CALC_TYPE",
    "PRISTINE_RELAXATION_CALC_TYPE",
    "QUANTUM_PHONON_CALC_TYPE",
    "QUANTUM_PHONON_JOB_MAPPING",
    "QUANTUM_PHONON_SET_CALC_TYPE",
    "QUANTUM_SINGLEPOINT_CALC_TYPE",
    "QUANTUM_SINGLEPOINT_JOB_MAPPING",
    "ROW_JOB_MAPPING_KEYS",
    "STAGE_SPECS",
    "STANDARD_JOB_OUTPUT_SUFFIXES",
    "SWEEP_JOB_MAPPING_KEYS",
    "TRANSITION_STATE_SEARCH_CALC_TYPE",
    "TRANSITION_STATE_SEARCH_SET_CALC_TYPE",
    "UEP_SOURCE_CALC_TYPE",
    "CalcTypeSpec",
    "NavigatorSection",
    "StageSpec",
    "calc_type_spec",
    "is_known_definition_calc_type",
    "stage_spec",
    "stage_page_name",
    "stage_spec_for_route",
]
