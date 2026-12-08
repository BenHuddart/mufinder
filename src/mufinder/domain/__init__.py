"""Domain models for MuFinder."""

from mufinder.domain.constants import MUON_GAMMA_OVER_2PI_MHZ_T, MUON_GAMMA_RAD_S_T, MUON_MASS_AMU
from mufinder.domain.enums import EndReason, FailureReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    ComparisonTable,
    GenerationRun,
    GenerationRunMove,
    Job,
    MagneticFieldRow,
    MuonSite,
    Project,
    ProvenanceRecord,
    RelaxationAnalysisWorkspace,
    Result,
    SavedMagneticStructure,
    SavedSample,
    StoppingSite,
    Structure,
)

__all__ = [
    "MUON_GAMMA_OVER_2PI_MHZ_T",
    "MUON_GAMMA_RAD_S_T",
    "MUON_MASS_AMU",
    "CalculationDefinition",
    "CalculationRun",
    "ComparisonTable",
    "EndReason",
    "FailureReason",
    "GenerationRun",
    "GenerationRunMove",
    "Job",
    "JobActivity",
    "JobStatus",
    "MagneticFieldRow",
    "MuonSite",
    "Project",
    "ProvenanceRecord",
    "RelaxationAnalysisWorkspace",
    "Result",
    "SavedMagneticStructure",
    "SavedSample",
    "StoppingSite",
    "Structure",
    "WorkflowStage",
]
