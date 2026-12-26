"""Domain models for MuFinder.

The constants load on first use: they need SciPy, and the splash screen's theme imports
this package before anything is on screen.
"""

from typing import TYPE_CHECKING

from mufinder._lazy_exports import lazy_exports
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

if TYPE_CHECKING:
    from mufinder.domain.constants import (
        MUON_GAMMA_OVER_2PI_MHZ_T,
        MUON_GAMMA_RAD_S_T,
        MUON_MASS_AMU,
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

_EXPORTS = {
    "MUON_GAMMA_OVER_2PI_MHZ_T": "mufinder.domain.constants",
    "MUON_GAMMA_RAD_S_T": "mufinder.domain.constants",
    "MUON_MASS_AMU": "mufinder.domain.constants",
}

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
