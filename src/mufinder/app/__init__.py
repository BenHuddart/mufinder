"""Application UI package."""

from mufinder._lazy_exports import lazy_exports

__all__ = [
    "ClusterSetupDialog",
    "ClusterSubmissionConfig",
    "ClusterSubmissionDialog",
    "CastepSetupDialog",
    "ConvergenceConfig",
    "ConvergenceWidget",
    "CutoffConvergenceWidget",
    "PristineRelaxationConfig",
    "PristineRelaxationWidget",
    "MuonRelaxationConfig",
    "MuonRelaxationWidget",
    "KPointConvergenceWidget",
    "MathLabel",
    "ParameterDialog",
    "ParameterHelpDialog",
    "LocalSubmissionDialog",
    "SubmissionConfig",
    "expand_convergence_jobs",
    "expand_pristine_relaxation_jobs",
    "expand_muon_relaxation_jobs",
]

_EXPORTS = {
    "ClusterSetupDialog": "mufinder.app.cluster_setup_dialog",
    "ClusterSubmissionConfig": "mufinder.domain.cluster",
    "ClusterSubmissionDialog": "mufinder.app.cluster_submission_dialog",
    "CastepSetupDialog": "mufinder.app.castep_setup_dialog",
    "ConvergenceConfig": "mufinder.app.convergence_types",
    "ConvergenceWidget": "mufinder.app.convergence_widget",
    "CutoffConvergenceWidget": "mufinder.app.convergence_widget",
    "PristineRelaxationConfig": "mufinder.app.relaxation_types",
    "PristineRelaxationWidget": "mufinder.app.relaxation_widget",
    "MuonRelaxationConfig": "mufinder.app.relaxation_types",
    "MuonRelaxationWidget": "mufinder.app.muon_relaxation_widget",
    "KPointConvergenceWidget": "mufinder.app.kpoint_convergence_widget",
    "MathLabel": "mufinder.app.math_label",
    "ParameterDialog": "mufinder.app.param_dialog",
    "ParameterHelpDialog": "mufinder.app.help_dialog",
    "LocalSubmissionDialog": "mufinder.app.submission_dialog",
    "SubmissionConfig": "mufinder.app.submission_dialog",
    "expand_convergence_jobs": "mufinder.app.convergence_adapter",
    "expand_pristine_relaxation_jobs": "mufinder.app.relaxation_adapter",
    "expand_muon_relaxation_jobs": "mufinder.app.relaxation_adapter",
}

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
