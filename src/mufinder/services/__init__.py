"""Service layer for MuFinder.

Exports load their module on first use, so importing one submodule does not import
the others and the libraries they need.
"""

from typing import TYPE_CHECKING

from mufinder._lazy_exports import lazy_exports

if TYPE_CHECKING:
    from mufinder.services.cluster_runner import ClusterJobRunner
    from mufinder.services.local_runner import LocalJobRunner
    from mufinder.services.project_service import (
        ProjectDocument,
        ProjectService,
        PromotableHost,
        SiteHostMismatch,
        StructureHostMismatch,
    )
    from mufinder.services.runner_protocol import JobRunner

__all__ = [
    "ClusterJobRunner",
    "JobRunner",
    "LocalJobRunner",
    "ProjectDocument",
    "ProjectService",
    "PromotableHost",
    "SiteHostMismatch",
    "StructureHostMismatch",
]

_EXPORTS = {
    "ClusterJobRunner": "mufinder.services.cluster_runner",
    "LocalJobRunner": "mufinder.services.local_runner",
    "ProjectDocument": "mufinder.services.project_service",
    "ProjectService": "mufinder.services.project_service",
    "PromotableHost": "mufinder.services.project_service",
    "SiteHostMismatch": "mufinder.services.project_service",
    "StructureHostMismatch": "mufinder.services.project_service",
    "JobRunner": "mufinder.services.runner_protocol",
}

__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
