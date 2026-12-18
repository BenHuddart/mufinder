"""Bind a single sweep page to the controller for its kind of values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from mufinder.app.convergence_widget import CutoffConvergenceWidget
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.workflow_config_codecs import deserialize_convergence_config
from mufinder.app.workflow_controllers import (
    ConvergenceCutoffController,
    ConvergenceCutoffDeps,
    ConvergenceKpointController,
    ConvergenceKpointDeps,
    LazyView,
    WorkflowControllerContext,
)
from mufinder.services.job_results import max_stress_for_job


def cutoff_key(value: float) -> str:
    return f"{float(value):.12g}"


def grid_key(grid: tuple[int, int, int]) -> str:
    return f"{int(grid[0])}x{int(grid[1])}x{int(grid[2])}"


def create_sweep_controller(
    kind: Literal["cutoff", "kpoint"],
    view: CutoffConvergenceWidget | KPointConvergenceWidget | LazyView[Any],
    context: WorkflowControllerContext,
    **window: Callable[..., Any],
) -> ConvergenceCutoffController | ConvergenceKpointController:
    """Create a sweep controller for ``kind`` without forcing a lazy view to build."""

    deps = dict(
        deserialize_convergence_config=deserialize_convergence_config,
        max_stress_for_job=lambda job_id: max_stress_for_job(context.document(), job_id),
        **window,
    )
    if kind == "cutoff":
        return ConvergenceCutoffController(
            context, ConvergenceCutoffDeps(cutoff_key=cutoff_key, **deps), view
        )
    return ConvergenceKpointController(
        context, ConvergenceKpointDeps(grid_key=grid_key, **deps), view
    )


def bind_sweep_page(
    view: CutoffConvergenceWidget | KPointConvergenceWidget,
    context: WorkflowControllerContext,
    *,
    shutting_down: Callable[[], bool],
    **window: Callable[..., Any],
) -> ConvergenceCutoffController | ConvergenceKpointController:
    """Connect the widget, with window-owned actions supplied by its caller."""

    kind: Literal["cutoff", "kpoint"] = (
        "cutoff" if isinstance(view, CutoffConvergenceWidget) else "kpoint"
    )
    controller = create_sweep_controller(kind, view, context, **window)
    controller.connect_page(shutting_down=shutting_down)
    return controller
