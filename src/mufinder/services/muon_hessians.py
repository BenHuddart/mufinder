"""What Quantum Corrections holds for one site's muon Hessian, for a page that only reads it.

Quantum Corrections owns every site's phonon (Hessian) job, bound under the
site's source key. :func:`muon_hessian_line` answers, for one source key, where
that Hessian stands with its owner, using the binding Quantum Corrections
itself uses: the newest definition that binds a job for the key decides, so a
failed or running rerun is never hidden behind an earlier completed result
(:func:`~mufinder.services.source_candidates.find_phonon_job_for_source_key`,
which also reads the ``job_ids_by_label`` alias of older definitions). A legacy
singlepoint still running for the row counts as its active job, as the owner's
row does.

A completed result is ``stale`` when
:func:`~mufinder.services.source_candidates.phonon_result_source_state` cannot
tie it to the site's current geometry (an earlier relaxation or geometry, or a
project that does not record which), the owner's own rule for leaving a ZPE out
of its ranking. The scope (muon only or full cell) and geometry belong to the
run: a result in another scope than the one asked for is ``different_scope``.

:func:`recorded_relaxation_muon_force` reads the pre-constraint muon force a
relaxation recorded, which the Hessian verdict combines with the modes.

Only reads; no Qt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Literal
from uuid import UUID

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import Result
from mufinder.domain.workflows import (
    QUANTUM_SINGLEPOINT_CALC_TYPE,
    QUANTUM_SINGLEPOINT_JOB_MAPPING,
)
from mufinder.services.job_monitoring import (
    OwnerDisposition,
    job_status_word,
    owner_disposition_for_job,
)
from mufinder.services.job_results import parse_numeric
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    job_for_mapping_key,
)
from mufinder.services.quantum_results import (
    DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A,
    HessianSaddleVerdict,
    PhononScopeName,
    phonon_scope_from_result_data,
)
from mufinder.services.source_candidates import (
    PhononSourceCandidate,
    PhononZpeSource,
    QuantumSourceCandidate,
    TransitionStateHessianAssessment,
    evaluate_transition_state_hessian,
    find_phonon_job_for_source_key,
    muon_relaxation_rows_by_job,
    newest_phonon_results,
    phonon_source_candidate_by_key,
    phonon_source_is_transition_state,
    phonon_job_for_row,
    relaxed_site_row_keys,
)
from mufinder.workflow.quantum import QUANTUM_PHONON_SET_CALC_TYPE

#: Why there is no Hessian line for a site without a geometry to run one on.
NO_GEOMETRY_REASON = "This site has no geometry to run a Hessian on."
#: Why an endpoint's Hessian is not read as an endpoint's once the site is a transition state.
RECLASSIFIED_AS_TRANSITION_STATE_REASON = "Reclassified as a transition state."
#: Why a saddle's Hessian is not read as a saddle's once the site is a stopping site.
RECLASSIFIED_AS_STOPPING_SITE_REASON = "Reclassified as a stopping site."

HessianRole = Literal["saddle", "endpoint"]


def recorded_relaxation_muon_force(
    document: ProjectDocument,
    candidate: PhononSourceCandidate | None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]],
) -> tuple[float | None, float, Literal["", "symmetry", "fixed"]]:
    """Return ``(recorded pre-constraint |F_μ|, force tolerance, muon constraint)``.

    The force and tolerance are the ones ``candidate``'s relaxation recorded; a
    relaxation that held the muon by symmetry or fixed it records no force and
    names that constraint. An unrelaxed source has neither.
    """

    if not isinstance(candidate, QuantumSourceCandidate):
        return None, DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A, ""
    result = (
        document.results.get(candidate.run.result_id)
        if candidate.run.result_id is not None
        else None
    )
    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    raw_tol = parse_numeric(data.get("geom_force_tol_eV_per_A"))
    tol = (
        float(raw_tol)
        if raw_tol is not None and math.isfinite(raw_tol) and raw_tol > 0.0
        else DEFAULT_STATIONARY_FORCE_TOL_EV_PER_A
    )
    force = parse_numeric(data.get("unconstrained_muon_force_eV_per_A"))
    if force is not None and math.isfinite(force):
        return float(force), float(tol), ""
    row_entry = relax_rows_by_job.get(candidate.job.id, {})
    mode = str(row_entry.get("muon_constraint") or "").strip().lower()
    if mode == "symmetry":
        return None, float(tol), "symmetry"
    if mode == "fixed":
        return None, float(tol), "fixed"
    return None, float(tol), ""


def relaxation_held_muon_by_symmetry(
    document: ProjectDocument, candidate: PhononSourceCandidate | None
) -> bool:
    """Whether ``candidate``'s finished relaxation held the muon on a symmetry element.

    Read from that run's own result, which records the constraint the run was
    written with (``muon_constraint`` and ``workflow_owns_ionic_constraints``),
    never from the row's current settings or the hop's symmetry now. The run must
    have completed and converged (``convergence_achieved``, or the result's
    ``geom_converged``). On such an element the muon force across it is zero by
    symmetry if the host kept that symmetry, which is assumed and not checked,
    and the relaxation converged the rest, so the geometry counts as
    force-checked though no unconstrained force was recorded. A muon fixed at a
    position, an unrelaxed source, or a run whose constraint is not recorded is
    not held by symmetry.
    """

    if not isinstance(candidate, QuantumSourceCandidate):
        return False
    run = candidate.run
    if run.status != JobStatus.COMPLETED or run.result_id is None:
        return False
    result = document.results.get(run.result_id)
    data = result.data if result is not None and isinstance(result.data, Mapping) else {}
    converged = run.convergence_achieved is True or data.get("geom_converged") is True
    return (
        converged
        and data.get("workflow_owns_ionic_constraints") is True
        and str(data.get("muon_constraint") or "").strip().lower() == "symmetry"
    )


@dataclass(frozen=True, slots=True)
class MuonHessianLine:
    """Where one site's muon Hessian stands with Quantum Corrections.

    ``disposition`` is one of :class:`~mufinder.services.job_monitoring.OwnerDisposition`.
    ``job_id`` and ``status`` are the owner's job and its status word;
    ``result_id``, ``scope`` (``"muon_only"`` or ``"full_cell"``),
    ``assessment`` (the verdict and whether the result confirms the current
    geometry) and ``zpe_eV`` describe a completed result, ``usable`` or not.
    ``reason`` says why an ``ineligible`` line cannot run.
    ``muon_held_by_symmetry`` is whether the geometry a current result read is a
    finished relaxation that held the muon on a symmetry element
    (:func:`relaxation_held_muon_by_symmetry`); always false for a stale result.
    """

    source_key: str
    disposition: OwnerDisposition
    job_id: UUID | None = None
    job_state: JobStatus | None = None
    status: str = ""
    result_id: UUID | None = None
    scope: PhononScopeName | None = None
    assessment: TransitionStateHessianAssessment | None = None
    zpe_eV: float | None = None
    phonon_file_recorded: bool = False
    reason: str = ""
    muon_held_by_symmetry: bool = False

    @property
    def verdict(self) -> HessianSaddleVerdict | None:
        return self.assessment.verdict if self.assessment is not None else None

    @property
    def source_state(self) -> PhononZpeSource | None:
        """Whether the result confirms the site's current geometry (``CURRENT``) or not."""

        return self.assessment.source_state if self.assessment is not None else None

    @property
    def has_result(self) -> bool:
        return self.result_id is not None


def _active_legacy_singlepoint(document: ProjectDocument, source_key: str):
    definition = active_definition(
        document, WorkflowStage.QUANTUM_CORRECTIONS, calc_type=QUANTUM_PHONON_SET_CALC_TYPE
    )
    job = job_for_mapping_key(
        document,
        definition,
        source_key,
        mapping_name=QUANTUM_SINGLEPOINT_JOB_MAPPING,
        calc_type=QUANTUM_SINGLEPOINT_CALC_TYPE,
    )
    return job if job is not None and job.status == JobStatus.ACTIVE else None


def _listed_in_quantum_corrections(document: ProjectDocument, source_key: str) -> bool:
    definition = active_definition(
        document, WorkflowStage.QUANTUM_CORRECTIONS, calc_type=QUANTUM_PHONON_SET_CALC_TYPE
    )
    return source_key in relaxed_site_row_keys(document, definition)


def muon_hessian_line(
    document: ProjectDocument,
    source_key: str,
    *,
    role: HessianRole,
    requested_scope: PhononScopeName | None = None,
    newest_phonons: Mapping[UUID, Result] | None = None,
    relax_rows_by_job: Mapping[UUID, Mapping[str, object]] | None = None,
    candidates: Mapping[str, PhononSourceCandidate] | None = None,
) -> MuonHessianLine:
    """Return where the muon Hessian of the site under ``source_key`` stands.

    ``role`` says what the reader takes the site for: a ``saddle`` (a saved
    transition state, relaxed or not) or an ``endpoint`` (a relaxed stopping
    site). A site no longer of that kind is ``ineligible``. A source with no
    phonon job is ``staged`` while Quantum Corrections lists it as a row
    (``relaxed_site_row_keys``) and ``missing`` otherwise. A completed result is ``stale`` unless it confirms the site's
    current geometry, then ``different_scope`` when ``requested_scope`` is
    given and the result's scope differs, else ``usable``. A site with no
    geometry left is ``ineligible`` unless the owner still binds a job for it,
    whose result then cannot confirm a geometry and reads ``stale``. ``newest_phonons``,
    ``relax_rows_by_job`` and ``candidates`` (every phonon source by key,
    unrelaxed transition states included) default to the document's; a caller
    reading many sites passes them once. Only reads.
    """

    key = str(source_key or "").strip()
    if not key:
        candidate = None
    elif candidates is not None:
        candidate = candidates.get(key)
    else:
        candidate = phonon_source_candidate_by_key(
            document, key, include_unrelaxed_transition_states=True
        )
    if candidate is not None:
        is_transition_state = phonon_source_is_transition_state(candidate)
        if role == "endpoint" and is_transition_state:
            return MuonHessianLine(
                key, OwnerDisposition.INELIGIBLE, reason=RECLASSIFIED_AS_TRANSITION_STATE_REASON
            )
        if role == "saddle" and not is_transition_state:
            return MuonHessianLine(
                key, OwnerDisposition.INELIGIBLE, reason=RECLASSIFIED_AS_STOPPING_SITE_REASON
            )

    # The page's active row shows a running legacy singlepoint when it binds no
    # phonon job, ahead of any earlier definition's result.
    active = active_definition(
        document, WorkflowStage.QUANTUM_CORRECTIONS, calc_type=QUANTUM_PHONON_SET_CALC_TYPE
    )
    if key and phonon_job_for_row(document, active, key) is None:
        legacy = _active_legacy_singlepoint(document, key)
        if legacy is not None:
            return MuonHessianLine(
                key,
                OwnerDisposition.ACTIVE,
                job_id=legacy.id,
                job_state=legacy.status,
                status=job_status_word(legacy),
            )

    if newest_phonons is None:
        newest_phonons = newest_phonon_results(document)
    definition, job, result = (
        find_phonon_job_for_source_key(document, key, completed_results=newest_phonons)
        if key
        else (None, None, None)
    )
    if job is None and candidate is None:
        return MuonHessianLine(key, OwnerDisposition.INELIGIBLE, reason=NO_GEOMETRY_REASON)
    if job is None:
        listed = _listed_in_quantum_corrections(document, key)
        return MuonHessianLine(key, OwnerDisposition.STAGED if listed else OwnerDisposition.MISSING)

    disposition = owner_disposition_for_job(job)
    base = {
        "job_id": job.id,
        "job_state": job.status,
        "status": job_status_word(job),
    }
    if disposition is not OwnerDisposition.USABLE:
        return MuonHessianLine(key, disposition, **base)  # type: ignore[arg-type]
    if result is None or not isinstance(result.data, Mapping):
        # Completed with nothing to read: as good as a run that did not finish.
        return MuonHessianLine(key, OwnerDisposition.ENDED, **base)  # type: ignore[arg-type]

    if relax_rows_by_job is None:
        relax_rows_by_job = muon_relaxation_rows_by_job(document)
    force, tol, _constraint = recorded_relaxation_muon_force(document, candidate, relax_rows_by_job)
    assessment = evaluate_transition_state_hessian(
        candidate,
        definition,
        job,
        result,
        relaxation_force_eV_per_A=force,
        relaxation_force_tol_eV_per_A=tol,
    )
    scope = phonon_scope_from_result_data(result.data)
    raw_zpe = parse_numeric(result.data.get("muon_zpe_total_eV"))
    zpe = float(raw_zpe) if raw_zpe is not None and math.isfinite(raw_zpe) else None
    if assessment.source_state is not PhononZpeSource.CURRENT:
        disposition = OwnerDisposition.STALE
    elif requested_scope is not None and scope != requested_scope:
        disposition = OwnerDisposition.DIFFERENT_SCOPE
    return MuonHessianLine(
        key,
        disposition,
        result_id=result.id,
        scope=scope,
        assessment=assessment,
        zpe_eV=zpe,
        phonon_file_recorded=bool(result.data.get("phonon_file")),
        # The constraint is the current relaxation's: it says nothing of an earlier geometry.
        muon_held_by_symmetry=(
            assessment.source_state is PhononZpeSource.CURRENT
            and relaxation_held_muon_by_symmetry(document, candidate)
        ),
        **base,  # type: ignore[arg-type]
    )


HessianSubmissionOutcome = Literal["submitted", "refused", "skipped"]


@dataclass(frozen=True, slots=True)
class MuonHessianSubmission:
    """What became of one source's muon Hessian in a batch submitted to Quantum Corrections.

    ``outcome`` is ``submitted`` (a job was created and went ahead),
    ``skipped`` (the source was left out before or at acceptance, because it
    was no longer missing, was reclassified, or its pre-screen was not
    confirmed) or ``refused`` (the submission was cancelled or Quantum
    Corrections did not let it go ahead). ``reason`` says why in a few words
    for the last two.
    """

    source_key: str
    outcome: HessianSubmissionOutcome
    reason: str = ""


__all__ = [
    "NO_GEOMETRY_REASON",
    "RECLASSIFIED_AS_STOPPING_SITE_REASON",
    "RECLASSIFIED_AS_TRANSITION_STATE_REASON",
    "HessianRole",
    "HessianSubmissionOutcome",
    "MuonHessianLine",
    "MuonHessianSubmission",
    "muon_hessian_line",
    "recorded_relaxation_muon_force",
]
