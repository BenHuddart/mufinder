"""The Magnetic Fields page's calculations, ready to run off the GUI thread.

Each calculation is two steps, as in
:mod:`mufinder.services.polarisation_simulations`: a ``prepare_…`` function
reads what the calculation needs from the project (the relaxed structure of a
distortion correction) and copies it into a request, and a
``run_prepared_…`` function calculates the request without reading the
project, so it can run on a worker thread. When the user cancels, a field
calculation stops at its next stage through its ``should_cancel``; the
tensor and nuclear-relaxation workers finish on their own. Either way the
cancelled result is discarded.
``run_magnetic_field_calculation``, ``run_dipolar_tensor_calculation`` and
``run_nuclear_relaxation_calculation`` do both in one call.

:func:`run_prepared_magnetic_field_calculation` chooses the calculation the
page's ``Calculate dipolar field`` button runs: the finite field list of a
commensurate structure, or sampled field distributions otherwise. It returns the
results with the status line that describes them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
from uuid import UUID

import numpy as np

from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.magnetic_fields import (
    DipolarTensorResult,
    MagneticFieldDistributionResult,
    MagneticFieldError,
    MagneticFieldOptions,
    MagneticFieldResult,
    _resolve_orbit_images,
    calculate_commensurate_fields,
    calculate_dipolar_tensors_for_atoms,
    calculate_incommensurate_field_distributions,
    classify_magnetic_model,
)
from mufinder.science.magnetic_structure import MagneticStructureModel
from mufinder.science.nuclear_relaxation import (
    NuclearRelaxationError,
    NuclearRelaxationOptions,
    NuclearRelaxationResult,
    calculate_nuclear_relaxation,
    calculate_nuclear_relaxation_with_distortion,
)
from mufinder.services.magnetic_field_results import (
    UNRELAXED_ESTIMATE_SUFFIX,
    is_unrelaxed_site_source,
)
from mufinder.services.magnetic_field_sites import MagneticMuonSiteOption, distortion_structure
from mufinder.services.project_document import ProjectDocument

#: The kinds of field result a calculation returns.
COMMENSURATE_RESULTS = "commensurate"
DISTRIBUTION_RESULTS = "distribution"


class NonFiniteFieldError(MagneticFieldError):
    """Raised when a calculated field contains a NaN or an infinity."""


def non_finite_field_label(results: Sequence[object]) -> str | None:
    """Return the site label of the first result whose field is not finite, or ``None``.

    A result is a calculated field object or a saved payload: its total field
    and magnitude, or its sampled distribution fields, must all be finite.
    """

    for index, result in enumerate(results, start=1):
        if isinstance(result, Mapping):
            label = result.get("site_label")
            arrays = [result.get(key) for key in ("total_T", "magnitude_T", "fields_T")]
            factors = result.get("fields_T_factors")
            if isinstance(factors, Mapping):
                arrays += [factors.get("continuous_T"), factors.get("listed_T")]
            harmonics = result.get("fields_T_harmonics")
            if isinstance(harmonics, Mapping):
                arrays += [
                    harmonics.get("offset_T"),
                    harmonics.get("continuous_cos_T"),
                    harmonics.get("continuous_sin_T"),
                    harmonics.get("listed_cos_T"),
                    harmonics.get("listed_sin_T"),
                ]
            raw_members = result.get("members")
            if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
                for member in raw_members:
                    if isinstance(member, Mapping):
                        arrays += [
                            member.get("total_T"),
                            member.get("magnitude_T"),
                            member.get("mean_T"),
                            member.get("total_rms_T"),
                            member.get("fields_T"),
                        ]
                        m_factors = member.get("fields_T_factors")
                        if isinstance(m_factors, Mapping):
                            arrays += [m_factors.get("continuous_T"), m_factors.get("listed_T")]
                        m_harmonics = member.get("fields_T_harmonics")
                        if isinstance(m_harmonics, Mapping):
                            arrays += [
                                m_harmonics.get("offset_T"),
                                m_harmonics.get("continuous_cos_T"),
                                m_harmonics.get("continuous_sin_T"),
                                m_harmonics.get("listed_cos_T"),
                                m_harmonics.get("listed_sin_T"),
                            ]
        else:
            label = getattr(result, "site_label", None)
            arrays = [getattr(result, key, None) for key in ("total", "magnitude", "fields_T")]
            for member in getattr(result, "members", ()) or ():
                arrays += [
                    getattr(member, key, None)
                    for key in ("total", "magnitude", "total_rms_T", "fields_T")
                ]
                m_factors = getattr(member, "fields_T_factors", None)
                if m_factors is not None:
                    arrays += [m_factors[0], m_factors[1]]
                m_harmonics = getattr(member, "fields_T_harmonics", None)
                if m_harmonics is not None:
                    arrays += [
                        m_harmonics.offset_T,
                        m_harmonics.continuous_cos_T,
                        m_harmonics.continuous_sin_T,
                        m_harmonics.listed_cos_T,
                        m_harmonics.listed_sin_T,
                    ]
        for values in arrays:
            if values is None:
                continue
            try:
                finite = bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
            except (TypeError, ValueError):
                continue
            if not finite:
                return str(label or f"site {index}")
    return None


def _raise_for_non_finite_fields(results: Sequence[object]) -> None:
    """Refuse calculated fields that contain a NaN or an infinity, naming the site."""

    label = non_finite_field_label(results)
    if label is not None:
        raise NonFiniteFieldError(
            f"the field at {label} is not a finite number (NaN or infinity), so it is not shown"
        )


def equivalent_site_count(
    host: Structure, site: MagneticMuonSiteOption, options: MagneticFieldOptions
) -> int | None:
    """How many positions a calculation at ``site`` covers, or ``None`` when symmetry fails."""

    if not options.find_equivalent_sites:
        return 1
    try:
        return len(_resolve_orbit_images(host, site.fractional_position, options))
    except MagneticFieldError:
        return None


def site_count_text(count: int | None) -> str:
    """``4 muon sites`` for a known count; ``the muon site`` when it is unknown."""

    return "the muon site" if count is None else plural(count, "muon site")


def cancelled_status(*, keeps_results: bool) -> str:
    """The status line after the user cancels a calculation; the results shown stay."""

    return (
        "Calculation cancelled; the earlier results are kept"
        if keeps_results
        else "Calculation cancelled"
    )


@dataclass(frozen=True)
class MagneticFieldCalculationRequest:
    """Everything one field calculation needs, copied out of the project."""

    host: Structure
    model: MagneticStructureModel
    site: MagneticMuonSiteOption
    options: MagneticFieldOptions
    distorted_structure: Structure | None
    site_count: int | None
    input_fingerprint: str | None = None
    site_source: str | None = None
    uses_image_plate: bool | None = None
    source_job_id: UUID | None = None


@dataclass(frozen=True)
class MagneticFieldCalculation:
    """A field calculation's results, their kind and the status line that describes them."""

    kind: str
    results: tuple[MagneticFieldResult, ...] | tuple[MagneticFieldDistributionResult, ...]
    status: str


def prepare_magnetic_field_calculation(
    document: ProjectDocument | None,
    host: Structure,
    model: MagneticStructureModel,
    site: MagneticMuonSiteOption,
    options: MagneticFieldOptions,
) -> MagneticFieldCalculationRequest:
    """Copy what calculating the fields at ``site`` needs out of ``document``.

    Raises :class:`MagneticFieldError` when the site asks for a distortion
    correction whose relaxed structure is no longer in the project.
    """

    distorted = None
    if site.include_distortion:
        distorted = distortion_structure(document, site)
        if distorted is None:
            raise MagneticFieldError(
                "the relaxed structure for the muon-induced distortion correction is no longer available"
            )
    return MagneticFieldCalculationRequest(
        host=copy.deepcopy(host),
        model=copy.deepcopy(model),
        site=site,
        options=options,
        distorted_structure=copy.deepcopy(distorted),
        site_count=equivalent_site_count(host, site, options),
    )


def run_prepared_magnetic_field_calculation(
    request: MagneticFieldCalculationRequest,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> MagneticFieldCalculation:
    """Calculate the fields of ``request``; reads no project.

    Raises :class:`NonFiniteFieldError` for a field that is not a finite
    number, and lets the backend's own errors through. ``should_cancel`` is
    asked between the calculation's stages; when it returns ``True`` the
    calculation stops with :class:`MagneticFieldCancelled`.
    """

    host = request.host
    model = request.model
    site = request.site
    options = request.options
    positions = [site.fractional_position]
    distorted_structures = [request.distorted_structure]
    corrected = " with muon-induced distortion corrections" if site.include_distortion else ""
    suffix = UNRELAXED_ESTIMATE_SUFFIX if is_unrelaxed_site_source(site.source) else ""
    if (
        classify_magnetic_model(
            host,
            model,
            tolerance=options.commensurate_tolerance,
            max_period=options.commensurate_max_period,
        )
        == "commensurate"
    ):
        results = calculate_commensurate_fields(
            host,
            model,
            positions,
            options=options,
            distorted_structures=distorted_structures,
            should_cancel=should_cancel,
        )
        _raise_for_non_finite_fields(results)
        total_sites = sum(max(1, int(getattr(item, "multiplicity", 1))) for item in results)
        if total_sites > len(results):
            summary = (
                f"Results: calculated {plural(len(results), 'unique commensurate field value')} "
                f"across {plural(total_sites, 'equivalent site')}{corrected}."
            )
        else:
            summary = f"Results: calculated {plural(len(results), 'commensurate field value')}{corrected}."
        return MagneticFieldCalculation(
            COMMENSURATE_RESULTS,
            results,
            summary + suffix,
        )
    distributions = calculate_incommensurate_field_distributions(
        host,
        model,
        positions,
        options=options,
        distorted_structures=distorted_structures,
        should_cancel=should_cancel,
    )
    _raise_for_non_finite_fields(distributions)
    total_dist_sites = sum(max(1, int(getattr(item, "multiplicity", 1))) for item in distributions)
    if total_dist_sites > len(distributions):
        status = (
            f"Results: sampled {plural(len(distributions), 'unique incommensurate field distribution')} "
            f"across {plural(total_dist_sites, 'equivalent site')}{corrected}"
        )
    else:
        status = f"Results: sampled {plural(len(distributions), 'incommensurate field distribution')}{corrected}"
    flagged = sum(
        1
        for result in distributions
        for check in getattr(result, "convergence", ())
        if not check.converged
    )
    if flagged:
        status += f"; {plural(flagged, 'convergence check needs', 'convergence checks need')} attention, select a row for details"
    status += "."
    return MagneticFieldCalculation(DISTRIBUTION_RESULTS, distributions, status + suffix)


def run_magnetic_field_calculation(
    document: ProjectDocument | None,
    host: Structure,
    model: MagneticStructureModel,
    site: MagneticMuonSiteOption,
    options: MagneticFieldOptions,
) -> MagneticFieldCalculation:
    """Calculate the fields at ``site`` in one call, on the calling thread."""

    return run_prepared_magnetic_field_calculation(
        prepare_magnetic_field_calculation(document, host, model, site, options)
    )


@dataclass(frozen=True)
class DipolarTensorRequest:
    """Everything one dipolar-tensor calculation needs, copied from the page."""

    host: Structure
    site: MagneticMuonSiteOption
    magnetic_ion_indices: tuple[int, ...]
    options: MagneticFieldOptions
    site_count: int | None


def prepare_dipolar_tensor_calculation(
    host: Structure,
    site: MagneticMuonSiteOption,
    *,
    magnetic_ion_indices: Sequence[int],
    include_equivalent_sites: bool,
) -> DipolarTensorRequest:
    """Copy what the dipolar tensors of the chosen ions at ``site`` need."""

    options = MagneticFieldOptions(
        find_equivalent_sites=bool(include_equivalent_sites),
        include_lorentz=False,
    )
    return DipolarTensorRequest(
        host=copy.deepcopy(host),
        site=site,
        magnetic_ion_indices=tuple(int(index) for index in magnetic_ion_indices),
        options=options,
        site_count=equivalent_site_count(host, site, options),
    )


def run_prepared_dipolar_tensor_calculation(
    request: DipolarTensorRequest,
) -> tuple[DipolarTensorResult, ...]:
    """Calculate the dipolar tensors of ``request``; reads no project."""

    return tuple(
        calculate_dipolar_tensors_for_atoms(
            request.host,
            [request.site.fractional_position],
            magnetic_ion_indices=list(request.magnetic_ion_indices),
            options=request.options,
        )
    )


def run_dipolar_tensor_calculation(
    host: Structure,
    site: MagneticMuonSiteOption,
    *,
    magnetic_ion_indices: Sequence[int],
    include_equivalent_sites: bool,
) -> tuple[DipolarTensorResult, ...]:
    """The dipolar tensors at ``site`` and, optionally, its equivalents, in one call."""

    return run_prepared_dipolar_tensor_calculation(
        prepare_dipolar_tensor_calculation(
            host,
            site,
            magnetic_ion_indices=magnetic_ion_indices,
            include_equivalent_sites=include_equivalent_sites,
        )
    )


@dataclass(frozen=True)
class NuclearRelaxationRequest:
    """Everything one nuclear-relaxation calculation needs, copied out of the project."""

    host: Structure
    site: MagneticMuonSiteOption
    options: NuclearRelaxationOptions
    distorted_structure: Structure | None


def prepare_nuclear_relaxation_calculation(
    document: ProjectDocument | None,
    host: Structure,
    site: MagneticMuonSiteOption,
    options: NuclearRelaxationOptions,
) -> NuclearRelaxationRequest:
    """Copy what the nuclear relaxation at ``site`` needs out of ``document``.

    Raises :class:`NuclearRelaxationError` when a distortion correction is
    asked for and the site has no relaxed structure in the project.
    """

    distorted = None
    if options.use_distortion_correction:
        if document is None or site.distortion_structure_id is None:
            raise NuclearRelaxationError("selected muon site has no distortion structure")
        distorted = distortion_structure(document, site)
        if distorted is None:
            raise NuclearRelaxationError("selected distortion structure is no longer available")
    return NuclearRelaxationRequest(
        host=copy.deepcopy(host),
        site=site,
        options=options,
        distorted_structure=copy.deepcopy(distorted),
    )


def run_prepared_nuclear_relaxation_calculation(
    request: NuclearRelaxationRequest,
) -> NuclearRelaxationResult:
    """Calculate the nuclear relaxation of ``request``; reads no project."""

    site = request.site
    if request.distorted_structure is not None:
        return calculate_nuclear_relaxation_with_distortion(
            request.host,
            request.distorted_structure,
            site.fractional_position,
            site_label=site.label,
            options=request.options,
        )
    return calculate_nuclear_relaxation(
        request.host,
        site.fractional_position,
        site_label=site.label,
        options=request.options,
    )


def run_nuclear_relaxation_calculation(
    document: ProjectDocument | None,
    host: Structure,
    site: MagneticMuonSiteOption,
    options: NuclearRelaxationOptions,
) -> NuclearRelaxationResult:
    """Calculate the nuclear relaxation at ``site`` in one call, on the calling thread."""

    return run_prepared_nuclear_relaxation_calculation(
        prepare_nuclear_relaxation_calculation(document, host, site, options)
    )
