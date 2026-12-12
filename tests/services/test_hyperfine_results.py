"""Tests for the hyperfine results service: the payload and the Magnetic Fields hand-off."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mufinder.castep_io.magres import hyperfine_tensor_for_species, parse_magres_hyperfine
from mufinder.domain.models import CalculationRun, Job, Result, StoppingSite, Structure
from mufinder.science.hyperfine import HyperfineError, per_bohr3_to_per_angstrom3
from mufinder.services.hyperfine_results import (
    HyperfineValueTexts,
    hyperfine_value_texts,
    HANDOFF_COUPLING_UNIT,
    HandoffTarget,
    NO_MULLIKEN_SPINS_WARNING,
    apply_magnetic_field_handoff,
    contact_shell_inputs,
    handoff_unavailable_reason,
    hyperfine_prefill_candidates_for_row,
    hyperfine_result_payload,
    mulliken_spins_in_structure_order,
    plan_magnetic_field_handoff,
)
from mufinder.services.magnetic_field_rows import add_row_from_stopping_site
from mufinder.services.project_service import ProjectService
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "hyperfine"

_EDGE = 5.0


def _structure(species=("Fe", "H:mu", "Fe")) -> Structure:
    positions = {"Fe": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], "H:mu": [[0.25, 0.25, 0.25]]}
    taken = {"Fe": 0, "H:mu": 0}
    fractional = []
    for name in species:
        fractional.append(positions[name][taken[name]])
        taken[name] += 1
    return Structure(
        lattice_vectors=[[_EDGE, 0.0, 0.0], [0.0, _EDGE, 0.0], [0.0, 0.0, _EDGE]],
        species=list(species),
        fractional_positions=fractional,
    )


def _mulliken_castep(path: Path, rows: list[tuple[str, int, float]]) -> Path:
    body = "\n".join(
        f"  {species:<8} {ion:4d}   up:   1.0  1.0  1.0  0.0  3.0  0.00  {spin:.2f}\n"
        "                      dn:   1.0  1.0  1.0  0.0  3.0"
        for species, ion, spin in rows
    )
    path.write_text(
        "     Atomic Populations (Mulliken)\n     -----------------------------\n"
        "Species   Ion Spin  s  p  d  f  Total  Charge  Spin\n"
        "==========================================================\n"
        f"{body}\n"
        "==========================================================\n",
        encoding="utf-8",
    )
    return path


def test_mulliken_spins_are_put_back_in_structure_order(tmp_path: Path) -> None:
    # CASTEP groups the populations by species in first-appearance order.
    structure = _structure(("Fe", "H:mu", "Fe"))
    castep = _mulliken_castep(
        tmp_path / "relax.castep", [("Fe", 1, 2.2), ("Fe", 2, 2.1), ("H:mu", 1, -0.02)]
    )

    assert mulliken_spins_in_structure_order(structure, castep) == (2.2, -0.02, 2.1)
    assert mulliken_spins_in_structure_order(structure, tmp_path / "missing.castep") is None
    short = _mulliken_castep(tmp_path / "short.castep", [("Fe", 1, 2.2)])
    assert mulliken_spins_in_structure_order(structure, short) is None


def test_contact_shell_inputs_separate_the_muon_from_the_host() -> None:
    shell = contact_shell_inputs(_structure(), (2.2, -0.02, 2.1))

    assert shell is not None
    assert shell["muon_cartesian_ang"] == pytest.approx([1.25, 1.25, 1.25])
    assert shell["host_moments_muB"] == [2.2, 2.1]
    assert shell["host_cartesian_ang"][1] == pytest.approx([0.5, 0.0, 0.0])
    assert contact_shell_inputs(_structure(), None) is None
    assert contact_shell_inputs(_structure(("Fe", "Fe")), (1.0, 1.0)) is None


def _result(shell: dict | None, *, site_job: str, structure_id: str) -> Result:
    tensor = hyperfine_tensor_for_species(
        parse_magres_hyperfine(FIXTURES / "fe_tetrahedral_muon.magres"), "H:mu"
    )
    payload = hyperfine_result_payload(
        tensor,
        shell=shell,
        source={
            "source_site_id": str(uuid4()),
            "source_relaxation_job_id": site_job,
            "relaxed_structure_id": structure_id,
            "charge_state": "positive_muon",
        },
    )
    return Result(result_type=HYPERFINE_CALC_TYPE, data=payload)


def _document(tmp_path: Path):
    return ProjectService().create_project(tmp_path / "h.mufinder", "H")


def _add_stopping_site_row(
    document,
    *,
    label: str,
    job_id: UUID | None = None,
    structure_id: UUID | None = None,
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
    contact_coupling: float = 0.0,
    contact_coupling_unit: str = "angstrom^-3",
):
    from mufinder.domain.models import (
        STOPPING_SITE_CLUSTER_ORIGIN,
        CalculationRun,
        Job,
        StoppingSite,
    )
    from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

    if document.project.host_structure_id is None:
        host = Structure(
            id=uuid4(),
            lattice_vectors=[[_EDGE, 0.0, 0.0], [0.0, _EDGE, 0.0], [0.0, 0.0, _EDGE]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id
    if structure_id is not None and job_id is None:
        job_id = uuid4()
        relaxed = _structure()
        relaxed.id = structure_id
        document.structures[relaxed.id] = relaxed
        res = Result(derived_structure_ids=[relaxed.id])
        document.results[res.id] = res
        job = Job(id=job_id)
        document.jobs[job.id] = job
        run = CalculationRun(job_id=job.id, result_id=res.id)
        document.runs[run.id] = run
    site = StoppingSite(
        name=label,
        host_structure_id=document.project.host_structure_id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=job_id,
        fractional_position=[0.25, 0.25, 0.25],
    )
    document.stopping_sites[site.id] = site
    return add_row_from_stopping_site(
        document,
        site.id,
        label=label,
        contact_nnn=contact_nnn,
        contact_rcont=contact_rcont,
        contact_coupling=contact_coupling,
        contact_coupling_unit=contact_coupling_unit,
    )


def test_handoff_fills_every_row_showing_the_site_with_its_own_shell(tmp_path: Path) -> None:
    document = _document(tmp_path)
    relaxation_job, relaxed_structure = uuid4(), uuid4()
    shell = contact_shell_inputs(_structure(), (2.2, -0.02, 2.0))
    result = _result(shell, site_job=str(relaxation_job), structure_id=str(relaxed_structure))
    row_a = _add_stopping_site_row(document, label="Row A", job_id=relaxation_job, contact_nnn=1)
    row_b = _add_stopping_site_row(
        document,
        label="Row B",
        structure_id=relaxed_structure,
        contact_nnn=2,
        contact_coupling=-0.5,
        contact_coupling_unit="T_per_muB",
    )
    other_row = _add_stopping_site_row(document, label="Other site")

    targets = plan_magnetic_field_handoff(document, result)

    assert [target.title for target in targets] == ["Row A", "Row B"]
    assert [target.row_id for target in targets] == [row_a.id, row_b.id]
    rho = per_bohr3_to_per_angstrom3(result.data["spin_density_bohr3"])
    # nnn=1 takes the nearer Fe (0.5 Å along x is 1.92 Å away, moment 2.0).
    assert targets[0].coupling == pytest.approx(rho / 2.0)
    assert not targets[0].overwrites
    assert targets[1].overwrites
    assert targets[1].existing_display == "-0.5 T/μB"
    assert apply_magnetic_field_handoff(document, targets) == 2
    assert row_a.contact_coupling_unit == HANDOFF_COUPLING_UNIT
    assert row_a.contact_coupling == pytest.approx(rho / 2.0, rel=1e-5)
    assert other_row.contact_coupling == 0.0


@pytest.mark.parametrize(
    ("existing_text", "existing_unit", "overwrites"),
    [
        pytest.param("", "angstrom^-3", False, id="empty"),
        pytest.param("0.0", "angstrom^-3", False, id="widget-default-zero"),
        pytest.param("0", "T_per_muB", False, id="zero-in-another-unit"),
        pytest.param("-0.5", "T_per_muB", True, id="different-value"),
        pytest.param("not a number", "angstrom^-3", True, id="unreadable"),
    ],
)
def test_handoff_confirms_only_replacing_a_nonzero_coupling(
    existing_text: str, existing_unit: str, overwrites: bool
) -> None:
    target = HandoffTarget(
        title="Row A",
        row_id=uuid4(),
        existing_text=existing_text,
        existing_unit=existing_unit,
        coupling=-0.02,
    )

    assert target.overwrites is overwrites


def test_handoff_without_a_matching_row_changes_nothing(tmp_path: Path) -> None:
    document = _document(tmp_path)
    result = _result(
        contact_shell_inputs(_structure(), (2.2, 0.0, 2.0)),
        site_job=str(uuid4()),
        structure_id=str(uuid4()),
    )
    other = _add_stopping_site_row(document, label="Other site")

    assert plan_magnetic_field_handoff(document, result) == []
    assert apply_magnetic_field_handoff(document, []) == 0
    assert other.contact_coupling == 0.0


def test_handoff_skips_a_row_whose_shell_fails(tmp_path: Path) -> None:
    document = _document(tmp_path)
    relaxation_job = uuid4()
    result = _result(
        contact_shell_inputs(_structure(), (2.2, 0.0, 2.0)),
        site_job=str(relaxation_job),
        structure_id=str(uuid4()),
    )
    # A 0.5 Å contact radius reaches no magnetic ion.
    _add_stopping_site_row(document, label="Row A", job_id=relaxation_job, contact_rcont=0.5)

    (target,) = plan_magnetic_field_handoff(document, result)

    assert target.coupling is None and target.error
    assert apply_magnetic_field_handoff(document, [target]) == 0


def test_a_result_without_mulliken_spins_cannot_be_handed_over(tmp_path: Path) -> None:
    result = _result(None, site_job=str(uuid4()), structure_id=str(uuid4()))

    assert handoff_unavailable_reason(result) == NO_MULLIKEN_SPINS_WARNING
    with pytest.raises(HyperfineError, match="no Mulliken spins"):
        plan_magnetic_field_handoff(_document(tmp_path), result)


def test_handoff_marks_completed_row_edited_when_coupling_changes(
    tmp_path: Path,
) -> None:
    from mufinder.domain.models import Result as StoredResult
    from mufinder.services.magnetic_field_results import (
        MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE,
        MAGNETIC_FIELD_RESULT_TYPE,
        magnetic_field_result,
    )
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowStatus,
        magnetic_field_row_owner,
        magnetic_field_row_status,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure

    document = _document(tmp_path)
    relaxation_job = uuid4()
    result = _result(
        contact_shell_inputs(_structure(), (2.2, -0.02, 2.0)),
        site_job=str(relaxation_job),
        structure_id=str(uuid4()),
    )
    from mufinder.science.magnetic_structure import MagneticStructureModel
    from tests.support.magnetic_fields import z_moment_component

    row = _add_stopping_site_row(document, label="Row A", job_id=relaxation_job, contact_nnn=1)
    saved_mag = create_magnetic_structure(
        document,
        name="FM",
        model=MagneticStructureModel(components=(z_moment_component("c1", "Fe1", 0),)).to_json(),
    )
    row.magnetic_structure_id = saved_mag.id
    store_row_field_result(
        document,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Row A", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.1}],
    )
    owner = magnetic_field_row_owner(row.id)
    tensor = StoredResult(result_type=MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE, data={"owner": owner})
    document.results[tensor.id] = tensor
    assert magnetic_field_row_status(document, row) == MagneticFieldRowStatus.COMPLETED

    targets = plan_magnetic_field_handoff(document, result)
    apply_magnetic_field_handoff(document, targets)

    # Updating the coupling marks the completed row EDITED while preserving results for comparison.
    assert magnetic_field_row_status(document, row) == MagneticFieldRowStatus.EDITED
    assert magnetic_field_result(document, owner, MAGNETIC_FIELD_RESULT_TYPE) is not None
    assert magnetic_field_result(document, owner, MAGNETIC_DIPOLAR_TENSOR_RESULT_TYPE) is not None

    # After recalculation, handing the same coupling over again leaves the row COMPLETED.
    store_row_field_result(
        document,
        row.id,
        kind="commensurate",
        results=[{"site_label": "Row A", "muon_position": [0.25, 0.25, 0.25], "magnitude_T": 0.2}],
    )
    assert magnetic_field_row_status(document, row) == MagneticFieldRowStatus.COMPLETED
    apply_magnetic_field_handoff(document, plan_magnetic_field_handoff(document, result))
    assert magnetic_field_row_status(document, row) == MagneticFieldRowStatus.COMPLETED


def test_handoff_warns_when_the_row_shell_splits_a_tie_of_different_moments(
    tmp_path: Path,
) -> None:
    # The muon sits halfway between two Fe with different Mulliken moments.
    structure = Structure(
        lattice_vectors=[[_EDGE, 0.0, 0.0], [0.0, _EDGE, 0.0], [0.0, 0.0, _EDGE]],
        species=["Fe", "H:mu", "Fe"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]],
    )
    document = _document(tmp_path)
    job = uuid4()
    result = _result(
        contact_shell_inputs(structure, (2.2, -0.02, 1.8)),
        site_job=str(job),
        structure_id=str(uuid4()),
    )
    _add_stopping_site_row(document, label="Row 1", job_id=job, contact_nnn=1)
    _add_stopping_site_row(document, label="Row 2", job_id=job, contact_nnn=2)

    first, second = plan_magnetic_field_handoff(document, result)

    assert first.coupling is not None
    assert "keeps 1 of the 2 magnetic ions" in first.warning
    assert "nnn = 2 includes them all" in first.warning
    assert second.warning == ""


def test_hyperfine_result_payload_omits_pseudo_keys_and_ignores_legacy_pseudo_keys(
    tmp_path: Path,
) -> None:
    relaxation_job, relaxed_structure = uuid4(), uuid4()
    shell = contact_shell_inputs(_structure(), (2.2, -0.02, 2.0))
    result = _result(shell, site_job=str(relaxation_job), structure_id=str(relaxed_structure))

    assert "pseudo_spin_density_bohr3" not in result.data
    assert "pseudo_contact_field_T" not in result.data

    # Legacy saved results with pseudo_* keys still work for hand-off.
    legacy = Result(
        result_type=HYPERFINE_CALC_TYPE,
        data={
            **result.data,
            "pseudo_spin_density_bohr3": -0.018,
            "pseudo_contact_field_T": -0.9434,
        },
    )
    document = _document(tmp_path)
    _add_stopping_site_row(document, label="Row 1", job_id=relaxation_job, contact_nnn=1)
    assert handoff_unavailable_reason(legacy) == ""
    (target,) = plan_magnetic_field_handoff(document, legacy)
    assert target.coupling == pytest.approx(
        per_bohr3_to_per_angstrom3(result.data["spin_density_bohr3"]) / 2.0
    )


def test_prefill_rejects_hyperfine_result_with_different_relaxed_structure_id(
    tmp_path: Path,
) -> None:
    document = _document(tmp_path)
    host = Structure(
        id=uuid4(),
        lattice_vectors=[[_EDGE, 0.0, 0.0], [0.0, _EDGE, 0.0], [0.0, 0.0, _EDGE]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    document.structures[host.id] = host
    document.project.host_structure_id = host.id

    relaxed_a = _structure()
    relaxed_b = _structure()
    document.structures[relaxed_a.id] = relaxed_a
    document.structures[relaxed_b.id] = relaxed_b

    relax_job = Job(id=uuid4(), label="relax_site_1")
    document.jobs[relax_job.id] = relax_job
    relax_run = CalculationRun(id=uuid4(), job_id=relax_job.id, run_index=1)
    relax_res = Result(
        id=uuid4(),
        calculation_run_id=relax_run.id,
        result_type="geometry_optimization",
        derived_structure_ids=[relaxed_a.id],
    )
    relax_run.result_id = relax_res.id
    document.runs[relax_run.id] = relax_run
    document.results[relax_res.id] = relax_res

    site = StoppingSite(
        id=uuid4(),
        name="Site A",
        host_structure_id=host.id,
        fractional_position=[0.25, 0.25, 0.25],
        representative_job_id=relax_job.id,
    )
    document.stopping_sites[site.id] = site
    row = add_row_from_stopping_site(document, site.id)

    shell = contact_shell_inputs(_structure(), (2.2, -0.02, 2.0))
    # Mismatched relaxed_structure_id must NOT match even though job/site IDs match.
    hf_job_mismatch = Job(id=uuid4(), label="hf_other_struct")
    document.jobs[hf_job_mismatch.id] = hf_job_mismatch
    run_mismatch = CalculationRun(id=uuid4(), job_id=hf_job_mismatch.id, run_index=1)
    document.runs[run_mismatch.id] = run_mismatch
    res_mismatch = _result(shell, site_job=str(relax_job.id), structure_id=str(relaxed_b.id))
    res_mismatch.calculation_run_id = run_mismatch.id
    res_mismatch.data["source_site_id"] = str(site.id)
    document.results[res_mismatch.id] = res_mismatch

    candidates, reason = hyperfine_prefill_candidates_for_row(document, row)
    assert candidates == []
    assert "No completed Hyperfine Coupling" in reason

    # Matching relaxed_structure_id IS returned.
    hf_job_match = Job(id=uuid4(), label="hf_same_struct")
    document.jobs[hf_job_match.id] = hf_job_match
    run_match = CalculationRun(id=uuid4(), job_id=hf_job_match.id, run_index=1)
    document.runs[run_match.id] = run_match
    res_match = _result(shell, site_job=str(relax_job.id), structure_id=str(relaxed_a.id))
    res_match.calculation_run_id = run_match.id
    res_match.data["source_site_id"] = str(site.id)
    document.results[res_match.id] = res_match

    candidates, reason = hyperfine_prefill_candidates_for_row(document, row)
    assert reason == ""
    assert len(candidates) == 1
    assert candidates[0].result_id == res_match.id


def test_handoff_overwrites_compares_full_precision_beyond_six_sig_figs() -> None:
    """Two couplings rounding to the same 6-sig-fig display string still prompt when numerically different."""

    from mufinder.services.hyperfine_results import format_coupling

    existing = -0.1234561
    updated = -0.1234564
    assert format_coupling(existing) == format_coupling(updated)

    differing = HandoffTarget(
        title="Row 1",
        row_id=uuid4(),
        existing_text=format_coupling(existing),
        existing_unit=HANDOFF_COUPLING_UNIT,
        coupling=updated,
        existing_value=existing,
    )
    assert differing.overwrites is True

    identical = HandoffTarget(
        title="Row 1",
        row_id=uuid4(),
        existing_text=format_coupling(existing),
        existing_unit=HANDOFF_COUPLING_UNIT,
        coupling=existing,
        existing_value=existing,
    )
    assert identical.overwrites is False


def test_handoff_overwrites_uses_exact_float_equality_and_skips_noop_writes(
    tmp_path: Path,
) -> None:
    """Tiny float changes still prompt; exact equal values skip writing and keep completed status."""

    from mufinder.domain.models import STOPPING_SITE_CLUSTER_ORIGIN, StoppingSite
    from mufinder.science.magnetic_structure import (
        AtomSelector,
        MagneticStructureModel,
        build_collinear_component,
    )
    from mufinder.services.hyperfine_results import (
        apply_magnetic_field_handoff,
        format_coupling,
    )
    from mufinder.services.magnetic_field_rows import (
        MagneticFieldRowStatus,
        add_row_from_stopping_site,
        magnetic_field_row_status,
        store_row_field_result,
    )
    from mufinder.services.magnetic_structures import create_magnetic_structure
    from tests.support.field_results import field_result
    from tests.support.magnetic_fields import coo_structure

    existing = 0.5
    tiny_delta = 0.5 + 1e-13
    assert tiny_delta != existing
    assert (
        HandoffTarget(
            title="Row 1",
            row_id=uuid4(),
            existing_text=format_coupling(existing),
            existing_unit=HANDOFF_COUPLING_UNIT,
            coupling=tiny_delta,
            existing_value=existing,
        ).overwrites
        is True
    )

    service = ProjectService()
    doc = service.create_project(tmp_path / "hf_noop.mufinder", "HF Noop")
    host = coo_structure()
    service.add_structure(doc, host)
    site = StoppingSite(
        name="Site 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        source_key="site:1",
        fractional_position=[0.5, 0.0, 0.0],
    )
    doc.stopping_sites[site.id] = site
    mag_struct = create_magnetic_structure(
        doc,
        name="FM",
        model=MagneticStructureModel(
            components=(
                build_collinear_component(
                    label="FM",
                    selector=AtomSelector.all(),
                    q_coeff=(0.0, 0.0, 0.0),
                    moment=(0.0, 0.0, 1.0),
                ),
            )
        ),
    )
    row = add_row_from_stopping_site(
        doc,
        site.id,
        label="Row 1",
        magnetic_structure_id=mag_struct.id,
        contact_coupling=existing,
        contact_coupling_unit=HANDOFF_COUPLING_UNIT,
    )
    store_row_field_result(
        doc,
        row.id,
        kind="commensurate",
        results=[field_result((0.0, 0.0, 0.2), position=(0.5, 0.0, 0.0)).to_json()],
    )
    assert magnetic_field_row_status(doc, row) is MagneticFieldRowStatus.COMPLETED

    # Applying an identical value is a no-op and keeps the row COMPLETED.
    same_target = HandoffTarget(
        title=row.label,
        row_id=row.id,
        existing_text=format_coupling(existing),
        existing_unit=HANDOFF_COUPLING_UNIT,
        coupling=existing,
        existing_value=existing,
    )
    assert same_target.overwrites is False
    apply_magnetic_field_handoff(doc, [same_target])
    assert magnetic_field_row_status(doc, row) is MagneticFieldRowStatus.COMPLETED
    assert row.contact_coupling == existing

    # Applying tiny_delta actually updates the row and marks it EDITED.
    changed_target = HandoffTarget(
        title=row.label,
        row_id=row.id,
        existing_text=format_coupling(existing),
        existing_unit=HANDOFF_COUPLING_UNIT,
        coupling=tiny_delta,
        existing_value=existing,
    )
    apply_magnetic_field_handoff(doc, [changed_target])
    assert row.contact_coupling == tiny_delta
    assert magnetic_field_row_status(doc, row) is MagneticFieldRowStatus.EDITED


def test_value_texts_round_as_the_hyperfine_jobs_table_and_leave_missing_values_empty() -> None:
    assert hyperfine_value_texts(
        {
            "isotropic_mhz": -324.2122,
            "contact_field_T": -1.19461,
            "dipolar_principal_mhz": [-137.614, 68.8, "bad", 68.812],
        }
    ) == HyperfineValueTexts("-324.21", "-1.1946", "-137.61, 68.80, 68.81")
    assert hyperfine_value_texts({"isotropic_mhz": True}) == HyperfineValueTexts("", "", "")
