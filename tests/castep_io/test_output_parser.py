"""Tests for CASTEP output parsing utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from mufinder.castep_io.output_parser import (
    _FORCE_BLOCK_HEADER_RE,
    CastepMemoryReport,
    force_tolerance_to_ev_per_a,
    parse_castep_memory_report,
    parse_castep_mulliken_atomic_spins,
    parse_castep_output,
    parse_converged_climbing_image,
)
from mufinder.castep_io.types import ValueWithUnit
from tests.support.castep_output import (
    RUN_BANNER,
    SHIELDING_WARNING,
    complete_table,
    kpoints_text,
    memory_run_text,
    partial_table,
)


GOLDEN_DIR = Path("tests/golden")


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# --- Summary fields, completion and failure markers ------------------------------


def test_parse_castep_output_success_extracts_summary_fields() -> None:
    parsed = parse_castep_output(GOLDEN_DIR / "castep_singlepoint_success.castep")

    assert parsed.completed is True
    assert parsed.total_energy == -1234.76543
    assert parsed.enthalpy == -1234.12
    assert parsed.num_scf_cycles == 12
    assert parsed.wall_time == 12.5
    assert parsed.geom_converged is True

    assert len(parsed.forces) == 2
    assert parsed.max_force == pytest.approx(0.038284097220647635, rel=1e-12)
    assert len(parsed.stress) == 3
    assert parsed.max_stress == 3.0
    assert any("WARNING" in line for line in parsed.warnings)
    assert parsed.error_message is None


@pytest.mark.parametrize(
    ("fixture", "energy", "enthalpy"),
    [
        ("geometry/Si2_bfgs.castep", -340.9537537942, -340.953487),
        ("geometry/Si2_lbfgs.castep", -340.7608175863, -340.760818),
        ("uep/Si8.castep", -1363.238649135, -1363.23864),
    ],
)
def test_last_accepted_scf_energy_and_separate_enthalpy(
    fixture: str, energy: float, enthalpy: float
) -> None:
    result = parse_castep_output(Path("tests/fixtures") / fixture)

    assert result.total_energy == energy
    assert result.enthalpy == enthalpy


@pytest.mark.parametrize(
    ("tail", "energy"),
    [
        ("", -11.0),
        ("Total energy corrected for finite basis set = -12 eV\n", -12.0),
        ("SCF iteration 1\nNB est. 0K energy = -13 eV\n", -13.0),
        ("Initial  -10.0  0.0  1.0  <-- SCF\nFinal energy = -14 eV\n", -14.0),
        ("Final energy = -15 eV\nFinal free energy = -16 eV\n", -15.0),
        (RUN_BANNER + "Final energy = -17 eV\n", -17.0),
        (RUN_BANNER + "LBFGS: finished iteration 0 with enthalpy= -10 eV\n", None),
        (" | Welcome to Academic Release CASTEP version 26.11 |\n", None),
    ],
)
def test_energy_precedence_is_local_to_one_scf_solve(
    tmp_path: Path, tail: str, energy: float | None
) -> None:
    text = (
        RUN_BANNER + "Final energy = -9 eV\n"
        "NB est. 0K energy = -10 eV\n"
        "NB dispersion corrected est. 0K energy* = -11 eV\n" + tail
    )
    assert parse_castep_output(_write(tmp_path, "solve.castep", text)).total_energy == energy


@pytest.mark.parametrize(
    ("tail", "energy"),
    [
        ("", -10.0),
        ("LBFGS: improving iteration 1 with line minimization\nFinal energy = -8 eV\n", -10.0),
        ("LBFGS: finished iteration 1 with enthalpy= -12 eV\n", -12.0),
        (
            "LBFGS: improving iteration 1 with line minimization\n"
            "Final energy = -13 eV\n"
            "LBFGS: finished iteration 1 with enthalpy= -13.1 eV\n",
            -13.0,
        ),
        (
            "LBFGS: improving iteration 1 with line minimization\n"
            "LBFGS: finished iteration 1 with enthalpy= -13.1 eV\n",
            None,
        ),
    ],
)
def test_only_a_finished_geometry_trial_supplies_energy(
    tmp_path: Path, tail: str, energy: float | None
) -> None:
    text = (
        "NB est. 0K energy = -10 eV\n"
        "LBFGS: finished iteration 0 with enthalpy= -10 eV\n"
        "LBFGS: starting iteration 1 with trial guess\n"
        "NB dispersion corrected est. 0K energy* = -12 eV\n" + tail
    )
    result = parse_castep_output(_write(tmp_path, "trial.castep", text))

    assert result.total_energy == energy
    assert not result.completed


def test_parse_castep_output_failed_reports_error_state() -> None:
    parsed = parse_castep_output(GOLDEN_DIR / "castep_failed.castep")

    assert parsed.completed is False
    assert parsed.total_energy is None
    assert parsed.error_message is not None
    assert "ERROR" in parsed.error_message


def test_parse_castep_output_handles_truncated_file(tmp_path: Path) -> None:
    truncated = tmp_path / "truncated.castep"
    truncated.write_text("SCF iteration 1\nSCF iteration 2\n", encoding="utf-8")

    parsed = parse_castep_output(truncated)

    assert parsed.completed is False
    assert parsed.total_energy is None
    assert parsed.forces == ()
    assert parsed.stress == ()
    assert parsed.error_message is None


def test_completion_via_calculation_complete_marker(tmp_path: Path) -> None:
    output = _write(tmp_path, "complete.castep", "Calculation complete and clean\n")

    parsed = parse_castep_output(output)

    assert parsed.completed is True
    assert parsed.error_message is None
    assert parsed.wall_time is None
    assert parsed.forces == ()
    assert parsed.stress == ()


def test_failure_marker_did_not_converge_blocks_completion(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "noconverge.castep",
        "SCF did not converge after 100 cycles\nTotal time = 5.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message is not None
    assert "did not converge" in parsed.error_message.lower()


def test_panic_marker_detected_as_error(tmp_path: Path) -> None:
    output = _write(tmp_path, "panic.castep", "internal panic in module xyz\n")

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message is not None
    assert "panic" in parsed.error_message.lower()


def test_geometry_optimization_failure_sets_geom_converged_false(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "geom_failed.castep",
        "Geometry optimization failed\nTotal time = 4.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.geom_converged is False
    # "failed" is a failure marker so completion is suppressed and an error
    # message is surfaced from the same line.
    assert parsed.completed is False
    assert parsed.error_message is not None
    assert "failed" in parsed.error_message.lower()


@pytest.mark.parametrize("closed", [True, False])
def test_boxed_warning_stops_before_calculation_output(tmp_path: Path, closed: bool) -> None:
    rule = "!" * 71
    box = f"{rule}\n{SHIELDING_WARNING}\n"
    if closed:
        box += rule + "\n"
    output = _write(tmp_path, "example.castep", box + "WARNING: check spin\nTotal time = 4.0 s\n")
    parsed = parse_castep_output(output)
    assert parsed.completed and parsed.wall_time == 4.0
    expected = SHIELDING_WARNING if closed else SHIELDING_WARNING.splitlines()[0]
    assert parsed.warnings == (expected, "WARNING: check spin")


_ACOUSTIC_WARNING_BOX = """\
???????????????????????????????????????????????????????????????????????
                     Warning in example_check
    Failed to identify 3 eigenvectors with acoustic character
    Acoustic sum rule correction will only be applied to 0 mode(s)
????????????????????????????????????????????????????????????????????????
"""


@pytest.mark.parametrize("broken_first", [False, True])
def test_a_boxed_castep_warning_does_not_fail_a_finished_run(
    tmp_path: Path, broken_first: bool
) -> None:
    """CASTEP boxes its warnings in ``?`` rules; their wording is not a failure.

    A phonon run of a molecular crystal can find no acoustic-like modes at Gamma
    and say so with "Failed to identify ...", then finish normally.
    """

    lines = _ACOUSTIC_WARNING_BOX.splitlines()
    prefix = "\n".join(lines[:-1]) + "\n + Vibrational Frequencies +\n" if broken_first else ""
    output = _write(
        tmp_path,
        "phonon.castep",
        " Run started: Wed, 04 Mar 2020 19:36:03 +0000\n"
        + prefix
        + _ACOUSTIC_WARNING_BOX
        + "Final energy, E             =  -17715.64280048     eV\n"
        + "Total time          =  30603.64 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.error_message is None
    assert parsed.completed is True
    complete = "\n".join(line.strip() for line in lines[1:-1])
    assert parsed.warnings == ((lines[1].strip(), complete) if broken_first else (complete,))


_BORDERED_WARNING_ROWS = """\
? WARNING in PHONON calculation: Check the geometry         ?
? Possible causes:                                         ?
? (a) A previous optimisation failed to converge            ?
? (b) An error occurred after an earlier warning            ?"""
_BOX_RULE = "?" * 60
_BOX_PADDING = "?" + " " * 58 + "?"


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize(
    ("after_box", "completed", "error_message"),
    [
        ("Total time = 12.34 s\n", True, None),
        ("", False, None),
        (
            "Geometry optimization failed\nTotal time = 12.34 s\n",
            False,
            "Geometry optimization failed",
        ),
    ],
    ids=["finished", "cut off", "failed later"],
)
def test_a_bordered_warning_box_is_kept_whole_and_is_not_a_failure(
    tmp_path: Path,
    padded: bool,
    closed: bool,
    after_box: str,
    completed: bool,
    error_message: str | None,
) -> None:
    padding = [_BOX_PADDING] if padded else []
    box = [_BOX_RULE, *padding, _BORDERED_WARNING_ROWS, *padding, *([_BOX_RULE] if closed else [])]
    output = _write(tmp_path, "phonon.castep", "\n".join(box) + "\n" + after_box)

    parsed = parse_castep_output(output)

    assert parsed.completed is completed
    assert parsed.error_message == error_message
    assert parsed.warnings == (_BORDERED_WARNING_ROWS,)


def test_a_bordered_box_that_is_not_a_warning_still_fails_the_run(tmp_path: Path) -> None:
    row = "? Error in example_check: no memory ?"
    output = _write(
        tmp_path, "error.castep", f"{_BOX_RULE}\n{row}\n{_BOX_RULE}\nTotal time = 4.0 s\n"
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message == row


@pytest.mark.parametrize(
    "tail", ["", _ACOUSTIC_WARNING_BOX, f"{_BOX_RULE}\n{_BORDERED_WARNING_ROWS}\n{_BOX_RULE}\n"]
)
def test_an_unclosed_warning_does_not_hide_a_later_failure(tmp_path: Path, tail: str) -> None:
    unclosed = "\n".join(_ACOUSTIC_WARNING_BOX.splitlines()[:-1])
    output = _write(
        tmp_path,
        "unclosed.castep",
        f"{unclosed}\n\nGeometry optimization failed\n{tail}Total time = 4.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message == "Geometry optimization failed"
    # The next box's opening rule does not close this one.
    assert parsed.warnings[0] == "Warning in example_check"


def test_a_time_quoted_in_a_closed_warning_does_not_end_its_box(tmp_path: Path) -> None:
    box = f"{_BOX_RULE}\n Warning in example_check\n Total time = 3 s used\n\n A step failed\n"
    output = _write(tmp_path, "quoted.castep", f"{box}{_BOX_RULE}\nTotal time = 4.0 s\n")

    parsed = parse_castep_output(output)

    assert parsed.completed is True
    assert parsed.error_message is None


def test_a_stray_rule_does_not_hide_a_later_failure(tmp_path: Path) -> None:
    """An unbalanced rule must not turn the next boxed warning inside out."""

    output = _write(
        tmp_path,
        "stray.castep",
        "????????????????????????????????????????\n"
        + _ACOUSTIC_WARNING_BOX
        + "Geometry optimization failed\nTotal time = 4.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message == "Geometry optimization failed"


def test_a_failure_outside_a_warning_box_still_fails_the_run(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "failed.castep",
        _ACOUSTIC_WARNING_BOX + "Geometry optimization failed\nTotal time = 4.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message == "Geometry optimization failed"


def test_earlier_restart_failure_does_not_shadow_later_completion(tmp_path: Path) -> None:
    # A resubmitted/continued calculation appends to the same .castep file,
    # so an early restart's transient failure (e.g. running out of geometry
    # optimization steps before a walltime-triggered continuation) must not
    # cause the job to be reported as failed once a later restart in the same
    # file completes successfully.
    output = _write(
        tmp_path,
        "resubmitted.castep",
        "Run started: Mon, 01 Jun 2026 09:00:00 +0100\n"
        "Final enthalpy = -39.0 eV\n"
        "LBFGS: WARNING - Geometry optimization failed to converge after 300 steps\n"
        "Total time = 10.0 s\n"
        "Run started: Tue, 02 Jun 2026 09:00:00 +0100\n"
        "LBFGS: Geometry optimization completed successfully.\n"
        "Final energy = -42.0 eV\n"
        "Total time = 5.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is True
    assert parsed.error_message is None
    assert parsed.geom_converged is True
    assert parsed.total_energy == -42.0
    assert parsed.enthalpy is None


def test_wall_time_falls_back_to_hms_when_no_seconds_value(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "hms.castep",
        "Final energy = -1.0 eV\nWall time spent 01:02:03.5 elapsed\n",
    )

    parsed = parse_castep_output(output)

    # 1*3600 + 2*60 + 3.5
    assert parsed.wall_time == pytest.approx(3723.5)
    # "Final energy" precedes the forces and stress, so without the closing
    # "Total time" summary the run is not complete.
    assert parsed.completed is False


_STRESS_ON_HEADER = (
    " Run started: Fri, 02 Oct 2026 10:00:00 +0100\n"
    " ***************************** General Parameters ******************************\n"
    " type of calculation                            : single point energy\n"
    " stress calculation                             : on\n"
)


_ENERGY_AND_FORCES = (
    "Final energy, E             =  -1363.109714972     eV\n"
    "Final free energy (E-TS)    =  -1363.109714972     eV\n"
    "NB est. 0K energy (E-0.5TS)      =  -1363.109714972     eV\n"
    "\n"
    " ******************************** Symmetrised Forces ********************************\n"
    " * Si              1      0.00000      0.00000      0.00000 *\n"
    " ************************************************************************************\n"
    "\n"
)


_STRESS_BLOCK = (
    " *********** Symmetrised Stress Tensor ***********\n"
    " *  x      1.000         0.100         0.000     *\n"
    " *  y      0.100         2.000         0.000     *\n"
    " *  z      0.000         0.000         3.000     *\n"
    " *************************************************\n"
    "\n"
)


def test_output_cut_off_during_stress_calculation_is_not_complete(tmp_path: Path) -> None:
    # Regression: "Final energy" is written before the forces and the stress
    # tensor, so a run killed (or read) mid-way through the stress calculation
    # must not be reported as a finished job.
    output = tmp_path / "stress_cut_off.castep"
    output.write_text(_STRESS_ON_HEADER + _ENERGY_AND_FORCES, encoding="utf-8")

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.error_message is None
    assert parsed.total_energy == pytest.approx(-1363.109714972)
    assert parsed.max_stress is None


def test_final_energy_without_closing_summary_is_not_complete(tmp_path: Path) -> None:
    output = tmp_path / "no_summary.castep"
    output.write_text(_ENERGY_AND_FORCES, encoding="utf-8")

    assert parse_castep_output(output).completed is False


def test_geometry_success_line_without_closing_summary_is_not_complete(tmp_path: Path) -> None:
    # The success banner precedes the final energy, forces and stress.
    output = tmp_path / "geom_no_summary.castep"
    output.write_text(
        "LBFGS: Geometry optimization completed successfully.\n" + _ENERGY_AND_FORCES,
        encoding="utf-8",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is False
    assert parsed.geom_converged is True


def test_stress_run_with_stress_tensor_and_summary_is_complete(tmp_path: Path) -> None:
    output = tmp_path / "stress_complete.castep"
    output.write_text(
        _STRESS_ON_HEADER
        + _ENERGY_AND_FORCES
        + _STRESS_BLOCK
        + "Total time          =     32.92 s\n",
        encoding="utf-8",
    )

    parsed = parse_castep_output(output)

    assert parsed.completed is True
    assert parsed.max_stress == pytest.approx(3.0)


def test_stress_run_missing_stress_tensor_is_not_complete_even_with_summary(tmp_path: Path) -> None:
    output = tmp_path / "stress_missing.castep"
    output.write_text(
        _STRESS_ON_HEADER + _ENERGY_AND_FORCES + "Total time          =     32.92 s\n",
        encoding="utf-8",
    )

    assert parse_castep_output(output).completed is False


def test_stress_tensor_from_an_earlier_restart_does_not_complete_a_later_one(
    tmp_path: Path,
) -> None:
    # The latest restart requested stress but stopped before printing it; the
    # earlier restart's tensor must not stand in for it.
    output = tmp_path / "stress_restart.castep"
    output.write_text(
        _STRESS_ON_HEADER
        + _ENERGY_AND_FORCES
        + _STRESS_BLOCK
        + "Total time          =     32.92 s\n"
        + _STRESS_ON_HEADER
        + _ENERGY_AND_FORCES
        + "Total time          =     12.00 s\n",
        encoding="utf-8",
    )

    assert parse_castep_output(output).completed is False


# --- Forces and stress -----------------------------------------------------------


def test_parse_castep_output_reads_max_force_line_without_force_block(tmp_path: Path) -> None:
    output = tmp_path / "max_force_only.castep"
    output.write_text(
        "NB est. 0K energy (E-0.5TS) = -4.2 eV\nMaximum force = 0.1234 eV/A\nTotal time = 3.0 s\n",
        encoding="utf-8",
    )

    parsed = parse_castep_output(output)

    assert parsed.total_energy == -4.2
    assert parsed.max_force == 0.1234


def test_ase_style_force_block_with_constrained_token(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "ase_forces.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Forces ********************",
                " * H        1      0.10000      0.00000(cons'd)      0.00000 *",
                " * H        2     -0.20000      0.00000      0.00000 *",
                "*****************************************************",
                "Total time = 2.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert len(parsed.forces) == 2
    assert parsed.forces[0] == ("H", pytest.approx(0.1), pytest.approx(0.0), pytest.approx(0.0))
    assert parsed.forces[1][0] == "H"
    # max_force is computed from the block when no explicit max-force line exists.
    assert parsed.max_force == pytest.approx(0.2)


def test_last_force_block_wins_when_multiple_blocks_present(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "multi_force.castep",
        "\n".join(
            [
                "Final energy = -1.0 eV",
                "*** Forces ***",
                "1 H   0.5   0.0   0.0",
                "",
                "*** Forces ***",
                "1 O   0.9   0.0   0.0",
                "2 O  -0.1   0.0   0.0",
                "",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    species = tuple(row[0] for row in parsed.forces)
    assert species == ("O", "O")
    assert parsed.max_force == pytest.approx(0.9)


def test_ase_style_stress_block_yields_three_rows_and_max_abs(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "ase_stress.castep",
        "\n".join(
            [
                "Final energy = -5.0 eV",
                "*********** Stress Tensor ***********",
                " *  x      1.50000      0.00000      0.00000  *",
                " *  y      0.00000     -7.25000      0.00000  *",
                " *  z      0.00000      0.00000      2.00000  *",
                "*************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert len(parsed.stress) == 3
    # max_stress is the largest absolute component (abs(-7.25)).
    assert parsed.max_stress == pytest.approx(7.25)


def test_plain_stress_block_negative_component_sets_max_stress(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "plain_stress.castep",
        "\n".join(
            [
                "Final energy = -2.0 eV",
                "*** Stress Tensor ***",
                "  1.0   0.0   0.0",
                "  0.0  -8.0   0.0",
                "  0.0   0.0   2.0",
                "",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert len(parsed.stress) == 3
    assert parsed.max_stress == pytest.approx(8.0)


class TestBlockHeaderDetection:
    """The substring guard in front of the header regexes is a speed device only.

    It must not become a second, stricter rule. These pin the case-insensitivity
    the guard could silently have broken — a lowercase ``forces`` header would
    still match the regex but be rejected by a case-sensitive pre-filter, and the
    result would be silently missing forces rather than an error.
    """

    def _output(self, force_header: str, stress_header: str) -> str:
        return f"""
 Run started: Fri, 10 Jan 2025 11:57:08 +0000
 Final energy, E             =  -100.0     eV

 {force_header}
 * Si  1   0.10000   0.20000   0.30000 *

 {stress_header}
 *  x      1.000000      0.000000      0.000000  *
 *  y      0.000000      2.000000      0.000000  *
 *  z      0.000000      0.000000      3.000000  *

 Total time =     1.00 s
"""

    @pytest.mark.parametrize(
        "force_header",
        [
            "*********************** Forces ***********************",
            "*********************** forces ***********************",
            "*********************** FORCES ***********************",
            "************* Unconstrained Forces *************",
        ],
    )
    def test_force_headers_are_found_in_any_case(self, tmp_path: Path, force_header: str) -> None:
        path = tmp_path / "seed.castep"
        path.write_text(self._output(force_header, "***** Stress Tensor *****"), encoding="utf-8")

        result = parse_castep_output(path)

        assert result.forces == (("Si", 0.1, 0.2, 0.3),)

    @pytest.mark.parametrize(
        "stress_header",
        [
            "***** Stress Tensor *****",
            "***** stress tensor *****",
            "***** STRESS TENSOR *****",
        ],
    )
    def test_stress_headers_are_found_in_any_case(self, tmp_path: Path, stress_header: str) -> None:
        path = tmp_path / "seed.castep"
        path.write_text(self._output("***** Forces *****", stress_header), encoding="utf-8")

        result = parse_castep_output(path)

        assert result.stress[0] == pytest.approx((1.0, 0.0, 0.0))

    def test_the_guard_is_permissive_and_the_regex_still_decides(self, tmp_path: Path) -> None:
        """A line can pass the substring guard and still not be a header.

        The guard only rejects lines the regex could never match; it must not be
        allowed to become the decision. This line contains "orce" (so the guard
        lets it through) but not the plural ``Forces`` the regex requires, so the
        regex is what rejects it. A change that promoted the guard to the
        decision would wrongly treat it as a header and truncate the real block.
        """

        prose = " the net force on each ion is reported below"
        assert "orce" in prose.casefold()
        assert _FORCE_BLOCK_HEADER_RE.search(prose) is None

        path = tmp_path / "seed.castep"
        path.write_text(
            self._output("***** Forces *****", "***** Stress Tensor *****").replace(
                " * Si  1   0.10000   0.20000   0.30000 *",
                " * Si  1   0.10000   0.20000   0.30000 *\n" + prose,
            ),
            encoding="utf-8",
        )

        result = parse_castep_output(path)

        assert result.forces == (("Si", 0.1, 0.2, 0.3),)


# --- Final lattice vectors -------------------------------------------------------


def test_final_lattice_vectors_parsed_and_last_block_wins(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "lattice.castep",
        "\n".join(
            [
                "Real Lattice",
                "   1.0   0.0   0.0",
                "   0.0   1.0   0.0",
                "   0.0   0.0   1.0",
                "some other text",
                "Unit Cell",
                "   2.0   0.0   0.0",
                "   0.0   2.0   0.0",
                "   0.0   0.0   3.0",
                "Final energy = -1.0 eV",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert parsed.final_lattice_vectors == (
        (2.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 0.0, 3.0),
    )


def test_lattice_header_with_leading_noise_rows_skipped_until_floats(tmp_path: Path) -> None:
    # The first rows after the header are non-numeric (no rows yet -> continue),
    # then three float rows are collected.
    output = _write(
        tmp_path,
        "lattice_noise.castep",
        "\n".join(
            [
                "Unit Cell",
                "header label without numbers",
                "   4.0   0.0   0.0",
                "   0.0   5.0   0.0",
                "   0.0   0.0   6.0",
                "Final energy = -1.0 eV",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert parsed.final_lattice_vectors == (
        (4.0, 0.0, 0.0),
        (0.0, 5.0, 0.0),
        (0.0, 0.0, 6.0),
    )


def test_lattice_block_breaks_on_gap_after_partial_rows(tmp_path: Path) -> None:
    # Header then two float rows, then a non-numeric line: because rows is
    # non-empty, parsing breaks before three rows accumulate -> no candidate.
    output = _write(
        tmp_path,
        "lattice_partial.castep",
        "\n".join(
            [
                "Real Lattice",
                "   1.0   2.0   3.0",
                "   4.0   5.0   6.0",
                "not a number row at all",
                "   7.0   8.0   9.0",
                "Final energy = -1.0 eV",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)

    assert parsed.final_lattice_vectors is None


def test_no_lattice_header_yields_none(tmp_path: Path) -> None:
    output = _write(
        tmp_path,
        "no_lattice.castep",
        "Final energy = -1.0 eV\nTotal time = 1.0 s\n",
    )

    parsed = parse_castep_output(output)

    assert parsed.final_lattice_vectors is None


# --- Mulliken atomic spins -------------------------------------------------------


def test_parse_castep_output_extracts_mulliken_spins_when_present(tmp_path: Path) -> None:
    output = tmp_path / "mulliken_spin.castep"
    output.write_text(
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "     -----------------------------",
                "Species          Ion Spin      s       p       d       f      Total   Charge(e)   Spin(hbar/2)",
                "==============================================================================================",
                "  Fe              1   up:     0.340   0.263   4.512   0.000   5.115     0.000        2.230",
                "                  1   dn:     0.359   0.400   2.126   0.000   2.885",
                "  Fe              2   up:     0.340   0.263   4.512   0.000   5.115     0.000       -2.230",
                "                  2   dn:     0.359   0.400   2.126   0.000   2.885",
                "==============================================================================================",
                "",
            ]
        ),
        encoding="utf-8",
    )

    assert parse_castep_mulliken_atomic_spins(output) == pytest.approx((2.23, -2.23))

    parsed = parse_castep_output(output)

    assert parsed.mulliken_atomic_spins == pytest.approx((2.23, -2.23))


def test_parse_castep_mulliken_spins_preserves_species_local_ion_order(tmp_path: Path) -> None:
    output = tmp_path / "mixed_species_mulliken_spin.castep"
    output.write_text(
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "     -----------------------------",
                "Species          Ion Spin      s       p       d       f      Total   Charge(e)   Spin(hbar/2)",
                "==============================================================================================",
                "  F               1   up:     0.973   2.775   0.000   0.000   3.748    -0.534       -0.037",
                "                  1   dn:     0.976   2.810   0.000   0.000   3.785",
                "  F               2   up:     0.976   2.810   0.000   0.000   3.786    -0.533        0.038",
                "                  2   dn:     0.973   2.775   0.000   0.000   3.748",
                "  Co              1   up:     0.153   0.167   4.976   0.000   5.295     1.067        2.658",
                "                  1   dn:     0.141   0.158   2.338   0.000   2.637",
                "  Co              2   up:     0.141   0.158   2.339   0.000   2.638     1.067       -2.656",
                "                  2   dn:     0.152   0.166   4.976   0.000   5.295",
                "==============================================================================================",
                "",
            ]
        ),
        encoding="utf-8",
    )

    assert parse_castep_mulliken_atomic_spins(output) == pytest.approx(
        (-0.037, 0.038, 2.658, -2.656)
    )


def test_mulliken_none_when_header_absent(tmp_path: Path) -> None:
    output = _write(tmp_path, "nospin.castep", "Final energy = -1.0 eV\n")

    assert parse_castep_mulliken_atomic_spins(output) is None


def test_mulliken_header_present_but_no_spin_rows_returns_none(tmp_path: Path) -> None:
    # Header exists, but the population rows have no "up:"/"dn:" channel, so
    # saw_spin stays False and the function returns None.
    output = _write(
        tmp_path,
        "nochannel.castep",
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "     -----------------------------",
                "Species   Ion      s       p       d       f      Total   Charge",
                "==================================================================",
                "  Fe       1     0.34    0.26    4.51    0.00    5.11     0.00",
                "==================================================================",
                "",
            ]
        ),
    )

    assert parse_castep_mulliken_atomic_spins(output) is None


def test_mulliken_stops_at_bond_section_and_skips_short_rows(tmp_path: Path) -> None:
    # Exercises: blank-line continue (before any spin), Species skip,
    # dashed/equals separator skip, short-token continue, "dn:" ignored,
    # and the "Bond" terminator break.
    output = _write(
        tmp_path,
        "bondstop.castep",
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "",
                "Species          Ion Spin   s   p   d   f   Total  Charge  Spin",
                "-------------------------------------------------------------",
                "  H              1   up:   0.5   0.0   0.0   0.0   0.5   0.0   0.9",
                "                 1   dn:   0.4   0.0   0.0   0.0   0.4",
                "ab",
                "  Bond                          Population      Length (A)",
                "  H 1 -- H 2                        0.50          0.74",
                "",
            ]
        ),
    )

    spins = parse_castep_mulliken_atomic_spins(output)

    assert spins == pytest.approx((0.9,))


def test_mulliken_up_row_with_unparseable_value_is_skipped(tmp_path: Path) -> None:
    # An "up:" row whose final token is not a float triggers the ValueError
    # branch (continue) without setting saw_spin; the second valid up row wins.
    output = _write(
        tmp_path,
        "badval.castep",
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "Species   Ion Spin   s   p   d   f   Total  Charge  Spin",
                "  Fe      1   up:   0.3   0.2   4.5   0.0   5.0   0.0   notanumber",
                "  Fe      2   up:   0.3   0.2   4.5   0.0   5.0   0.0   1.5",
                "",
            ]
        ),
    )

    spins = parse_castep_mulliken_atomic_spins(output)

    assert spins == pytest.approx((1.5,))


def test_mulliken_blank_line_after_spin_terminates_block(tmp_path: Path) -> None:
    # After a valid spin row, a blank line breaks the loop (saw_spin True),
    # so a later up row outside the block is not included.
    output = _write(
        tmp_path,
        "blankbreak.castep",
        "\n".join(
            [
                "     Atomic Populations (Mulliken)",
                "Species   Ion Spin   s   p   d   f   Total  Charge  Spin",
                "  Fe      1   up:   0.3   0.2   4.5   0.0   5.0   0.0   2.0",
                "",
                "  Fe      2   up:   0.3   0.2   4.5   0.0   5.0   0.0   9.9",
                "",
            ]
        ),
    )

    spins = parse_castep_mulliken_atomic_spins(output)

    assert spins == pytest.approx((2.0,))


# --- Pre-constraint muon force parsing -------------------------------------------


def test_parse_castep_output_extracts_unconstrained_muon_force_from_real_fixture() -> None:
    parsed = parse_castep_output(Path("tests/fixtures/alpha_n2/aN2_mu_phonon.castep"))

    assert parsed.forces[-1] == (
        "H:mu",
        pytest.approx(-0.00066),
        pytest.approx(0.00386),
        pytest.approx(0.00071),
    )
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx(
        (-0.00066, 0.00386, 0.00071)
    )
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(
        ((-0.00066) ** 2 + 0.00386**2 + 0.00071**2) ** 0.5
    )


def test_colon_qualified_muon_species_is_distinct_from_host_hydrogen(tmp_path: Path) -> None:
    both = _write(
        tmp_path,
        "host_h_and_muon.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Symmetrised Forces ********************",
                " * H               1      0.50000      0.00000      0.00000 *",
                " * H:mu            1      0.03000      0.04000      0.00000 *",
                "************************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(both)
    assert parsed.forces == (("H", 0.5, 0.0, 0.0), ("H:mu", 0.03, 0.04, 0.0))
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.03, 0.04, 0.0))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.05)

    host_h_only = _write(
        tmp_path,
        "host_h_only.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Symmetrised Forces ********************",
                " * H               1      0.50000      0.00000      0.00000 *",
                "************************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed_host = parse_castep_output(host_h_only)
    assert parsed_host.forces == (("H", 0.5, 0.0, 0.0),)
    assert parsed_host.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_host.unconstrained_muon_force_eV_per_A is None


def test_paired_unconstrained_and_constrained_tables_extract_pre_constraint_muon_force(
    tmp_path: Path,
) -> None:
    output = _write(
        tmp_path,
        "paired_forces.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                "Final energy = -10.0 eV",
                "**************** Unconstrained Symmetrised Forces ****************",
                " *                Cartesian components (eV/A)                    *",
                " * Si              1      0.10000      0.00000      0.00000 *",
                " * H:mu            1      0.90000      0.00000      0.00000 *",
                "******************************************************************",
                "**************** Constrained Symmetrised Forces ******************",
                " *                Cartesian components (eV/A)                    *",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "******************************************************************",
                "LBFGS: starting iteration 1 with trial guess",
                "Final energy = -11.0 eV",
                "**************** Unconstrained Symmetrised Forces ****************",
                " *                Cartesian components (eV/A)                    *",
                " * Si              1      0.00100      0.00000      0.00000 *",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "******************************************************************",
                "**************** Constrained Symmetrised Forces ******************",
                " *                Cartesian components (eV/A)                    *",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.00000(cons'd) 0.00000      0.00000 *",
                "******************************************************************",
                "LBFGS: finished iteration 1 with enthalpy= -11.0 eV",
                "LBFGS: Geometry optimization completed successfully.",
                "Total time = 5.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)
    # CastepResult.forces preserves backwards-compatible last-block behaviour.
    assert parsed.forces == (("Si", 0.0, 0.0, 0.0), ("H:mu", 0.0, 0.0, 0.0))
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.3, 0.4, 0.0))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.5)


def test_final_configuration_without_its_own_unconstrained_table_returns_none(
    tmp_path: Path,
) -> None:
    # Even when the constrained rows are identical (e.g. all 0.00000(cons'd) for a
    # fully constrained muon on both accepted and rejected trials), Final Configuration
    # must not reach back to a prior step's unconstrained table.
    output = _write(
        tmp_path,
        "final_config_constrained_only.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                "Final energy = -10.0 eV",
                "**************** Unconstrained Forces ****************",
                " * Si              1      0.00100      0.00000      0.00000 *",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "**************** Constrained Forces ******************",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "BFGS: Final Configuration:",
                "**************** Constrained Forces ******************",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "Total time = 5.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None


def test_aborted_final_geometry_step_without_force_table_returns_none(tmp_path: Path) -> None:
    for boundary in (
        "Starting BFGS iteration          2 ...",
        "LBFGS: starting iteration         2 with trial guess (lambda=  1.000000)",
        "Final energy, E             =  -11.0     eV",
        "BFGS: Final Configuration:",
    ):
        output = _write(
            tmp_path,
            "aborted_step.castep",
            "\n".join(
                [
                    "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                    "Final energy, E             =  -10.0     eV",
                    "******************** Forces ********************",
                    " *           Cartesian components (eV/A)        *",
                    " * H:mu            1      0.30000      0.40000      0.00000 *",
                    "************************************************",
                    boundary,
                    "",
                ]
            ),
        )
        parsed = parse_castep_output(output)
        assert parsed.unconstrained_muon_force_vector_eV_per_A is None, boundary
        assert parsed.unconstrained_muon_force_eV_per_A is None, boundary


def test_force_table_unit_conversion_for_unconstrained_muon_force_preserves_legacy_forces(
    tmp_path: Path,
) -> None:
    from mufinder.domain.constants import BOHR_RADIUS_ANGSTROM, HARTREE_EV

    ha_bohr = _write(
        tmp_path,
        "ha_bohr_forces.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Forces ********************",
                " *       Cartesian components (Hartree/Bohr)    *",
                " * H:mu            1      0.03000      0.04000      0.00000 *",
                "************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(ha_bohr)
    # Legacy CastepResult.forces remains unaltered (raw table values).
    assert parsed.forces == (
        ("H:mu", pytest.approx(0.03), pytest.approx(0.04), pytest.approx(0.0)),
    )
    factor = HARTREE_EV / BOHR_RADIUS_ANGSTROM
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx(
        (0.03 * factor, 0.04 * factor, 0.0)
    )
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.05 * factor)

    # Unsupported or non-Cartesian units return None rather than misinterpreting values as eV/A.
    for unit_header in (
        " *       Cartesian components (kcal/mol/A)      *",
        " *       Fractional components (eV/A)           *",
    ):
        unknown = _write(
            tmp_path,
            "unknown_unit.castep",
            "\n".join(
                [
                    "Final energy = -10.0 eV",
                    "******************** Forces ********************",
                    unit_header,
                    " * H:mu            1      0.03000      0.04000      0.00000 *",
                    "************************************************",
                    "Total time = 1.0 s",
                    "",
                ]
            ),
        )
        parsed_unknown = parse_castep_output(unknown)
        assert parsed_unknown.unconstrained_muon_force_vector_eV_per_A is None, unit_header
        assert parsed_unknown.unconstrained_muon_force_eV_per_A is None, unit_header


@pytest.mark.parametrize(
    ("header", "muon_row"),
    [
        pytest.param(
            "**************** Constrained Symmetrised Forces ****************",
            " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
            id="constrained-header-all-consd",
        ),
        pytest.param(
            "**************** Constrained Symmetrised Forces ****************",
            " * H:mu            1      0.00000      0.00000      0.00000 *",
            id="constrained-header-without-suffix",
        ),
        pytest.param(
            "******************** Symmetrised Forces ********************",
            " * H:mu            1      0.10000(cons'd) 0.00000      0.00000 *",
            id="plain-header-partial-consd",
        ),
        pytest.param(
            "******************** Forces ********************",
            " * H:mu            1      0.10000 (cons'd) 0.20000      0.30000 *",
            id="plain-header-spaced-consd",
        ),
    ],
)
def test_constrained_only_final_step_returns_none_for_unconstrained_muon_force(
    tmp_path: Path, header: str, muon_row: str
) -> None:
    output = _write(
        tmp_path,
        "constrained_only.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                header,
                " * Si              1      0.00000      0.00000      0.00000 *",
                muon_row,
                "************************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None


def test_earlier_step_unconstrained_force_does_not_leak_into_constrained_final_step(
    tmp_path: Path,
) -> None:
    # Step 1 has unconstrained H:mu force, Step 2 (final) has only constrained H:mu force.
    multi_step = _write(
        tmp_path,
        "stale_step.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Forces ********************",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "************************************************",
                "Final energy = -11.0 eV",
                "**************** Constrained Symmetrised Forces ****************",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "****************************************************************",
                "Total time = 2.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(multi_step)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None

    # Same rule even without Final energy lines when two unconstrained-header tables appear.
    bare_blocks = _write(
        tmp_path,
        "bare_two_blocks.castep",
        "\n".join(
            [
                "*** Forces ***",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "",
                "*** Forces ***",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed_bare = parse_castep_output(bare_blocks)
    assert parsed_bare.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_bare.unconstrained_muon_force_eV_per_A is None

    # Earlier restart before Run started: must not leak into a constrained latest restart.
    restarted = _write(
        tmp_path,
        "restarted_constrained.castep",
        "\n".join(
            [
                "Run started: Mon, 01 Jun 2026 09:00:00 +0100",
                "*** Forces ***",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "Total time = 1.0 s",
                "Run started: Tue, 02 Jun 2026 09:00:00 +0100",
                "*** Constrained Forces ***",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed_restarted = parse_castep_output(restarted)
    assert parsed_restarted.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_restarted.unconstrained_muon_force_eV_per_A is None


def test_host_constrained_but_free_muon_still_reports_unconstrained_muon_force(
    tmp_path: Path,
) -> None:
    output = _write(
        tmp_path,
        "frozen_host_free_muon.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                "******************** Forces ********************",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.00000      0.30000     -0.40000 *",
                "************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )

    parsed = parse_castep_output(output)
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.0, 0.3, -0.4))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.5)


def test_plain_force_row_supports_colon_species_and_consd_and_multiple_muons_return_none(
    tmp_path: Path,
) -> None:
    plain = _write(
        tmp_path,
        "plain_muon.castep",
        "\n".join(
            [
                "*** Forces ***",
                "1 Si    0.1  0.0  0.0",
                "1 H:mu  0.0  0.6  0.8",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(plain)
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.0, 0.6, 0.8))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(1.0)

    two_muons = _write(
        tmp_path,
        "two_muons.castep",
        "\n".join(
            [
                "*** Forces ***",
                " * H:mu            1      0.10000      0.00000      0.00000 *",
                " * H:mu            2      0.20000      0.00000      0.00000 *",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed_two = parse_castep_output(two_muons)
    assert len(parsed_two.forces) == 2
    assert parsed_two.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_two.unconstrained_muon_force_eV_per_A is None


@pytest.mark.parametrize(
    "header",
    [
        "**************** DM correction to forces ****************",
        "**************** Ewald Forces ****************",
        "**************** Local Forces ****************",
        "**************** Non-local Forces ****************",
        "**************** Dispersion Forces ****************",
        "**************** Symmetrised Ewald Forces ****************",
        "**************** Unconstrained Dispersion Forces ****************",
        "**************** Forces (Ewald) ****************",
    ],
)
def test_partial_and_component_force_tables_do_not_qualify_as_unconstrained_muon_force(
    tmp_path: Path, header: str
) -> None:
    only_component = _write(
        tmp_path,
        "component_only.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                header,
                " *                Cartesian components (eV/A)                    *",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "******************************************************************",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(only_component)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None

    # A component table in the same step before, between, or after total tables must
    # neither masquerade as a total force nor discard the step's total force table.
    same_step = _write(
        tmp_path,
        "component_with_total.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                header,
                " * H:mu            1      9.00000      0.00000      0.00000 *",
                "******************** Unsymmetrised Forces ********************",
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                header,
                " * H:mu            1      8.00000      0.00000      0.00000 *",
                "**************** Constrained Symmetrised Forces ****************",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed_same = parse_castep_output(same_step)
    assert parsed_same.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.3, 0.4, 0.0))
    assert parsed_same.unconstrained_muon_force_eV_per_A == pytest.approx(0.5)


@pytest.mark.parametrize(
    "header",
    [
        "******************** Forces ********************",
        "******************** Symmetrised Forces ********************",
        "******************** Unsymmetrised Forces ********************",
        "******************** Total Forces ********************",
        "**************** Unconstrained Forces ****************",
        "**************** Unconstrained Symmetrised Forces ****************",
        "******************** Forces (eV/A) ********************",
    ],
)
def test_total_force_headers_qualify_for_unconstrained_muon_force(
    tmp_path: Path, header: str
) -> None:
    output = _write(
        tmp_path,
        "total_forces.castep",
        "\n".join(
            [
                "Final energy = -10.0 eV",
                header,
                " * H:mu            1      0.30000      0.40000      0.00000 *",
                "Total time = 1.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(output)
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.3, 0.4, 0.0))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.5)


@pytest.mark.parametrize(
    "section_boundary",
    [
        " +                           Vibrational Frequencies                          +",
        " ****************** Dynamical Matrix ******************",
        " ****************** Phonon Frequencies ******************",
        " ****************** Force Constants ******************",
    ],
)
def test_phonon_perturbation_forces_do_not_pair_with_final_constrained_summary(
    tmp_path: Path, section_boundary: str
) -> None:
    # Case 1: Perturbation header precedes displaced forces, then summary header, then constrained only.
    after_pert = _write(
        tmp_path,
        "phonon_pert_after.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                " Perturbation    1 (of    3): H:mu  1 X at q=( 0.000, 0.000, 0.000):    12.34s",
                "******************** Forces ********************",
                " * H:mu            1      0.90000      0.00000      0.00000 *",
                section_boundary,
                "**************** Constrained Symmetrised Forces ****************",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "Total time = 50.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(after_pert)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None

    # Case 2: Displaced forces precede the Perturbation timing line, followed by constrained summary.
    before_pert = _write(
        tmp_path,
        "phonon_pert_before.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                "******************** Forces ********************",
                " * H:mu            1      0.90000      0.00000      0.00000 *",
                " Perturbation    1 (of    3): H:mu  1 X at q=( 0.000, 0.000, 0.000):    12.34s",
                section_boundary,
                "**************** Constrained Symmetrised Forces ****************",
                " * H:mu            1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                "Total time = 50.0 s",
                "",
            ]
        ),
    )
    parsed_before = parse_castep_output(before_pert)
    assert parsed_before.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_before.unconstrained_muon_force_eV_per_A is None


def test_phonon_run_extracts_final_undisplaced_forces_and_ignores_perturbation_and_output_filenames(
    tmp_path: Path,
) -> None:
    # A run stopped inside a perturbation must not expose displaced perturbation forces.
    mid_pert = _write(
        tmp_path,
        "mid_perturbation.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                " Perturbation    1 (of    3): H:mu  1 X at q=( 0.000, 0.000, 0.000):    12.34s",
                "******************** Forces ********************",
                " * H:mu            1      0.90000      0.00000      0.00000 *",
                "",
            ]
        ),
    )
    parsed_mid = parse_castep_output(mid_pert)
    assert parsed_mid.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed_mid.unconstrained_muon_force_eV_per_A is None

    # After Vibrational Frequencies, the undisplaced final Forces table IS extracted, and
    # trailing filenames containing 'phonon' do not act as a step boundary.
    completed = _write(
        tmp_path,
        "phonon_complete.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                " Perturbation    1 (of    3): H:mu  1 X at q=( 0.000, 0.000, 0.000):    12.34s",
                "******************** Forces ********************",
                " * H:mu            1      0.90000      0.00000      0.00000 *",
                " +                           Vibrational Frequencies                          +",
                "******************** Forces ********************",
                " * Si              1      0.00000(cons'd) 0.00000(cons'd) 0.00000(cons'd) *",
                " * H:mu            1      0.03000      0.04000      0.00000 *",
                "Writing phonon data to si_muon_phonon.phonon",
                "Writing model to si_muon_phonon.check",
                "Total time = 60.0 s",
                "",
            ]
        ),
    )
    parsed_done = parse_castep_output(completed)
    assert parsed_done.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.03, 0.04, 0.0))
    assert parsed_done.unconstrained_muon_force_eV_per_A == pytest.approx(0.05)


def test_post_force_scf_filenames_do_not_trigger_step_boundary(tmp_path: Path) -> None:
    # Real CASTEP writes seednames like si-scf1.check / si.scf2.castep_bin after the final
    # Forces table; unanchored SCF regexes must not treat those lines as a new SCF step.
    with_scf_filenames = _write(
        tmp_path,
        "scf_filenames.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                "Final energy = -10.0 eV",
                "******************** Forces ********************",
                " * H:mu            1      0.03000      0.04000      0.00000 *",
                "************************************************",
                "Writing analysis data to si.scf2.castep_bin",
                "Writing model to si-scf1.check",
                "Total time = 10.0 s",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(with_scf_filenames)
    assert parsed.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.03, 0.04, 0.0))
    assert parsed.unconstrained_muon_force_eV_per_A == pytest.approx(0.05)

    # Genuine anchored SCF rows after a force table still start a new step and return None.
    for scf_line in (
        "  SCF iteration 2",
        "      1    -10.100000   <-- SCF",
    ):
        interrupted = _write(
            tmp_path,
            "scf_after_forces.castep",
            "\n".join(
                [
                    "Final energy = -10.0 eV",
                    "******************** Forces ********************",
                    " * H:mu            1      0.03000      0.04000      0.00000 *",
                    "************************************************",
                    scf_line,
                    "",
                ]
            ),
        )
        parsed_interrupted = parse_castep_output(interrupted)
        assert parsed_interrupted.unconstrained_muon_force_vector_eV_per_A is None, scf_line
        assert parsed_interrupted.unconstrained_muon_force_eV_per_A is None, scf_line


@pytest.mark.parametrize(
    "entry_banner",
    [
        "  Parallel strategy changed for perturbation using 4 k-points",
        "  | Finite displacement phonon requirements              64.1 MB         0.0 MB |",
    ],
)
def test_pre_perturbation_entry_banners_suppress_displaced_perturbation_forces(
    tmp_path: Path, entry_banner: str
) -> None:
    # Verbose IPRINT>=2 run stops during Perturbation 1 after printing displaced forces
    # and before the Perturbation 1 completion timing line is written.
    interrupted = _write(
        tmp_path,
        "verbose_pert1_stopped.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                entry_banner,
                "******************** Forces ********************",
                " * H:mu            1      0.95000      0.00000      0.00000 *",
                "",
            ]
        ),
    )
    parsed = parse_castep_output(interrupted)
    assert parsed.unconstrained_muon_force_vector_eV_per_A is None
    assert parsed.unconstrained_muon_force_eV_per_A is None

    # Once Vibrational Frequencies finishes the perturbation phase, the final undisplaced
    # Forces table is still extracted cleanly.
    completed = _write(
        tmp_path,
        "verbose_pert1_completed.castep",
        "\n".join(
            [
                "Run started: Wed, 01 Apr 2026 10:00:00 +0100",
                entry_banner,
                "******************** Forces ********************",
                " * H:mu            1      0.95000      0.00000      0.00000 *",
                " +                           Vibrational Frequencies                          +",
                "******************** Forces ********************",
                " * H:mu            1      0.03000      0.04000      0.00000 *",
                "Total time = 60.0 s",
                "",
            ]
        ),
    )
    parsed_done = parse_castep_output(completed)
    assert parsed_done.unconstrained_muon_force_vector_eV_per_A == pytest.approx((0.03, 0.04, 0.0))
    assert parsed_done.unconstrained_muon_force_eV_per_A == pytest.approx(0.05)


# --- Memory estimate and parallel layout ------------------------------------------


def test_memory_report_reads_the_complete_table_not_a_later_partial_one(
    tmp_path: Path,
) -> None:
    text = (
        memory_run_text(processes=8, kpoints=4, total="780.6 MB")
        + "Final energy, E             =  -340.6018153772     eV\n"
        + partial_table("102.8 MB")
    )

    report = parse_castep_memory_report(_write(tmp_path, "si.castep", text))

    assert report == CastepMemoryReport("780.6 MB", kpoint_count=4, process_count=8)


def test_memory_report_takes_the_memory_column_not_the_disk_column(tmp_path: Path) -> None:
    path = _write(tmp_path, "si.castep", RUN_BANNER + complete_table("1.5 GB", disk="9.9 GB"))

    assert parse_castep_memory_report(path).memory_per_process == "1.5 GB"


def test_memory_report_reads_only_the_last_run_of_an_appended_file(tmp_path: Path) -> None:
    first = memory_run_text(processes=2, kpoints=10, total="500.0 MB")
    last = memory_run_text(processes=16, kpoints=4, total="900.0 MB")

    report = parse_castep_memory_report(_write(tmp_path, "si.castep", first + last))

    assert report == CastepMemoryReport("900.0 MB", kpoint_count=4, process_count=16)


def test_a_continued_run_without_its_own_complete_table_has_no_estimate() -> None:
    # The fixture's second run continues from a checkpoint and prints only a
    # partial table; the first run's complete table belongs to another attempt.
    report = parse_castep_memory_report(Path("tests/fixtures/geometry/Si2_lbfgs.castep"))

    assert report == CastepMemoryReport(None, kpoint_count=4, process_count=2)


def test_a_restart_killed_before_run_started_does_not_report_the_previous_run(
    tmp_path: Path,
) -> None:
    fixture = Path("tests/fixtures/geometry/Si2_lbfgs.castep").read_text(encoding="utf-8")
    second_run = fixture.index(" Run started:", fixture.index(" Run started:") + 1)
    path = _write(tmp_path, "si.castep", fixture[:second_run])

    assert parse_castep_memory_report(path) == CastepMemoryReport()


def test_a_run_killed_before_the_table_has_no_estimate(tmp_path: Path) -> None:
    path = _write(tmp_path, "si.castep", memory_run_text(processes=4, kpoints=None, total=None))

    assert parse_castep_memory_report(path) == CastepMemoryReport(process_count=4)


def test_a_table_cut_off_before_its_total_has_no_estimate(tmp_path: Path) -> None:
    cut = complete_table().split("|                                               ---")[0]
    path = _write(tmp_path, "si.castep", RUN_BANNER + kpoints_text(4) + cut)

    assert parse_castep_memory_report(path).memory_per_process is None


def test_a_run_on_one_core_prints_no_process_count(tmp_path: Path) -> None:
    path = _write(tmp_path, "si.castep", memory_run_text(processes=None, total="748.9 MB"))

    assert parse_castep_memory_report(path) == CastepMemoryReport("748.9 MB", kpoint_count=4)


def test_a_farmed_run_reports_its_farm_count(tmp_path: Path) -> None:
    path = _write(tmp_path, "si_farm001.castep", memory_run_text(processes=4, farms=2))

    report = parse_castep_memory_report(path)

    assert (report.process_count, report.farm_count) == (4, 2)


def test_older_outputs_give_the_process_count_in_their_own_words() -> None:
    # CASTEP 19.11 writes "Calculation parallelised over N processes." and
    # prints a second complete table for the phonon stage; the last one counts.
    report = parse_castep_memory_report(Path("tests/fixtures/alpha_n2/aN2_mu_phonon.castep"))

    assert report == CastepMemoryReport("971.9 MB", kpoint_count=4, process_count=180)


# --- Climbing image of a converged NEB run ---------------------------------------

_CLIMBING = " Using climbing image:        3\n"
_CONVERGED = " Convergence achieved in    3 iterations\n"


@pytest.mark.parametrize(
    ("text", "image"),
    [
        (_CLIMBING + _CLIMBING + _CONVERGED, 3),
        (_CLIMBING, None),
        (_CONVERGED, None),
        (_CLIMBING + _CLIMBING.replace("3", "4") + _CONVERGED, None),
        (RUN_BANNER + _CLIMBING + RUN_BANNER + _CLIMBING + _CONVERGED, 3),
        (RUN_BANNER + _CLIMBING + _CONVERGED + RUN_BANNER + _CLIMBING, None),
    ],
    ids=["converged", "unconverged", "no-image", "two-images", "restarted", "restart-unconverged"],
)
def test_the_climbing_image_is_read_from_the_last_converged_run(
    tmp_path: Path, text: str, image: int | None
) -> None:
    assert parse_converged_climbing_image(_write(tmp_path, "neb.castep", text)) == image


@pytest.mark.parametrize(
    ("raw", "tolerance"),
    [
        (0.02, 0.02),
        ("0.08 eV/ang", 0.08),
        (ValueWithUnit(0.001, "HA/BOHR"), 0.0514221),
        ({"value": 0.05, "unit": "eV/ang"}, 0.05),
        (ValueWithUnit(0.05, "furlong"), None),
        ("tight", None),
        (0.0, None),
        (None, None),
    ],
)
def test_a_force_tolerance_is_read_in_ev_per_angstrom(raw: object, tolerance: float | None) -> None:
    assert force_tolerance_to_ev_per_a(raw) == pytest.approx(tolerance, rel=1e-5)
