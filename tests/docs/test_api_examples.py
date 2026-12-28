"""The worked examples on the ``Using MuFinder as a library`` page run.

``docs/api/using_mufinder.rst`` includes each script under ``docs/api/examples``
verbatim, so these tests run the scripts as a reader would: in a fresh process,
from the repository root (the parsing example reads a fixture by relative
path), against the installed package. Each test checks one stable line of the
script's output.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = PROJECT_ROOT / "docs" / "api" / "examples"

# Each script runs in well under a second; the limit only stops a hung run.
RUN_TIMEOUT_S = 60

# Windows' usual encoding for redirected output, used on every platform so that an
# example printing a character it lacks fails everywhere.
OUTPUT_ENCODING = "cp1252"


def _run_example(name: str) -> list[str]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLES / name)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        encoding=OUTPUT_ENCODING,
        env={**os.environ, "PYTHONIOENCODING": OUTPUT_ENCODING},
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return [line.strip() for line in completed.stdout.splitlines()]


def test_parse_castep_output_example_prints_the_final_energy() -> None:
    lines = _run_example("parse_castep_output.py")

    assert "Final energy: -340.953754 eV" in lines
    assert "Final enthalpy: -340.953487 eV" in lines
    assert "Geometry converged: True" in lines


def test_generate_muon_sites_example_is_reproducible_from_its_seed() -> None:
    lines = _run_example("generate_muon_sites.py")

    assert "Generated 5 sites" in lines
    assert "Random Site 1  0.6394 0.0250 0.2750" in lines


def test_dipolar_field_example_matches_the_documented_iron_ferromagnet() -> None:
    pytest.importorskip("muesr")
    pytest.importorskip("mulfc")

    lines = _run_example("dipolar_field.py")

    # docs/user_guide/magnetic_fields_theory.rst, "Ferromagnet", octahedral site.
    assert "Dipolar Bz: -0.9260 T" in lines
    assert "Lorentz Bz: 0.7245 T" in lines
    assert "Total Bz: -0.2015 T" in lines


def test_magnetic_structure_export_example_builds_the_antiferromagnet() -> None:
    lines = _run_example("magnetic_structure_export.py")

    assert "Atoms: 16 Fe16" in lines
    assert "Moments along c: [-2.2, 2.2] muB" in lines
    assert "MnSi q (r.l.u.): (0.0147, 0.0147, 0.0147)" in lines


def test_polarisation_example_finds_the_iron_precession_line() -> None:
    pytest.importorskip("muesr")
    pytest.importorskip("mulfc")

    lines = _run_example("polarisation.py")

    assert "|B| at each site: 0.2015 T, 0.2015 T, 2.5766 T" in lines
    assert "Zero-field P(0): 1.000" in lines
    # gamma_mu / 2 pi x 0.2015 T = 27.31 MHz, on the spectrum's 0.0625 MHz grid.
    assert "Spectrum peak: 27.30 MHz, 0.201 T" in lines


def test_dynamics_example_shows_the_tail_and_motional_narrowing() -> None:
    lines = _run_example("dynamics.py")

    assert "nu = 0.0 us^-1: G(10 us) = 0.333" in lines
    assert "Largest difference from Abragam at nu = 5 us^-1: 0.0034" in lines


def test_demagnetizing_tensor_example_matches_the_closed_form_prism() -> None:
    lines = _run_example("demagnetizing_tensor.py")

    assert "Fourier N: [0.1756 0.1756 0.6487]" in lines
    assert "Aharoni N: [0.1747 0.1747 0.6506]" in lines
    assert "Tr N: 1.000000, FFT box: (80, 80, 40)" in lines
