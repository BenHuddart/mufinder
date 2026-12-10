"""Shared fixtures for workflow expansion tests."""

from __future__ import annotations

import pytest

from mufinder.workflow.bridge import structure_to_spec
from mufinder.workflow.types import StructureSpec
from tests.support.structures import host_structure


@pytest.fixture
def interleaved_muon_structure_spec() -> StructureSpec:
    """Interleaved multi-species host with both host H and muon H:mu."""

    structure = host_structure(
        label="FeOH_mu",
        lattice=5.0,
        species=("Fe", "O", "H", "Fe", "H:mu", "O"),
        positions=(
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.1, 0.1, 0.1),
            (0.5, 0.5, 0.5),
            (0.25, 0.25, 0.25),
            (0.0, 0.5, 0.5),
        ),
    )
    return structure_to_spec(structure)
