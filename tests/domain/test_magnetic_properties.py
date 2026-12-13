"""Tests for the readers of persisted magnetic metadata on ``Structure.properties``."""

from __future__ import annotations

from typing import Any

import pytest

from mufinder.domain.magnetic_properties import (
    MISMATCHED_SPIN_DATA,
    NON_COLLINEAR_SPIN_DATA,
    unusable_spin_data,
    atomic_spins_from_magnetic_moments,
    atomic_spins_from_structure,
    collinear_spins_from_structure,
    has_nonzero_spins,
    magnetic_moments_are_collinear,
    propagation_vector_from_structure,
)
from mufinder.domain.models import Structure


def _structure(species_count: int = 2, **properties: Any) -> Structure:
    return Structure(
        label="host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"] * species_count,
        fractional_positions=[[0.5 * index, 0.0, 0.0] for index in range(species_count)],
        properties=dict(properties),
    )


# has_nonzero_spins


def test_has_nonzero_spins_treats_none_and_all_zero_as_no_spins() -> None:
    assert has_nonzero_spins(None) is False
    assert has_nonzero_spins([]) is False
    assert has_nonzero_spins([0.0, -0.0, 1e-13]) is False
    assert has_nonzero_spins([0.0, -2.0]) is True


def test_has_nonzero_spins_honours_an_explicit_tolerance() -> None:
    assert has_nonzero_spins([0.05], tolerance=0.1) is False
    assert has_nonzero_spins([0.5], tolerance=0.1) is True


# magnetic_moments_are_collinear


def test_parallel_and_antiparallel_moments_are_collinear() -> None:
    moments = [{"vector": [0.0, 0.0, 2.6]}, {"vector": [0.0, 0.0, -2.6]}, {"vector": [0, 0, 1]}]

    assert magnetic_moments_are_collinear({"moments": moments}) is True


def test_moments_rounded_to_a_few_decimals_are_collinear() -> None:
    moments = [{"vector": [0.577, 0.577, 0.577]}, {"vector": [-0.5774, -0.5774, -0.5773]}]

    assert magnetic_moments_are_collinear({"moments": moments}) is True


def test_moments_along_different_axes_are_not_collinear() -> None:
    moments = [{"vector": [1.0, 0.0, 0.0]}, {"vector": [0.0, 1.0, 0.0]}]

    assert magnetic_moments_are_collinear({"moments": moments}) is False


def test_collinearity_ignores_zero_and_malformed_moments() -> None:
    moments = [
        {"vector": [0.0, 0.0, 0.0]},
        {"vector": ["x", 0.0, 1.0]},
        {"vector": [1.0, 0.0]},
        "not a moment",
        {"vector": [0.0, 0.0, 1.0]},
    ]

    assert magnetic_moments_are_collinear({"moments": moments}) is True
    assert magnetic_moments_are_collinear({}) is True


# atomic_spins_from_magnetic_moments


def test_moment_spins_skip_malformed_moments_and_honour_atom_index() -> None:
    magnetic = {
        "moments": [
            "not-a-dict",
            {"atom_index": "x", "vector": [0, 0, 1]},
            {"atom_index": 99, "vector": [0, 0, 1]},
            {"atom_index": 0, "vector": [0, 0]},
            {"atom_index": 0, "vector": "nope"},
            {"atom_index": 0, "vector": [0, 0, "bad"]},
            {"atom_index": 0, "vector": [0, 0, 4.0]},
        ]
    }

    assert atomic_spins_from_magnetic_moments(magnetic, atom_count=1) == pytest.approx([4.0])


def test_moment_spins_are_none_without_a_numeric_moment() -> None:
    assert atomic_spins_from_magnetic_moments({}, atom_count=2) is None
    assert atomic_spins_from_magnetic_moments({"moments": []}, atom_count=2) is None
    assert (
        atomic_spins_from_magnetic_moments({"moments": [{"vector": [0, 0, "x"]}]}, atom_count=2)
        is None
    )


def test_moment_spins_report_all_zero_moments_as_spins_not_none() -> None:
    magnetic = {"moments": [{"vector": [1.0, 0.0, 0.0]}]}

    assert atomic_spins_from_magnetic_moments(magnetic, atom_count=2) == [0.0, 0.0]


def test_moment_spins_place_by_atom_index_only_when_asked() -> None:
    magnetic = {"moments": [{"atom_index": 1, "vector": [0, 0, 3.0]}, {"vector": [0, 0, -1.0]}]}

    assert atomic_spins_from_magnetic_moments(magnetic, atom_count=3) == [0.0, -1.0, 0.0]
    assert atomic_spins_from_magnetic_moments(magnetic, atom_count=3, honour_atom_index=False) == [
        3.0,
        -1.0,
        0.0,
    ]


# atomic_spins_from_structure


def test_structure_spins_pad_to_the_species_count_by_default() -> None:
    structure = _structure(3, magnetic_structure={"moments": [{"vector": [0, 0, 2.5]}]})

    assert atomic_spins_from_structure(structure) == [2.5, 0.0, 0.0]


def test_structure_spins_honour_an_explicit_atom_count() -> None:
    moments = [{"vector": [0, 0, 1.0]}, {"vector": [0, 0, 2.0]}, {"vector": [0, 0, 3.0]}]
    structure = _structure(2, magnetic_structure={"moments": moments})

    assert atomic_spins_from_structure(structure, atom_count=4) == [1.0, 2.0, 3.0, 0.0]
    assert atomic_spins_from_structure(structure, atom_count=1) == [1.0]


def test_structure_spins_place_moments_in_list_order_ignoring_atom_index() -> None:
    structure = _structure(
        2, magnetic_structure={"moments": [{"atom_index": 1, "vector": [0, 0, 5.0]}]}
    )

    assert atomic_spins_from_structure(structure) == [5.0, 0.0]


def test_structure_spins_are_none_without_magnetic_structure_or_numeric_moments() -> None:
    assert atomic_spins_from_structure(_structure()) is None
    assert atomic_spins_from_structure(_structure(magnetic_structure="not-a-dict")) is None
    assert (
        atomic_spins_from_structure(_structure(magnetic_structure={"moments": [{"vector": None}]}))
        is None
    )


# propagation_vector_from_structure


def test_propagation_vector_prefers_the_top_level_property() -> None:
    structure = _structure(
        propagation_vector=[0.5, 0.0, 0.0],
        magnetic_structure={"propagation_vector": [0.0, 0.0, 0.25]},
    )

    assert propagation_vector_from_structure(structure) == (0.5, 0.0, 0.0)
    assert propagation_vector_from_structure(structure, strict=True) == (0.5, 0.0, 0.0)


def test_propagation_vector_falls_back_to_magnetic_structure_then_zero() -> None:
    assert propagation_vector_from_structure(
        _structure(magnetic_structure={"propagation_vector": [0, 0, 0.25]})
    ) == (
        0.0,
        0.0,
        0.25,
    )
    assert propagation_vector_from_structure(_structure()) == (0.0, 0.0, 0.0)
    assert propagation_vector_from_structure(_structure(), strict=True) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("stored", "lenient", "strict"),
    [
        ([0.5], (0.5, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ([0.5, "x", 0.25], (0.5, 0.0, 0.25), (0.0, 0.0, 0.0)),
        ([0.1, 0.2, 0.3, 0.4], (0.1, 0.2, 0.3), (0.0, 0.0, 0.0)),
        (["0.5", 0, 0], (0.5, 0.0, 0.0), (0.5, 0.0, 0.0)),
        ("0.5 0 0", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ({"x": 1}, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        (7, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ],
    ids=[
        "short",
        "non-numeric-component",
        "long",
        "numeric-strings",
        "string",
        "mapping",
        "scalar",
    ],
)
def test_propagation_vector_lenient_and_strict_readings(
    stored: object,
    lenient: tuple[float, float, float],
    strict: tuple[float, float, float],
) -> None:
    structure = _structure(propagation_vector=stored)

    assert propagation_vector_from_structure(structure) == lenient
    assert propagation_vector_from_structure(structure, strict=True) == strict


# collinear_spins_from_structure


def test_collinear_spins_reads_atomic_spins_initial_moments_and_magnetic_structure() -> None:
    assert collinear_spins_from_structure(_structure(2, atomic_spins=[2.5, -2.5])) == [2.5, -2.5]
    assert collinear_spins_from_structure(_structure(2, initial_magnetic_moments=[3.0, -3.0])) == [
        3.0,
        -3.0,
    ]

    # Falls back to initial_magnetic_moments if atomic_spins has wrong length or non-numeric entries.
    assert collinear_spins_from_structure(
        _structure(2, atomic_spins=[1.0], initial_magnetic_moments=[2.0, -2.0])
    ) == [2.0, -2.0]
    assert collinear_spins_from_structure(
        _structure(2, atomic_spins=[True, False], initial_magnetic_moments=[2.0, -2.0])
    ) == [2.0, -2.0]

    # Reads collinear z-axis, in-plane x-axis, and tilted [111] magnetic_structure moments.
    z_mag = _structure(
        3,
        magnetic_structure={
            "moments": [
                {"atom_index": 0, "vector": [0.0, 0.0, 3.0]},
                {"atom_index": 2, "vector": [0.0, 0.0, -3.0]},
            ]
        },
    )
    assert collinear_spins_from_structure(z_mag) == pytest.approx([3.0, 0.0, -3.0])

    x_mag = _structure(
        3,
        magnetic_structure={
            "moments": [
                {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                {"atom_index": 2, "vector": [-3.0, 0.0, 0.0]},
            ]
        },
    )
    assert collinear_spins_from_structure(x_mag) == pytest.approx([3.0, 0.0, -3.0])

    tilted_mag = _structure(
        2,
        magnetic_structure={
            "moments": [
                {"vector": [1.0, 1.0, 1.0]},
                {"vector": [-1.0, -1.0, -1.0]},
            ]
        },
    )
    assert collinear_spins_from_structure(tilted_mag) == pytest.approx([3.0**0.5, -(3.0**0.5)])

    # Zero atomic_spins falls back to nonzero magnetic_structure unless supercell_asset is present.
    assert collinear_spins_from_structure(
        _structure(
            2,
            atomic_spins=[0.0, 0.0],
            magnetic_structure={"moments": [{"vector": [0.0, 0.0, 2.0]}]},
        )
    ) == pytest.approx([2.0, 0.0])
    assert collinear_spins_from_structure(
        _structure(
            2,
            atomic_spins=[0.0, 0.0],
            supercell_asset={"source": "explicit"},
            magnetic_structure={"moments": [{"vector": [0.0, 0.0, 2.0]}]},
        )
    ) == [0.0, 0.0]

    # Non-collinear magnetic_structure returns None even when scalar spins are attached.
    noncollinear = _structure(
        2,
        atomic_spins=[2.0, -2.0],
        magnetic_structure={
            "moments": [
                {"atom_index": 0, "vector": [3.0, 0.0, 0.0]},
                {"atom_index": 1, "vector": [0.0, 3.0, 0.0]},
            ]
        },
    )
    assert collinear_spins_from_structure(noncollinear) is None
    assert collinear_spins_from_structure(_structure(2)) is None


@pytest.mark.parametrize(
    ("properties", "expected"),
    [
        # No spins, and all-zero spins of the right length: nothing to report.
        ({}, ""),
        ({"atomic_spins": [0.0, 0.0]}, ""),
        # The selected list wins over an unused one of the wrong length.
        ({"atomic_spins": [0.0, 0.0], "initial_magnetic_moments": [1.0]}, ""),
        ({"atomic_spins": [2.0]}, MISMATCHED_SPIN_DATA),
        ({"initial_magnetic_moments": [1.0, 1.0, 1.0]}, MISMATCHED_SPIN_DATA),
        # A wrong-length list of zeros has no spin to lose.
        ({"atomic_spins": [0.0]}, ""),
        (
            {
                "magnetic_structure": {
                    "moments": [{"vector": [1.0, 0.0, 0.0]}, {"vector": [0.0, 1.0, 0.0]}]
                }
            },
            NON_COLLINEAR_SPIN_DATA,
        ),
    ],
)
def test_unusable_spin_data_says_why_spins_cannot_be_used(
    properties: dict[str, Any], expected: str
) -> None:
    structure = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        properties=properties,
    )

    assert unusable_spin_data(structure) == expected
