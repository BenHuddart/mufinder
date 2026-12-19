"""Tests for the convergence sweep key codecs and configuration."""

from __future__ import annotations

from dataclasses import fields

import pytest

from mufinder.app.convergence_types import (
    CUTOFF_KEY_CODEC,
    KPOINT_GRID_CODEC,
    ConvergenceConfig,
    group_sweep_overrides,
    parse_kpoint_grid,
    shared_sweep_params,
)


def test_cutoff_codec_round_trips_table_text_and_state() -> None:
    assert CUTOFF_KEY_CODEC.parse("300") == 300.0
    assert CUTOFF_KEY_CODEC.format(300.0) == "300"
    assert CUTOFF_KEY_CODEC.describe(412.5) == "412.5 eV"
    assert CUTOFF_KEY_CODEC.to_state(300) == 300.0
    assert CUTOFF_KEY_CODEC.normalize("360") == 360.0


@pytest.mark.parametrize(
    ("raw", "key", "text"),
    [
        ("500.123456789", 500.123456789, "500.123456789"),
        ("0500.0", 500.0, "500"),
        # Twelve significant figures, as a CASTEP input and a job name write a cutoff.
        ("500.12345678901234", 500.123456789, "500.123456789"),
        (360.00000000000006, 360.0, "360"),
    ],
)
def test_cutoff_codec_keys_a_cutoff_as_the_column_shows_it(
    raw: object, key: float, text: str
) -> None:
    assert CUTOFF_KEY_CODEC.coerce_shown(raw) == key
    assert CUTOFF_KEY_CODEC.parse(str(raw)) == key
    assert CUTOFF_KEY_CODEC.format(key) == text
    assert CUTOFF_KEY_CODEC.parse(text) == key
    assert CUTOFF_KEY_CODEC.describe(key) == f"{text} eV"


def test_a_cutoff_from_a_job_or_definition_keeps_every_figure() -> None:
    # Only the page's rows are keyed as shown; a definition's or job's cutoff
    # is matched as stored, as its job mapping was written.
    assert CUTOFF_KEY_CODEC.coerce(360.00000000000006) == 360.00000000000006
    assert CUTOFF_KEY_CODEC.coerce_shown("abc") is None
    assert KPOINT_GRID_CODEC.coerce_shown([5, 5, 5]) == (5, 5, 5)
    assert KPOINT_GRID_CODEC.coerce_shown([0, 1, 1]) is None


def test_cutoff_codec_coerce_rejects_non_numbers() -> None:
    assert CUTOFF_KEY_CODEC.coerce("abc") is None
    assert CUTOFF_KEY_CODEC.coerce(None) is None
    with pytest.raises(ValueError):
        CUTOFF_KEY_CODEC.parse("abc")


@pytest.mark.parametrize(
    ("cutoff", "accepted"),
    [
        (-50.0, False),
        (0.0, False),
        (0.999, False),
        (1.0, True),
        (10_000.0, True),
        (10_001.0, False),
    ],
)
def test_cutoff_codec_accepts_the_generator_range_only(cutoff: float, accepted: bool) -> None:
    # Parsed and saved either way, so a saved row reopens as it was.
    assert CUTOFF_KEY_CODEC.parse(CUTOFF_KEY_CODEC.format(cutoff)) == cutoff
    assert CUTOFF_KEY_CODEC.coerce(cutoff) == cutoff
    assert CUTOFF_KEY_CODEC.in_range(cutoff) is accepted


@pytest.mark.parametrize(
    ("grid", "accepted"),
    [((1, 1, 1), True), ((9999, 2, 2), True), ((10_000, 1, 1), False), ((2, 2, 10_000), False)],
)
def test_kpoint_codec_accepts_the_grid_dialog_range_only(
    grid: tuple[int, int, int], accepted: bool
) -> None:
    assert KPOINT_GRID_CODEC.parse(KPOINT_GRID_CODEC.format(grid)) == grid
    assert KPOINT_GRID_CODEC.coerce(list(grid)) == grid
    assert KPOINT_GRID_CODEC.in_range(grid) is accepted


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2 x 2 x 1", (2, 2, 1)),
        ("2x2x1", (2, 2, 1)),
        ("2, 2, 1", (2, 2, 1)),
        (" 2 2 1 ", (2, 2, 1)),
        ("4 4 6", (4, 4, 6)),
        ("4x4x6", (4, 4, 6)),
        ("4×4×6", (4, 4, 6)),
        ("4 × 4 × 6", (4, 4, 6)),
    ],
)
def test_kpoint_grid_parse_accepts_any_separator(text: str, expected: tuple[int, int, int]) -> None:
    assert parse_kpoint_grid(text) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("2 x 2", "exactly three integers"),
        ("2 x 2 x 2 x 2", "exactly three integers"),
        ("0 x 2 x 2", "positive integers"),
    ],
)
def test_kpoint_grid_parse_rejects_malformed_grids(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_kpoint_grid(text)


def test_kpoint_codec_normalises_lists_and_tuples_and_writes_lists() -> None:
    assert KPOINT_GRID_CODEC.normalize([3, 3, 2]) == (3, 3, 2)
    assert KPOINT_GRID_CODEC.normalize((3.0, 3.0, 2.0)) == (3, 3, 2)
    assert KPOINT_GRID_CODEC.format((3, 3, 2)) == "3×3×2"
    assert KPOINT_GRID_CODEC.describe((3, 3, 2)) == "3×3×2"
    assert KPOINT_GRID_CODEC.to_state((3, 3, 2)) == [3, 3, 2]


@pytest.mark.parametrize("raw", ["3x3x2", [3, 3], [3, 0, 2], [3, "a", 2], None])
def test_kpoint_codec_coerce_rejects_what_is_not_a_grid(raw: object) -> None:
    assert KPOINT_GRID_CODEC.coerce(raw) is None


def test_convergence_config_holds_every_sweep_in_sweep_values() -> None:
    cutoff = ConvergenceConfig(sweep_values=(300.0, 400.0))
    kpoint = ConvergenceConfig(sweep_parameter="kpoint_mp_grid", sweep_values=((2, 2, 2),))

    assert cutoff.sweep_values == (300.0, 400.0)
    assert kpoint.sweep_values == ((2, 2, 2),)
    assert "cutoff_energies" not in {field.name for field in fields(ConvergenceConfig)}
    with pytest.raises(TypeError):
        ConvergenceConfig(cutoff_energies=(300.0,))  # type: ignore[call-arg]


def test_convergence_config_rejects_an_unknown_sweep_parameter() -> None:
    with pytest.raises(ValueError, match="sweep_parameter"):
        ConvergenceConfig(sweep_parameter="smearing_width")


def test_shared_sweep_params_keeps_common_values_and_adds_the_task() -> None:
    shared = shared_sweep_params(
        [
            {"xc_functional": "PBE", "max_scf_cycles": 80},
            {"xc_functional": "PBE", "max_scf_cycles": 120},
        ],
        defaults={"xc_functional": "LDA"},
        workflow_stage="convergence_cutoff",
    )

    assert shared == {"xc_functional": "PBE", "task": "SINGLEPOINT"}


def test_shared_sweep_params_with_no_points_is_the_defaults() -> None:
    defaults = {"xc_functional": "LDA"}

    shared = shared_sweep_params([], defaults=defaults, workflow_stage="convergence_cutoff")

    assert shared == defaults
    assert shared is not defaults


def test_group_sweep_overrides_groups_keys_that_differ_alike() -> None:
    shared = {"task": "SINGLEPOINT", "xc_functional": "PBE"}
    effective = {
        300.0: {**shared, "max_scf_cycles": 80},
        360.0: {**shared, "max_scf_cycles": 120},
        420.0: {**shared, "max_scf_cycles": 80},
        480.0: dict(shared),
    }

    overrides = group_sweep_overrides((300.0, 360.0, 420.0, 480.0), effective, shared)

    assert overrides == {
        frozenset({300.0, 420.0}): {"max_scf_cycles": 80},
        frozenset({360.0}): {"max_scf_cycles": 120},
    }
