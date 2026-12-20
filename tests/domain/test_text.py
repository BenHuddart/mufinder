from __future__ import annotations

import pytest

from mufinder.domain.text import (
    UNIT_CELL_TEXT,
    KeptFolder,
    dimensions_text,
    file_stem,
    folder_outcome_status,
    folder_phrase,
    grid_text,
    kept_folders_message,
    listed,
    natural_sort_key,
    plural,
    quote_control,
    space_group_text,
    submission_failures_summary,
    supercell_text,
    wrap_tooltip_text,
)


@pytest.mark.parametrize(
    ("n", "expected"),
    [(0, "0 jobs"), (1, "1 job"), (2, "2 jobs"), (12, "12 jobs"), (-1, "-1 jobs")],
)
def test_plural_adds_an_s_unless_the_count_is_one(n: int, expected: str) -> None:
    assert plural(n, "job") == expected


def test_plural_uses_the_given_plural_form() -> None:
    assert plural(1, "analysis", "analyses") == "1 analysis"
    assert plural(3, "analysis", "analyses") == "3 analyses"
    assert plural(0, "directory", "directories") == "0 directories"


def test_plural_makes_a_following_verb_agree() -> None:
    assert plural(1, "job was", "jobs were") == "1 job was"
    assert plural(4, "job was", "jobs were") == "4 jobs were"


def test_natural_sort_key_compares_numbers_as_numbers_and_ignores_case() -> None:
    labels = ["site_10", "Site_2", "site_1", "mu", "site_2b"]

    assert sorted(labels, key=natural_sort_key) == ["mu", "site_1", "Site_2", "site_2b", "site_10"]


def test_natural_sort_key_keeps_non_decimal_digits_as_text() -> None:
    assert natural_sort_key("Mu¹²_3") == ((1, "mu¹²_"), (0, 3))


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("P4_2/mnm", "P4₂/mnm"), ("P6_3mc", "P6₃mc"), ("Fm-3m", "Fm-3m"), ("P2_12_12_1", "P2₁2₁2₁")],
)
def test_space_group_text_writes_screw_axes_as_subscripts(symbol: str, expected: str) -> None:
    assert space_group_text(symbol) == expected


def test_plain_error_drops_the_errno_and_the_path() -> None:
    import errno

    from mufinder.domain.text import plain_error

    assert plain_error(PermissionError(errno.EACCES, "Permission denied", "/a/b")) == (
        "permission denied"
    )
    assert plain_error(FileNotFoundError(errno.ENOENT, "No such file", "/a/b")) == (
        "it is no longer there"
    )
    assert plain_error(OSError(errno.ENAMETOOLONG, "File name too long", "/a/b")) == (
        "the path is too long"
    )
    too_long = FileNotFoundError(errno.ENOENT, "The filename or extension is too long")
    too_long.winerror = 206
    assert plain_error(too_long) == "the path is too long"
    assert plain_error(OSError(errno.ENOSPC, "No space left on device", "/a/b")) == (
        "no space left on device"
    )
    assert plain_error(ValueError("Unknown block FOO.")) == "Unknown block FOO"


def test_listed_joins_items_as_a_sentence_lists_them() -> None:
    assert listed([]) == ""
    assert listed(["a"]) == "a"
    assert listed(["a", "b"]) == "a and b"
    assert listed(["a", "b", "c"]) == "a, b and c"


def test_folder_phrase_agrees_with_the_number_of_folders_and_sorts_them() -> None:
    assert folder_phrase("kept", ["a"]) == "kept folder 'a'"
    assert folder_phrase("deleted", ["b", "a"]) == "deleted folders 'a' and 'b'"
    assert folder_phrase("deleted", ["Mu_10", "Mu_2", "Mu_1"]) == (
        "deleted folders 'Mu_1', 'Mu_2' and 'Mu_10'"
    )


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({}, "Removed 1 job"),
        ({"deleted": 1}, "Removed 1 job; deleted 1 folder"),
        # "Move files" and "Move all" moved the folders.
        ({"archived": 2}, "Removed 1 job; moved 2 folders"),
        ({"kept": 1}, "Removed 1 job; kept 1 folder"),
        ({"deleted": 1, "kept": 1}, "Removed 1 job; deleted 1 folder; kept 1"),
        ({"deleted": 7, "kept": 3}, "Removed 1 job; deleted 7 folders; kept 3"),
        (
            {"deleted": 2, "archived": 1, "kept": 1},
            "Removed 1 job; deleted 2 folders; moved 1; kept 1",
        ),
        ({"kept": 1}, "Removed 1 job; kept 1 folder"),
    ],
)
def test_folder_outcome_status_gives_counts_with_one_noun(counts, expected) -> None:
    assert folder_outcome_status("Removed 1 job", **counts) == expected


def test_kept_folders_message_says_why_for_one_folder() -> None:
    reasons = ("another job uses it", "other jobs use them")

    assert kept_folders_message([KeptFolder("a", reasons)]) == (
        "MuFinder kept 1 folder because another job uses it.",
        "- 'a': another job uses it.",
    )


def test_kept_folders_message_sorts_and_agrees_for_several() -> None:
    reasons = ("another job uses it", "other jobs use them")
    kept = [KeptFolder(name, reasons) for name in ("Mu_10", "Mu_2")]

    assert kept_folders_message(kept) == (
        "MuFinder kept 2 folders because other jobs use them.",
        "- 'Mu_2': another job uses it.\n- 'Mu_10': another job uses it.",
    )


def test_kept_folders_message_with_mixed_reasons_says_each_thing_once() -> None:
    kept = [KeptFolder("a", ("one", "many")), KeptFolder("b", ("other", "others"))]

    assert kept_folders_message(kept) == (
        "MuFinder kept 2 folders.",
        "- 'a': one.\n- 'b': other.",
    )


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            ["- mu_1: sbatch: error: Invalid account"],
            "'mu_1' failed to submit: sbatch: error: Invalid account.",
        ),
        (
            ["- mu_1: Permission denied.", "- mu_2: Permission denied."],
            "2 jobs failed to submit: Permission denied.",
        ),
        (["- mu_1: Permission denied", "- mu_2: Disk full"], "2 jobs failed to submit."),
        (["- mu_1: line one\nline two", "- mu_2: line one\nline two"], "2 jobs failed to submit."),
        ([f"- mu_{i}: {'x' * 161}" for i in (1, 2)], "2 jobs failed to submit."),
        (
            [
                "- mu_1: timed out",
                "- Cluster submission stopped responding after 3 minutes; 2 pending jobs were "
                "cancelled.",
            ],
            "'mu_1' failed to submit: timed out. Cluster submission stopped responding after "
            "3 minutes; 2 pending jobs were cancelled.",
        ),
        # An exception with no text leaves an empty reason: the job still counts.
        (["- mu_1: ", "- mu_2: Permission denied"], "2 jobs failed to submit."),
        (["- mu_1: ", "- mu_2: "], "2 jobs failed to submit."),
        # A label holding ": " is told apart by the submitted labels, the longest first.
        (
            ["- Site: apical: Permission denied"],
            "'Site: apical' failed to submit: Permission denied.",
        ),
    ],
)
def test_submission_failures_summary_counts_and_names_a_shared_reason(lines, expected) -> None:
    labels = ["mu_1", "mu_2", "Site", "Site: apical"]

    assert submission_failures_summary(lines, labels) == expected


def test_kept_folders_message_with_a_reason_only_for_one_folder() -> None:
    kept = [KeptFolder("a", ("one", "")), KeptFolder("b", ("one", ""))]

    assert kept_folders_message(kept).summary == "MuFinder kept 2 folders."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8g · site 1 → 16m · site 2", "8g_site_1_16m_site_2"),
        ("Mu-1 (+) relaxed.v2", "mu-1_relaxed.v2"),
        ("  →  ", ""),
    ],
)
def test_file_stem_keeps_letters_digits_dashes_and_dots(text: str, expected: str) -> None:
    assert file_stem(text) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((4, 4, 6), "4×4×6"),
        ([1, 1, 1], "1×1×1"),
        ((32, 64), "32×64"),
    ],
)
def test_grid_text_joins_integers_with_multiplication_sign_and_no_spaces(
    values, expected: str
) -> None:
    assert grid_text(values) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((2, 3, 4), "2×3×4"),
        ((1.5, 2.0, 0.25), "1.5×2×0.25"),
        ((5.0, 5.0, 0.2), "5×5×0.2"),
    ],
)
def test_dimensions_text_formats_numbers_without_spaces(values, expected: str) -> None:
    assert dimensions_text(values) == expected


@pytest.mark.parametrize(
    ("matrix", "kwargs", "expected"),
    [
        (None, {}, UNIT_CELL_TEXT),
        (((1, 0, 0), (0, 1, 0), (0, 0, 1)), {}, UNIT_CELL_TEXT),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], {"unit_cell": "unit cell"}, "unit cell"),
        (((2, 0, 0), (0, 2, 0), (0, 0, 3)), {}, "2×2×3"),
        (((1, 1, 0), (0, 1, 0), (0, 0, 1)), {}, "Custom 3×3"),
        (((1, 1, 0), (0, 1, 0), (0, 0, 1)), {"custom": "custom"}, "custom"),
        (
            ((1, 1, 0), (0, 1, 0), (0, 0, 1)),
            {"spell_out_custom": True},
            "[1 1 0; 0 1 0; 0 0 1]",
        ),
        (((-1, 0, 0), (0, 1, 0), (0, 0, 1)), {}, "Custom 3×3"),
    ],
)
def test_supercell_text_formats_unit_diagonal_and_custom_matrices(
    matrix, kwargs: dict[str, object], expected: str
) -> None:
    assert supercell_text(matrix, **kwargs) == expected


def test_quote_control_uses_non_breaking_spaces_inside_single_quotes() -> None:
    assert quote_control("Inspect…") == "'Inspect…'"
    assert quote_control("Check now") == "'Check\u00a0now'"
    assert quote_control("Memory per CPU (GB)") == "'Memory\u00a0per\u00a0CPU\u00a0(GB)'"


def test_wrap_tooltip_text_keeps_short_lines_and_wraps_long_ones_cleanly() -> None:
    assert wrap_tooltip_text("") == ""
    short = "Last checked: 2 min ago, from the cluster's queue\nThe scheduler reported the job as running."
    assert wrap_tooltip_text(short) == short

    # Multi-sentence lines split cleanly between sentences and never break NBSP control names.
    check_now = quote_control("Check now")
    multi = (
        f"The job finished, but MuFinder could not record its result. "
        f"Use {check_now} to record it from the output on SCARF."
    )
    assert wrap_tooltip_text(multi) == (
        "The job finished, but MuFinder could not record its result.\n"
        f"Use {check_now} to record it from the output on SCARF."
    )

    # Long single sentences prefer clause or conjunction breaks and keep quoted controls intact.
    mem = quote_control("Memory per CPU (GB)")
    oom = f"Ran out of memory\n\nTo run it again, request either more {mem} or more cores per job, so each process holds less"
    wrapped_oom = wrap_tooltip_text(oom)
    assert wrapped_oom == (
        "Ran out of memory\n\n"
        f"To run it again, request either more {mem}\n"
        "or more cores per job, so each process holds less"
    )
    assert all(len(line) <= 72 for line in wrapped_oom.splitlines())
    assert mem in wrapped_oom
