"""Tests for finding template variables in a pasted job script."""

from __future__ import annotations

import pytest

from mufinder.services.script_template import validate_template_text
from mufinder.services.script_template_detect import (
    SuggestionConfidence,
    TemplateSuggestion,
    apply_suggestions,
    detect_template_variables,
)

TYPICAL_SCRIPT = """#!/bin/bash
#SBATCH --job-name=quartz_relax
#SBATCH --ntasks=64
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --time=24:00:00
#SBATCH --partition=compute
#SBATCH --mem-per-cpu=4G
#SBATCH --account=demo-project
#SBATCH --output=quartz_relax.%j.out

# Load CASTEP and run quartz_relax
module load castep/25.1
export OMP_NUM_THREADS=1
cd /work/demo/quartz_relax

srun -n 64 castep.mpi quartz_relax
echo "Finished quartz_relax"
"""


def _found(text: str) -> list[tuple[int, str, str, bool]]:
    return [
        (suggestion.line, suggestion.original, suggestion.variable, suggestion.preselected)
        for suggestion in detect_template_variables(text)
    ]


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param(
            "#!/bin/bash\n#SBATCH -J relax\n#SBATCH -n 16\n#SBATCH -N 1\n"
            "#SBATCH -t 2:00:00\n#SBATCH -p short\n",
            [
                (2, "relax", "job_name", True),
                (3, "16", "num_processes", True),
                (4, "1", "num_nodes", True),
                (5, "2:00:00", "walltime", True),
                (6, "short", "queue", True),
            ],
            id="short-options",
        ),
        pytest.param(
            "#SBATCH --job-name relax\n#SBATCH --ntasks 16\n#SBATCH --nodes=1\n"
            "#SBATCH --ntasks-per-node 16\n#SBATCH --time=2:00:00\n"
            "#SBATCH --partition short\n#SBATCH --mem-per-cpu=3800M\n",
            [
                (1, "relax", "job_name", True),
                (2, "16", "num_processes", True),
                (3, "1", "num_nodes", True),
                (4, "16", "cores_per_node", True),
                (5, "2:00:00", "walltime", True),
                (6, "short", "queue", True),
                (7, "3800M", "mem_per_cpu", True),
            ],
            id="long-options-equals-and-space",
        ),
        pytest.param(
            "#SBATCH -n 8 --time=1:00:00 -A demo --qos=normal\n",
            [(1, "8", "num_processes", True), (1, "1:00:00", "walltime", True)],
            id="two-options-on-one-line",
        ),
        pytest.param(
            "#SBATCH --mem=8G\n#SBATCH --cpus-per-task=1\n#SBATCH -A demo\n"
            "#SBATCH --qos=normal\n#SBATCH -o out.%j\n#SBATCH --mail-type=END\n",
            [],
            id="other-options-left-alone",
        ),
        pytest.param(
            "#SBATCH -n 8 # was 16\n",
            [(1, "8", "num_processes", True)],
            id="trailing-comment-not-read",
        ),
        pytest.param(
            '#SBATCH --comment="testing --partition debug queue" -n 4\n',
            [(1, "4", "num_processes", True)],
            id="quoted-value-of-another-option-not-read",
        ),
        pytest.param(
            "#SBATCH --partition=compute --ntasks=8\n#SBATCH --mem-per-cpu=4G -t 1:00:00\n",
            [
                (1, "compute", "queue", False),
                (1, "8", "num_processes", True),
                (2, "4G", "mem_per_cpu", False),
                (2, "1:00:00", "walltime", True),
            ],
            id="optional-value-sharing-a-line-starts-unticked",
        ),
        pytest.param(
            "#SBATCH -J 'relax'\n",
            [(1, "'relax'", "job_name", True)],
            id="quoted-value",
        ),
        pytest.param(
            "mpirun -np 24 castep.mpi relax\n",
            [
                (1, "24", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="mpirun-np",
        ),
        pytest.param(
            "mpiexec -n 4 castep.mpi relax\nsrun --ntasks=4 castep.mpi relax\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
                (2, "4", "num_processes", True),
                (2, "castep.mpi", "castep_executable", True),
                (2, "relax", "seed_name", True),
            ],
            id="mpiexec-and-srun-equals-each-line",
        ),
        pytest.param(
            "castep.mpi relax\n",
            [
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="bare-binary",
        ),
        pytest.param(
            "srun --cpu-bind=cores /apps/castep/25.1/bin/castep.mpi relax > relax.log\n",
            [
                (1, "/apps/castep/25.1/bin/castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
                (1, "relax", "seed_name", False),
            ],
            id="full-path-binary-and-seed-reused-on-the-line",
        ),
        pytest.param(
            "srun --chdir=/work/castep_runs -n 4 castep.serial relax\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.serial", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="option-value-is-not-the-binary",
        ),
        pytest.param(
            "srun --output /scratch/castep.out -n 4 castep.mpi quartz\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "quartz", "seed_name", True),
            ],
            id="option-value-named-like-castep-is-not-the-binary",
        ),
        pytest.param(
            "srun -n 4 castep.mpi quartz>quartz.log 2>&1\ncastep.mpi 2>err\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "quartz", "seed_name", True),
                (1, "quartz", "seed_name", False),
                (2, "castep.mpi", "castep_executable", True),
            ],
            id="seed-next-to-a-redirection",
        ),
        pytest.param(
            "srun -n 1 castep.mpi quartz\nsrun -n $SLURM_NTASKS castep.mpi quartz\n",
            [
                (1, "1", "num_processes", False),
                (1, "castep.mpi", "castep_executable", True),
                (1, "quartz", "seed_name", True),
                (2, "castep.mpi", "castep_executable", True),
                (2, "quartz", "seed_name", True),
            ],
            id="literal-count-disagreeing-with-a-shell-count-starts-unticked",
        ),
        pytest.param(
            "srun -n 4 {{ castep_executable }} quartz\n",
            [(1, "4", "num_processes", True), (1, "quartz", "seed_name", True)],
            id="templated-binary-with-spaces-in-the-braces",
        ),
        pytest.param(
            "srun -n 4 castep.mpi seed_name\nseed_name=local\necho ${!seed_name} seed_name\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "seed_name", "seed_name", True),
                (3, "seed_name", "seed_name", False),
            ],
            id="seed-cross-check-skips-shell-variable-names",
        ),
        pytest.param(
            "srun -n 4 castep.mpi quartz  # quartz run\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "quartz", "seed_name", True),
            ],
            id="seed-cross-check-skips-a-trailing-comment",
        ),
        pytest.param(
            "srun --label castep.mpi {{seed_name}} > castep.out\n",
            [(1, "castep.mpi", "castep_executable", True)],
            id="redirection-target-is-not-the-binary",
        ),
        pytest.param(
            "srun -n 1 castep.serial setup\nsrun -n 64 {{castep_executable}} {{seed_name}}\n",
            [
                (1, "1", "num_processes", False),
                (1, "castep.serial", "castep_executable", False),
                (1, "setup", "seed_name", False),
                (2, "64", "num_processes", False),
            ],
            id="run-line-disagreeing-with-a-templated-one-starts-unticked",
        ),
        pytest.param(
            "#!/bin/bash\ncat > child.sh <<'EOF'\ncd /work/example\nsrun -n 8 castep.mpi demo\n"
            "EOF\ncd /work/demo\n",
            [(6, "/work/demo", "working_directory", True)],
            id="here-document-body-left-alone",
        ),
        pytest.param(
            "#!/bin/bash\n#SBATCH -t 1:00:00\nmodule load castep\n#SBATCH -n 8\n",
            [(2, "1:00:00", "walltime", True), (4, "8", "num_processes", False)],
            id="directive-after-the-first-command-starts-unticked",
        ),
        pytest.param(
            "srun --chdir /work/castep_runs -n 4 castep.mpi relax\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="directory-named-castep-is-not-the-binary",
        ),
        pytest.param(
            'srun -n 4 castep.mpi "relax"\n',
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, '"relax"', "seed_name", True),
            ],
            id="quoted-seed",
        ),
        pytest.param(
            "srun -n 1 castep.serial prep\nsrun -n 64 castep.mpi relax\n"
            "srun -n 64 castep.mpi relax\n",
            [
                (1, "1", "num_processes", False),
                (1, "castep.serial", "castep_executable", False),
                (1, "prep", "seed_name", False),
                (2, "64", "num_processes", False),
                (2, "castep.mpi", "castep_executable", False),
                (2, "relax", "seed_name", False),
                (3, "64", "num_processes", False),
                (3, "castep.mpi", "castep_executable", False),
                (3, "relax", "seed_name", False),
            ],
            id="run-lines-that-disagree-start-unticked",
        ),
        pytest.param(
            "srun -n 4 castep.mpi relax\necho ${relax} $relax\n",
            [
                (1, "4", "num_processes", True),
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="shell-variable-named-like-the-seed-left-alone",
        ),
        pytest.param(
            "srun -n $SLURM_NTASKS castep.mpi relax\n",
            [
                (1, "castep.mpi", "castep_executable", True),
                (1, "relax", "seed_name", True),
            ],
            id="slurm-ntasks-left-alone",
        ),
        pytest.param(
            "module load CASTEP\nsrun hostname\n",
            [],
            id="module-load-is-not-a-run-line",
        ),
        pytest.param(
            "#!/bin/bash\n#SBATCH -J relax\n\nsrun -n 4 castep.mpi relax\n"
            'echo "relax finished"\n# relax notes stay alone\n',
            [
                (2, "relax", "job_name", True),
                (4, "4", "num_processes", True),
                (4, "castep.mpi", "castep_executable", True),
                (4, "relax", "seed_name", True),
                (5, "relax", "seed_name", False),
            ],
            id="seed-reused-in-job-name-and-echo",
        ),
        pytest.param(
            "cd /work/demo/run1\ncd $SLURM_SUBMIT_DIR\ncd run2\ncd ${HOME}/run3\n"
            "cd /work/demo && ls\ncd /scratch/run||exit\n",
            [(1, "/work/demo/run1", "working_directory", True)],
            id="cd-absolute-only",
        ),
        pytest.param(
            'cd "/scratch/demo run"\n',
            [(1, '"/scratch/demo run"', "working_directory", True)],
            id="cd-quoted-path-with-a-space",
        ),
        pytest.param(
            "cd /project/shared\ncp input.cell /scratch/job/\ncd /scratch/job\n",
            [
                (1, "/project/shared", "working_directory", False),
                (3, "/scratch/job", "working_directory", False),
            ],
            id="cd-lines-that-disagree-start-unticked",
        ),
        pytest.param(
            "cd '/work/demo/run1'\n",
            [(1, "'/work/demo/run1'", "working_directory", True)],
            id="cd-quoted-absolute",
        ),
        pytest.param(
            "#!/bin/bash\n#SBATCH -J $job_name\n#SBATCH -n ${num_processes}\n"
            "cd $working_directory\n$castep_command\n# $seed_name in a comment\n"
            "echo $SLURM_JOB_ID $$walltime\n",
            [
                (2, "$job_name", "job_name", True),
                (3, "${num_processes}", "num_processes", True),
                (4, "$working_directory", "working_directory", True),
                (5, "$castep_command", "castep_command", True),
            ],
            id="dollar-name-template",
        ),
        pytest.param(
            "seed_name=relax\necho $seed_name $walltime\n",
            [(2, "$walltime", "walltime", True)],
            id="dollar-name-assigned-by-the-script",
        ),
        pytest.param(
            "for seed_name in alpha beta; do\n  echo $seed_name\ndone\n",
            [],
            id="dollar-name-bound-by-a-loop",
        ),
        pytest.param(
            'echo "Use seed_name=demo"\necho "\\$seed_name" $seed_name\n',
            [(2, "$seed_name", "seed_name", False), (2, "$seed_name", "seed_name", True)],
            id="dollar-name-mentioned-in-text-or-escaped",
        ),
        pytest.param(
            'cd "$working_directory"\necho "$seed_name"\n',
            [
                (1, '"$working_directory"', "working_directory", True),
                (2, "$seed_name", "seed_name", True),
            ],
            id="quoted-working-directory-takes-its-quotes",
        ),
        pytest.param(
            "cd \"$working_directory/sub\"\nprintf '%s\\n' '$seed_name'\necho $job_name # $walltime\n",
            [
                (1, "$working_directory", "working_directory", False),
                (2, "$seed_name", "seed_name", False),
                (3, "$job_name", "job_name", True),
                (3, "$walltime", "walltime", False),
            ],
            id="dollar-name-in-literal-shell-text-starts-unticked",
        ),
        pytest.param(
            "#!/bin/bash\n#SBATCH -J {{job_name}}\n#SBATCH -n {{num_processes}}\n"
            "#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
            "cd {{working_directory}}\n"
            "srun -n {{num_processes}} {{castep_executable}} {{seed_name}}\n",
            [],
            id="already-templated",
        ),
        pytest.param(
            "#!/bin/bash\n{{castep_executable}} relax\n",
            [(2, "relax", "seed_name", True)],
            id="templated-binary-with-hard-coded-seed",
        ),
        pytest.param(
            "#!/bin/bash\nmodule load python\nexport OMP_NUM_THREADS=1\npython analyse.py\n",
            [],
            id="nothing-to-detect",
        ),
        pytest.param("", [], id="empty"),
        pytest.param(
            "#SBATCH\t-n\t8   \n\tsrun\t-n 8\tcastep.mpi\trelax  \t\n",
            [
                (1, "8", "num_processes", True),
                (2, "8", "num_processes", True),
                (2, "castep.mpi", "castep_executable", True),
                (2, "relax", "seed_name", True),
            ],
            id="tabs-and-trailing-spaces",
        ),
    ],
)
def test_detect_template_variables_finds_expected_values(
    script: str, expected: list[tuple[int, str, str, bool]]
) -> None:
    assert _found(script) == expected


def test_long_cd_line_with_a_comment_is_quick() -> None:
    line = "cd /" + "/".join(["a"] * 40) + " # enter scratch\n"

    assert detect_template_variables(line * 50) == []


def test_suggestion_carries_span_reason_and_both_lines() -> None:
    [count, *_rest] = detect_template_variables("#SBATCH --ntasks=64 --time=1:00:00\n")

    assert count == TemplateSuggestion(
        line=1,
        start=17,
        end=19,
        original="64",
        replacement="{{num_processes}}",
        variable="num_processes",
        reason="--ntasks sets the number of processes.",
        line_before="#SBATCH --ntasks=64 --time=1:00:00",
        line_after="#SBATCH --ntasks={{num_processes}} --time=1:00:00",
        confidence=SuggestionConfidence.HIGH,
    )


def test_reasons_name_the_option_and_launcher() -> None:
    reasons = [
        suggestion.reason
        for suggestion in detect_template_variables(
            "#SBATCH -p short\nmpirun -np 4 /opt/castep.mpi relax\ncp relax.castep /tmp\n"
        )
    ]

    assert reasons == [
        "-p sets the partition.",
        "-np sets the number of processes mpirun starts.",
        "castep.mpi is the CASTEP program this line runs.",
        "relax is the seed name CASTEP runs with.",
        "relax is the seed name on the CASTEP line.",
    ]


def test_typical_script_suggestions_and_confidence() -> None:
    assert _found(TYPICAL_SCRIPT) == [
        (2, "quartz_relax", "job_name", True),
        (3, "64", "num_processes", True),
        (4, "2", "num_nodes", True),
        (5, "32", "cores_per_node", True),
        (6, "24:00:00", "walltime", True),
        (7, "compute", "queue", True),
        (8, "4G", "mem_per_cpu", True),
        (15, "/work/demo/quartz_relax", "working_directory", True),
        (17, "64", "num_processes", True),
        (17, "castep.mpi", "castep_executable", True),
        (17, "quartz_relax", "seed_name", True),
        (18, "quartz_relax", "seed_name", False),
    ]


def test_preselected_suggestions_make_a_valid_template() -> None:
    chosen = [s for s in detect_template_variables(TYPICAL_SCRIPT) if s.preselected]

    result = apply_suggestions(TYPICAL_SCRIPT, chosen)

    assert validate_template_text(result) == []
    assert "#SBATCH --ntasks={{num_processes}}\n" in result
    assert "cd {{working_directory}}\n" in result
    assert "srun -n {{num_processes}} {{castep_executable}} {{seed_name}}\n" in result
    assert 'echo "Finished quartz_relax"\n' in result
    assert "# Load CASTEP and run quartz_relax\n" in result
    assert "#SBATCH --output=quartz_relax.%j.out\n" in result


def test_applying_a_subset_changes_only_those_values() -> None:
    script = "#SBATCH -n 8 -t 1:00:00\nsrun -n 8 castep.mpi relax\n"
    suggestions = detect_template_variables(script)
    chosen = [s for s in suggestions if s.variable in {"walltime", "seed_name"}]

    assert apply_suggestions(script, chosen) == (
        "#SBATCH -n 8 -t {{walltime}}\nsrun -n 8 castep.mpi {{seed_name}}\n"
    )
    assert apply_suggestions(script, []) == script


@pytest.mark.parametrize(
    "script",
    [
        TYPICAL_SCRIPT,
        "#!/bin/bash\n#SBATCH -J $job_name\ncd $working_directory\n"
        "srun -n $num_processes castep.mpi $seed_name\n",
        "#SBATCH -J relax -n 4\nmpirun -np 4 castep.mpi relax > relax.out\n",
    ],
)
def test_applying_everything_is_idempotent(script: str) -> None:
    applied = apply_suggestions(script, detect_template_variables(script))

    assert detect_template_variables(applied) == []


def test_crlf_lines_are_detected_and_kept() -> None:
    script = "#!/bin/bash\r\n#SBATCH -n 8\r\nsrun -n 8 castep.mpi relax\r\n"
    suggestions = detect_template_variables(script)

    assert [(s.line, s.original) for s in suggestions] == [
        (2, "8"),
        (3, "8"),
        (3, "castep.mpi"),
        (3, "relax"),
    ]
    assert suggestions[0].line_before == "#SBATCH -n 8\r"
    assert apply_suggestions(script, suggestions) == (
        "#!/bin/bash\r\n#SBATCH -n {{num_processes}}\r\n"
        "srun -n {{num_processes}} {{castep_executable}} {{seed_name}}\r\n"
    )


def test_lines_are_counted_at_newlines_only() -> None:
    script = "#!/bin/bash\n# page\x0cbreak\n#SBATCH -n 8\n"
    [suggestion] = detect_template_variables(script)

    assert (suggestion.line, suggestion.original) == (3, "8")
    assert apply_suggestions(script, [suggestion]) == (
        "#!/bin/bash\n# page\x0cbreak\n#SBATCH -n {{num_processes}}\n"
    )


def test_suggestions_never_overlap() -> None:
    script = "cd /work/relax\nsrun -n 4 castep.mpi relax\ncp relax.castep /work/relax/\n"
    suggestions = detect_template_variables(script)

    for line in {s.line for s in suggestions}:
        spans = sorted((s.start, s.end) for s in suggestions if s.line == line)
        assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:], strict=False))
    assert apply_suggestions(script, suggestions) == (
        "cd {{working_directory}}\n"
        "srun -n {{num_processes}} {{castep_executable}} {{seed_name}}\n"
        "cp {{seed_name}}.castep /work/{{seed_name}}/\n"
    )


def test_apply_refuses_a_suggestion_from_other_text() -> None:
    [suggestion] = detect_template_variables("#SBATCH -n 8\n")

    with pytest.raises(ValueError, match="does not match"):
        apply_suggestions("#SBATCH -n 16\n", [suggestion])
    with pytest.raises(ValueError, match="does not match"):
        apply_suggestions("", [suggestion])
    with pytest.raises(ValueError, match="does not match"):
        apply_suggestions("#SBATCH -N 8\n", [suggestion])


def test_apply_refuses_overlapping_suggestions() -> None:
    [suggestion] = detect_template_variables("#SBATCH -n 8\n")

    with pytest.raises(ValueError, match="overlap"):
        apply_suggestions("#SBATCH -n 8\n", [suggestion, suggestion])
