"""Tests for script template helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from string import Template

import pytest

from tests.support.cluster_profiles import template_profile
from mufinder.services.script_template import (
    TEMPLATE_VARIABLES,
    OmittedLine,
    PreviewLine,
    TemplateEdit,
    TemplateSpan,
    builtin_template_text,
    close_template_variable,
    is_comment_line,
    omitted_line_reason,
    preview_template_lines,
    preview_template_values,
    SubmissionTemplateNotes,
    submission_template_notes,
    template_line_spans,
    template_text_advice,
    template_text_ignores_memory,
    template_text_ignores_queue,
    TemplateTextError,
    TemplateVariableUse,
    fill_template_text,
    find_template_variables,
    format_mem_per_cpu,
    format_mem_per_cpu_directive,
    mem_per_cpu_request_gb,
    template_sends_memory_request,
    format_partition_directive,
    insert_partition_directive,
    insert_sbatch_directive,
    load_template,
    load_template_for_cluster,
    populate_template,
    render_job_script,
    template_display_name,
    template_sets_partition,
    template_variable,
    validate_template_text,
    render_template_text,
    template_text_lines,
)


def test_load_template_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "run.sh"
    path.write_text("#!/bin/sh\necho $job_name\n", encoding="utf-8")

    template = load_template(path)

    assert isinstance(template, Template)
    assert "$job_name" in template.template


def test_populate_template_substitutes_known_variables() -> None:
    template = Template("run $job_name with $num_processes")

    rendered = populate_template(template, {"job_name": "test", "num_processes": "16"})

    assert rendered == "run test with 16"


def test_populate_template_safe_substitute_keeps_unknowns() -> None:
    template = Template("run $job_name and $unknown")

    rendered = populate_template(template, {"job_name": "test"})

    assert rendered == "run test and $unknown"


def test_load_template_supports_builtin_tokens() -> None:
    template = load_template("builtin:scarf-slurm")

    assert "#SBATCH -p scarf" in template.template
    assert "castep.mpi $seed_name" in template.template


def test_load_template_for_cluster_prefers_scarf_builtin_when_unset() -> None:
    template = load_template_for_cluster(
        "",
        cluster_name="SCARF",
        queue_system="SLURM",
    )

    assert "module load CASTEP" in template.template


def test_load_template_for_cluster_uses_generic_slurm_when_unset() -> None:
    template = load_template_for_cluster(
        "",
        cluster_name="alpha",
        queue_system="slurm",
    )

    assert "#SBATCH --ntasks-per-node=$cores_per_node" in template.template


def test_load_template_for_cluster_raises_for_unknown_queue() -> None:
    with pytest.raises(ValueError, match="No template script"):
        load_template_for_cluster(
            "",
            cluster_name="alpha",
            queue_system="pbs",
        )


def _render_kwargs(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "template_script_path": "",
        "cluster_name": "alpha",
        "queue_system": "slurm",
        "seed_name": "job1",
        "num_processes": 8,
        "cores_per_node": 4,
        "walltime": "01:00:00",
        "remote_dir": "/remote/job1",
        "castep_executable": "castep.mpi",
    }
    kwargs.update(overrides)
    return kwargs


def test_render_job_script_slurm_uses_srun_command() -> None:
    script = render_job_script(**_render_kwargs(queue_system="slurm", num_processes=8))

    assert "srun -n 8 castep.mpi job1" in script
    assert "mpirun" not in script


def test_render_job_script_non_slurm_uses_mpirun_command(
    tmp_path: Path,
) -> None:
    # The generic slurm built-in only fires for slurm; give a custom template so
    # the non-slurm branch has something to render into.
    template_path = tmp_path / "custom.sh"
    template_path.write_text("cmd: $castep_command\n", encoding="utf-8")

    script = render_job_script(
        **_render_kwargs(
            template_script_path=str(template_path),
            queue_system="pbs",
            num_processes=6,
        )
    )

    assert "mpirun -np 6 castep.mpi job1" in script
    assert "srun" not in script


def test_render_job_script_computes_node_ceiling() -> None:
    def _render(procs: int, cores: int) -> str:
        return render_job_script(
            **_render_kwargs(
                template_script_path="",
                queue_system="slurm",
                num_processes=procs,
                cores_per_node=cores,
            )
        )

    # 10 processes / 4 per node -> ceil(2.5) == 3 nodes.
    assert "#SBATCH -N 3" in _render(10, 4)
    # Exact division stays exact.
    assert "#SBATCH -N 2" in _render(8, 4)
    # Fewer processes than a node still yields at least one node.
    assert "#SBATCH -N 1" in _render(1, 4)


def test_render_job_script_substitutes_all_variables(tmp_path: Path) -> None:
    template_path = tmp_path / "full.sh"
    template_path.write_text(
        "job=$job_name procs=$num_processes nodes=$num_nodes "
        "cores=$cores_per_node wall=$walltime dir=$working_directory "
        "seed=$seed_name cmd=$castep_command\n",
        encoding="utf-8",
    )

    script = render_job_script(
        **_render_kwargs(
            template_script_path=str(template_path),
            queue_system="slurm",
            seed_name="myseed",
            num_processes=10,
            cores_per_node=4,
            walltime="12:00:00",
            remote_dir="/scratch/myseed",
            castep_executable="castep.mpi",
        )
    )

    assert "job=myseed" in script
    assert "procs=10" in script
    assert "nodes=3" in script
    assert "cores=4" in script
    assert "wall=12:00:00" in script
    assert "dir=/scratch/myseed" in script
    assert "seed=myseed" in script
    assert "cmd=srun -n 10 castep.mpi myseed" in script


def test_render_job_script_scarf_builtin_fallback() -> None:
    script = render_job_script(
        **_render_kwargs(
            template_script_path="",
            cluster_name="SCARF",
            queue_system="slurm",
        )
    )

    assert "module load CASTEP" in script
    assert "#SBATCH -p scarf" in script


def test_render_job_script_generic_slurm_builtin_fallback() -> None:
    script = render_job_script(
        **_render_kwargs(
            template_script_path="",
            cluster_name="alpha",
            queue_system="SLURM",
        )
    )

    assert "#SBATCH --ntasks-per-node=4" in script
    assert "srun -n 8 castep.mpi job1" in script


@pytest.mark.parametrize(
    ("mem_per_cpu_gb", "expected"),
    [
        # Whole gigabytes keep the readable G suffix.
        (6.0, "#SBATCH --mem-per-cpu=6G"),
        (8, "#SBATCH --mem-per-cpu=8G"),
        # SLURM rejects a fractional G, so anything else becomes whole megabytes.
        (7.5, "#SBATCH --mem-per-cpu=7680M"),
        (0.5, "#SBATCH --mem-per-cpu=512M"),
        # No request, or a nonsensical one, emits nothing at all.
        (None, ""),
        (0.0, ""),
        (-4.0, ""),
        ("not-a-number", ""),
        # Positive, but rounds down to zero whole megabytes.
        (0.0004, ""),
    ],
)
def test_format_mem_per_cpu_directive(mem_per_cpu_gb: object, expected: str) -> None:
    assert format_mem_per_cpu_directive(mem_per_cpu_gb) == expected


def test_insert_sbatch_directive_places_after_last_directive() -> None:
    script = "#!/bin/bash\n#SBATCH -J job\n#SBATCH -t 01:00:00\n\nsrun castep.mpi job\n"

    result = insert_sbatch_directive(script, "#SBATCH --mem-per-cpu=6G")

    assert result == (
        "#!/bin/bash\n"
        "#SBATCH -J job\n"
        "#SBATCH -t 01:00:00\n"
        "#SBATCH --mem-per-cpu=6G\n"
        "\n"
        "srun castep.mpi job\n"
    )


def test_insert_sbatch_directive_is_a_no_op_for_empty_directive() -> None:
    script = "#!/bin/bash\n#SBATCH -J job\n"

    assert insert_sbatch_directive(script, "") == script


@pytest.mark.parametrize(
    "existing",
    ["#SBATCH --mem=64G", "#SBATCH --mem-per-cpu=4G", "#SBATCH --mem-per-gpu=2G"],
)
def test_insert_sbatch_directive_respects_template_owned_memory_request(existing: str) -> None:
    # A hand-written memory directive always wins; MuFinder must not emit a
    # second, conflicting request into the same script.
    script = f"#!/bin/bash\n#SBATCH -J job\n{existing}\n\nsrun castep.mpi job\n"

    assert insert_sbatch_directive(script, "#SBATCH --mem-per-cpu=6G") == script


def test_insert_sbatch_directive_falls_back_to_after_the_shebang() -> None:
    script = "#!/bin/bash\ncd /work\nsrun castep.mpi job\n"

    result = insert_sbatch_directive(script, "#SBATCH --mem-per-cpu=6G")

    assert result == "#!/bin/bash\n#SBATCH --mem-per-cpu=6G\ncd /work\nsrun castep.mpi job\n"


def test_insert_sbatch_directive_prepends_when_there_is_no_shebang() -> None:
    result = insert_sbatch_directive("srun castep.mpi job\n", "#SBATCH --mem-per-cpu=6G")

    assert result == "#SBATCH --mem-per-cpu=6G\nsrun castep.mpi job\n"


def test_insert_sbatch_directive_terminates_an_unterminated_final_line() -> None:
    result = insert_sbatch_directive("#!/bin/bash\n#SBATCH -J job", "#SBATCH --mem-per-cpu=6G")

    assert result == "#!/bin/bash\n#SBATCH -J job\n#SBATCH --mem-per-cpu=6G\n"


def test_render_job_script_emits_mem_per_cpu_for_generic_slurm() -> None:
    script = render_job_script(**_render_kwargs(queue_system="slurm"), mem_per_cpu_gb=6.0)

    assert "#SBATCH --mem-per-cpu=6G" in script
    # The directive must stay inside the leading block sbatch parses, i.e. above
    # the first command line.
    assert script.index("#SBATCH --mem-per-cpu=6G") < script.index("cd /remote/job1")


def test_render_job_script_emits_mem_per_cpu_for_scarf_builtin() -> None:
    script = render_job_script(
        **_render_kwargs(template_script_path="", cluster_name="SCARF", queue_system="slurm"),
        mem_per_cpu_gb=6.0,
    )

    assert "#SBATCH --mem-per-cpu=6G" in script
    assert script.index("#SBATCH --mem-per-cpu=6G") < script.index("module load CASTEP")


def test_render_job_script_converts_fractional_gigabytes_to_megabytes() -> None:
    script = render_job_script(**_render_kwargs(queue_system="slurm"), mem_per_cpu_gb=7.5)

    assert "#SBATCH --mem-per-cpu=7680M" in script
    assert "7.5G" not in script


@pytest.mark.parametrize("cluster_name", ["alpha", "SCARF"])
@pytest.mark.parametrize("mem_per_cpu_gb", [None, 0.0])
def test_render_job_script_is_byte_for_byte_unchanged_without_a_request(
    cluster_name: str,
    mem_per_cpu_gb: float | None,
) -> None:
    kwargs = _render_kwargs(
        template_script_path="", cluster_name=cluster_name, queue_system="slurm"
    )

    assert render_job_script(**kwargs, mem_per_cpu_gb=mem_per_cpu_gb) == render_job_script(**kwargs)
    assert "--mem" not in render_job_script(**kwargs, mem_per_cpu_gb=mem_per_cpu_gb)


def test_render_job_script_ignores_mem_per_cpu_off_the_slurm_path(tmp_path: Path) -> None:
    # --mem-per-cpu is an sbatch directive; a non-slurm scheduler must not see it.
    template_path = tmp_path / "custom.sh"
    template_path.write_text("#!/bin/bash\n$castep_command\n", encoding="utf-8")

    script = render_job_script(
        **_render_kwargs(template_script_path=str(template_path), queue_system="pbs"),
        mem_per_cpu_gb=6.0,
    )

    assert "--mem-per-cpu" not in script


def test_render_job_script_applies_mem_per_cpu_to_a_custom_template(tmp_path: Path) -> None:
    template_path = tmp_path / "custom.sh"
    template_path.write_text(
        "#!/bin/bash\n#SBATCH -J $job_name\n#SBATCH -t $walltime\n\n$castep_command\n",
        encoding="utf-8",
    )

    script = render_job_script(
        **_render_kwargs(template_script_path=str(template_path), queue_system="slurm"),
        mem_per_cpu_gb=6.0,
    )

    assert "#SBATCH --mem-per-cpu=6G" in script


def test_render_job_script_shell_quotes_executable_with_spaces(tmp_path: Path) -> None:
    template_path = tmp_path / "quote.sh"
    template_path.write_text("$castep_command\n", encoding="utf-8")

    script = render_job_script(
        **_render_kwargs(
            template_script_path=str(template_path),
            queue_system="slurm",
            num_processes=4,
            castep_executable="/opt/my castep/castep.mpi",
        )
    )

    assert "srun -n 4 '/opt/my castep/castep.mpi' job1" in script


def test_render_job_script_emits_the_chosen_partition() -> None:
    script = render_job_script(
        **_render_kwargs(queue_system="slurm"), queue_name="daily", mem_per_cpu_gb=6.0
    )

    lines = script.splitlines()
    assert "#SBATCH -p daily" in lines
    # Both directives stay inside the leading #SBATCH block, partition first.
    assert (
        lines.index("#SBATCH -t 01:00:00")
        < lines.index("#SBATCH -p daily")
        < lines.index("#SBATCH --mem-per-cpu=6G")
    )


def test_render_job_script_without_a_queue_emits_no_partition() -> None:
    assert render_job_script(
        **_render_kwargs(queue_system="slurm"), queue_name=""
    ) == render_job_script(**_render_kwargs(queue_system="slurm"))
    assert "#SBATCH -p" not in render_job_script(**_render_kwargs(queue_system="slurm"))


@pytest.mark.parametrize(
    "partition_line", ["#SBATCH -p scarf", "#SBATCH --partition=scarf", "#SBATCH --partition scarf"]
)
def test_render_job_script_keeps_a_template_partition(tmp_path: Path, partition_line: str) -> None:
    template_path = tmp_path / "custom.sh"
    template_path.write_text(
        f"#!/bin/bash\n#SBATCH -J $job_name\n{partition_line}\n\n$castep_command\n",
        encoding="utf-8",
    )

    script = render_job_script(
        **_render_kwargs(template_script_path=str(template_path), queue_system="slurm"),
        queue_name="daily",
    )

    assert partition_line in script
    assert "daily" not in script


def test_render_job_script_keeps_the_scarf_builtin_partition() -> None:
    script = render_job_script(
        **_render_kwargs(template_script_path="builtin:scarf-slurm", queue_system="slurm"),
        queue_name="devel",
    )

    assert "#SBATCH -p scarf" in script
    assert "devel" not in script


def test_render_job_script_ignores_the_queue_off_the_slurm_path(tmp_path: Path) -> None:
    template_path = tmp_path / "custom.sh"
    template_path.write_text("#!/bin/bash\n$castep_command\n", encoding="utf-8")

    script = render_job_script(
        **_render_kwargs(template_script_path=str(template_path), queue_system="pbs"),
        queue_name="daily",
    )

    assert "daily" not in script


def test_partition_directive_helpers() -> None:
    assert format_partition_directive(" daily ") == "#SBATCH -p daily"
    assert format_partition_directive("") == ""
    assert insert_partition_directive("#!/bin/bash\n#SBATCH -J x\nrun\n", "daily") == (
        "#!/bin/bash\n#SBATCH -J x\n#SBATCH -p daily\nrun\n"
    )
    # --ntasks-per-node is not a partition option.
    assert "#SBATCH -p daily" in insert_partition_directive(
        "#SBATCH --ntasks-per-node=4\n", "daily"
    )
    # A partition request does not count as a memory request, and vice versa.
    assert insert_sbatch_directive("#SBATCH -p a\n", "#SBATCH --mem-per-cpu=6G").endswith(
        "--mem-per-cpu=6G\n"
    )
    assert insert_partition_directive("#SBATCH --mem=4G\n", "daily").endswith("#SBATCH -p daily\n")


def test_template_sets_partition(tmp_path: Path) -> None:
    with_partition = tmp_path / "with.sh"
    with_partition.write_text(
        "#!/bin/bash\n#SBATCH --partition=gpu\n$castep_command\n", encoding="utf-8"
    )
    without = tmp_path / "without.sh"
    without.write_text("#!/bin/bash\n#SBATCH -J $job_name\n$castep_command\n", encoding="utf-8")

    assert (
        template_sets_partition(str(with_partition), cluster_name="x", queue_system="slurm") is True
    )
    assert template_sets_partition(str(without), cluster_name="x", queue_system="slurm") is False
    assert template_sets_partition("", cluster_name="SCARF", queue_system="slurm") is True
    assert template_sets_partition("", cluster_name="x", queue_system="slurm") is False
    assert (
        template_sets_partition(
            str(tmp_path / "missing.sh"), cluster_name="x", queue_system="slurm"
        )
        is False
    )
    assert (
        template_sets_partition(str(with_partition), cluster_name="x", queue_system="addqueue")
        is False
    )


# The exact scripts the built-in templates and a ``$name`` file template render
# today. Template text stored in a profile must never change these.
_PINNED_GENERIC_SLURM = """#!/bin/bash

#SBATCH -J job1
#SBATCH -n 8
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH -t 01:00:00
#SBATCH -p daily
#SBATCH --mem-per-cpu=7680M

cd /remote/job1

srun -n 8 castep.mpi job1
"""

_PINNED_SCARF = """#!/bin/bash

#SBATCH -J job1
#SBATCH -n 8
#SBATCH -p scarf
#SBATCH -t 01:00:00
#SBATCH --mem-per-cpu=4G

module load CASTEP
cd /remote/job1

srun -n 8 castep.mpi job1
"""

_DOLLAR_FILE_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --ntasks=$num_processes
#SBATCH --nodes=$num_nodes
#SBATCH --time=$walltime
module load castep
cd $working_directory
echo "$$SLURM_JOB_ID $unknown_name {{seed_name}} $queue $mem_per_cpu $castep_executable"
$castep_command
"""

_PINNED_DOLLAR_FILE = """#!/bin/bash
#SBATCH --job-name=job1
#SBATCH --ntasks=8
#SBATCH --nodes=2
#SBATCH --time=01:00:00
#SBATCH -p daily
#SBATCH --mem-per-cpu=4G
module load castep
cd /remote/job1
echo "$SLURM_JOB_ID $unknown_name {{seed_name}} $queue $mem_per_cpu $castep_executable"
srun -n 8 castep.mpi job1
"""


def test_built_in_and_file_templates_render_byte_for_byte(tmp_path: Path) -> None:
    file_template = tmp_path / "site.sh"
    file_template.write_text(_DOLLAR_FILE_TEMPLATE, encoding="utf-8")

    assert (
        render_job_script(**_render_kwargs(), mem_per_cpu_gb=7.5, queue_name="daily")
        == _PINNED_GENERIC_SLURM
    )
    assert (
        render_job_script(
            **_render_kwargs(cluster_name="SCARF"), mem_per_cpu_gb=4.0, queue_name="daily"
        )
        == _PINNED_SCARF
    )
    assert (
        render_job_script(
            **_render_kwargs(template_script_path=str(file_template)),
            mem_per_cpu_gb=4.0,
            queue_name="daily",
        )
        == _PINNED_DOLLAR_FILE
    )
    assert render_job_script(
        **_render_kwargs(template_script_path=str(file_template), queue_system="pbs"),
        mem_per_cpu_gb=4.0,
        queue_name="daily",
    ) == _PINNED_DOLLAR_FILE.replace("#SBATCH -p daily\n#SBATCH --mem-per-cpu=4G\n", "").replace(
        "srun -n 8", "mpirun -np 8"
    )


_TEXT_TEMPLATE = """#!/bin/bash
#SBATCH -J {{job_name}}
#SBATCH -n {{ num_processes }}
#SBATCH -N {{num_nodes}}
#SBATCH --ntasks-per-node={{cores_per_node}}
#SBATCH -t {{walltime}}
#SBATCH -p {{queue}}
#SBATCH --mem-per-cpu={{mem_per_cpu}}
# {{seed_name}} runs below
module load castep
cd {{working_directory}}
echo "$SLURM_JOB_ID $job_name {{castep_executable}}"
{{castep_command}}
"""


def test_template_variable_catalogue() -> None:
    names = [variable.name for variable in TEMPLATE_VARIABLES]

    assert names == [
        "job_name",
        "seed_name",
        "num_processes",
        "num_nodes",
        "cores_per_node",
        "walltime",
        "working_directory",
        "castep_executable",
        "castep_command",
        "queue",
        "mem_per_cpu",
    ]
    assert [variable.name for variable in TEMPLATE_VARIABLES if variable.optional] == [
        "queue",
        "mem_per_cpu",
    ]
    assert all(
        variable.label and variable.description.endswith(".") and variable.example
        for variable in TEMPLATE_VARIABLES
    )
    assert template_variable("walltime") is TEMPLATE_VARIABLES[5]
    assert template_variable("unknown") is None


def test_render_job_script_fills_every_variable_of_template_text() -> None:
    script = render_job_script(
        **_render_kwargs(
            template_script_text=_TEXT_TEMPLATE,
            num_processes=10,
            castep_executable="/opt/my castep",
        ),
        mem_per_cpu_gb=7.5,
        queue_name=" daily ",
    )

    assert script == (
        "#!/bin/bash\n"
        "#SBATCH -J job1\n"
        "#SBATCH -n 10\n"
        "#SBATCH -N 3\n"
        "#SBATCH --ntasks-per-node=4\n"
        "#SBATCH -t 01:00:00\n"
        "#SBATCH -p daily\n"
        "#SBATCH --mem-per-cpu=7680M\n"
        "# job1 runs below\n"
        "module load castep\n"
        "cd /remote/job1\n"
        "echo \"$SLURM_JOB_ID $job_name '/opt/my castep'\"\n"
        "srun -n 10 '/opt/my castep' job1\n"
    )


def test_template_text_wins_over_a_template_file(tmp_path: Path) -> None:
    file_template = tmp_path / "site.sh"
    file_template.write_text("#SBATCH -J $job_name\n$castep_command\n", encoding="utf-8")

    script = render_job_script(
        **_render_kwargs(
            template_script_path=str(file_template),
            template_script_text="#!/bin/bash\n{{castep_command}}\n",
        )
    )

    assert script == "#!/bin/bash\nsrun -n 8 castep.mpi job1\n"


def test_template_text_leaves_out_lines_with_an_empty_optional_variable() -> None:
    text = (
        "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
        "{{castep_command}}\n"
    )

    assert render_job_script(**_render_kwargs(template_script_text=text)) == (
        "#!/bin/bash\nsrun -n 8 castep.mpi job1\n"
    )
    assert render_job_script(
        **_render_kwargs(template_script_text=text), queue_name="gpu", mem_per_cpu_gb=4.0
    ) == ("#!/bin/bash\n#SBATCH -p gpu\n#SBATCH --mem-per-cpu=4G\nsrun -n 8 castep.mpi job1\n")

    filled = fill_template_text(text, {"queue": "", "mem_per_cpu": None, "castep_command": "x"})
    assert filled.script == "#!/bin/bash\nx\n"
    assert filled.omitted == (
        OmittedLine(line=2, variables=("queue",)),
        OmittedLine(line=3, variables=("mem_per_cpu",)),
    )


def test_template_text_refuses_a_render_that_leaves_out_every_castep_line() -> None:
    text = "#!/bin/bash\n{{castep_command}} --mem={{mem_per_cpu}}\n"

    with pytest.raises(TemplateTextError) as raised:
        render_job_script(**_render_kwargs(template_script_text=text))

    assert [str(problem) for problem in raised.value.problems] == [
        "Line 2: This line runs CASTEP but is left out because {{mem_per_cpu}} has no value."
    ]
    assert render_job_script(
        **_render_kwargs(template_script_text=text), mem_per_cpu_gb=4.0
    ).endswith("srun -n 8 castep.mpi job1 --mem=4G\n")


def test_template_text_quotes_the_working_directory_like_the_command() -> None:
    script = render_job_script(
        **_render_kwargs(
            template_script_text="#!/bin/bash\ncd {{working_directory}}\n{{castep_command}}\n",
            remote_dir="/work/my results/job1",
        )
    )

    assert "cd '/work/my results/job1'\n" in script


def test_template_text_never_gets_directives_spliced_in() -> None:
    text = "#!/bin/bash\n#SBATCH -J {{job_name}}\n{{castep_command}}\n"

    assert render_job_script(
        **_render_kwargs(template_script_text=text), queue_name="daily", mem_per_cpu_gb=6.0
    ) == ("#!/bin/bash\n#SBATCH -J job1\nsrun -n 8 castep.mpi job1\n")


def test_validate_template_text_reports_each_problem_by_line() -> None:
    text = (
        "#!/bin/bash\n"
        "#SBATCH -J {{jobname}}\n"
        "#SBATCH -t {{}}\n"
        "cd {{working_directory}\n"
        "# {{castep_command}}\n"
    )

    problems = validate_template_text(text)

    assert [str(problem) for problem in problems] == [
        "Line 2: {{jobname}} is not a template variable.",
        "Line 3: {{}} names no variable.",
        "Line 4: {{ is not closed with }}.",
        "The template does not run CASTEP. Use {{castep_command}}, or {{seed_name}} on a "
        "line that is not a comment.",
    ]
    with pytest.raises(TemplateTextError) as raised:
        render_job_script(**_render_kwargs(template_script_text=text))
    assert raised.value.problems == tuple(problems)
    assert "Line 2: {{jobname}} is not a template variable." in str(raised.value)


@pytest.mark.parametrize(
    ("typed", "offered"),
    [
        ("walltme", "walltime"),
        ("jobname", "job_name"),
        ("Walltime", "walltime"),
        ("castep_comand", "castep_command"),
        ("num_procs", "num_processes"),
        ("nodes", None),
        ("foo", None),
        ("seed", None),
    ],
)
def test_close_template_variable_offers_the_one_close_name(typed: str, offered) -> None:  # noqa: ANN001
    assert close_template_variable(typed) == offered


def test_close_template_variable_offers_nothing_when_two_names_are_close() -> None:
    # Equally close, and both close though not equally.
    assert close_template_variable("alpha_x", ("alpha_a", "alpha_b")) is None
    assert close_template_variable("alpha_ab", ("alpha_a", "alpha_b", "alpha_abc")) is None
    assert close_template_variable("alpha_ab", ("alpha_abc", "omega")) == "alpha_abc"


def test_a_mistyped_variable_carries_the_edit_to_its_close_name() -> None:
    text = "#!/bin/bash\n#SBATCH -t {{walltme}} -J {{ jobnme }}\n#SBATCH -N {{nodes}}\n{{castep_command}}\n"

    problems = validate_template_text(text)

    assert [(p.line, p.fix_label, p.fix) for p in problems] == [
        (2, "Use {{walltime}}", TemplateEdit(2, 11, 22, "{{walltime}}")),
        (2, "Use {{job_name}}", TemplateEdit(2, 26, 38, "{{job_name}}")),
        (3, "", None),
    ]
    assert problems[0].message == "{{walltme}} is not a template variable."


@pytest.mark.parametrize(
    "text",
    [
        "#!/bin/bash\n{{castep_command}}\n",
        "#!/bin/sh\n{{ castep_command }}\n",
        "#!/bin/bash\nsrun -n {{num_processes}} castep.mpi {{seed_name}}\n",
        "#!/bin/bash\n  mpirun castep {{seed_name}} # run\n",
    ],
)
def test_validate_template_text_accepts_a_template_that_runs_castep(text: str) -> None:
    assert validate_template_text(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "#!/bin/bash\n#SBATCH -J {{seed_name}}\n",
        "#!/bin/bash\nsrun castep.mpi job\n",
        "#!/bin/bash\necho {{job_name}}\n",
    ],
)
def test_validate_template_text_refuses_a_template_that_does_not_run_castep(text: str) -> None:
    assert [problem.line for problem in validate_template_text(text)] == [0]


@pytest.mark.parametrize("text", ["{{castep_command}}\n", "\n#!/bin/bash\n{{castep_command}}\n"])
def test_validate_template_text_needs_a_shebang_on_the_first_line(text: str) -> None:
    assert [str(problem) for problem in validate_template_text(text)] == [
        "Line 1: A job script must start with #! and its shell, such as #!/bin/bash."
    ]


def test_find_template_variables_gives_each_use_with_its_place() -> None:
    uses = find_template_variables("a {{queue}} b {{ nope }}\n{{seed_name}}")

    assert uses == [
        TemplateVariableUse(name="queue", line=1, start=2, end=11),
        TemplateVariableUse(name="nope", line=1, start=14, end=24),
        TemplateVariableUse(name="seed_name", line=2, start=0, end=13),
    ]
    assert [use.known for use in uses] == [True, False, True]


def test_format_mem_per_cpu() -> None:
    assert format_mem_per_cpu(4.0) == "4G"
    assert format_mem_per_cpu(7.5) == "7680M"
    assert format_mem_per_cpu(None) == ""
    assert format_mem_per_cpu(0) == ""


def test_template_sets_partition_for_template_text() -> None:
    def sets(text: str, queue_system: str = "slurm") -> bool:
        return template_sets_partition(
            "", cluster_name="x", queue_system=queue_system, template_script_text=text
        )

    assert sets("#SBATCH -p gpu\n{{castep_command}}\n") is True
    assert sets("#SBATCH --partition=gpu\n{{castep_command}}\n") is True
    assert sets("#SBATCH -p {{queue}}\n{{castep_command}}\n") is False
    assert sets("#SBATCH -p gpu\n#SBATCH -p {{queue}}\n{{castep_command}}\n") is False
    # {{queue}} outside a partition line does not reach the partition.
    assert sets("#SBATCH -p gpu\necho {{queue}}\n{{castep_command}}\n") is True
    assert sets("#SBATCH -J x\n{{castep_command}}\n") is False
    assert sets("#SBATCH -p gpu\n{{castep_command}}\n", queue_system="addqueue") is False
    # Text wins over the SCARF built-in, which names its partition.
    assert (
        template_sets_partition(
            "", cluster_name="SCARF", queue_system="slurm", template_script_text="{{seed_name}}"
        )
        is False
    )


def test_template_display_name_names_template_text() -> None:
    assert (
        template_display_name("/t/site.sh", cluster_name="x", template_script_text="x")
        == "Custom template"
    )
    assert template_display_name("/t/site.sh", cluster_name="x", template_script_text=" ") == (
        "site.sh"
    )


# ------------------------------------------------------------------ the editor


@pytest.mark.parametrize("token", ["builtin:slurm-basic", "builtin:scarf-slurm"])
@pytest.mark.parametrize(("queue", "memory"), [("", None), ("compute", None), ("compute", 7.5)])
def test_builtin_template_text_renders_its_builtin_script(
    token: str, queue: str, memory: float | None
) -> None:
    inputs = dict(
        cluster_name="Cluster",
        queue_system="slurm",
        seed_name="Si_relax",
        num_processes=64,
        cores_per_node=32,
        walltime="24:00:00",
        remote_dir="/work/user/Si_relax",
        castep_executable="castep.mpi",
        mem_per_cpu_gb=memory,
        queue_name=queue,
    )
    text = builtin_template_text(token, cluster_name="Cluster")

    assert validate_template_text(text) == []
    assert render_job_script(
        template_script_path="", template_script_text=text, **inputs
    ) == render_job_script(template_script_path=token, **inputs)


def test_builtin_template_text_picks_the_profile_fallback() -> None:
    scarf = builtin_template_text("builtin:scarf-slurm", cluster_name="Other")
    slurm = builtin_template_text("builtin:slurm-basic", cluster_name="SCARF")

    assert builtin_template_text("", cluster_name="scarf") == scarf
    assert builtin_template_text("/my/file.sh", cluster_name="SCARF") == scarf
    assert builtin_template_text("", cluster_name="Redwood") == slurm
    assert scarf != slurm


def test_template_line_spans_marks_known_unknown_and_unclosed_variables() -> None:
    line = "x {{walltime}} {{wall}} {{ y"

    assert template_line_spans(line) == [
        TemplateSpan(2, 14, "variable"),
        TemplateSpan(15, 23, "unknown"),
        TemplateSpan(24, 26, "unknown"),
    ]
    assert template_line_spans("plain") == []


@pytest.mark.parametrize(
    ("line", "comment"),
    [("# a note", True), ("  # indented", True), ("#SBATCH -n 4", False), ("#!/bin/bash", False)],
)
def test_is_comment_line(line: str, comment: bool) -> None:
    assert is_comment_line(line) is comment


def test_preview_template_lines_align_with_the_template() -> None:
    text = (
        "#!/bin/bash\n"
        "#SBATCH -p {{queue}}\n"
        "#SBATCH -t {{walltime}}\n"
        "echo {{nope}} {{ open\n"
        "{{castep_command}}\n"
    )
    values = {"queue": "", "walltime": "01:00:00", "castep_command": "srun -n 4 castep.mpi Si"}

    lines = preview_template_lines(text, values)

    assert len(lines) == len(text.split("\n"))
    assert lines[0] == PreviewLine("#!/bin/bash")
    assert lines[1] == PreviewLine("#SBATCH -p {{queue}}", omitted=("queue",))
    assert lines[2] == PreviewLine("#SBATCH -t 01:00:00", (TemplateSpan(11, 19, "value"),))
    assert lines[3] == PreviewLine(
        "echo {{nope}} {{ open",
        (TemplateSpan(5, 13, "unknown"), TemplateSpan(14, 16, "unknown")),
    )
    assert lines[4].text == "srun -n 4 castep.mpi Si"
    assert lines[5] == PreviewLine("")


def test_omitted_line_reason_names_each_missing_value() -> None:
    assert omitted_line_reason(("mem_per_cpu",)) == "no memory request"
    assert omitted_line_reason(("queue", "mem_per_cpu")) == "no queue chosen and no memory request"


def test_preview_template_values_use_the_profile_defaults() -> None:
    values = preview_template_values(template_profile())

    assert values == {
        "job_name": "Si_relax",
        "seed_name": "Si_relax",
        "num_processes": "32",
        "num_nodes": "1",
        "cores_per_node": "32",
        "walltime": "12:00:00",
        "working_directory": "/work/alice/Si_relax",
        "castep_executable": "castep.mpi",
        "castep_command": "srun -n 32 castep.mpi Si_relax",
        "queue": "compute",
        "mem_per_cpu": "4G",
    }


def test_preview_template_values_follow_a_queue_and_a_missing_username() -> None:
    values = preview_template_values(
        template_profile(username="", default_mem_per_cpu_gb=None), queue_name="big"
    )

    assert values["queue"] == "big"
    assert values["cores_per_node"] == values["num_processes"] == "128"
    assert values["walltime"] == "48:00:00"
    assert values["castep_executable"] == "c2"
    assert values["mem_per_cpu"] == ""
    assert values["working_directory"] == "/path/to/jobs/Si_relax"
    assert preview_template_values(template_profile(default_queue_name=""), None)["queue"] == ""


def _apply(text: str, edit: TemplateEdit) -> str:
    lines = text.split("\n")
    line = lines[edit.line - 1]
    lines[edit.line - 1] = line[: edit.start] + edit.text + line[edit.end :]
    return "\n".join(lines)


def test_template_text_advice_adds_missing_queue_and_memory_lines() -> None:
    text = "#!/bin/bash\n#SBATCH -n {{num_processes}}\n#SBATCH -t 1:00:00\n\n{{castep_command}}\n"

    advice = template_text_advice(text)

    assert [(item.line, item.fix_label) for item in advice] == [
        (0, "Add queue line"),
        (0, "Add memory line"),
    ]
    assert "does not use {{queue}}" in advice[0].message
    fixed = _apply(text, advice[0].fix)
    assert fixed.split("\n")[3] == "#SBATCH -p {{queue}}"
    fixed = _apply(fixed, template_text_advice(fixed)[0].fix)
    assert fixed.split("\n")[3:5] == [
        "#SBATCH -p {{queue}}",
        "#SBATCH --mem-per-cpu={{mem_per_cpu}}",
    ]
    assert template_text_advice(fixed) == []


@pytest.mark.parametrize(
    ("line", "fixed"),
    [
        ("#SBATCH -p scarf", "#SBATCH -p {{queue}}"),
        ("#SBATCH --partition=long", "#SBATCH --partition={{queue}}"),
        ("#SBATCH --partition long", "#SBATCH --partition {{queue}}"),
    ],
)
def test_template_text_advice_puts_the_queue_in_a_hard_coded_partition(
    line: str, fixed: str
) -> None:
    text = (
        f"#!/bin/bash\n{line}\n#SBATCH --mem-per-cpu={{{{mem_per_cpu}}}}\n{{{{castep_command}}}}\n"
    )

    (advice,) = template_text_advice(text)

    assert (advice.line, advice.fix_label) == (2, "Use {{queue}}")
    assert _apply(text, advice.fix).split("\n")[1] == fixed


@pytest.mark.parametrize("option", ["--mem=16G", "--mem-per-cpu=4000M", "--mem 8G"])
def test_template_text_advice_puts_mem_per_cpu_in_a_hard_coded_memory_request(
    option: str,
) -> None:
    text = f"#!/bin/bash\n#SBATCH -p {{{{queue}}}}\n#SBATCH {option}\n{{{{castep_command}}}}\n"

    (advice,) = template_text_advice(text)

    assert (advice.line, advice.fix_label) == (3, "Use {{mem_per_cpu}}")
    assert _apply(text, advice.fix).split("\n")[2] == "#SBATCH --mem-per-cpu={{mem_per_cpu}}"


@pytest.mark.parametrize(
    ("text", "line"),
    [("#!/bin/bash\n{{castep_command}}", "#!/bin/bash"), ("{{castep_command}}", "")],
)
def test_template_text_advice_without_sbatch_lines_adds_after_the_shebang_or_first(
    text: str, line: str
) -> None:
    advice = template_text_advice(text)[0]

    fixed = _apply(text, advice.fix).split("\n")
    expected = [line, "#SBATCH -p {{queue}}"] if line else ["#SBATCH -p {{queue}}"]
    assert fixed[: len(expected)] == expected


def test_template_text_advice_warns_of_an_optional_variable_off_an_sbatch_line() -> None:
    text = (
        "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
        "echo {{queue}} {{queue}}\n{{castep_command}}\n"
    )

    advice = template_text_advice(text)

    assert [(item.line, item.fix) for item in advice] == [(4, None)]
    assert str(advice[0]) == (
        "Line 4: {{queue}} is not on an #SBATCH line; the whole line is left out when it "
        "has no value."
    )
    assert template_text_advice("   \n") == []


def test_submission_template_notes_name_the_choices_the_template_ignores(tmp_path) -> None:  # noqa: ANN001
    plain = "#!/bin/bash\n{{castep_command}}\n"
    config = template_profile(template_script_text=plain)
    none = SubmissionTemplateNotes()

    assert submission_template_notes(
        config, queue_name="compute", memory_requested=True
    ) == SubmissionTemplateNotes(
        queue="The job script template does not use the chosen queue.",
        memory="The job script template does not use the memory request.",
    )
    assert submission_template_notes(
        config, queue_name="", memory_requested=True
    ) == SubmissionTemplateNotes(memory="The job script template does not use the memory request.")
    assert submission_template_notes(config, queue_name="", memory_requested=False) == none
    covered = template_profile(
        template_script_text="#!/bin/bash\n#SBATCH -p x\n#SBATCH --mem=4G\n{{castep_command}}\n"
    )
    assert submission_template_notes(
        covered, queue_name="compute", memory_requested=True
    ) == SubmissionTemplateNotes(
        queue="The job script template sets its own partition, which takes precedence."
    )
    uses = template_profile(
        template_script_text=(
            "#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
            "{{castep_command}}\n"
        )
    )
    assert submission_template_notes(uses, queue_name="compute", memory_requested=True) == none
    # A file naming a partition wins over the queue; files get the memory line written in.
    fixed = tmp_path / "fixed.sh"
    fixed.write_text("#!/bin/bash\n#SBATCH -p fixed\n$castep_command\n", encoding="utf-8")
    assert submission_template_notes(
        template_profile(template_script_path=str(fixed)),
        queue_name="compute",
        memory_requested=True,
    ) == SubmissionTemplateNotes(
        queue="The job script template sets its own partition, which takes precedence."
    )
    assert (
        submission_template_notes(template_profile(), queue_name="compute", memory_requested=True)
        == none
    )
    # addqueue uses no script.
    assert (
        submission_template_notes(
            replace(config, queue_system="addqueue"), queue_name="compute", memory_requested=True
        )
        == none
    )


def test_a_partition_line_sbatch_does_not_read_is_not_said_to_take_precedence() -> None:
    late = "#!/bin/bash\n{{castep_command}}\n#SBATCH -p fixed\n"
    config = template_profile(template_script_text=late)

    assert not template_sets_partition(
        "", cluster_name="Alpha", queue_system="slurm", template_script_text=late
    )
    assert submission_template_notes(
        config, queue_name="compute", memory_requested=False
    ) == SubmissionTemplateNotes(queue="The job script template does not use the chosen queue.")


def test_template_text_advice_moves_a_shared_option_to_a_line_of_its_own() -> None:
    text = "#!/bin/bash\n#SBATCH -J job --mem 4G -t 1:00:00\n#SBATCH -p {{queue}}\n{{castep_command}}\n"

    (advice,) = template_text_advice(text)

    assert advice.fix_label == "Use {{mem_per_cpu}}"
    assert _apply(text, advice.fix).split("\n")[1:3] == [
        "#SBATCH -J job -t 1:00:00",
        "#SBATCH --mem-per-cpu={{mem_per_cpu}}",
    ]


def test_template_text_advice_skips_options_inside_quotes() -> None:
    text = (
        '#!/bin/bash\n#SBATCH --comment="try -p debug here"\n#SBATCH --partition=compute\n'
        "#SBATCH --mem-per-cpu={{mem_per_cpu}}\n{{castep_command}}\n"
    )

    (advice,) = template_text_advice(text)

    assert advice.line == 3
    assert _apply(text, advice.fix).split("\n")[2] == "#SBATCH --partition={{queue}}"


def test_template_text_advice_only_reads_directives_before_the_first_command() -> None:
    text = (
        "#!/bin/bash\n#SBATCH -n 4\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n"
        "module load CASTEP\n#SBATCH -p late\n{{castep_command}}\n"
    )

    (advice,) = template_text_advice(text)

    assert (advice.line, advice.fix_label) == (0, "Add queue line")
    assert _apply(text, advice.fix).split("\n")[1:5] == [
        "#SBATCH -n 4",
        "#SBATCH --mem-per-cpu={{mem_per_cpu}}",
        "#SBATCH -p {{queue}}",
        "module load CASTEP",
    ]
    # Rendering a $name template file still places a spliced line after its last one.
    assert insert_partition_directive("#!/bin/bash\n#SBATCH -n 4\necho\n#SBATCH -J x\n", "q") == (
        "#!/bin/bash\n#SBATCH -n 4\necho\n#SBATCH -J x\n#SBATCH -p q\n"
    )


def test_template_text_advice_counts_lines_as_the_editor_does() -> None:
    # A form feed is a line break to splitlines() but not to the editor.
    text = "#!/bin/bash\n# a\fb\n#SBATCH -p {{queue}}\n#SBATCH --mem=1G\necho {{queue}}\n"

    advice = template_text_advice(text)

    assert [item.line for item in advice] == [4, 5]


def test_format_mem_per_cpu_ignores_values_that_are_not_finite() -> None:
    assert format_mem_per_cpu(float("nan")) == ""
    assert format_mem_per_cpu(float("inf")) == ""


def test_template_text_advice_replaces_a_quoted_memory_request() -> None:
    text = '#!/bin/bash\n#SBATCH -p {{queue}}\n#SBATCH --mem="4G"\n{{castep_command}}\n'

    (advice,) = template_text_advice(text)

    assert advice.fix_label == "Use {{mem_per_cpu}}"
    assert _apply(text, advice.fix).split("\n")[2] == "#SBATCH --mem-per-cpu={{mem_per_cpu}}"


def test_variables_only_in_ignored_directives_count_as_unused() -> None:
    text = (
        "#!/bin/bash\nmodule load CASTEP\n#SBATCH -p {{queue}}\n"
        "#SBATCH --mem-per-cpu={{mem_per_cpu}}\n{{castep_command}}\n"
    )

    assert [advice.fix_label for advice in template_text_advice(text)] == [
        "Add queue line",
        "Add memory line",
    ]
    assert template_text_ignores_queue(text)
    assert template_text_ignores_memory(text)
    assert not template_text_ignores_queue("#!/bin/bash\n#SBATCH -p {{queue}}\necho\n")


def test_format_mem_per_cpu_ignores_values_too_large_to_convert() -> None:
    assert format_mem_per_cpu(1e308) == ""


def test_template_text_lines_break_only_at_newlines() -> None:
    # A form feed (or \v, \x1c,  ) is a line break to str.splitlines,
    # but not to the editor: validation, rendering and the preview agree.
    text = "#!/bin/bash\n# a\fb {{queue}}\n{{castep_command}}\n"

    assert template_text_lines(text) == [
        "#!/bin/bash",
        "# a\fb {{queue}}",
        "{{castep_command}}",
        "",
    ]
    assert "".join(template_text_lines(text, keepends=True)) == text
    assert [use.line for use in find_template_variables(text)] == [2, 3]
    assert validate_template_text("#!/bin/bash\n# a\f{{bad}}\n{{castep_command}}\n")[0].line == 2

    values = {"queue": "", "castep_command": "srun castep.mpi Si"}
    # The whole line 2 is left out, not just the part after the form feed.
    assert render_template_text(text, values) == "#!/bin/bash\nsrun castep.mpi Si\n"
    preview = preview_template_lines(text, values)
    assert [line.omitted for line in preview[:3]] == [(), ("queue",), ()]


@pytest.mark.parametrize(
    ("mem_per_cpu_gb", "expected"),
    [(None, None), (8.0, 8.0), (7.5, 7.5), (7.4999, 7.5), (5.93, 6072 / 1024), (0.0, None)],
)
def test_mem_per_cpu_request_gb_is_what_the_script_sends(
    mem_per_cpu_gb: float | None, expected: float | None
) -> None:
    assert mem_per_cpu_request_gb(mem_per_cpu_gb) == expected


@pytest.mark.parametrize(
    ("text", "sends"),
    [
        ("#!/bin/bash\n#SBATCH --mem-per-cpu={{mem_per_cpu}}\n{{castep_command}}\n", True),
        ("#!/bin/bash\n#SBATCH --mem=16G\n{{castep_command}}\n", False),
        ("#!/bin/bash\n{{castep_command}}\n", False),
        ("#!/bin/bash\n#SBATCH -J job_{{mem_per_cpu}}\n{{castep_command}}\n", False),
        ("", True),
    ],
)
def test_template_sends_memory_request(text: str, sends: bool) -> None:
    config = template_profile(queues=(), default_queue_name="", template_script_text=text)

    assert template_sends_memory_request(config, queue_name="") is sends


def test_template_file_with_its_own_memory_line_keeps_it(tmp_path) -> None:  # noqa: ANN001
    own = tmp_path / "own.sh"
    own.write_text("#!/bin/bash\n#SBATCH --mem=16G\n$castep_command\n", encoding="utf-8")
    plain = tmp_path / "plain.sh"
    plain.write_text("#!/bin/bash\n#SBATCH -n 4\n$castep_command\n", encoding="utf-8")

    for path, sends in ((own, False), (plain, True)):
        config = template_profile(queues=(), default_queue_name="", template_script_path=str(path))
        assert template_sends_memory_request(config, queue_name="") is sends
