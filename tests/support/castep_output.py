"""Synthetic ``.castep`` diagnostics, memory estimates and parallel layouts.

The line formats are those CASTEP 26.11 printed for small synthetic Si cells
(serial, MPI and task-farmed runs); the figures are made up.
"""

from __future__ import annotations

SHIELDING_WARNING = """\
!          WARNING! Fractional occupancy of states detected           !
!                       Magnetic Shielding  is not                    !
!                     implemented for metallic systems                !"""

RUN_BANNER = " Run started: Sat, 12 Dec 2026 22:31:12 +0000\n"


def layout_text(processes: int | None, *, farms: int | None = None) -> str:
    """Return the run's ``HOW THIS CASTEP CALCULATION WILL RUN`` lines.

    ``processes=None`` gives the one line a run on one core prints.
    """

    if processes is None:
        return "This calculation will use 1 CPU core in total.\n"
    split = (
        f"Calculation is split into {farms} farms.\n"
        if farms
        else "Calculation is not split into farms.\n"
    )
    return (
        f"This calculation will use {processes} CPU cores in total:\n\n"
        f"   MPI processes:                          {processes}\n"
        "   OpenMP threads per process:             1\n\n" + split
    )


def kpoints_text(count: int) -> str:
    return f"                       Number of kpoints used =             {count}\n"


def complete_table(total: str = "780.6 MB", disk: str = "0.0 MB") -> str:
    """Return an estimate table with the baseline row, as each run prints first."""

    return (
        "+---------------- MEMORY AND SCRATCH DISK ESTIMATES PER PROCESS --------------+\n"
        "|                                                     Memory          Disk    |\n"
        "| Baseline code, static data and system overhead      690.0 MB         0.0 MB |\n"
        "| Model and support data                               89.2 MB         0.0 MB |\n"
        "|                                               ----------------------------- |\n"
        f"| Approx. total storage required per process          {total}         {disk} |\n"
        "+-----------------------------------------------------------------------------+\n"
    )


def partial_table(total: str = "102.8 MB") -> str:
    """Return an estimate table without the baseline row, as geometry steps print."""

    return (
        "+---------------- MEMORY AND SCRATCH DISK ESTIMATES PER PROCESS --------------+\n"
        "|                                                     Memory          Disk    |\n"
        "| Model and support data                              100.0 MB         0.0 MB |\n"
        "| Geometry minimisation requirements                    1.5 MB         0.0 MB |\n"
        "|                                               ----------------------------- |\n"
        f"| Approx. total storage required per process          {total}       512.0 MB |\n"
        "+-----------------------------------------------------------------------------+\n"
    )


def memory_run_text(
    *,
    processes: int | None = 8,
    kpoints: int | None = 4,
    farms: int | None = None,
    total: str | None = "780.6 MB",
) -> str:
    """Return one run: banner, layout, k-point count and complete table.

    ``kpoints=None`` leaves the count out, and ``total=None`` the table, as in
    a run killed before CASTEP printed them.
    """

    text = RUN_BANNER + layout_text(processes, farms=farms)
    if kpoints is not None:
        text += kpoints_text(kpoints)
    if total is not None:
        text += complete_table(total)
    return text
