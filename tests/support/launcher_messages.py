"""What an MPI launcher writes to stderr when a local CASTEP run fails.

The local runner records a failed process's whole stderr as the job's message.
``OPEN_MPI_5_ABORT_WITHOUT_HELP_FILES`` is an Open MPI 5 run of ``mpirun -n 2
castep.mpi`` on a parameter file CASTEP rejects, on an install whose launcher
help files are missing (host name changed; its launcher starts each of its
own notices with a NUL character). The other texts follow Open MPI's
published help messages, with the job's names filled in.
"""

from __future__ import annotations

_RULE = "-" * 74

#: The notice Open MPI prints when a process calls ``MPI_ABORT``, with the
#: launcher's trailing help-aggregation lines.
OPEN_MPI_ABORT_NOTICE = f"""{_RULE}
MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD
with errorcode 1.

NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.
You may or may not see output from other processes, depending on
exactly when Open MPI kills them.
{_RULE}
[node01:12345] 3 more processes have sent help message help-mpi-api.txt / mpi-abort
[node01:12345] Set MCA parameter "orte_base_help_aggregate" to 0 to see all help / error messages
"""

#: Open MPI 5's abort notice followed by the launcher's own report of the abort.
OPEN_MPI_5_ABORT_NOTICE = f"""{_RULE}
MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD
  Proc: [[37140,1],0]
  Errorcode: 1

NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.
You may or may not see output from other processes, depending on
exactly when Open MPI kills them.
{_RULE}
{_RULE}
prterun has exited due to process rank 0 with PID 0 on
node node01 calling "abort". This may have caused other processes
in the application to be terminated by signals sent by prterun
(as reported here).
{_RULE}
"""

_TCP_WARNING = (
    "[node01][[37140,1],{rank}][../../../../../../opal/mca/btl/tcp/btl_tcp_proc.c:266:"
    "mca_btl_tcp_proc_create_interface_graph] Unable to find reachable pairing between "
    "local and remote interfaces"
)

#: A real run's stderr: transport warnings, the abort notice, then the
#: launcher's report of the abort in the form it takes when its help file is missing.
OPEN_MPI_5_ABORT_WITHOUT_HELP_FILES = f"""{_TCP_WARNING.format(rank=0)}
{_TCP_WARNING.format(rank=1)}
{_RULE}
MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD
  Proc: [[37140,1],0]
  Errorcode: 1

NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.
You may or may not see output from other processes, depending on
exactly when Open MPI kills them.
{_RULE}
\0{_RULE}
Sorry!  You were supposed to get help about:
    prun:proc-ordered-abort
But I couldn't open the help file:
    /usr/lib/x86_64-linux-gnu/prrte3/share/prte/help-prun.txt: No such file or directory.
Sorry!
{_RULE}
\0"""

#: The launcher could not start the program.
EXECUTABLE_NOT_FOUND = f"""{_RULE}
mpirun was unable to find the specified executable file, and therefore
did not launch the job.  This error was first reported for process
rank 0; it may have occurred for other processes as well.

NOTE: A common cause for this error is misspelling a mpirun command
      line parameter option (remember that mpirun interprets the first
      unrecognized command line token as the executable).

Node:       node01
Executable: castep.mpi
{_RULE}
"""

#: The launcher could not place the processes asked for.
NOT_ENOUGH_SLOTS = f"""{_RULE}
There are not enough slots available in the system to satisfy the 64
slots that were requested by the application:

  castep.mpi

Either request fewer slots for your application, or make more slots
available for use.
{_RULE}
"""


def missing_help_notice(topic: str) -> str:
    """Return the notice a launcher whose help files are missing prints for ``topic``."""

    return f"""{_RULE}
Sorry!  You were supposed to get help about:
    {topic}
But I couldn't open the help file:
    /usr/lib/x86_64-linux-gnu/prrte3/share/prte/help-prte-rmaps-base.txt: No such file or directory.
Sorry!
{_RULE}
"""


#: Too few slots, on an install whose launcher help files are missing.
NOT_ENOUGH_SLOTS_WITHOUT_HELP_FILES = missing_help_notice("prte-rmaps-base:alloc-error")
