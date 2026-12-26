Running and Monitoring Jobs
===========================

Every workflow turns its calculations into jobs. You start them from the job
table on a workflow page, on this computer or on an HPC cluster, and follow
them in the ``Job Dashboard``, the tray at the bottom of the main
window. This page shows how to submit jobs, read the dashboard, watch a
relaxation, recover from a failure and set up a cluster.

For developers: the service contract behind these behaviours (state authority,
runner contracts and the stuck-job safeguards) is in :doc:`/job_lifecycle`.

Submitting jobs
---------------

Each workflow job table runs its ``ready`` rows either on this computer or on a
configured cluster. A row's inputs are written when it is submitted, not when
it is configured: each run action first saves the workflow's current
configuration and then submits the rows.

To submit jobs from a workflow page:

1. Configure the rows in the job table.
2. Optionally select the rows to run. Highlighted rows are what is affected.
3. Click the run button below the table. With nothing selected the buttons read
   ``Run all locally`` and ``Run all on cluster`` and every row is submitted;
   rows that are not ready are skipped. With rows selected they read ``Run
   selected locally`` and ``Run selected on cluster``. A row is ready when it
   has not run yet (it reads ``ready``), or its job ``failed``, ``stopped`` or
   was ``cancelled``, whether or not you dismissed it from the Job Dashboard.
   Running a row whose job ended may first ask, once for all of them, whether
   to continue from the previous run or start again (see
   :ref:`resubmit-continue-or-start-again`); ``Cancel`` there submits nothing.
   The buttons are disabled when no row they would submit is ready, and their
   tooltip says why, naming the rows' statuses (``Every selected row is
   running or completed.``) or a page's own reason, such as an invalid sweep
   value.
4. Fill in the submission dialog (see `Local submission`_ and
   `Cluster submission`_) and click its accept button, which names the
   submission: ``Run 6 jobs`` locally, ``Submit 6 jobs`` on a cluster.

The same actions are in a row's right-click menu, which opens the same menu in
every workflow table, in this order: ``Run local``, ``Run on cluster``,
``Cancel``, ``Inspect failure``, ``Configure…``, ``Remove``, then any
table-specific entries below a separator (``Continue relaxation…`` and
``Export relaxed structure`` in the relaxation tables), and last, below another
separator, ``Open containing folder`` and ``Export inputs/outputs…``. Quantum
Corrections and Hyperfine Coupling have no ``Remove``. Right-clicking a row
outside the selection selects it first (see :ref:`workflow-row-menu`). With
focus on the table, the Menu key or Shift+F10 opens the same menu for the
current row (with focus on a row's button, for that row), selecting it first
when it is outside the selection. A row
whose job ended is run again with ``Run local`` or ``Run on cluster``, edited
with ``Configure…`` and removed with ``Remove``, as any other row.
``Run local`` and ``Run on cluster`` follow the run buttons' rule for the
selected rows: disabled, with the same reason as their tooltip, when none of
them can run. The Job Dashboard's ``Resubmit…`` says why in the same way when
no selected job can run again, and so does a dashboard row's ``Resubmit…``
button for its job.

The last two entries reach a job's files on disk, whatever its status, and
work for completed jobs, which the Job Dashboard does not list:

``Open containing folder``
   Opens the selected row's job folder in the file manager. It needs exactly
   one selected row whose job folder exists on this computer; a cluster job's
   folder appears once its outputs are retrieved.
``Export inputs/outputs…``
   Asks for a folder and copies the CASTEP input and output files of every
   selected row's job into it, one sub-folder per job named after its seed
   (``_2``, ``_3``… are added when two jobs share a seed). The files copied
   are ``.cell``, ``.param``, ``-in.cell``, ``.castep``, ``-out.cell``, ``-out.cif``,
   ``.geom``, ``.md``, ``.ts``, ``.bands``, ``.phonon``, ``.den_fmt`` and the
   ``.err`` and ``.NNNN.err`` error files, including task-farmed ``_farmNNN`` copies.
   Checkpoints (``.check``, ``.castep_bin``) are left out. Replacing files
   already in the folder is confirmed first, and files that cannot be copied
   are listed when the copy ends. A folder that already holds the jobs' own
   folders (such as ``files/pristine_relaxation``) is refused, since the files
   would be copied onto themselves.

When an entry does not apply, it is greyed out and its tooltip says why: the
row has no job yet, or its job has no local folder or no CASTEP files.

The button row below each table also offers ``Configure selected
parameters…`` and ``Remove selected``. Quantum Corrections has no ``Remove
selected`` because its rows are derived from completed relaxations.

Local submission
~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/local_submission_dialog.webp
   :alt: The local submission dialog headed 'Run 6 Cutoff Energy jobs', with
         cores per job, jobs at once and the cores the run uses.

   The local submission dialog for the six-row cutoff sweep of the CoF₂
   example (:doc:`/user_guide/examples/cof2`).

``Run all locally`` and ``Run selected locally`` open ``Run calculations
locally``. Before the first local run, choose the CASTEP executable and the
``mpirun`` launcher in ``Setup > CASTEP``: ``CASTEP executable`` and ``MPI
launcher``, each with ``Browse…``, the latter also with ``Auto-detect``. Each
path is saved as soon as you finish editing it (see
:doc:`/getting_started/castep_setup`). ``mpirun`` is also discovered on ``PATH`` and in common
install prefixes. Multi-core local runs need a configured or discovered
``mpirun``; without one, cores per job are limited to 1. Installing the CASTEP
keyword catalogue from the same dialog is described in
:doc:`/castep_keyword_catalog`.

The heading names the page the jobs come from and how many there are (``Run 6
Cutoff Energy jobs``); hold the pointer over it to list the jobs.

1. Set ``Cores per job``. The first local run in a project offers every
   physical core of this computer (every logical core where the physical count
   cannot be read): OpenMPI's ``mpirun`` refuses more processes than physical
   cores, so on a computer with two threads per core the logical count would
   not start. Later runs offer the count used last in that project, capped at
   this computer's physical cores the same way. Without ``mpirun`` the count is
   1 and is not remembered.
2. With more than one job, set ``Jobs at once``: 1 runs them one after
   another, a larger number runs that many side by side.
3. Read the line beneath: ``Uses 16 of 20 cores`` multiplies the two numbers
   and compares the total with this computer's logical cores. It turns to the
   warning colour when the total is larger, since jobs that share cores run
   slower. A task-farming check blocks the run button when a row's farm count
   exceeds the cores per job. An uneven split between farms gives a warning
   and still allows submission.
4. Click ``Run 6 jobs`` (the button gives the count).

Jobs run in the background, so the window never blocks, inside the job
directories created at submission time. A local job passes through ``queued``
only when the parallel-concurrency limit is already full. Status text in the
dashboard and the workflow tables is colour-coded.

Cluster submission
~~~~~~~~~~~~~~~~~~

``Run all on cluster`` and ``Run selected on cluster`` open ``Run calculations
on a remote cluster``. It chooses the cluster and overrides its runtime
settings for this submission.

1. Pick the ``Remote cluster``. ``Edit cluster…`` beside it opens that
   cluster's profile in ``Setup > HPC clusters``; when it closes, the dialog
   shows the profile as saved and checks the request again, keeping what was
   typed.
2. Pick a ``Queue or partition``. It lists the profile's queues for SLURM and
   ``addqueue`` alike, starting on the default queue. Picking a queue fills
   cores per job, maximum runtime and memory from that queue; a hint shows the
   queue's maximum walltime, and says so when the job template sets its own
   partition. A name the profile does not list can be typed and is submitted as
   it is. Pressing ``Enter`` in the box keeps the typed name and does not
   submit the dialog. The last-used queue is remembered per project with the
   other last-used settings.
3. Check ``Remote working directory`` and ``Username``, then set
   ``Processor cores per job`` and ``Maximum runtime`` (``HH:MM:SS``).
   The line under the core count says how many k-points the jobs' initial SCF
   uses and names any task farms, and ``Balanced choices`` lists core counts
   that divide evenly over those it knows (see :ref:`balanced-core-counts`).
   For an ``addqueue`` cluster, ``Node placement`` sets how the cores spread
   across compute nodes (see :ref:`addqueue-node-placement`).
4. Set the memory request. For a SLURM cluster tick ``Memory per CPU (GB)`` to
   request memory per allocated CPU; it is off by default, so jobs are
   submitted with no memory directive (see :ref:`slurm-memory-requests`). For
   an ``addqueue`` cluster set ``Memory per core (GB)`` and, optionally,
   ``Submission note``. Where the profile gives its nodes' memory, a hint under
   the field gives the most memory per process the request fits (see
   :ref:`cluster-node-memory`).
5. Enter ``Cluster password or key passphrase``, and for a cluster behind a
   gateway ``Jump host password or key passphrase``, unless a matching
   connection is already active or the system keyring option supplies them (see
   `Cluster profiles and connections`_).
6. Click ``Submit 6 jobs`` (the button counts the jobs being submitted). It
   stays disabled while a request is certain to fail (see
   :ref:`cluster-submission-checks`).

MuFinder uploads the generated ``.cell`` / ``.param`` inputs and submits them to
the cluster's scheduler. A ``Submitting to cluster`` window shows which job is
being sent. Its ``Cancel`` keeps the jobs already submitted, cancels the job
being sent once the cluster has accepted it, and submits none of the rest.

- On SLURM the chosen queue becomes an ``#SBATCH -p`` directive and the memory
  request an ``#SBATCH --mem-per-cpu`` line. The partition is written into the
  script and left out when the template already names one with ``-p`` or
  ``--partition`` (as the built-in SCARF template does), so a hand-written
  partition wins. Template text (see `Job script templates`_) gets neither
  line written in: it places them itself with ``{{queue}}`` and
  ``{{mem_per_cpu}}``. A warning, in the warning colour on its own line
  directly under ``Queue or partition``, says when the queue's template sets
  its own partition, which takes precedence, or when its template text does
  not use the chosen queue (no ``#SBATCH`` line names a partition or uses
  ``{{queue}}``). The queue's walltime limit stays a plain hint under it. A
  second warning, directly under ``Memory per CPU (GB)`` and only while that
  box is ticked, says when the template text does not use the memory request
  (no ``#SBATCH`` line requests memory or uses ``{{mem_per_cpu}}``). Neither
  shows for an ``addqueue`` cluster. Only ``#SBATCH`` lines before the
  script's first command count, as ``sbatch`` reads no later ones.
- The job template's job name is the job's CASTEP seed name, so a SLURM
  queue lists each job under its own label (``Sweep_1_ecut_400``,
  ``quantum_phonon_…``, ``barrier_…``), and a batch mixing workflows keeps each
  job's own name.
- On Redwood, MuFinder submits with ``addqueue``, using the chosen queue,
  ``Memory per core (GB)`` and ``Submission note``, and the node placement
  described below.
- Cluster submission refuses job labels containing anything other than letters,
  digits, ``.``, ``_`` and ``-``, because remote paths and scheduler commands
  use the label directly. Remote job directories are deleted recursively over
  SFTP, never through a remote shell command.
- When a matching cluster connection is already active, submission reuses it
  and does not ask for a password or passphrase again. A new connection is
  reported in the status bar (*"Connected to SCARF as alice"*) and the
  submission carries on; a connection that fails stops it with a warning that
  says why (see `Host keys and connection checks`_).

.. _cluster-submission-checks:

Checks before submission
^^^^^^^^^^^^^^^^^^^^^^^^

The dialog blocks a request that is certain to fail or be refused, warns about
one that would run but waste resources, and only hints where the judgement
rests on an estimate. A block is shown in the error colour on its own line
directly under the field it is about, which carries it as its accessible
description too, and the submit button stays disabled until the field is corrected;
``Enter`` does not submit past it. The block clears as soon as the request
fits.

The dialog opens showing all its settings where the screen has room. On a
screen too short for them, the dialog is no taller than the screen, the
``Submission settings`` scroll, and the submit button and ``Cancel`` stay at the
bottom; a block that appears is scrolled into view, so the reason the submit
button is disabled is never out of sight.

.. list-table::
   :header-rows: 1
   :widths: 50 30 20

   * - Check
     - Shown under
     - Outcome
   * - More task farms than processor cores
     - ``Processor cores per job``
     - Block
   * - More cores than the profile's nodes run, with ``Scheduler decides`` or
       on SLURM
     - ``Processor cores per job``
     - Block
   * - A node placement that does not divide the cores, or that the profile's
       nodes cannot hold
     - ``Node placement``
     - Block
   * - A walltime that is not readable, or longer than the queue's maximum
     - ``Maximum runtime``
     - Block
   * - A queue name that would need quoting
     - ``Queue or partition``
     - Block
   * - A memory request that fits no node of the profile
     - The memory field
     - Block
   * - Cores that divide unevenly into task farms
     - ``Processor cores per job``
     - Warning
   * - A job template that ignores the queue or the memory request
     - ``Queue or partition``, ``Memory per CPU (GB)``
     - Warning
   * - A core count that shares the k-points unevenly
     - ``Balanced choices``
     - Hint

A block that rests on the cluster profile's figures (its node list, node memory
or a queue's maximum walltime) names them and ends *Use Edit cluster… if the
cluster profile is out of date.* (*Correct the cluster profile in Setup > HPC
clusters if it is out of date.* where the dialog cannot open the profile). A
block about the request alone, such as a walltime that is not readable, does
not. A missing cluster, username, working directory, SLURM walltime or
password is still asked for when the submit button is clicked.

.. _cluster-node-memory:

Node memory
^^^^^^^^^^^

A profile's node list (see `Cluster nodes`_) may give each kind of node its
memory. The memory each process asks for is ``Memory per core (GB)`` on an
``addqueue`` cluster and ``Memory per CPU (GB)`` on a SLURM cluster while it is
ticked, as the job script writes it (in whole megabytes). Unticked, or when the
queue's job script template does not carry the request (it has no
``{{mem_per_cpu}}``, or a memory line of its own), the scheduler or the template
decides and no memory is checked.

One node holds as many processes as both its processes per node and its memory
allow. At 7.5 GB per process, a Redwood node of 32 processes and 190 GB holds
25 (187.5 GB), the node of 155 GB holds 20, and a node of 64 processes and
510 GB holds all 64. A node whose memory is not known limits nothing by memory.

- With a ``Node placement`` of a number per node, enough nodes must each hold
  that many processes. 32 per node at 7.5 GB needs 240 GB on each node, so on
  Redwood it fits only the 28 nodes of 510 GB, and 29 such nodes are refused.
- With ``Scheduler decides``, and on SLURM, the nodes together must hold the
  job's processes.

Nothing is rounded in the request's favour. The hint under the memory field
gives the most memory per process the layout fits, rounded down to 0.01 GB:
``Up to 15.93 GB per process fits the cluster profile's nodes at 32 per node.``
With ``Scheduler decides``, and on SLURM, the figure allows the scheduler to
spread the processes over as many nodes as it has, so it can be far above what
a full node gives, and the hint says so. A SLURM template that fixes the
processes on each node (``-N`` with ``--ntasks-per-node``) can need more memory
per node than the hint allows. No hint shows when the profile gives no node memory.

.. _balanced-core-counts:

Balanced core counts
^^^^^^^^^^^^^^^^^^^^

MuFinder estimates how evenly the initial SCF work could split across cores
using the k-point and farm counts. Actual CPU use and run time can vary.
MuFinder works out, without running CASTEP, how many k-points each
job's initial SCF uses, from the ``.cell`` and ``.param`` inputs the submission
sends: those a row's job will be written with, including a job run again after
its row was edited; for a relaxation run again with ``Continue``, the inputs it
keeps from its run; and for a relaxation continued with ``Continue
relaxation…``, the inputs it has just written to its folder. The count runs
before the dialog opens, behind a busy indicator when it takes a while.

- The line under ``Processor cores per job`` gives the count: ``The initial SCF
  uses 12 k-points.`` for one job, ``Each job's initial SCF uses 12 k-points.``
  when every job uses the same number, and the range for a mixed batch. A
  task-farmed job names its farms too: ``4 task farms, each with 6 k-points in
  the initial SCF.`` For a batch, a sentence such as ``Each job uses 4 task
  farms.`` or ``The jobs use 2 to 4 task farms.`` follows the count. When the
  farm counts differ, the tooltip lists every job's farms and k-points. The line also
  says how many jobs have no count, with the reason when they share one; the
  line's tooltip lists each such job with its reason.
- For a mixed batch with jobs that have no count, the line says how many jobs
  the count covers: ``2 jobs' initial SCFs each use 4 k-points. 1 job has no
  k-point count: …``.
- ``Balanced choices`` lists the core counts balanced for every job with a
  count, smallest first. A count is balanced for a job when it divides evenly
  into the job's task farms and each farm's cores divide the k-point count or
  are a whole multiple of it. A count must also divide evenly into the task
  farms of a job with no k-point count. The list stops at four times the largest k-point
  count times its farms. Picking an entry sets ``Processor cores per job``; the
  list shows the entry the core count matches.
- Each entry says how its cores divide: ``24: 4 farms × 6 cores, 1 k-point per
  core``, or ``12: 2 cores per k-point`` without farming. The k-point part is
  left out unless every job has the same k-point count. When the jobs' farm
  counts differ, an entry is the core count alone.
- When no job has a k-point count but some are farmed, the list offers up to
  eight multiples of the farm count (the least common multiple of different
  counts), and the line says that the choices consider only the farms.
- When the core count shares a job's k-points unevenly, a note under the list
  says which: ``Each farm gets 5 cores, which do not share 6 k-points evenly.``
  Cores that do not divide into the farms get the task-farm warning instead,
  and fewer cores than farms the block.
  The note is advice only: the submit button stays enabled, and the task-farm checks
  are unchanged.

The count is the number of symmetry-distinct points of the Monkhorst-Pack grid
(``KPOINT_MP_GRID``, or the grid ``KPOINT_MP_SPACING`` gives) under time
reversal and, when the cell sets ``SYMMETRY_GENERATE``, the symmetry operations
spglib finds at 0.001 Å, with atoms told apart by their full species label
(``H`` and ``H:mu`` differ) and, for a spin-polarised run, by their ``SPIN=``
value. A ``KPOINTS_LIST`` counts its points. A job has no count when its inputs
hold something this does not model: non-collinear spins, spin-orbit coupling,
a ``SYMMETRY_TOL`` other than 0.001 Å, ``KPOINT_MP_OFFSET``, ``SYMMETRY_OPS``
or another k-point or symmetry entry, a cell entry not known to leave the
generated symmetry alone, ``SPIN=`` values on ``POSITIONS_ABS`` rows, a spacing
in a unit other than ``1/ang``, a species not written as its element symbol
(optionally followed by ``:`` and a tag, as in ``H:mu``), no k-point
specification, or inputs that cannot be read.
The count is for the initial SCF: a run that continues from a checkpoint, or a
geometry that changes symmetry during a run, may use another.

.. _addqueue-node-placement:

Node placement on addqueue clusters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``Node placement`` appears below ``Processor cores per job`` for ``addqueue``
clusters only. It starts on ``Scheduler decides``, which sends the total alone
(``-n 128``) and leaves the spread across nodes to the scheduler.

The other entries split the total equally, one entry per number of processes
per node that divides the total exactly, largest first: for 128 cores,
``2 nodes × 64 per node`` sends ``-n 2x64`` and ``4 nodes × 32 per node`` sends
``-n 4x32``. The line under the list shows the ``-n`` value that will be sent.
Only splits the profile's node list (see `Cluster nodes`_) can hold are
listed. Redwood has 19 nodes that run up to 32 processes and 28 that run up to
64, so a split of more than 32 per node can use at most 28 nodes, one of 32 or
fewer at most 47, and none can exceed 64 per node. The nodes' memory can narrow
this further (see :ref:`cluster-node-memory`). A cluster with no recorded node
list offers every exact split.
Requesting 32 or fewer per node does not choose the node type; the scheduler
may still place them on larger nodes.

Changing ``Processor cores per job`` rebuilds the list and keeps the chosen
processes per node. If that number no longer fits the new total, the entry is
shown as ``(not possible)``, a block under it says why, and the submit button
stays disabled until another split is picked or the total fits again. MuFinder never
rounds the request. The choice is remembered with the other last-used
submission settings; a project saved before the option existed starts on
``Scheduler decides``. SLURM submissions are unchanged.

Working with selected rows
~~~~~~~~~~~~~~~~~~~~~~~~~~

The workflow job tables (cutoff and k-point convergence, pristine and muon
relaxation, UEP, Energy Barriers, Quantum Corrections) and the Job Dashboard
share one rule for controls embedded in a row: highlighted rows are what is
affected.

- A control on a row that is part of a multi-row selection targets the
  selection. When at least two selected rows can take the action, MuFinder
  asks first, with three choices: apply to all selected (or eligible) rows,
  apply to this row only, or cancel. Cancelling changes nothing, and a
  drop-down returns to the value it showed before. When only one selected row
  can take it, the clicked row is acted on without a prompt.
- A control on a row outside the selection first makes that row the selection,
  then acts on it alone, without a prompt.
- The prompt uses the same wording in every table. It names the action and the
  number of rows, and when some selected rows cannot take the action (for
  example rows locked because their job has been queued) it states how many
  will be skipped.
- After the prompt is answered the table selection is set to the selected
  rows (``All``) or the clicked row (``This ... only``); cancelling restores the
  previous selection.
- Controls that propagate: the ``Supercell`` drop-down, the ``Fix cell``
  checkbox, the per-row remove button, and every Job Dashboard row button
  (``Cancel``, ``Resubmit…``, ``Inspect…``, ``Check now`` and ``✕``).
- A row's ``Configure…`` button and ``Open analysis`` in the UEP table always act
  on their own row and never prompt, whatever is selected. On a selected row
  they leave the selection as it is; on a row outside the selection that row
  becomes the selection, as for any row control. To configure the selected
  rows together, click
  ``Configure selected parameters…`` or choose ``Configure…`` from the row menu.

What a click will affect is shown before the click, without changing any text
inside the rows, so tables stay usable on a small laptop screen:

- While two or more rows are selected, the row controls that will act on all of
  them are drawn with a heavier border. Single-row controls are not.
- Each workflow table shows ``N selected`` beside its buttons. The Job
  Dashboard shows ``N selected · row actions apply to all selected`` in its
  header strip, only while two or more rows are selected.
- After a multi-row ``Supercell`` or ``Fix cell`` change the status bar reports
  how many rows were changed and how many were skipped.

A selection may mix rows an action applies to with rows it does not (a
finished row when cancelling, a completed row when running). Every action then acts on
the rows it applies to and says how many it left out:

- Run, Cancel and Inspect in the row menu are offered when at least one
  selected row qualifies, act on those rows only, and carry the count when it
  is partial, for example ``Cancel (2 of 5)``. An entry is greyed
  out, with no count, only when no selected row qualifies. A row with no label yet has no job
  and counts as not qualifying. On the convergence pages a row whose value is
  invalid or repeats another row's cannot run, so Run is greyed out when every
  row it would run is one of those.
- The run buttons and the menu's run entries submit the rows that are ready and
  the status bar counts the rest: ``Submitted 3 jobs; skipped 2 rows``. The
  summary gives counts only, so it fits the status bar; the Journal and the
  Job Dashboard say where the jobs went.
- The three-way prompt of a row control states the same split (``Set this
  supercell on 3 of 5 selected rows? 2 are not eligible and will be
  skipped.``).

Actions that remove, cancel, dismiss or delete are always confirmed,
whichever way they are triggered (row control, button below the table,
right-click menu, or Delete/Backspace):

- Removing rows asks once for the whole batch, stating the number of rows and
  how many already have a submitted job (the cutoff and k-point tables also
  state how many jobs are still queued or running and will be cancelled). This
  includes rows that were never submitted. When a removed row's job folder
  holds files (cutoff and k-point sweeps, pristine and muon relaxations,
  energy-barrier paths), one prompt then asks what to do with them:
  ``Delete files``, ``Move files`` (into a ``removed_from_workflow`` folder)
  and, when more than one folder may be asked about, ``Delete all`` /
  ``Move all``; for several rows it also says which of them it is about. ``Cancel`` is its default button and its
  Escape choice. Every row's question is answered
  before anything is removed, cancelled, deleted or moved, and ``Cancel`` at
  any of them keeps every row of the batch as it was, rows not yet configured
  included.
- For a row control on a multi-row selection the three-way prompt is the
  confirmation, so you are not asked twice. When removing rows, that prompt
  names each choice that would cancel a queued or running job and says how
  many (and, on the convergence pages, any jobs that stay in the project).
- Removing rows or a convergence sweep says, in the same confirmation, when
  a job it removes may still have output on its cluster, as ``Dismiss`` does,
  counting those jobs (``The result of 1 job being removed is not in the
  project yet``): removing does not fetch it, so use ``Check now`` or
  ``Refresh queue`` first to keep it.
- A single-row ``Cancel`` or ``Dismiss`` on the Job Dashboard, and ``Cancel``
  or ``Dismiss`` in a workflow table's or the dashboard's right-click menu, ask
  before acting, as does Delete or Backspace on the dashboard. Running a job
  again asks before it deletes a previous run's output (see
  :ref:`resubmit-continue-or-start-again`).
- Deleting a saved supercell, a comparison table, a magnetic field workspace
  or an analysis, and removing imported relaxations, are confirmed the same way.
- In every confirmation the safe choice is the default button and the one
  Escape selects, and the buttons are labelled with the action
  (``Delete supercell`` / ``Cancel``, ``Remove 3 rows``) rather than Yes/No.
  When the action is itself cancelling jobs, the safe button is ``Don't
  cancel`` instead of ``Cancel`` (``Cancel 2 jobs`` / ``Don't cancel``), so it
  cannot be read as the action. Delete or Backspace on the dashboard over
  active and ended jobs together asks ``Cancel 1, dismiss 1`` / ``Keep them``.
  In the three-way row-control prompt Escape
  answers that safe button; it is the default button when the control removes,
  cancels or dismisses, and the all-selected choice is the default otherwise
  (``Supercell``, ``Fix cell``, ``Resubmit…``, ``Inspect…``, ``Check now``).
- Questions that change nothing destructive also name their answers:
  ``Save`` / ``Don't save`` / ``Cancel`` when closing a project whose layouts or
  viewer choices changed since the last save, ``Switch
  host`` / ``Cancel`` for a host-structure mismatch, ``Change functional`` /
  ``Cancel`` when adopting a result converged with another functional, and
  ``Trust host key`` / ``Cancel`` for an unknown SSH host key.
- If a save fails while closing, for example on a read-only folder or a full
  disk, the reason is shown and the window stays open, whether or not closing
  asked first. The next close asks, so ``Don't save`` is always a way out. The
  file that could not be written keeps its earlier content. The exception is a
  project with only an upgrade or tidying from opening it to write: that closes
  without a message, and opening it next time does the same work again.

The Job Dashboard
-----------------

.. figure:: ../_generated/screenshots/job_dashboard.webp
   :alt: The main window with the Job Dashboard tray below the Cutoff
         Convergence page, listing a failed, a stopped and a cancelled job.

   Failed, stopped and cancelled cutoff jobs of the CoF₂ example on the ``Job
   Dashboard``.

The ``Job Dashboard`` lists the jobs that still need attention: active jobs,
failed jobs, stopped jobs and cancelled jobs. Completed jobs leave it after
their results are handled, and a failed, stopped or cancelled job that you
``Dismiss`` is hidden without losing its records. Tick ``Show dismissed`` in the
header strip to list the dismissed jobs as well (it starts unticked in each project
you open): their labels are greyed, the
tooltip says when each was dismissed, and their actions work as on any other
row. Rows are listed in the order
their jobs were created, and that order survives closing and reopening the
project: resubmitting or continuing a job does not move its row.

The tray's header strip
~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/job_dashboard_collapsed.webp
   :alt: The main window with the Job Dashboard collapsed to its header strip,
         which reads 1 failed, 1 stopped and 1 cancelled.

   The same jobs with the ``Job Dashboard`` collapsed to its header strip.

The strip along the top of the tray stays in view while the tray is shown. From
left to right it holds:

- the ``Job Dashboard`` button, which collapses the tray to the strip and expands
  it again. Ctrl+J (Cmd+J on macOS) does the same from anywhere in the window;
  expanding with the key moves focus into the table, and collapsing with focus in
  the table moves it to the button;
- a count of the listed jobs in each state, each with its state's glyph and word
  (``4 running``, ``12 queued``, ``2 failed``), in the order running, queued,
  submitting, retrieving, failed, stopped, cancelled. A state with no jobs is
  left out, and an empty dashboard reads ``No jobs``. The counts cover the jobs
  the dashboard lists, so dismissed jobs count only while ``Show dismissed`` is
  ticked. Each count is a toggle that filters the table by its state (see
  `Filtering by state`_);
- ``Show all``, while any count is ticked;
- the selection hint, while two or more rows are selected;
- ``Show dismissed``, which works whether the tray is collapsed or expanded.

Expanded, the tray is as tall as its rows need, and at least one row tall. It
takes at most 70 % of the height it shares with the page above it; beyond that
the table scrolls. It grows and shrinks as jobs join and leave the dashboard,
and follows the window as it is resized. Dragging the tray's top edge sets a
height of your own, kept within the open project across folds, unfolds and
emptying/reopening (clamped to the 70 % cap if the window shrinks).

When the rows need more room than the page above can give up, the page keeps
its size and its lower part is hidden behind the tray. The page does not
scroll: collapse the tray to see the rest of it. Collapsing the tray, or the rows
needing less room, shows the whole page again. Moving keyboard focus with Tab to
a control the tray hides collapses the tray, and a tray that comes to cover the
focused control takes focus to its ``Job Dashboard`` button, so focus is never out of sight. The window never changes size for the tray,
and its smallest size is the same collapsed or expanded. Double-clicking a row,
or ``Open in`` its stage, collapses the tray only while it hides part of the page.

Collapsed, the tray is the strip alone and cannot be dragged taller. Its rows
are out of sight, so the selection is cleared and Delete and Backspace do
nothing; the runtimes stop ticking until the tray is expanded, while the counts
keep up. Creating or opening a project shows the strip with the table collapsed,
even when the project contains jobs.

While the dashboard lists no jobs, the tray is the strip alone, reading ``No
jobs`` (or, while a count is ticked, that count at ``0`` with ``Show all``), and
the ``Job Dashboard`` button and Ctrl+J do nothing. If you start with no listed jobs,
the tray opens automatically when you submit a job or use ``Show dismissed``
to list one. When the last listed job leaves, the tray returns to the strip.
If you collapse the tray, it stays collapsed as jobs come and go; a collapse
that MuFinder makes to reveal a focused control or opened stage page does not
count as a user fold, so new jobs open the tray again. A state filter that lists none of the
jobs leaves the tray as it was: the jobs are still there, and ``Show all`` in
the strip lists them again.

At the window's smallest size the page has no height to spare, so an expanded
tray with jobs covers the bottom of the page, the ``Run jobs`` box included.
Moving focus to a run button with Tab collapses the tray, and the
``Job Dashboard`` button or Ctrl+J shows the whole page again.

The tray always sits at the bottom of the window; it cannot be moved or float
on its own. ``View > Job Dashboard`` shows and hides it.

Filtering by state
~~~~~~~~~~~~~~~~~~

Click a count in the strip to list only the jobs in that state: ``2 failed``
lists the two failed jobs. Click more counts to list several states together;
the table lists the jobs in any ticked state. A ticked count has a border and a
filled background. Click it again to untick it, or click ``Show all``, which
shows after the counts while any is ticked, to untick them all and list every
job.

- The counts always cover every job the dashboard lists, ticked or not, so the
  strip still reads the whole dashboard while the table shows part of it.
- A ticked state whose last job leaves the dashboard stays in the strip as a
  ticked ``0 failed``, until you untick it or click ``Show all``: over an empty
  table while other jobs are listed, or as the strip alone when none are. An
  unticked state with no jobs is left out.
- ``Show dismissed`` decides which jobs are listed, and the ticked counts narrow
  that list by state. Ticking or unticking ``Show dismissed`` keeps the ticked
  counts: with ``failed`` ticked, it adds or removes the dismissed failed jobs.
- A row the filter hides leaves the selection; the rows still shown stay
  selected, and a hidden row comes back unselected. Row buttons, the context
  menu and Delete and Backspace act only on the rows shown.
- The expanded tray fits the rows shown, and at least one row.
- Clicking a count while the tray is collapsed ticks it and expands the tray.
  Unticking a count or ``Show all`` leaves the tray as it is, and collapsing or
  expanding the tray keeps the ticked counts.
- The filter is not kept: every project opens with no count ticked, and so does
  MuFinder.

The table
~~~~~~~~~

Each row has these columns:

``Job``
   The job's label. A **μ⁺** badge marks a positive muon and **Mu** marks
   muonium. The badge appears before the label for Relaxations, Quantum
   Corrections, Hyperfine Coupling and Energy Barriers jobs whose charge
   state is known. Hold the pointer over the label to read the charge state
   in full. Jobs without a known muon charge state have no badge.

   When you cancel or resubmit a job, the confirmation shows its badge
   and names the charge state. This also applies when you reconnect to
   cancel a job on a cluster. If the label is blank, the initial dashboard
   prompt identifies the job by its row number. For several jobs the
   prompt gives counts by charge state, separately for jobs to cancel
   and jobs to dismiss.

   This lets you distinguish two runs of the same site even when both are
   called ``Random Site 1``. The badge leaves the saved label, CASTEP seed
   and scheduler job name unchanged.

``Stage``
   The navigator's name for the page the job belongs to, such as ``Cutoff
   Energy``, ``Relaxations`` or ``Quantum Corrections``.

``Status``
   The job's state with its reason or progress beside it:
   ``failed · SCF did not converge``, ``stopped · walltime``, ``running · step
   12 of 100``. Hold the pointer over the cell for when and how the status was
   last checked (``Last checked: 2 min ago, from the cluster's queue``) and
   what that check found (``The scheduler reported the job as queued.``); for a failed or stopped job the tooltip first gives the cause
   and at most one short next step, in the words of the ``Failed job`` dialog
   (see `When a job fails`_). A small clock on the row means the
   status of an active cluster job could not be confirmed; the tooltip says
   why. The cluster is not connected, the job has not been checked for a
   while, no scheduler job ID was recorded for it, or MuFinder lost track of
   it: the scheduler no longer lists the job and its folder on the cluster
   holds no output from this run. Such a job stays active, since it may still
   be queued or running, and MuFinder never ends it on its own. A job
   MuFinder lost track of is checked again every minute and completes as soon
   as its output appears. A job with no scheduler job ID is looked at only
   when you press ``Refresh queue``, which completes it when the output in its
   folder is complete. ``Cancel`` ends either in the project.

``Where``
   ``local``, or the cluster's name (``SCARF``).

``Job ID``
   The scheduler's job ID (``4127731``). It is blank for a local job and for a
   cluster job that has none yet.

``Runtime``
   How long the job has run.

``Cores``
   The processes it runs on.

``Action``
   Every action that applies to the job, each in its own place (see `Acting
   on jobs`_). Return, Enter or Space press them; see `Using the dashboard
   from the keyboard`_ for how to reach them.

Every column is at least as wide as its contents, and ``Job``, ``Stage``,
``Status``, ``Where`` and ``Job ID`` share the spare width, ``Job`` the most.
A very long failure reason is shortened with ``…``; its tooltip gives it in
full. ``Runtime`` and ``Cores`` are right-aligned. When the window is too narrow
for every column, the table scrolls sideways.

Double-click a row to show its stage's page with the job's row selected. The
counts in the header strip filter the table by state (see `Filtering by
state`_); select rows to act on them, as in `Working with selected rows`_.

Job states
~~~~~~~~~~

The ``Status`` column shows where each job is:

``ready``
   Shown in a workflow table for a row that has not run: it has no job yet, or
   its job has been created but not submitted. Submit it from that
   table (see `Submitting jobs`_). The Job Dashboard does not list these.

``submitting``
   MuFinder is handing the job to a local process or a cluster scheduler.

``queued``
   The job has been accepted and is waiting to run, including a cluster job
   SLURM holds, requeues, or is still configuring before it starts.

``running``
   CASTEP is running locally or on the selected cluster. When a queued cluster
   job starts, the status bar reports *"Cluster job started running: <label>"*
   once the check that saw it ends. A check that changes several jobs reports
   them together, for example *"Checked 5 cluster jobs: 1 completed, 1 stopped
   at its walltime limit"*.
   A running relaxation shows its geometry-optimisation progress (see
   :ref:`geometry-optimisation-progress`).

``retrieving``
   A cluster job has finished on the scheduler and MuFinder is copying and
   parsing output files.

``completed``
   The calculation finished successfully. Completed jobs leave the dashboard.

``failed``
   The process, scheduler, retrieval, or parser reported a failure. Failed jobs
   remain in the dashboard so their diagnostics can be inspected with
   ``Inspect…``. They can be run again from their row or with ``Resubmit…``. A cluster job fails when
   the scheduler reports that it failed, or when the scheduler no longer runs
   it and its CASTEP output is incomplete, unreadable or missing. A job the
   scheduler reports as failed still completes when its CASTEP output is
   complete.

``stopped``
   A cluster calculation reached its walltime limit before producing a
   successful CASTEP completion marker: the scheduler reported ``TIMEOUT``, or
   the scheduler log downloaded with an incomplete output records a time-limit
   kill. A local job that was still active when MuFinder closed also ends up
   here, unless its CASTEP output is complete: then it is completed when the
   project is opened. When CASTEP outlived MuFinder and finishes later, the job
   is completed the next time the project is opened. Stopped jobs remain in the
   dashboard and can be inspected and resubmitted.

``cancelled``
   You cancelled a queued or running job. Cancelled jobs remain in the
   dashboard and can be resubmitted.

Failed, stopped and cancelled jobs are the jobs that did not finish. MuFinder
records why each one did not finish, and that reason decides which of the three
words its row shows.

Acting on jobs
~~~~~~~~~~~~~~

Each row's ``Action`` column shows every action that applies to the job, in
three slots that keep their places down the table: the first runs or stops the
job, the second looks at it, and the third dismisses it. A slot with nothing to
offer stays blank.

.. list-table::
   :header-rows: 1

   * - Job state
     - First slot
     - Second slot
     - Third slot
   * - ``queued``
     - ``Cancel``
     -
     -
   * - ``submitting``
     - ``Cancel``
     - ``Check now`` when closing cut off a cluster submission
     -
   * - ``retrieving``
     - ``Cancel``
     - ``Check now`` on a cluster job
     -
   * - ``running``
     - ``Cancel``
     - ``Inspect…`` on a relaxation that shows its progress
     -
   * - ``failed``, ``stopped``
     - ``Resubmit…``
     - ``Inspect…``
     - ``✕``
   * - ``failed`` or ``stopped`` on a cluster because its output could not be
       retrieved or its result recorded, or MuFinder lost track of it
     - ``Resubmit…``
     - ``Check now``
     - ``✕``
   * - ``cancelled``
     - ``Resubmit…``
     -
     - ``✕``
   * - ``cancelled`` on a cluster that was not told
     - ``Resubmit…``
     - ``Check now``
     - ``✕``

``Resubmit…`` is greyed out on a job that no workflow row holds any more, on a
job whose sweep is not the one on show on its page, and on an imported job: it
follows the same rule as the right-click menu's ``Resubmit…``, and its tooltip
gives the same reason. A dismissed job listed with ``Show dismissed`` keeps its
other buttons but has no ``✕``. Hold the pointer over ``✕`` to see what it
does.

Right-click a row for the same actions applied to the selection, followed by
``Open in <stage>``: each is enabled when it applies to at least one selected
job, acts on those jobs only, and carries the count when it is partial
(``Dismiss (2 of 3)``). The context-menu key and Shift+F10 open the same menu
for the current row.

``Cancel``
   Cancels an active job after asking for confirmation.

   When a cluster job has a scheduler job ID but its cluster is not
   connected, a ``Cluster not connected`` question names the cluster and the
   number of jobs (the job itself when there is one), with three answers:

   - ``Reconnect and cancel`` connects as ``Refresh queue`` does, asking for a
     password or passphrase when the profile needs one, and then cancels the
     jobs on the cluster. Jobs on the cluster that was connected are
     cancelled there first.
   - ``Cancel in project only`` cancels the jobs in MuFinder without
     contacting the cluster, where they may keep running.
   - ``Don't cancel``, the default and the answer to Escape, leaves the jobs
     active and unchanged. Nothing is connected and nothing is recorded.

   Jobs on several clusters that are not connected share one question, and
   ``Reconnect and cancel`` connects to each in turn, leaving the last one
   connected. If a connection fails, the question opens again with the reason
   and what to check, so you can try again or cancel in the project only. A
   job that ends while the question is open is left as it is, and after
   ``Reconnect and cancel`` a job whose cluster came back meanwhile is
   cancelled there without connecting again.

   A cluster job with no scheduler job ID, or whose cluster is not set up in
   ``Setup > HPC clusters``, is cancelled in the project only without a
   question, since connecting cannot help: the status bar says the cluster
   was not contacted. A job cancelled in the project only may still be queued
   or running on the cluster, so its row keeps ``Check now``, its status
   tooltip says the cluster was not told, and ``Refresh queue`` stays in the
   status bar. Once a check gets an answer the question is settled: a job the
   scheduler still lists returns to ``queued`` or ``running``, where
   ``Cancel`` reaches the scheduler, and a job it no longer lists stays
   cancelled without ``Check now``. A job with no scheduler job ID cannot be
   asked about, so it keeps ``Check now`` until a check finds its complete
   output or you run it again. A job whose submission was cut off when
   MuFinder closed is treated the same way.

   If the scheduler refuses the cancel, a ``Cluster cancellation failed``
   warning names the job and its scheduler job ID, with the scheduler's own
   message under ``Details``, and the status bar says the cancel failed. If
   the connection drops while the cancel is asked, the status bar shows the
   connection as lost before the warning opens, and the warning says the
   connection was lost; use ``Cancel`` again, which offers to reconnect. A
   cancel is only ever sent to the job's own cluster: if MuFinder is connected
   to another cluster by the time the cancel is made (a connection you gave up
   waiting for that completed later), nothing is sent, and the warning says
   MuFinder is not connected to the job's cluster; use ``Cancel`` again. Jobs
   cancelled together share one warning. The job stays active, since it may
   still be queued or running, and ``Refresh queue`` shows whether it is
   still on the cluster. A scheduler may also refuse to cancel a job that has
   just ended; the next check then settles it as usual.

   Removing a row cancels its active jobs in the same way, once the removal's
   own questions are answered. The removal is already confirmed, so the
   question then also says the row is removed whichever you choose and that a
   job you don't cancel stays active in the Job Dashboard. A job whose row you
   removed stays on the Job Dashboard until its cancel is confirmed: after a
   failed cancel, or when you answered ``Don't cancel``, it stays active there
   with ``Cancel``. After ``Don't cancel``, the removal's status bar message
   says how many jobs you left active.

   A cluster job that is still ``submitting`` has no scheduler job ID yet, so
   its cancel waits for one: once the cluster accepts the job, MuFinder
   records it as submitted and then cancels it there, and the status bar says
   the cancellation was requested until the cluster confirms it. If the
   submission fails, there is nothing to cancel. If you close MuFinder before
   the cluster accepts the job, the cancel is not sent. A job the cluster
   accepted as MuFinder closed opens ``queued`` with its scheduler job ID, so
   use ``Cancel`` again. A job whose submission the close cut off opens with
   no scheduler job ID, so ``Cancel`` can end it in the project only and it
   may still be running on the cluster, as described above.

   If you close MuFinder while ``Cancel`` is connecting, nothing more is asked
   or cancelled; the jobs stay as they were. A removal waiting on that
   ``Cancel`` stops too and saves nothing; its rows and files stay as they
   were, unless a row's folder vanished while the removal asked its
   questions, when the rows before that one have already gone.

``Inspect…``
   Shows why a failed or stopped job failed (see `When a job fails`_). On a
   running relaxation it opens the progress dialog (see `Watching a
   relaxation`_).

``Check now``
   Offered in place of ``Inspect…`` on a failed or stopped cluster job whose
   output may still be on the cluster: it could not be retrieved, its result
   could not be recorded, or MuFinder lost track of the job. It is also
   offered on a cluster job stuck ``retrieving``, cancelled in the project
   only, or whose submission was cut off when MuFinder closed (whether active
   or cancelled), which may still be running there. The status tooltip says why
   the row offers it. MuFinder asks the scheduler about the job and, when
   the scheduler no longer runs it, fetches its output. When the job's cluster
   is not connected, it connects first, as ``Refresh queue`` does, asking for
   your password if the cluster profile needs one, or for a key passphrase when
   one could help, as for an encrypted key file; a cluster it cannot reach
   is named in a warning and the job is left as it was. The row changes when
   the answer arrives: a calculation that finished on the cluster is completed
   from the retrieved output, so its result is used without running it again,
   and a job the scheduler lists again returns to ``queued`` or ``running``. A
   check that finds nothing new leaves the job as it was. Active jobs are
   checked every minute, and ``Refresh queue`` in the status bar checks every
   job on the cluster at once (see `Monitoring and retrieval`_).

``Resubmit…``
   Runs the job's workflow row again, as the row's ``Run`` does, on the job's
   own target: locally, or on its own cluster, which the submission dialog
   preselects. The inputs are rebuilt from the row as it shows now, an edit
   made with ``Configure…`` and not run since included, and when the job has a
   checkpoint MuFinder asks whether to continue from it or start again (see
   :ref:`resubmit-continue-or-start-again`). Available for failed, stopped and
   cancelled jobs whose row still holds them. Cancelling it, or the row's
   ``Run``, leaves the edit stored on the row, as the row's ``Run`` does;
   ``Resubmit…`` stays available for the job and asks the same question again.
   A relaxation row's ``Continue relaxation…`` is not offered until the row
   runs: use ``Run`` or ``Resubmit…`` and choose ``Continue``. The scheduler submit script is
   regenerated on every submission, so an updated walltime, core count, or
   memory request takes effect on resubmission.

``✕`` (Dismiss)
   Hides a failed, stopped or cancelled job from the dashboard, after asking
   for confirmation. Nothing else changes: its records are kept, its workflow
   row still reads ``failed``, ``stopped`` or ``cancelled``, and ``Show
   dismissed`` lists it again. The confirmation says when the job's output may
   still be on the cluster: dismissing does not retrieve it, so use ``Check
   now`` or ``Refresh queue`` first to keep the result. A job that runs again,
   from its row, ``Resubmit…`` or a ``Check now`` or ``Refresh queue`` that
   finds it, is listed again.

``Open in <stage>``
   In the right-click menu, and what a double-click on the row does: shows the
   stage's page with the job's row selected. When a job has no row on the page,
   the page still shows and the status bar says so. For a selection it needs
   the selected jobs to belong to one stage.

Pressing Delete or Backspace with dashboard rows selected cancels the active
jobs and dismisses the failed, stopped and cancelled ones, after one summary
that states both and names a lone job; refusing it leaves every selected job
untouched. The status bar then reports both. It never
runs a job again or deletes its records.

A ``Cancel`` or ``✕`` on a single row asks for confirmation; on a row inside
a multi-row selection the "all selected jobs / this job only / cancel" prompt
serves as that confirmation. Every row button acts this way on a selection.
For ``Cancel`` the prompt asks ``Cancel all 2 selected jobs?`` with the buttons
``All 2 selected jobs``, ``This job only`` and ``Don't cancel``; a single job
asks ``Cancel job 'name'?`` with ``Cancel job`` and ``Don't cancel``. ``Don't
cancel`` is the default button and the Escape choice, and leaves every job as
it was, whatever it is doing.

.. _removed-row-jobs:

A removed row's job
~~~~~~~~~~~~~~~~~~~

Removing a workflow row whose job is queued or running cancels that job. The
row and its folder go at once, but the job stays on the dashboard until its
cancellation is confirmed, so a job that may still be running is never lost
from sight. It belongs to no row any more: ``Resubmit…`` is greyed out.

- A queued local job is cancelled at once and goes with its row.
- A running local job stays, reading ``running`` with ``Cancel``, until its
  process has ended; then it goes.
- A cluster job with a scheduler job ID on the connected cluster stays with its
  last status and ``Cancel`` until the scheduler confirms the cancel, or a check
  finds it cancelled, finished or failed; then it goes.
- A cluster job with a scheduler job ID whose cluster is set up but not
  connected is offered a reconnect, as ``Cancel`` above offers it, once the
  removal's own questions are answered; the question says the row goes
  whatever you answer:
  after ``Reconnect and cancel`` the job waits as on the connected cluster;
  after ``Cancel in project only`` as in the next item; after ``Don't
  cancel`` it stays active with ``Cancel`` on the Job Dashboard.
- A cluster job MuFinder cannot contact (no scheduler job ID, or its cluster
  not set up), or one you chose to cancel in the project only, reads
  ``cancelled`` with ``Check now`` and ``✕``, as any such job does (see
  ``Cancel`` above). A check that finds it no longer queued or running removes
  it; one that finds it queued or running makes it active again, with
  ``Cancel``. ``✕`` dismisses it as usual: it is hidden, not deleted.

Such a job never completes. If its output turns out complete, it is ended as
cancelled and removed, since its row and folder are gone. A removed row's job
still waiting when the project is closed is an ordinary job, bound to no row,
when the project is opened again: it is checked like any other job, and ``✕``
hides it as it hides any job. A row added again with the same name while such a
job is kept gets a job folder of its own.

Using the dashboard from the keyboard
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The table is one stop on the way round the window, however many rows it has. Tab
goes from the table to the current row's buttons, first slot to third, and then on
to the next control in the window; Shift+Tab comes back the same way. Tab skips a
blank slot and a greyed-out button. Shift+Tab from outside lands on the table, and Tab from there goes to
the row's buttons. Passing through leaves the selection as it is.

- With focus on the table, the arrow keys move the current row.
- With focus on a button, Up and Down move to the same button on the row above or
  below (or to that row's first button when its slot is blank or greyed out), and Left and Right
  move between the row's buttons. Up and Down select a row outside the selection,
  and leave the selection alone on a row inside it.
- The context-menu key or Shift+F10 opens the right-click menu: for the row whose
  button has focus, or for the current row when the table has focus. A row outside
  the selection is selected first.
- Delete or Backspace cancels or dismisses the selected jobs, as described above.
- Ctrl+J (Cmd+J on macOS) collapses and expands the tray (see `The tray's header
  strip`_).
- In the header strip, Tab goes from the ``Job Dashboard`` button to each count
  from left to right, then ``Show all`` while it shows, ``Show dismissed`` and the
  table. Space ticks and unticks the count that has focus (see `Filtering by
  state`_). When the focused count or ``Show all`` leaves the strip, focus moves
  to the control beside it in the strip, the one to its right first, or to the
  ``Job Dashboard`` button when no count is left.

A job can leave the dashboard at any moment. Focus moves only if it was on that
job's row: it goes to the same button on the next row, or on the previous row if
that was the last, and to the table when no rows are left. Focus in a form
field or anywhere else stays where it is, and the selection does not change.

A job's own folder
~~~~~~~~~~~~~~~~~~

Every job writes in a folder of its own, under ``files/`` and named after its seed. A
new row whose folder another job already uses, an imported run's for example, gets
the next free name when it is submitted (``positivemuon_Site_1_2``), and its CASTEP
files are named to match. A row whose job has not run yet keeps that job when its
page's ``Run`` submits it again, so it stays in the folder it has and no second job is
made for it. A reconfigured row gets a new job
in its earlier job's folder. A folder that no job uses is written into as it stands.

An older project can hold two jobs in one folder. Opening it changes nothing, and
neither job's files or records change until you act. Finished jobs stay as they are,
and their results still read. A job waiting to run in such a folder is not started:
``Jobs not started`` names it and its folder under ``Details``, and the other jobs of
the submission go ahead. The page's ``Run``, the dashboard's ``Resubmit…`` and
``Continue relaxation…`` all refuse it this way, before anything is cleared.
Remove its row and add it again, and the new job gets a folder of its own. The folder stays,
because the other job uses it.

The pristine- and muon-relaxation tables additionally offer a per-row
``Continue relaxation…`` action for ``completed``, ``failed``, ``stopped``, or
``cancelled`` rows: it edits that row's parameters in place and resumes the
same job from its CASTEP checkpoint rather than starting over, so it is the
recovery path that keeps a run directory's ``.check``/``.castep`` files intact
(unlike ``Start again``, which deletes them). See
:ref:`continue-relaxation`.

Watching a relaxation
---------------------

.. _geometry-optimisation-progress:

Geometry-optimisation progress
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/geometry_progress_dialog.webp
   :alt: The geometry progress window of a running BFGS relaxation at iteration 3,
         with its three criteria tabulated and plotted against their tolerances.

   A running pristine relaxation of CoF₂ (:doc:`/user_guide/examples/cof2`), read from a
   synthetic CASTEP output.

A running pristine or muon relaxation shows how far its geometry optimisation
has got beside its status: ``running · step 14 of 100`` means CASTEP has finished
iteration 14 of the ``GEOM_MAX_ITER`` limit. ``running · starting`` means the run
has echoed its parameters but not finished a step.

To see more detail:

1. Hover the ``Status`` cell. The tooltip lists the convergence criteria CASTEP
   tests (``dE/ion``, ``|F|max``, ``|dR|max``, ``Smax``; a run that fixes every
   ion or the cell tests fewer) with each value against its tolerance and, after
   a continuation, which restart the figures belong to.
2. Click the row's ``Inspect…``. The progress dialog
   (``Geometry progress - <label>``) shows the same table and a plot of each
   criterion over the iterations against its tolerance.
3. Leave the dialog open. It updates as new steps arrive, and its ``Refresh``
   button reads the output at once.

The progress comes from the job's growing ``.castep`` output
(preferring ``<seed>_farm001.castep`` for a farmed run). Only the most recent
restart is read, because CASTEP counts iterations from 0 again after a
continuation. An iteration counts once its table is complete, so a file read
mid-write never shows a partial count. MuFinder reads the output as soon as a
relaxation is seen running, then every 60 seconds while the Job Dashboard is
shown (collapsed or expanded), and when a progress dialog opens or its ``Refresh`` is pressed (at most
once every 10 seconds per job). Each read fetches only what CASTEP has appended
since the last one, and neither a local nor a cluster read blocks the window. A
read that fails keeps the last progress shown. Progress is never saved in the
project.

When a job fails
----------------

.. _job-failure-reasons:

Why a job failed
~~~~~~~~~~~~~~~~

A failed or stopped row names its cause in the ``Status`` column, for example
``stopped · walltime`` or ``failed · memory``. A CASTEP error, or a failure with
no recognised cause, shows the line of the recorded message that says what
happened instead (``failed · SCF did not converge``). Hovering the cell shows the
cause and at most one next step (see below).

A local run that exits with an error records everything the process wrote to
its error stream, and for an MPI run most of that is the launcher's notice. The line shown skips blank
lines, ruled lines, Open MPI's ``MPI_ABORT was invoked …`` notice with the
launcher's report of the abort and its ``more processes have sent help
message`` lines, MPICH's ``application called MPI_Abort`` line, and, after an
abort, Open MPI's per-component warnings such as ``Unable to find reachable
pairing between local and remote interfaces``. A cause the launcher states in
a notice of its own is shown as the notice's first sentence, for example
``mpirun was unable to find the specified executable file, and therefore did
not launch the job.``; an install whose launcher help files are missing gives
only the notice's name (``MPI launcher error: prte-rmaps-base:alloc-error``).
When nothing else is left the line reads ``CASTEP stopped without saying
why.``, or ``CASTEP`` when the job's ``.err`` file names a CASTEP error. A
process that exited with an error and wrote nothing records ``Process exited
with code 1.``; under a CASTEP error that says nothing more, so the line reads
``CASTEP`` there too. The
Journal gives the cause's sentence followed by the line of the message that
says what happened, an exit-code line included. The recorded message itself is kept whole, and
the ``Failed job`` dialog shows it under ``Details``.

To read the diagnosis, click the row's ``Inspect…`` (``Inspect failure`` in a
workflow table's right-click menu). The ``Failed job`` dialog shows, in order:

1. **A headline**: a few words for a recognised cause (``Ran out of memory``);
   for a CASTEP error, the error line of its ``.err`` file; otherwise the line
   of the recorded message the ``Status`` column shows; otherwise ``No cause
   found in the logs`` when this run's logs were read, or ``No cause recorded``
   when there were none to read. The ``Status`` tooltip reads no logs, so there
   it is always ``No cause recorded``.
2. **Facts**, as short rows: CASTEP's memory estimate and the run's k-points
   and processes, why a submission was refused, a missing output folder, and
   the folder on the cluster when none of this run's logs were retrieved.
3. **What to do**, at most two bullets, only where one applies to the job.
4. **Details**, collapsed at first: the recorded message in full, the log line
   that shows the cause with its file (``From slurm-4242.out``), and the
   context around the failure lines of each error file in the output folder
   (``<seed>.err``, ``<seed>.NNNN.err`` and scheduler ``slurm-*.out`` files).
   A log last written before the job was submitted is an earlier run's in the
   same folder and is left out; when only such logs are there, Details reads
   ``This run's error and scheduler log files are not in the output folder,
   only an earlier run's.``, and for a cluster job names the cluster folder
   where they may still be.

For a ``memory`` job, CASTEP's estimate is read from
``<seed>_farm001.castep`` (a task-farmed run) or ``<seed>.castep``, off the main
window's thread. Only the last run in the output counts, and only if it printed
a complete estimate table; an output older than the submission is ignored. It
is CASTEP's own figure, and real use is often higher. CASTEP runs one process
on each core, and the cluster submission dialog that ``Resubmit…`` opens offers
two remedies: request more memory for each core (``Memory per CPU (GB)`` on a
SLURM cluster, ``Memory per core (GB)`` on an ``addqueue`` cluster), or request
more ``Processor cores per job``, which leaves each process's memory as it was
but gives each a smaller share of the calculation to hold (beyond one process
per k-point, CASTEP splits the plane-wave data). Where that dialog shows
``Balanced choices``, they list core counts that suit the k-point and task-farm
counts it knows (see :ref:`balanced-core-counts`).

The dialog is never smaller than its wrapped text needs at its current width,
nor taller than the screen.

The dialog's buttons act on the job directly:

- ``Resubmit…`` (when the job's workflow row still holds it) runs the
  dashboard's ``Resubmit…``: the row runs again with inputs rebuilt from it,
  after the continue-or-start-again question when the job has a checkpoint
  (see :ref:`resubmit-continue-or-start-again`).
- ``Continue relaxation…`` (a pristine or muon relaxation whose row can be
  continued) opens the row's ``Continue relaxation…`` dialog, to change its
  parameters before resuming.
- ``Open folder`` (when the output folder exists) shows the folder in the file
  manager and keeps the dialog open.
- ``Close`` does nothing further.

With several jobs selected, the dialog is ``Failed jobs``: it lists the jobs
under each headline, at most six headlines (each cut to one line) and twelve
jobs, and counts the rest; on a screen too short for the list, the list scrolls
and the buttons stay in view. ``Details`` holds each job's report under its name.
``Resubmit…`` runs all their rows again; ``Continue relaxation…`` and ``Open
folder`` act on one job, so they are offered only when one job is selected.

The cause is recorded when the job fails or stops, from the failure message and
the job's logs in its local output directory: the scheduler's ``*-<id>.out``
and CASTEP's ``<seed>.err`` / ``<seed>[_farmNNN].NNNN.err``, which the cluster
runner downloads before reporting the failure. A CASTEP error file the cluster
shows as written before the job was submitted is an earlier run's in the same
remote folder and is not downloaded. The causes, highest priority
first, are:

.. list-table::
   :header-rows: 1

   * - Label
     - Recorded when
   * - ``walltime``
     - The scheduler log records a time-limit kill (SLURM's ``DUE TO TIME
       LIMIT``, PBS's ``walltime … exceeded limit``) or the scheduler reported
       ``TIMEOUT``.
   * - ``memory``
     - The scheduler log records an ``oom-kill`` event or an exceeded memory
       limit, or the scheduler reported ``OUT_OF_MEMORY``.
   * - ``node fail``
     - The scheduler log records ``DUE TO NODE FAILURE``, or the scheduler
       reported ``NODE_FAIL``.
   * - ``CASTEP``
     - A CASTEP ``.err`` file has content; its first line is the evidence.
   * - ``no output``
     - The output could not be parsed, or the scheduler reported the job
       finished and its folder holds no output from this run.
   * - ``lost track``
     - MuFinder was closed while a local job ran, or a local job's process
       ended without reporting. A cluster job with this cause may have finished
       on the cluster; ``Check now`` or ``Refresh queue`` fetches its output.
   * - ``submit``
     - The local runner or the scheduler rejected the submission.

A cluster job that stops is always recorded as ``walltime``: the cluster
runner reports ``stopped`` only for the scheduler's ``TIMEOUT`` state or for a
time-limit kill in the scheduler log of a run with incomplete output, so the
cause is known even when the scheduler log could not be downloaded.

A scheduler kill outranks a CASTEP error file, which outranks a retrieval
failure, so a job killed at its walltime before CASTEP wrote any output is
reported as ``walltime``, not ``no output``. Logs last modified before the job
was submitted are ignored, so a continuation in a reused directory is not
blamed on the previous run's errors. Jobs that failed before causes were
recorded show ``failed`` alone; ``Inspect…`` still diagnoses them from their
logs.

MuFinder never resubmits a failed job by itself: the cause tells you whether to
raise the walltime or memory request, continue from the checkpoint, or fix the
input. A row's ``Status`` tooltip gives the cause as the ``Failed job``
dialog's headline, then at most one next step on one line, taken from the
dialog's *What to do* and naming only an action the row offers. On a cluster
job whose row offers ``Resubmit…``, a ``walltime`` row reads *Ran out of time*
and *To run it again: 'Resubmit…' with a longer 'Maximum runtime'*, and a
``memory`` row *Ran out of memory* and *To run it again, request either more
'Memory per CPU (GB)' or more cores per job, so each process holds less*, naming
the memory field of the job's own cluster profile (``Memory per core (GB)`` on
an ``addqueue`` profile). A failure
with no recognised cause but a recorded message, and a ``CASTEP`` failure whose
recorded message has no line of CASTEP's own (*CASTEP stopped with an error*),
point at ``Inspect…`` for the job's logs. A cause quoted from the recorded message (a CASTEP error, a refused
submission) is shown as recorded, however long. The recorded message, the logs
and the longer advice are in the dialog.

.. _resubmit-continue-or-start-again:

Running a job again: continue or start again
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A failed, stopped or cancelled job runs again from its workflow row: the row's
``Run`` (or ``Run all``), or the dashboard's ``Resubmit…``, which runs the same
row. The job's inputs are rebuilt from the row's current settings, and the job
keeps its identity and its row. A row whose job ended can also be edited
first, in its table or its ``Configure…`` dialog. Both ``Run`` and ``Resubmit…``
use the row's edits to build the new inputs.
An edited relaxation or UEP row runs as a new job in the same folder (a
relaxation row reads ``ready`` until then), and the failed job keeps its record
on the dashboard. A convergence sweep's row keeps its job. A continued
relaxation keeps the project defaults its run used. Some edits require a
fresh run (see ``Continue`` below).

Before that, ``Resubmit…`` checks what the submission needs. Local jobs need a
CASTEP executable: without one, ``CASTEP executable missing`` offers ``Open
Setup > CASTEP…``, and the resubmission goes on once an executable is set
there. Cluster jobs need a configured cluster: without one, ``No configured
clusters`` offers ``Open Setup > HPC clusters…`` in the same way. Cancelling
either leaves those jobs out and resubmits the rest. The keyword-catalogue
warning (see :doc:`/castep_keyword_catalog`) also comes first; cancelling it
resubmits nothing. The same prompts guard every local and cluster submission.

Relaxation inputs, and those of a Quantum Corrections phonon job, contain
``CONTINUATION : DEFAULT``, so such a job run in its own folder resumes from
the ``{seed}.check`` file its previous run left there. That includes the new
job of an edited row, run locally in the folder the earlier job used; on a
cluster a new job gets a new remote folder and nothing resumes. A job run
locally resumes from the checkpoint in its local folder wherever it ran last: a
cluster's checkpoint stays on the cluster, so a cluster job run locally with
none in its folder starts from the beginning, after a ``Start again`` or
``Cancel`` question when its folder holds output retrieved from the cluster. A
row whose earlier job may still have output on its cluster to retrieve into
the folder does not run: ``Jobs not started`` names it and says to use ``Check
now`` on the Job Dashboard first, or, when its cluster can no longer be
checked, to dismiss the earlier job; the other jobs selected run. A dismissed
job's output is never retrieved over the row's later run. When at least
one of the jobs has a checkpoint, or its checkpoint could not be checked (a
cluster job while its cluster is not connected), MuFinder asks once, in ``Run
again``:

``Continue`` (the default)
   Keeps the previous run's files, locally and on the cluster, and resumes
   from the checkpoint with the rebuilt inputs. A relaxation keeps the inputs
   its run used: the cutoff, k-point sampling and functional it took from the
   project's defaults stay as they were, and only settings stored on the row
   itself are taken from the row (see :ref:`continue-relaxation`). A cluster
   job is submitted into its own remote folder, where its checkpoint is; the
   new ``.cell`` and ``.param`` are uploaded there, and the output of the
   previous run is never taken for this run's. A job whose checkpoint is
   missing starts from the beginning.

``Start again``
   Deletes the previous run's output, checkpoint included, and runs the job
   from the beginning. Its local output folder is cleared (see `What starting
   again clears`_). On its own cluster its remote
   folder is deleted and the inputs uploaded afresh, with no overwrite prompt,
   but only once the scheduler confirms the previous run has finished: a job
   the scheduler still lists as queued or running, or cannot be asked about,
   is not started again, keeps its folders and record, and is reported.

``Cancel``
   Submits nothing and changes no job.

The question says which jobs have a checkpoint and which could not be checked,
gives ``Continue`` and ``Start again`` a line each saying what they keep, delete
and rebuild, and says how many other jobs in the selection start again whatever
the answer.

CASTEP can reuse checkpoint data even when it reports a new setting.
MuFinder compares the proposed inputs with the run's inputs before offering
``Continue``. For a relaxation, MuFinder allows changes to selected SCF,
metals method, smearing, geometry optimisation and constraint settings
(see :ref:`continued-settings`). For a Quantum Corrections phonon job,
MuFinder allows changes only to the maximum number of SCF cycles and the
mixing settings. MuFinder requires a fresh run for any other change,
including a removed or unknown setting. For example, changing the cutoff,
k-point grid or functional requires ``Start again``.

A job whose ``.cell`` or ``.param`` cannot be read needs a fresh run because
MuFinder cannot compare the inputs. A local run also needs a fresh start
if its checkpoint predates the row's last cluster run. That submission
rewrote the ``.cell`` and ``.param`` beside the local checkpoint.
A setting the row set for the run and now leaves to the project
default, or the reverse, is compared with the run's value like any setting on
the row. The values compare as CASTEP reads them, so
formatting, keyword aliases, units and order alone do not count as changes.

When you proceed, each job that cannot continue starts again. The question
names the affected jobs and settings, for example ``'Site 1 (muonium)'
cannot continue. MuFinder requires a fresh run for changes to the cutoff
energy.`` A muon job is named with its charge state whenever
it is known, in words in these lines and with its badge when the question is
about that one job; for several jobs each group (those that continue, those
that cannot and the others) is counted by charge state. Starting again deletes
the checkpoint, so ``Cancel`` is the default if any job cannot continue
because of a change. With several such jobs, ``Show details`` lists each
one's settings. When no job can continue, the question is ``Start again`` or
``Cancel``, with ``Cancel`` the default. A job ``Continue relaxation…`` left
ready to continue (its submission cancelled) continues without a question
while its inputs are unchanged.

Nothing is cleared or changed until the submission is accepted. The answer is
applied only after the submission dialog is accepted (and, for a cluster, the
cluster is connected and every overwrite question answered); cancelling the
submission dialog, or a submission refused before it starts, leaves every job
as it was: still failed, stopped or cancelled, with its files and its journal
unchanged.

With no checkpoint to continue from, the jobs start again without a question,
unless one of them may still have output on its cluster that was never
retrieved (it could not be fetched or its result recorded, MuFinder lost
track of it, or it was cancelled without the cluster being told). Starting
again does not retrieve it, so MuFinder asks first, with ``Cancel`` as the
default: ``Start again`` goes ahead; ``Cancel`` keeps the job so you can use
``Check now`` or ``Refresh queue`` first. When the continue-or-start-again
question is asked anyway, the same warning is in it and ``Cancel`` is its
default, so there is only ever one question. A row's own ``Continue
relaxation…`` remains the way to change a relaxation's parameters while seeing
what changes (see :ref:`continue-relaxation`).

``Resubmit…`` applies only to a job whose workflow row still holds it, on the
sweep on show for a convergence job: a job whose row was removed or
reconfigured away, or an imported job, has no row to run, so its row's
``Resubmit…`` is greyed out, with the reason as its tooltip. With jobs from
several workflows or targets selected, each workflow and target is submitted
in turn, and the cluster submission dialog preselects the job's own cluster.

What starting again clears
~~~~~~~~~~~~~~~~~~~~~~~~~~

Starting a job again deletes everything in its local output folder except its
``.cell``/``.param`` inputs, which are then rebuilt from the row. The folder
must be the job's own: it is left alone, and the job is kept out of the
submission and reported with the reason, when it is outside
``<project>/files/<stage>/``, is a link or is reached through one, is not in
its own workflow and charge folder (a muon relaxation), is not named after the
job, or is used by another job. Running the job from such a folder would
resume from a checkpoint you chose to discard. A Quantum Corrections phonon job
is the one exception: the singlepoint an older project ran in the same seed
folder does not keep the folder, so clearing it lets the row rerun as a fresh
phonon job, while the singlepoint stays in the Job Dashboard as a record.
Imported jobs never run again, so their folders are never cleared.

Running on a cluster
--------------------

Cluster profiles and connections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/cluster_setup_dialog.webp
   :alt: The Remote Cluster Connections dialog with the built-in SCARF profile
         selected on the Connection tab.

   ``Setup > HPC clusters`` with the built-in SCARF profile selected.

To add or edit a cluster, choose ``Setup > HPC clusters…``. Profiles are
stored globally, including built-in SCARF and Redwood presets.

1. Select a cluster in ``Saved clusters``, or click ``Add`` for a new one.
   ``Duplicate`` copies the selected cluster and ``Remove`` (or Delete or
   Backspace in the cluster list) deletes it after asking. Cluster names must
   differ by more than letter case.
2. Fill in the four tabs: ``Connection``, ``Scheduler``, ``Queues`` and
   ``Nodes``. Edits are kept per cluster while you switch between clusters.
3. Click ``Test connection`` to check the settings.
4. Click ``OK`` to save all clusters together.

- A profile sets the ``Host name``, ``Username``, ``Queue system``, ``Default
  remote working directory``, ``Cores per node``, ``Default walltime`` and
  ``CASTEP executable`` path, plus a ``Template script`` for SLURM profiles and
  ``Default memory per core (GB)`` for ``addqueue`` profiles. Walltimes use
  SLURM's formats (``HH:MM:SS``, ``D-HH:MM:SS`` and the shorter forms) and are
  checked on save.
- The built-in SCARF and Redwood profiles ship without usernames: the empty
  ``Username`` field asks for yours (``your SCARF username``). A profile can be
  saved without one, but submission refuses a cluster that has no username, or
  no jump host username when it uses a jump host, and its message offers
  ``Open Setup > HPC clusters…``, which opens that profile. A username typed in
  the submission dialog applies to that run.
- ``{username}`` in ``Default remote working directory`` stands for the
  username, so the SCARF profile's ``/work4/isis/{username}`` becomes
  ``/work4/isis/alice`` for the user ``alice``. The submission dialog leaves the
  directory empty until there is a username.
- ``Template script`` names the job script a SLURM profile uses: ``Built-in
  SCARF template``, ``Built-in SLURM template``, the name of your file, or
  ``Custom template`` for template text. ``Edit template…`` opens the
  template editor, ``Use custom file…`` picks a file, and ``Use built-in``
  clears both and goes back to the built-in template. See `Job script
  templates`_.
- ``Generate keywords using`` and ``Keyword shell init (optional)`` on the
  ``Scheduler`` tab set how MuFinder runs CASTEP on this cluster to build the
  keyword catalogue (see :doc:`/getting_started/castep_setup`).
- A profile lists its queues (SLURM partitions or ``addqueue`` queues); see
  `Cluster queues`_.
- A SLURM profile may tick ``Request default memory per CPU (GB)``, which
  pre-seeds the submission dialog. It is off by default, so a profile without
  it generates batch scripts with no memory directive (see
  :ref:`slurm-memory-requests`).
- For clusters behind a gateway, tick ``Connect through an SSH jump host`` in
  the ``Jump host`` group. Its fields appear when the box is ticked: a separate
  host name, port, username, authentication method and SSH key path.
- The ``Scheduler commands`` group sets explicit paths for the submit, queue
  check, cancel and accounting (``sacct``) commands. A command without a configured path is located by
  probing the non-interactive SSH shell. Redwood uses
  ``/usr/local/shared/slurm/bin/sacct`` for accounting; a saved Redwood profile
  without an accounting-path setting receives this default. An explicitly saved
  empty path keeps command discovery enabled.
- SSH key authentication is primary, with password fallback
  (``Authentication method``: ``SSH key`` or ``Password``).
- The Redwood preset targets ``glamdring.physics.ox.ac.uk`` through the Physics
  gateway ``bastion.physics.ox.ac.uk``. MuFinder prompts separately for the
  Physics/bastion and Glamdring credentials because those accounts can differ.
  The preset submits with ``/usr/local/shared/bin/addqueue``; a saved profile
  keeps whatever submit command path it was saved with.
- ``Cores per node`` is the total the submission dialog starts with, not a
  limit; the limits are the node list on the ``Nodes`` tab (see `Cluster
  nodes`_).

Built-in profiles and MuFinder's defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A saved profile keeps the values it was saved with, so a SCARF or Redwood
profile saved by an earlier MuFinder can hold settings that MuFinder's built-in
presets have since changed. A profile counts as built-in when its name is
``SCARF`` or ``Redwood`` (in any letter case); a renamed copy is a custom
profile and is never compared.

A built-in profile's settings fall into two kinds:

- **Cluster properties**, the same for every user of the cluster: host name and
  port; whether a jump host is used, with its host name and port; queue system;
  template script; CASTEP executable; cores per node; keyword shell init; the
  four scheduler command paths; the default queue and the queue list; and the
  node groups on the ``Nodes`` tab.
- **Your own settings**, never compared and never changed: the cluster name,
  usernames, authentication methods, SSH key paths, password keyring use, the
  default remote working directory, default walltime, default memory requests
  and ``Generate keywords using``.

When a built-in profile's cluster properties differ from the current preset,
the dialog shows *This profile differs from MuFinder's current defaults for
SCARF in 2 settings:* above the tabs, with one line per difference, such as
``Cores per node: 24 (default 64)``. A long value is cut short with ``…``, and
the list scrolls past three lines. It is worked out again as you edit: setting a
value back to the default removes its line. The template scripts, the profile's
and its queues', are compared only when the profile or the preset uses SLURM,
since ``addqueue`` submits without one, and the jump host's name and port only
when one of them uses a jump host. The warning does not stop you saving a
profile that differs.

``Update to defaults`` asks first, then gives every compared cluster property
its default value in the dialog and leaves your own settings, and anything not
compared, as they are. The question names what the update discards that you
made yourself: a custom template script or template file, queues the default
does not list (with their settings), a template of a queue's own and a CASTEP
executable of your own.

When the saved profile's queue system differs from the default, the update
changes it, and the question says so:

- A memory request moves, with its amount, to the field the new scheduler
  reads: ``Default memory per core (GB)`` for ``addqueue``, ``Request default
  memory per CPU (GB)`` for SLURM. A SLURM profile with no request gets none.
  A queue system you have only switched in the dialog, not saved, counts as
  the saved one, with the memory request you left in its field, so the
  starting value the switch fills in never becomes a request.
- The default walltime is kept. Only a SLURM profile with none gets
  ``01:00:00``, the rule for saving any SLURM profile.

Like any other edit, the change is saved when you press ``OK`` and dropped by
``Cancel``. When it changes the host or jump host, passwords typed in a
submission dialog are asked for again, as after any other host edit.

Job script templates
^^^^^^^^^^^^^^^^^^^^

A SLURM profile submits each job with a script made from its template.
Template text is a job script written out in full, with ``{{name}}`` wherever
MuFinder fills in a value (spaces inside the braces are allowed, as in
``{{ walltime }}``). Template text is used instead of a template file, and a
queue's own template, file or text, is used instead of the profile's. Click
``Edit template…`` on the ``Scheduler`` tab to write it in the template editor.

.. code-block:: bash

   #!/bin/bash
   #SBATCH -J {{job_name}}
   #SBATCH -n {{num_processes}}
   #SBATCH -t {{walltime}}
   #SBATCH -p {{queue}}
   #SBATCH --mem-per-cpu={{mem_per_cpu}}

   module load CASTEP
   cd {{working_directory}}
   {{castep_command}}

.. list-table:: Template variables
   :header-rows: 1
   :widths: 25 55 20

   * - Variable
     - Filled with
     - Example
   * - ``{{job_name}}``
     - The job's CASTEP seed name.
     - ``Si_relax``
   * - ``{{seed_name}}``
     - The CASTEP seed name.
     - ``Si_relax``
   * - ``{{num_processes}}``
     - The number of MPI processes for the job.
     - ``64``
   * - ``{{num_nodes}}``
     - The number of nodes, from the processes and the cores per node.
     - ``2``
   * - ``{{cores_per_node}}``
     - The queue's cores per node.
     - ``32``
   * - ``{{walltime}}``
     - The requested walltime.
     - ``24:00:00``
   * - ``{{working_directory}}``
     - The job's directory on the cluster.
     - ``/work/user/Si_relax``
   * - ``{{castep_executable}}``
     - The queue's CASTEP executable.
     - ``castep.mpi``
   * - ``{{castep_command}}``
     - The command that runs CASTEP on the job's processes.
     - ``srun -n 64 castep.mpi Si_relax``
   * - ``{{queue}}`` (optional)
     - The chosen partition.
     - ``compute``
   * - ``{{mem_per_cpu}}`` (optional)
     - The memory request per CPU as SLURM writes it.
     - ``4G`` or ``7680M``

- A line that uses an optional variable with no value is left out of the
  script: ``#SBATCH -p {{queue}}`` disappears when no queue is chosen, and
  ``#SBATCH --mem-per-cpu={{mem_per_cpu}}`` when no memory is requested. The
  stored text itself is never changed.
- MuFinder adds nothing else to template text. Unlike a template file or a
  built-in template, it gets no ``#SBATCH -p`` or ``#SBATCH --mem-per-cpu``
  line written in, so a template that should follow the chosen queue and
  memory uses ``{{queue}}`` and ``{{mem_per_cpu}}``. A template that names a
  partition itself on an ``#SBATCH`` line before the first command, and never
  uses ``{{queue}}`` there, makes the submission dialog say that the template
  sets its own partition.
- Anything else in the script is left as written, including shell variables
  such as ``$SLURM_JOB_ID``.
- ``{{working_directory}}`` and ``{{castep_executable}}`` are shell-quoted
  when they need it, as they are in ``{{castep_command}}``.
- ``OK`` refuses template text whose first line does not start with ``#!``
  (``sbatch`` needs it), that names a variable not in the table, has a ``{{``
  with no ``}}`` on its line, or does not run CASTEP: it must use
  ``{{castep_command}}``, or ``{{seed_name}}`` on a line that is not a
  comment. The message names each problem and its line. A submission whose
  only CASTEP line is left out (because it also uses an optional variable with
  no value) fails before anything is sent, and so does one on a queue whose
  template text cannot be used, before any job folder is cleared.
- ``Use built-in`` and ``Use custom file…`` ask before they discard template
  text. When the profile's text was written over a template file,
  ``Use template file`` shows beside them: it discards the text, after asking,
  and the profile uses that file again.
- A queue can hold template text of its own, which is used instead of the
  profile's. Select the queue on the ``Queues`` tab and click ``Edit queue
  template…``; its editor starts from the profile's template text, or from the
  built-in template when the profile has none, and previews the queue's own
  values. The ``Template script`` cell then reads ``Custom template``, cannot
  be typed in, and opens the editor on a double-click. ``Clear template text``
  discards the queue's text, after asking, and the cell shows the file it
  named before; with no file there, the queue uses the profile's template. A queue's text is kept, unused, while the profile uses
  ``addqueue``.
- Template files keep the ``$name`` form (``$job_name``, ``$num_processes``,
  ``$num_nodes``, ``$cores_per_node``, ``$walltime``, ``$working_directory``,
  ``$seed_name``, ``$castep_command``), and their scripts are made as before.

The template editor
"""""""""""""""""""

.. figure:: ../_generated/screenshots/template_editor_dialog.webp
   :alt: The Job script template dialog with the variable list on the left,
         the SCARF template in the middle and its preview on the right, and a
         warning with a Use {{queue}} button underneath.

   ``Edit template…`` on the built-in SCARF profile.

``Job script template`` shows three columns under its toolbar, with messages
underneath:

- ``Variables`` lists every template variable with its label, marked
  ``optional`` or ``used``; hovering one shows its description and an example.
  Double-click a variable, press Enter on it or click ``Insert at cursor`` to
  write ``{{name}}`` at the cursor, in place of any selected text. Selecting a
  variable tints its uses in the template. ``Hide variables`` in the toolbar
  hides the list; it then reads ``Show variables`` and brings the list back.
- ``Template`` is the text, in a fixed-width font with line numbers. Long lines
  scroll sideways rather than wrap. Known variables are tinted, a ``{{…}}``
  that names no variable (or a ``{{`` left open) is underlined in the error
  colour, and
  shell comments are muted. Hovering a variable shows its label, description
  and the value the preview gives it. Typing ``{{`` offers the variable names
  that match what follows; Enter takes the highlighted one. Tab moves to
  the next control. Undo and Redo take back every change,
  including those the editor's buttons make, except loading a file.
- ``Preview`` is the script the template makes with the profile's defaults: its
  default queue with that queue's overrides, default walltime, cores per node,
  CASTEP executable, default memory per CPU when the profile requests one, and
  a job ``Si_relax`` on one node's cores in a folder of that name under the
  default working directory (``/path/to/jobs`` when that needs a username the
  profile does not have yet). Each preview line stands beside its template
  line, and the two scroll together. Filled-in values are tinted; a line left
  out of the script stays in place, greyed and struck through; a ``{{…}}`` that
  names no variable is left as written and marked. The preview catches up a
  moment after typing stops.

The messages list, by kind:

- ``Error``: what stops the template being used, as ``OK`` would refuse it
  (above). ``OK`` is unavailable while there is one. A ``{{…}}`` that is not
  a template variable but is close to exactly one (``{{walltme}}``) has a
  button, ``Use {{walltime}}``, that puts that variable in its place; each
  such mistake gets its own button. A name close to none (``{{nodes}}``), or
  to more than one, has no button.
- ``Warning``: no ``#SBATCH`` line before the first command uses
  ``{{queue}}``, or none uses ``{{mem_per_cpu}}`` (``sbatch`` reads no later
  ``#SBATCH`` line). Each has a button: ``Add queue line`` and ``Add memory
  line`` insert ``#SBATCH -p {{queue}}`` or ``#SBATCH
  --mem-per-cpu={{mem_per_cpu}}`` after the last of those ``#SBATCH`` lines
  (after the ``#!`` line when there is none). Where one of them already names a
  partition or a memory request, the button is ``Use {{queue}}`` or ``Use
  {{mem_per_cpu}}`` and puts the variable in its place (a ``--mem`` or
  ``--mem-per-gpu`` request becomes ``--mem-per-cpu={{mem_per_cpu}}``); when
  that option shares its line with others, it moves to a line of its own, so
  leaving it out keeps the rest. A
  warning also marks an optional variable on a line that is not an ``#SBATCH``
  line, since the whole line goes when it has no value. Warnings never stop
  ``OK``.
- ``Note``: each line the preview left out, and why (``no queue chosen``, ``no
  memory request``).

A message about one line has a ``Line N`` button that puts the cursor on that
line.

- A profile with no template text opens on the built-in template it uses,
  written as template text with ``{{queue}}`` and ``{{mem_per_cpu}}`` lines
  where the built-in gets them written in, so it makes the same script. A
  profile that names a template file opens on the built-in it would fall back
  to. ``OK`` without a change keeps the profile on its built-in template or
  file.
- ``Reset to built-in`` (``Reset to profile template`` for a queue whose
  profile has template text) puts that starting text back, asking first when
  it would discard other text.
- ``Load from file…`` replaces the text with a file's, asking first when it
  would discard other text. A ``$name`` template file is loaded as written, so
  its variables show as errors until they are rewritten as ``{{name}}``. When
  the loaded file has values MuFinder can fill in, a ``Note`` at the top of the
  messages says so with a ``Detect variables…`` button (see `Detecting
  variables`_).
- ``Cancel``, Escape or closing the window with changes asks first, with
  ``Keep editing`` as the safe choice.

Detecting variables
"""""""""""""""""""

.. figure:: ../_generated/screenshots/detect_variables_dialog.webp
   :alt: The Detect variables dialog listing changes line by line, each with
         a tick box, the line as written above the changed line and the reason,
         with the seed name in an echo line left unticked.

   ``Detect variables…`` on a pasted job script.

``Detect variables…`` in the editor's toolbar reads the template text for
values written into it that MuFinder can fill in, and lists each as a change to
a ``{{name}}`` variable. Nothing changes until ``Apply``. When there is nothing
to change it says ``No values to replace were found.``

It looks for:

- In ``#SBATCH`` lines, the values of ``-J``/``--job-name`` (``{{job_name}}``),
  ``-n``/``--ntasks`` (``{{num_processes}}``), ``-N``/``--nodes``
  (``{{num_nodes}}``), ``--ntasks-per-node`` (``{{cores_per_node}}``),
  ``-t``/``--time`` (``{{walltime}}``), ``-p``/``--partition``
  (``{{queue}}``) and ``--mem-per-cpu`` (``{{mem_per_cpu}}``), written with
  ``=`` or a space, several to a line.
- Each line that runs CASTEP (a program named ``castep`` or
  ``castep.<suffix>``, with or without a folder, run directly or through
  ``srun``, ``mpirun`` or ``mpiexec``): the ``-n``, ``-np`` or ``--ntasks``
  count, the program (``{{castep_executable}}``) and the seed name after it
  (``{{seed_name}}``).
- ``cd`` to an absolute path on a line of its own (``{{working_directory}}``).
- The seed name of a CASTEP line wherever else it stands as a word on a
  command line, such as an ``echo`` or a ``cp``.
- The ``$name`` variables of a template file (``$job_name``,
  ``${walltime}`` and the others listed above), each as its ``{{name}}``, so
  a ``$name`` file loaded into the editor converts in one step. A name the
  script sets itself (``seed_name=…``, ``for seed_name in …``) is its own
  shell variable and is left alone.

It leaves alone comment lines other than ``#SBATCH``, other ``#SBATCH``
options (account, QoS, output files, mail, ``--mem``, ``--cpus-per-task``),
module loads and exports, values already written as ``{{name}}``, counts and
paths written as shell variables (``$SLURM_NTASKS``, ``cd
$SLURM_SUBMIT_DIR``), relative paths, and the body of a here-document
(``cat > file <<EOF`` … ``EOF``), which is text, not commands the job runs.

Each row has a tick box, the line number, the line as written with the line
after its own change directly beneath it, and why it is suggested. Both lines
are in a fixed-width font and start in one column, so the replaced value sits
above its ``{{name}}``; the value and the variable are tinted as in the
editor. The dialog opens wide enough to show a line of up to 100 characters
whole, as far as the screen allows; a longer line scrolls sideways. Two changes on one line are two rows. Rows start ticked when the
change is safe to make as it stands. These start unticked, for you to check:

- the seed name found outside the CASTEP line;
- a partition or memory value on an ``#SBATCH`` line with other options, since
  the whole line is left out when no queue or memory is chosen;
- CASTEP lines that disagree (a serial set-up run before the parallel one,
  including one already written with variables), and ``cd`` lines to different
  folders, since each variable has one value per job;
- an ``#SBATCH`` line after the script's first command, which ``sbatch`` does
  not read;
- a ``$name`` inside single quotes, after a backslash or after a ``#`` comment.

``Select all`` and ``Select none`` tick or clear every row. ``Apply N changes``
(the default button) makes the ticked changes as one step that Undo takes back;
with no row ticked it is unavailable. The dialog opens with ``Apply`` focused,
so Enter applies the ticked rows at once. ``Cancel`` or Escape changes nothing. The
changes are stored only when the editor's ``OK`` is clicked.

Passwords and the system keyring
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To connect to Redwood without typing both passwords each time, open
``Setup > HPC clusters``, select Redwood and enter your Glamdring username
and your Physics username under ``Jump host``. Use password authentication
for both. Select the ``?`` beside the password store option to see instructions
for this computer. You can copy the details before enabling the option.

Set up both entries outside MuFinder, even if the usernames are the same.
MuFinder reads the passwords for SSH and can reuse them in memory for the
connection. It never writes passwords to the store, settings or project.

**Windows**

1. Keep both SSH ports at 22. Open **Credential Manager > Windows Credentials
   > Add a generic credential** in Windows.
2. For Physics, copy the ``Internet or network address`` and ``User name``
   shown by the ``?`` button. Enter your Physics password in Windows and
   select ``OK``. Repeat for Glamdring with its own address and password.
   The addresses start with ``mufinder/bastion/`` and ``mufinder/glamdring/``.
   Copy the whole address, including any percent signs. The user name must
   match the profile exactly, including capitals.
3. Tick ``Use Windows Credential Manager passwords`` in MuFinder.

**macOS**

1. In Terminal, run the two commands shown by the ``?`` button. Each asks
   for a password and adds a generic password to the login Keychain. The
   services are ``bastion`` for Physics and ``glamdring`` for Glamdring.
2. Tick ``Use macOS Keychain passwords``.

**Linux**

1. Unlock the Secret Service keyring in your desktop session. Install
   ``secret-tool`` if needed (on Ubuntu, ``sudo apt install libsecret-tools``).
2. In a terminal, run both ``secret-tool store`` commands shown by the ``?``
   button. Each asks for the password for the displayed service and account.
3. Tick ``Use system keyring passwords``.

Use ``Test connection`` to check the setup. Host-key checks still apply.
If a password is missing or unreadable, open ``Details`` for the affected
account and setup instructions. Correct the entry in the system store or
clear the checkbox to enter passwords manually. Changing either host, port,
account, authentication method or the checkbox prevents reuse of the old
credentials on the next connection.

The lookup runs in the background. If a busy dialog appears, ``Cancel`` or
Escape abandons the result without connecting. Each macOS or Linux command
has a 120-second timeout.

Host keys and connection checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Unknown SSH host keys are never trusted automatically. MuFinder shows the
  key's SHA-256 fingerprint and asks before trusting it, for both the jump host
  and the target cluster host, and stores each trusted key in your settings;
  bastion trust records are stored separately from Glamdring trust records. A
  host key that differs from the trusted one stops the connection and shows the
  stored and presented fingerprints.
- A connection that fails says why in one sentence and lists what to check,
  with the SSH library's own error under ``Details``:

  - **Host key not trusted yet**: the fingerprint and algorithm, and to trust
    the key only if it matches the cluster documentation or a fingerprint from
    your system administrator.
  - **Host key changed**: the stored and presented fingerprints, that this can
    be a real server change or a security problem, and to verify the new
    fingerprint with the cluster administrators before trusting it.
  - **Authentication failed**: the username and password, or for a key the
    reason: the server did not accept the sign-in (check the username, SSH key path and key
    passphrase), the key file could not be read (check the SSH key path), the
    key file needs a passphrase (enter it when asked), or the key file could not
    be opened with the passphrase entered (a wrong passphrase and a damaged file
    look the same). A missing key file stops the sign-in before any other key
    is tried. A server that ends the session during sign-in, as after too many
    attempts, can instead read as no SSH session.
  - **Not answering as an SSH server** (the host and port accept a connection
    but send no SSH banner): the hostname and SSH port, VPN or network access,
    and trying again, since a busy login node can close the connection.
  - **No SSH session**: VPN or network access, the hostname, port and proxy
    settings, and whether the cluster's SSH service is available. When the
    cluster is reached through a jump host that answered, it is the cluster's
    hostname, port and SSH service.

  For a cluster behind a jump host, each warning names the endpoint that failed:
  a sign-in refused by the jump host names its username and host and gives the
  checks for its own sign-in method, under ``Jump host`` in ``Setup > HPC
  clusters``.

  When ``Check now`` or ``Refresh queue`` cannot reach several clusters, one
  warning gives each cluster a line with its reason (a changed host key keeps
  its security sentence) and points to ``Test connection`` in ``Setup > HPC
  clusters``, naming the clusters it shows checks for unless that is all of
  them. Each cluster's fingerprints, checks and SSH error are under
  ``Details``.
- Connection checks (``Test connection`` and the pre-flight check before
  cluster keyword generation) run behind a cancellable progress dialog, so an
  unreachable or slow host never freezes the window. Unknown-host-key prompts
  appear in front of you and the check retries automatically once the key is
  trusted.
- Jump-host submissions show separate credential fields for the gateway and
  the target cluster. With the system keyring option enabled, submission and
  reconnect use the keyring entries instead of password prompts.
- A key passphrase prompt (``Test connection``, cluster keyword generation,
  ``Check now``, ``Refresh queue`` and ``Cancel``'s reconnect) connects
  without a passphrase when the box is left empty; ``Cancel`` stops the
  connection, as it does at a password prompt.
- Reconnecting reuses the password or passphrase cached from the last
  connection only while the profile keeps the same name, host, port and
  username for both the target and the jump host, and the jump host stays
  enabled or disabled; after any of them changes, the cached secret is never
  offered to the new endpoint.

Cluster queues
~~~~~~~~~~~~~~

A cluster with several queues is one profile, not one profile per queue. On the
``Queues`` tab:

1. Click ``Add queue`` and type a ``Name``. Select a queue and click ``Remove
   queue`` (or press Delete or Backspace) to delete it; MuFinder asks first.
2. Optionally override the profile's values for that queue in the cells
   ``Default walltime``, ``Max walltime``, ``Cores per node``, memory
   (``Memory per CPU (GB)`` for SLURM, ``Memory per core (GB)`` for
   ``addqueue``), ``CASTEP executable`` and, for SLURM, ``Template script``. A
   blank cell uses the profile's value from the ``Scheduler`` tab; the maximum
   walltime has no profile value, and a queue without one has no limit that
   MuFinder checks. ``Edit queue template…`` gives the selected queue template
   text of its own (see `Job script templates`_).
3. Choose the ``Default queue``. Renaming the default queue keeps it the
   default.

Saving refuses a queue without a name, a repeated name, a name that would need
shell quoting (letters, digits, ``.``, ``_`` and ``-``, with commas between
several SLURM partitions), an unreadable walltime, a default walltime above the
maximum (including one inherited from the profile), and a cores-per-node or
memory value that is not positive. The dialog also refuses to switch to another
cluster until the table is valid, so no cell is dropped unseen.

The submission dialog applies the chosen queue's template, cores per node and
executable to every job of a submission, and keyword generation runs on the
default queue with its overrides. A profile saved with a single default queue
name shows that queue as one row with no overrides (see
:doc:`/compatibility_policy`).

Cluster nodes
~~~~~~~~~~~~~

The ``Nodes`` tab lists the compute nodes of the profile's default queue, one
row per kind of node, for SLURM and ``addqueue`` profiles alike: ``Nodes`` (how
many), ``Processes per node`` and ``Memory per node (GB)``, left blank where it
is not known. The submission dialog checks each request on the default queue,
or on no named queue, against them (see :ref:`cluster-submission-checks`). A
request on another queue, whose nodes may differ, and a profile without rows
are not checked.

1. Click ``Add node group``. The new row starts as one node of the profile's
   ``Cores per node``; edit its cells.
2. Select a row and click ``Remove node group`` (or press Delete or Backspace)
   to delete it; MuFinder asks first.

Saving refuses a node count or processes per node that is not a positive whole
number and a memory that is not a positive number. The dialog also refuses to
switch to another cluster until the table is valid.

The presets record the nodes their schedulers listed on 12 December 2026:

.. list-table::
   :header-rows: 1

   * - Preset
     - Nodes
     - Processes per node
     - Memory per node (GB)
   * - SCARF (the default ``scarf`` partition)
     - 388
     - 64
     - 257
   * -
     - 66
     - 384
     - 1536
   * - Redwood
     - 1
     - 32
     - 155
   * -
     - 18
     - 32
     - 190
   * -
     - 28
     - 64
     - 510

A saved profile keeps the node list and ``Cores per node`` it was saved with,
including a list with no memory figures, which the memory check skips. A SCARF
or Redwood profile on the preset's host saved without any node list takes the
preset's (see :doc:`/compatibility_policy`). An older saved SCARF or Redwood
profile lists its node groups as a difference from the defaults, and ``Update to
defaults`` puts the figures above in (see `Built-in profiles and MuFinder's
defaults`_).

Monitoring and retrieval
~~~~~~~~~~~~~~~~~~~~~~~~

- The dashboard shows each job's execution target (``Cluster``), remote job
  id, a live ``Runtime`` and the process count used at submission.
- While the open project has cluster jobs that are active (including one whose
  output is being retrieved), failed or stopped cluster jobs whose output may
  still be on the cluster because it could not be retrieved or its result
  recorded, or MuFinder lost track of them, or cluster jobs cancelled in the
  project only (dismissed ones included), the status bar shows the connection
  state, when the queue was last checked (``Queue last checked``) and a
  ``Refresh queue`` button. With no project, or with only local jobs, completed
  jobs and jobs whose output has already been read, these three are hidden.
- The connection state names the cluster. ``Not connected to SCARF`` in grey is
  the ordinary idle state, for example after reopening a project.
  ``Connected to SCARF`` is green. ``Connection to SCARF lost`` is red and means
  a connection dropped while jobs on that cluster are active: their status is
  not being updated until you reconnect. A cluster with only failed or stopped
  jobs never reads as lost; it reads ``Not connected``.
- ``Refresh queue`` checks the queue now. When no connection is open to a cluster
  with such jobs, active or with output left to fetch, it reconnects first. It does what ``Check now`` does for every
  job on the connected cluster: the active ones, including any with no scheduler
  job ID, and the failed, stopped and cancelled ones, dismissed or not. A job
  the scheduler lists again returns to ``queued`` or ``running``, and a job
  whose folder holds complete output from its run is completed and its result
  used, a job you cancelled included. The scheduler is asked about every job in
  one pass; a job's output is downloaded again only when it was not already
  read to a verdict, so a job whose retrieved output showed a CASTEP error or a
  walltime stop is not fetched again. A
  job whose submission was rejected is left out. A press while a check is
  running waits for it and then runs. The status bar reports what the refresh
  changed (``Checked 5 cluster jobs: 1 completed, 1 started running``), or
  ``Refreshed queue: checked 2 jobs at 12:34:56`` when nothing changed, or that
  the check failed; ``Queue last checked`` updates either way. If a job's
  connection has died unnoticed, the first refresh reports it as lost and the
  next one reconnects. The button is
  disabled, with a tooltip saying why, when no job has a remote job id to poll,
  such as while the only cluster job is still being submitted.
- The queue is polled periodically, updating when each job was last checked, shown
  in its ``Status`` tooltip. The periodic poll, like the check when a project
  opens or a cluster connects, looks at active jobs only and is skipped while
  another check is running.
  SLURM polling tolerates stale or expired job ids (``Invalid job id
  specified``) by falling back to per-job status checks instead of failing the
  whole refresh.
- Connection, queue refresh, submission, cancellation and polling failures show
  a one-line summary, with the full error and recovery advice under
  ``Details``.
- When a cluster job finishes, MuFinder copies the output back (``retrieving``).
  A failed or stopped job that kept its remote metadata can use ``Retry
  retrieval`` instead of being resubmitted.

Outputs
~~~~~~~

After a run, MuFinder parses the ``.castep`` output and saves the parsed data
as the job's result. The parser extracts:

- the completion and failure markers (see *What counts as completion* under
  :ref:`re-completing-continued-job`);
- the final total energy and, separately, the enthalpy of the last run,
  where available;
- the latest force and stress blocks, and the maximum force magnitude and
  maximum stress component magnitude;
- the SCF cycle count and wall time;
- warnings, error markers and geometry-convergence markers.

If a restart stops between the welcome banner and ``Run started:``, energy
and enthalpy are unavailable. The status still describes the preceding run.

For a geometry optimisation, MuFinder takes the last ``finished iteration``
line to accept the most recent trial. It uses that trial's last SCF summary,
ignoring unfinished later trials. If the optimiser returns to an earlier
trial without repeating its SCF summary, check the selected energy against
the output. Without geometry step markers MuFinder uses the final
SCF summary. Within that summary, MuFinder prefers the finite-basis-corrected
total energy, then the dispersion-corrected 0 K estimate, then
``NB est. 0K energy``. The remaining choices, in order, are ``Final energy``,
``Final free energy`` and ``Total energy``. If the selected step has no energy,
the value is unavailable. A correction printed only at iteration zero cannot
be applied to a later geometry.

Opening a project leaves saved energies unchanged. To check a saved value,
compare it with the lines above in the original ``.castep`` file or read the
file with :func:`~mufinder.castep_io.output_parser.parse_castep_output` as in
:doc:`/api/using_mufinder`. If the value differs, check relative energies and
site rankings before using them.

The convergence tables show the total energy and maximum force with enough
precision to compare small differences.
