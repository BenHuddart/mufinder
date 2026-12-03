Convergence Testing
===================

Convergence Testing finds the plane-wave cutoff energy and the Monkhorst-Pack
k-point grid that every later calculation in the project uses. It is usually
the first set of CASTEP calculations you run on a new host. MuFinder runs a
sweep of single-point calculations over one setting at a time, plots the total
energy, maximum force, and (optionally) maximum stress against that setting,
and recommends the smallest value from which they stay within a tolerance of
the finest point of the sweep. When you adopt
the recommendation it becomes a *project default*: the pristine-relaxation,
UEP, and muon-relaxation workflows then use it, together with the XC
functional the sweep was run with.

In the workflow navigator, ``Convergence Testing`` is a group with two stages
listed under it:

- ``Cutoff Energy`` opens the ``Cutoff Convergence`` page, which sweeps
  ``CUT_OFF_ENERGY``;
- ``K-Point Grid`` opens the ``K-Point Convergence`` page, which sweeps
  ``KPOINT_MP_GRID``.

Selecting ``Convergence Testing`` itself opens an overview page that summarizes
both project defaults (see `The overview page`_). The navigator marks the
group under way once either stage has started, and complete once both a
project default cutoff and a project default k-point grid are set.

Before you start
----------------

Convergence Testing needs:

- **A host structure.** Load one first; every sweep runs on the host unit cell
  or on a supercell saved from it.
- **A supercell, if you want one.** By default the sweeps run on the host unit
  cell. To converge on a supercell instead, save it in the
  :doc:`/user_guide/supercells` first (or from the ``Manage supercells…`` button on the
  sweep page). See `Limitations`_ before choosing a supercell.
- **A decision about the XC functional.** A converged cutoff or grid is only
  meaningful for the functional it was converged with. New sweep rows take the
  project default functional, so set it before you start: click ``Edit…`` on
  the ``Project defaults`` strip at the top of either sweep page and choose an
  ``XC functional``. With no project functional set, rows use the catalog
  default (``LDA``).
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalog (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

Converge the cutoff first, then the k-point grid: the k-point sweep takes the
adopted cutoff as its default ``CUT_OFF_ENERGY``.

1. **Open the cutoff sweep.** Select ``Cutoff Energy`` in the navigator (or
   click ``Open cutoff convergence`` on the overview page). In the ``Simulation
   cell`` drop-down, leave ``Single unit cell`` selected or choose a saved
   supercell. The cell is the sweep's and is fixed once one of its rows has a
   job.
2. **List the cutoffs.** Click ``Generate from range…`` and set
   ``Start (eV)``, ``Stop (eV)``, and ``Step (eV)`` (300, 1400, and 100 eV by
   default), or click ``Add cutoff`` to add rows one at a time. The rows are
   kept in order of cutoff. Double-click a value to edit it.
3. **Check the parameters.** Select the rows and click ``Configure selected
   parameters…``, or click one row's ``Configure…`` button. The defaults
   are listed in `Parameter dialogs`_. Tick ``Calculate Stress`` if you want
   stress to count towards convergence. The cutoff sweep writes no k-point
   setting by default (see `What MuFinder writes`_); add ``K-Point MP Grid``
   with ``+ Add parameter`` if you want to control the sampling.
4. **Run the sweep.** Click ``Run all locally`` or ``Run all on cluster``. With
   rows selected the buttons read ``Run selected locally`` / ``Run selected on
   cluster`` and submit only those rows. The ``Status`` column then follows
   each job, and ``Total Energy (eV)`` and ``Max |Force| (eV/Ang)`` fill in as
   jobs complete.
5. **Examine the results.** When at least two rows have completed with both an
   energy and a force, click ``Examine cutoff convergence``. Set the
   thresholds and click ``Analyse convergence`` (see `Examining the
   results`_).
6. **Adopt the cutoff.** Read the ``Energy``, ``Force`` and ``Sweep length``
   rows (see :doc:`/user_guide/convergence_criteria`), then click ``Set <value> eV as project default cutoff``. The cutoff
   appears on the ``Project defaults`` strip and its plot is pinned on the
   overview page.
7. **Open the k-point sweep.** Select ``K-Point Grid`` in the navigator and
   pick the same simulation cell as the cutoff sweep.
8. **List the grids.** Click ``Generate from spacing…`` and set ``Minimum
   spacing (Å⁻¹)`` (``0.04`` by default) to generate every distinct grid
   CASTEP produces between ``1 x 1 x 1`` and that spacing (see `Generating
   k-point grids`_), or click ``Add grid`` to enter grids by hand.
9. **Check the parameters and run.** As in steps 3 and 4. The rows now use the
   adopted cutoff.
10. **Examine and adopt the grid.** Click ``Examine K-point convergence``, then
    ``Analyse convergence``, then ``Set <grid> as project default k-point
    grid``.
11. **Check the overview.** Select ``Convergence Testing``: both cards show
    the adopted value, the functional, and the criteria, with the pinned
    plots.

If you change the XC functional later, run both sweeps again with the new
functional (see `Stale defaults`_). Rows that have already run keep the
functional they ran with, so add a new sweep with ``New sweep…`` (see
`Several sweeps on a page`_), which copies the values, and run that.

The overview page
-----------------

.. figure:: ../_generated/screenshots/convergence_overview.webp
   :alt: The Convergence Testing overview with a 600 eV cutoff and a 4 x 4 x 6
         grid adopted and their plots pinned.

   The overview of the CoF₂ example (:doc:`/user_guide/examples/cof2`) after adopting a
   cutoff and a grid; the pinned sweeps are illustrative data.

The ``Convergence Testing`` page has two cards, ``Cutoff Convergence`` and
``K-Point Convergence``. Each card has an ``Open ...`` button that jumps to its
sweep page and lists:

- ``Project default`` — the current default cutoff or grid, or ``Not set``;
- ``Sweep`` — the name of the sweep the pinned plot was adopted from, when the
  plot records it; the name stays when that sweep is removed;
- ``Cutoff default`` (k-point card only) — the cutoff the grid sits alongside;
- ``Functional`` — the functional the value was converged with, or ``Not
  recorded``;
- ``Criteria`` — the thresholds used, or ``Set manually`` for a value typed
  into the ``Project defaults`` dialog.

Below the summary, each card shows a read-only copy of the examiner plot as it
was when the value was adopted, drawn more compactly: the same panels relative to
the finest point with their threshold bands, but no titles or legends, since the
``Criteria`` row above states the thresholds. A plot pinned without the swept cell's
atom count shows the energy of the whole cell, labelled ``ΔE of the cell (meV)``,
with no energy band, since the threshold is per atom; adopting the value again from
the examiner pins it per atom. At the default window size both
cards fit without scrolling; the plots take the height the window has left.
The k-point card uses the examiner's axes, with the number of k-points on a
logarithmic scale and round spacings along the top, and names only the adopted
grid. The pinned plot is replaced by a placeholder when
nothing has been adopted, when the default has since been edited or cleared by
hand, or when the active host structure has changed.

The sweep pages
---------------

.. figure:: ../_generated/screenshots/cutoff_convergence_page.webp
   :alt: The Cutoff Convergence page with six cutoff rows from 300 to 800 eV
         ready to run.

   The ``Cutoff Convergence`` page of the CoF₂ example with six configured
   cutoffs ready to run.

``Cutoff Convergence`` and ``K-Point Convergence`` share one layout.

``Project defaults`` strip
   The current ``XC``, ``Cutoff`` and ``K-points`` defaults. Hover a value for
   how it was established, or click ``Edit…`` to open the ``Project defaults``
   dialog (see `Adopting a result as a project default`_).
``Simulation cell``
   A drop-down of the cell the sweep on show runs on (``Single unit cell`` plus
   every supercell saved for the active host) and ``Manage supercells…`` to
   open the :doc:`/user_guide/supercells`. The cell belongs to the sweep: the
   drop-down follows the tab on show. Hover it for the full name of the cell.
   Until a row of the sweep has a job, choosing another cell moves the sweep to
   it, and the rows stay listed. A saved supercell that a sweep runs on, with
   or without jobs, is in use: the editor does not delete it, and saves a
   changed matrix as a new copy (see :doc:`/user_guide/supercells`). Once one has (a job just defined counts), the
   drop-down is disabled for that sweep and its tooltip says why: to run on
   another cell, add a sweep with ``New sweep…``. ``Manage supercells…`` then
   still opens the editor to save, rename or delete supercells, without
   ``Use selected``.

   If a sweep's cell stops being available, after the active host changes or
   when its saved supercell no longer resolves, the drop-down reads ``Single
   unit cell``. A sweep that has no jobs moves to the cell shown at its next
   run; when it was on a saved supercell, a warning line under the row says
   that supercell was not available. A sweep whose rows have
   jobs (a sweep saved before job mappings included, when its rows find jobs by
   name) keeps its cell: the warning line reads "This sweep's simulation cell is
   not available on this host structure. 'New Sweep…' starts a sweep on the
   current cell.", and every way of running it (the run buttons, the row menu's
   ``Run local`` / ``Run on cluster`` and the Job Dashboard's ``Resubmit…``)
   refuses with a box that says the same. Nothing is stored or submitted. To
   run its values on the current cell, use ``New sweep…``, which copies them;
   the sweep keeps its jobs and results, and runs again if its host comes back.
Sweep tabs (``Cutoff Sweeps`` / ``K-Point Grid Sweeps``)
   One tab per sweep, named after it (a long name is cut short on the tab and
   its tooltip gives it whole), with ``New sweep…`` at the right of the
   tab bar (see `Several sweeps on a page`_). A page starts with one sweep,
   ``Sweep 1``. Each tab holds the sweep's table, and the row controls, the
   selection count, ``Examine`` and the run buttons act on the tab on show.
Sweep table
   One row per sweep point, in order of sweep value after each ``Add`` or
   generator run that adds a row:

   ``Cutoff Energy (eV)`` / ``K-Point Grid``
      The swept value. Double-click to edit it while the row has no job
      (see below). A cutoff is a number from 1 to 10000 eV, the range
      ``Generate from range…`` allows, to twelve significant figures, the
      figures its CASTEP input and job name write: a cutoff typed with more is
      the cutoff the column shows on reopening, and the row runs, keeps its
      parameters and is saved as that cutoff. A grid is written as
      ``4 x 4 x 4``; any three whole numbers from 1 to 9999 separated by
      non-digits are accepted, the range ``Add grid`` allows. Any other value
      (text, ``nan``, a cutoff of ``0`` or ``-50``, a grid of ``10000 1 1``) is
      invalid: its row reads ``not generated``, goes last when rows are put in
      order, cannot be run, and its ``Configure…`` says to change the value
      first. ``Add cutoff`` says so instead of adding a cutoff above the range,
      and ``Add grid`` suggests no axis above it.

      Editing a value keeps the row's parameters: the row has the same
      parameters under its new value and still reads ``Configured…``. A value
      typed as text keeps them with the row until it is corrected; a row is
      saved only with a value that is a number or a grid, so a row left as
      text is not saved. A value another row already holds is listed twice:
      the two rows share that value's parameters, which are left as they were,
      and the edited row's own go. The repeat is the edited row when the
      other row has a job, wherever the two are in the table, else the lower
      of the two; it has no parameters of its own: edited to a new value it
      starts from the defaults. The other row edited to a new value takes the
      parameters with it, and the repeat keeps sharing them.
   ``Status``
      The row's job status, starting at ``ready``.
   ``Total Energy (eV)``
      The final total energy of the completed job.
   ``Max |Force| (eV/Ang)``
      The largest force on any atom in the completed job.
   ``Parameters``
      ``Configure…``, or ``Configured…`` once the row has its own values
      or has been submitted. It opens that row's parameters alone, whatever
      is selected.
   (unlabelled)
      An ``x`` button that removes the row.
Row controls
   ``Add cutoff`` / ``Add grid``, ``Generate from range…`` / ``Generate from
   spacing…``, ``Remove selected``, ``Configure selected parameters…``,
   and ``Examine cutoff convergence`` / ``Examine K-point convergence``.
   Right-click selected rows to run, cancel, inspect a failure, configure, or
   remove them. ``Delete`` (``Backspace`` on macOS)
   removes the selected rows.
``Run Jobs``
   The run buttons, for the sweep on show. Only rows that have not been
   submitted yet are run. The sweep's name names its jobs (see `What
   MuFinder writes`_).

Once a row has been submitted, its value and its parameters are locked while
the job runs and after it completes: the value cell can no longer be edited
and its dialog opens read-only (see `Parameter dialogs`_), which shows the
parameters its job ran with. A row whose
job failed, stopped or was cancelled keeps its parameters editable, since
running it again rebuilds its inputs from the row: it runs again in its own job
and folder, under the same job name. Its value is locked, as is the value of a
row whose job is defined but not yet submitted: the job belongs to that value.
Hover the value for why; to run another value, remove the row and add the value
again.

A sweep can hold an ended job that no row shows, bound to a value the sweep no
longer lists. The page lists the sweep's values only; that job stays in the
project and on the Job Dashboard, keeps the sweep's cell and name fixed, and
goes, counted in the confirmation, when the sweep is removed. Values must
be unique within a sweep; MuFinder refuses to run a sweep with a duplicate or
invalid value. When a value is listed twice, one row shows its job and the
other, the repeat, has none: a job stays with the row that showed it, even when
a row above is edited to its value, and with no job the first row shows the
value. The repeat stays editable, so a value typed by mistake can be
corrected; removing it removes that row only, never the other row's job or
files, and its ``Configure…`` says to change the value first. Removing the row
that shows the job removes it from the sweep as below, and the other becomes
an ordinary ``ready`` row.
``Configure selected parameters…`` and the right-click ``Configure…`` open the
selected rows that hold a valid value of their own and leave out repeats and
invalid values; when the selection holds nothing else, they say why instead.
The run buttons and the right-click ``Run local`` and ``Run on cluster`` are
unavailable when every row they would run is blank, invalid or a repeat, and
their tooltip says why. With a valid row among them they act as the run
buttons do: a selection of a valid and a blank row runs the valid row.

A project saved with a cutoff or grid outside its range reopens with that row
as it was: still invalid, with its parameters kept. A row whose job is queued,
running or completed keeps its job, status and results even if its value is
outside the range, and is not run again. A row whose job failed, stopped or was
cancelled is invalid like any other: it reads ``not generated`` and cannot run.
Its value is locked like any row with a job, so remove the row (its job goes
with it, as described under row removal below) and add a value in range.

A sweep can be extended after it has run. Adding, generating or editing values,
or removing rows, leaves every row whose value has already run with its status,
energy and force; a value that has not run reads ``ready``. ``Examine cutoff
convergence`` / ``Examine K-point convergence`` stays available while two or
more rows have completed with both an energy and a force, and examines those
rows. ``Run all locally`` or ``Run all on cluster`` then submits the new rows and
leaves the completed ones as they are.

A row that is queued, running or completed keeps the parameters its job ran
with. Changing the project functional, the project cutoff the k-point sweep
uses, or the shared parameters with ``Configure selected parameters…`` never
sends it back to ``ready``: its result stays, its read-only dialog shows what
it ran with, and the run buttons submit only the rows that have not run, or
whose job failed, stopped or was cancelled. To run a whole sweep again with new
settings, add a sweep with ``New sweep…``, which copies the values and the rows'
own parameters, and run it.

Every sweep's rows, and which tab is on show, are restored when the project is
reopened. A row you configured reopens with the parameters it was saved with,
whichever project was open before; a row you never configured uses the
defaults of the project just opened. Rows that use the default parameters keep
their completed jobs across a reload, so adding a cutoff and running submits
only the new row.

Removing a row removes its job from the project, on both pages. The
confirmation says when a job is still queued or running and will be cancelled;
such a job stays on the Job Dashboard until its cancellation is confirmed (see
:ref:`removed-row-jobs`).
When the job's directory contains files, removing the cutoff or grid also asks
what to do with them: ``Delete files`` deletes them, ``Move files`` moves them
into a ``removed_from_workflow`` folder, and ``Cancel`` (the default, which
Enter and Escape choose) keeps the row and its job. For several rows the
question is asked for each row whose job has files and says which of the rows
being removed it is about (``1 of 3 being removed``); when more than one
folder may be asked about it adds ``Delete all`` and ``Move all``, which answer
for that folder and every one still to be asked about. Every question
is answered before anything changes: only then are jobs cancelled, files
deleted or moved and rows removed, and ``Cancel`` at any question leaves every
row, job and file as it was, running jobs still running.
A row whose job is queued or running has its folder checked before the job is
cancelled: a folder MuFinder has no permission to delete or move (a read-only
folder, for one) keeps its row, with a warning that says why, and its job keeps
running. If the files still
cannot be deleted or moved once the job is cancelled (a file another program
holds open), the row stays with a warning and shows its job cancelled.
A row without a job, or whose job has no files, goes with no question. A folder another job also uses is not offered: the row
goes, the folder stays and a box says why. A folder that is a link, or is
reached through one, is refused and the row stays until the link is removed.
Removing a sweep's last row leaves the sweep as an empty tab. The status bar
counts the rows removed, a repeated value and a value that cannot be read
included, and the folders deleted or moved, and the table keeps the keyboard
focus, on the row after the removed ones. MuFinder then saves the project, so
the rows stay removed when the project is reopened; when that save fails the
status bar says so, for example ``Removed 1 convergence cutoff entry; autosave
failed; deleted 1 folder``.

A sweep saved by a build that predates job mappings finds each row's job by
its name alone, and another sweep's job can have the same name. Removing a row
of such a sweep removes the row from the sweep but leaves its job, with the
job's files, in the project: nothing is cancelled and no file question is
asked. The confirmation and the status bar say how many jobs stay on the Job
Dashboard.

When two sweeps on the page both show one job, removing its row from one sweep
leaves the job to the other: the row goes, but the job, its records and its
files stay, nothing is cancelled and no file question is asked for it. The
confirmation and the status bar say how many jobs another sweep also shows
stay. On a sweep with a job mapping, a value added back after its row was
removed stays a new ``ready`` row, including after saving and reopening the
project, and runs in a job and folder of its own. A job that only a sweep no
tab shows holds is removed with the row, as any other job is.

Several sweeps on a page
~~~~~~~~~~~~~~~~~~~~~~~~

A page can hold several sweeps side by side, for example the same cutoffs with
another functional, with spin polarisation or on a supercell. Each is a tab of
its own, with its own cell, rows, jobs and results; a finished sweep stays on
the page whatever you start next.

``New sweep…``
   Asks for a name, ``Sweep 2`` (the next number) to start with, the
   ``Simulation cell`` the new sweep runs on (the sweep on show's to start with;
   ``Single unit cell`` or any saved supercell of the active host), and whether
   to ``Copy the values and row parameters`` of the sweep on show (the default)
   or ``Start empty``. Results and jobs are never copied: a copied row reads
   ``ready``. Rows with their own parameters keep them, whichever cell is
   chosen; the others take the page's current defaults. Change what differs
   with ``Configure selected parameters…`` on the new sweep's rows, then run
   it. The new sweep is shown, and the ``Simulation cell`` drop-down with it.
Names
   A sweep's name names its jobs, so it needs a letter from A to Z or a digit,
   is at most 64 characters long, and must
   differ from every other sweep's name on the page, ignoring case and also as
   a job name (``Sweep 2`` and ``Sweep_2`` give the same job names). A refused
   name is explained in the dialog, which stays open. A sweep stored with only a
   job name prefix is named by it, for example ``cutoff_convergence``.
Right-click a tab
   ``Rename…`` renames the sweep while none of its rows has a job; once one has
   (a job just defined counts), the sweep keeps its name, since its jobs are
   named after it. ``Remove sweep`` removes the sweep with its jobs: it asks
   first, with ``Cancel`` as the default, says how many jobs the sweep holds and
   how many are queued or running and will be cancelled, then asks what to do
   with each job's files as a row removal does, every question before anything
   changes. ``Cancel`` at a file question keeps the whole sweep as it was. A sweep that finds its
   jobs by name, as above, is removed without its jobs, which stay in the
   project with their files, and a job another sweep also shows stays with
   that sweep, as for a row. MuFinder then saves the project, and the status
   bar says when that save fails (``Removed sweep 'Sweep 2'; autosave failed``).
   The last sweep on a page
   cannot be removed, only emptied by removing its rows. ``Delete`` and
   ``Backspace`` never remove a sweep.

The Job Dashboard's ``Open in Stage`` shows the tab of the sweep that holds the
job. Its ``Resubmit…`` is offered for a job of the sweep on show. ``Examine``
opens on the sweep on show; the page keeps the analysis of one sweep, so
examining another starts afresh.

Adding cutoffs
~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/cutoff_range_dialog.webp
   :alt: The Generate Cutoffs From Range dialog over the CoF2 cutoff sweep,
         saying it adds 6 cutoffs and 6 are already listed.

   ``Generate cutoffs from range`` over the six cutoffs of the CoF₂ example.

``Add cutoff`` adds 300 eV to an empty table, otherwise the highest cutoff
plus 20 eV. ``Generate from range…`` opens ``Generate cutoffs from range``,
which adds every value from ``Start (eV)`` to ``Stop (eV)`` inclusive in steps
of ``Step (eV)`` that is not listed yet. A line under the fields says how many
cutoffs that adds and how many of the range's values are already listed, and
follows the fields as you type. The dialog remembers its last values.

A generator never changes the rows already listed: their values, parameters
and results stay as they are. To start a sweep again, select its rows and
remove them (see `The sweep pages`_), then generate.

After ``Add cutoff`` or a generator that adds a value, the rows are put in order of cutoff, from
lowest to highest, so a value below the listed ones goes to the top. A row
whose value you edit in place stays where it is until the next ``Add cutoff``
or ``Generate from range…``. A row whose value is not a number goes to the
bottom.

Generating k-point grids
~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/kpoint_convergence_page.webp
   :alt: The K-Point Convergence page with the grids generated for CoF2
         down to 0.04 Å⁻¹.

   Grids generated for CoF₂ with a minimum spacing of 0.04 Å⁻¹.

``Add grid`` opens ``Add K-point grid``, pre-filled with the next grid up: one
more k-point along each axis than the largest listed grid (``1 x 1 x 1`` when
no row holds a valid grid), stepping past any grid already listed. Edit the values for
an anisotropic step; ``Generate from spacing…`` follows the cell's own spacing.

``Generate from spacing…`` opens ``Generate K-point grids``. MuFinder walks
CASTEP's own spacing-to-grid rule, ``n_i = floor(|b_i| / (2 pi s)) + 1``, from
large spacings down to ``Minimum spacing (Å⁻¹)``, using the reciprocal
lattice of the selected simulation cell, and adds every distinct grid it passes
through, from ``1 x 1 x 1`` up to the grid CASTEP would use at the minimum
spacing. Every generated grid is therefore one CASTEP can produce from some
``KPOINT_MP_SPACING``. In an anisotropic cell each axis steps up at its own
spacing, so the list can be longer than a simple ``n x n x n`` ramp. Only the
grids not listed yet are added, and a line under the field says how many that
is and how many are already listed, following the spacing as you type.

.. figure:: ../_generated/screenshots/kpoint_spacing_dialog.webp
   :alt: The Generate K-Point Grids dialog over the CoF2 k-point sweep at a
         minimum spacing of 0.03 Å⁻¹, saying how many grids it adds and how
         many are already listed.

   ``Generate K-point grids`` at 0.03 Å⁻¹ over the grids listed for 0.04.

As with cutoffs, a generator leaves the listed rows as they are, and after
``Add grid`` or a generator the rows are put in order: by the number of
k-points (the product of the three integers), then by the grid itself, so
``2 x 1 x 1`` comes before ``1 x 1 x 3``. An edited row stays where it is until
the next ``Add grid`` or ``Generate from spacing…``.

``Generate from spacing…`` generates for the cell of the sweep on show. If you
move a sweep that has no jobs to another cell, its listed grids stay listed as
they are; remove them and generate again to list the grids of the new cell.

The count line in ``Generate K-point grids`` follows the spacing as typed. A
spacing outside 0.001 to 10 Å⁻¹, or one so fine that a grid would have more
than 1000 k-points along an axis, shows a note instead of a count.

Parameter dialogs
~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/parameter_dialog.webp
   :alt: The parameter dialog of the 500 eV cutoff row, with the swept cutoff
         shown as set by the sweep.

   The ``Configure…`` dialog of the 500 eV row.

The dialog is titled ``Configure cutoff parameters`` on the cutoff page and
``Configure K-point parameters`` on the k-point page, whether it opens for one
row or for a selection. When any row it opens is locked, it is read-only and
titled ``Inspect cutoff parameters`` / ``Inspect K-point parameters``.

The row dialog follows the shared workflow layout, with the swept keyword
shown as ``Variable (set by sweep)``. Its first line names the rows it is for
(``Included cutoffs: 500 eV``, ``Included grids: 4 x 4 x 4``); for more than
three it names the first three and counts the rest, and its tooltip names them
all. ``+ Add parameter`` adds any other
catalogued keyword. When several rows are configured together, a parameter
whose value differs between them is marked ``mixed`` and, if left alone, keeps
each row's own value.

Rows that have not been configured use these defaults:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Parameter
     - Cutoff sweep
     - K-point sweep
   * - ``Basis Precision`` / ``Cutoff Energy``
     - swept
     - project default cutoff; ``FINE`` basis precision while none is set
   * - ``SCF Energy Tolerance``
     - 1e-06 eV
     - 1e-06 eV
   * - ``K-Point MP Grid``
     - not written
     - swept
   * - ``XC Functional``
     - project default, else ``LDA``
     - project default, else ``LDA``
   * - ``Spin Polarized``
     - off
     - not written
   * - ``Max SCF Cycles``
     - 100
     - 100
   * - ``Calculate Stress``
     - off
     - off
   * - ``Metals Method``
     - ``DM``
     - not written
   * - ``Generate Symmetry``
     - on
     - on

The cutoff sweep also offers a ``Continuation`` row, empty by default.

What MuFinder writes
--------------------

Each row is one CASTEP ``SINGLEPOINT`` job. Its seed and folder are named
after its sweep, with characters other than letters, digits, ``.``, ``_`` and
``-`` written as ``_``: ``<sweep>_ecut_<cutoff>`` (for example
``Sweep_1_ecut_300``) or ``<sweep>_kgrid_<a>x<b>x<c>`` (for example
``Sweep_1_kgrid_4x4x4``).
Folders are created in the project's ``files/convergence_cutoff`` and
``files/convergence_kpoint`` folders when the job is first submitted.

The ``.cell`` file contains the selected cell's ``LATTICE_CART`` and
``POSITIONS_FRAC`` blocks and, unless ``Generate Symmetry`` is unchecked,
``SYMMETRY_GENERATE``. A k-point job adds its
``KPOINT_MP_GRID``. A cutoff job writes no k-point keyword unless you add one,
so CASTEP chooses the sampling itself. The ``.param`` file contains ``TASK :
SINGLEPOINT``, the swept or default ``CUT_OFF_ENERGY`` (or ``BASIS_PRECISION``),
and the other parameters from the table above. A default cutoff-sweep
``.param`` file reads::

   TASK : SINGLEPOINT
   XC_FUNCTIONAL : LDA
   CUT_OFF_ENERGY : 300 eV
   SPIN_POLARIZED : FALSE
   ELEC_ENERGY_TOL : 1e-06 eV
   MAX_SCF_CYCLES : 100
   CALCULATE_STRESS : FALSE
   METALS_METHOD : DM

Examining the results
---------------------

.. figure:: ../_generated/screenshots/convergence_examiner.webp
   :alt: The cutoff examiner after an analysis: the recommended 600 eV first in the
         results, a line under them reading Rows differ in MAX_SCF_CYCLES,
         NEXTRA_BANDS, and the energy and force panels below.

   The cutoff examiner of the CoF₂ example (:doc:`/user_guide/examples/cof2`) after
   ``Analyse convergence``; the sweep's two coarsest cutoffs ran with their own SCF
   settings. The sweep is illustrative data.

``Examine cutoff convergence`` and ``Examine K-point convergence`` open the
examiner dialog. It uses only rows with ``completed`` status, and opens with a
summary of how many completed points have energy, force, and stress values and
how many atoms are used for per-atom normalization.

``Convergence Criteria``
   One row with the energy threshold, the force threshold, and an optional
   stress threshold.
``Analyse convergence``
   Runs the analysis on every completed point that has both an energy and a
   force (at least two are needed), writes the results, and redraws the plot.
``Close``
   Closes the dialog. The thresholds and the last analysis stay saved.

The buttons sit beside the thresholds, and move under them when the window is
too narrow for the adopt button's text. The whole dialog fits the window without
scrolling: a short results box, then the plot, which takes all the remaining
height and has a button that opens it in its own window with zoom, pan and save
tools. Pointing at a point shows its values in a note beside it; an image saved
from the window leaves that note out.

The results give the recommended value first, then the sweep length of a cutoff
sweep and any notes on the data, then the thresholds, the reference point, and the
outcome for each quantity; a long list scrolls inside the box. The plot has an
energy panel above a force panel, each showing every point's distance from the
finest point with the threshold as a band about zero, the energy per atom in
meV/atom. Every quantity is judged against
the finest point of the sweep; :doc:`/user_guide/convergence_criteria` gives
the rule, the thresholds' defaults and limits, the sweep-length check, and how
to read the results and the plot.

Rows of one sweep can be configured differently, for example to help one of them
converge. Under the results, a line names the parameters the completed rows
ran with differently, by CASTEP keyword, such as ``Rows differ in
MAX_SCF_CYCLES, NEXTRA_BANDS``. Each row is compared with the parameters its
job ran with: the sweep's shared parameters and the row's own. A keyword a row
leaves out counts as its default value (the one its parameter dialog shows), so
a row that sets a keyword to its default does not differ from a row that leaves
it out. The swept
cutoff or grid is never listed, and a k-point grid left out because it shares a
k-point count is not compared. When the rows agree there is no line. It is for
information only: every completed row is still examined, and MuFinder does not
judge which differences matter. The line takes at most two lines: a longer list
names as many keywords as fit and counts the rest (``and 4 more``), and pointing
at the line names them all. The line describes the rows completed now, so after
more rows finish it can name a row the saved analysis did not use until you
analyse again.

The thresholds, results, and plot are saved with the project, so reopening
the examiner shows the last analysis. A saved analysis that did not use this
criterion is not shown: the examiner keeps its
thresholds and plotted points and opens at the summary with an ``Earlier
analysis`` row saying it was set aside, so click ``Analyse convergence`` to
judge the sweep again.

Adopting a result as a project default
--------------------------------------

After a successful analysis the adopt button names the value, for example
``Set 500 eV as project default cutoff`` or ``Set 4 x 4 x 4 as project
default k-point grid``. Clicking it:

- sets the project default cutoff or grid, and records the thresholds, the
  simulation cell, and the XC functional the completed rows were run
  with; a grid is stored together with the lattice of the cell it was
  converged on, so later workflows can rescale it to their own cells;
- makes that functional the project default functional. If it differs from
  the current project functional MuFinder first asks *Change project
  functional?*; answering ``No`` adopts nothing. If the completed rows used
  different functionals, no functional is recorded and the project functional
  is left unchanged;
- pins the plot on the overview page, with the name of the sweep on show,
  and adds an entry to the Journal. Adopting again, from the same sweep or
  another, replaces the pinned plot.

From then on, new rows in the pristine-relaxation, UEP, and muon-relaxation
workflows default to the adopted functional, cutoff, and grid; rows you have
configured with your own values keep them. The k-point sweep's own rows pick
up the adopted cutoff. For supercell rows MuFinder rescales the grid to keep
the same reciprocal-space sampling density.
The parameter dialogs of those workflows can also use the grid as a ``K-Point MP
Spacing``; see
:doc:`/user_guide/convergence_criteria`.

The ``Project defaults`` dialog (``Edit…`` on the strip) shows, for the cutoff
and the grid, the criteria and converged-with functional, and lets you
change any of the three defaults by hand. The cutoff is entered in eV and the
grid as three positive integers (``4 4 4`` or ``4x4x4``); invalid input is
reported inline and the dialog stays open. A cutoff or grid typed in there is
recorded as ``Set manually``, with no criteria and no functional, does not
change the project functional, and removes the pinned plot from the overview
page. A grid typed in by hand is taken to be for the host unit cell and is
rescaled for supercell rows like an adopted one. Leaving a field blank clears
that default. The functional can also be chosen here before any convergence
test has run, or cleared with ``Not set``.

Stale defaults
~~~~~~~~~~~~~~

Converged values are kept when the project functional changes. If the cutoff
or grid was converged with a functional other than the current project
functional, the strip shows it in warning colour with that functional in
brackets, for example ``700 eV (PBE)``, and the ``Project defaults`` dialog
says *Converged with PBE, but the project functional is LDA. Re-run the
convergence test to confirm this value.* Re-run the sweep with the new
functional and adopt the new result. Values set manually, and values whose
functional was not recorded, are never flagged.

Limitations
-----------

- Each sweep varies one setting with everything else fixed. The cutoff sweep
  uses CASTEP's own k-point sampling unless you set one, and the k-point sweep
  uses the project cutoff (or ``FINE`` basis precision), so check that the
  adopted pair is still converged if either changes substantially.
- Every point is a single-point calculation on the unrelaxed cell; there is no
  muon in the cell.
- The examiner normalizes energies by the number of atoms in the cell the
  sweep ran on, and the k-point examiner (and the overview plot, which reuses
  its analysis) computes spacings from that cell's lattice, whether it is the
  unit cell or a saved supercell.
- The pristine-relaxation, UEP, and muon-relaxation workflows rescale an
  adopted grid from the cell it was converged on to each row's cell at
  equivalent k-point density. A unit-cell row uses the grid exactly, unless the
  grid was converged on a supercell of that unit cell, in which case it is
  rescaled too. A row's ``Supercell`` tooltip names the rescaled grid, and when
  pristine or muon relaxation jobs are run the status bar counts the rescaled
  rows among them.
- The k-point examiner places grids by their number of k-points, so two grids
  with the same product ``a x b x c`` (possible with grids entered by hand)
  cannot both be examined. It keeps one, preferring a grid with a completed
  result and then the one that samples the cell most uniformly, and names the
  grid it left out under ``Notes`` in the results.
- Convergence is judged against the finest point of the sweep, which is
  assumed converged. The sweep-length check tests that assumption for cutoff
  sweeps when the energies decay smoothly enough to fit; for k-point sweeps,
  and when the limit cannot be estimated, extend the sweep beyond the value
  you want to certify (see :doc:`/user_guide/convergence_criteria`).
