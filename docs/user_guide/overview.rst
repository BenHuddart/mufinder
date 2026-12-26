Overview
========

This page is an index of what MuFinder can do. It describes the application
shell, then each stage of the project navigator in the order the navigator
lists them, then the behaviour every workflow shares. Each section gives a few
sentences and links the page that explains the stage as a task, and the worked
example that shows it on real or literature-tuned data.

Worked examples
---------------

Five worked examples show the stages on a project. Their screenshots are the
figures of the pages that follow. :doc:`/getting_started/first_project` is a
short tutorial on the first of them.

- :doc:`/user_guide/examples/cof2`: rutile CoF₂, from the host structure
  through convergence, the UEP, positive-muon and muonium relaxations,
  clustering and zero-point motion to the local field. Its outputs are
  synthetic, tuned to published values.
- :doc:`/user_guide/examples/fe`: bcc iron, a ferromagnet for the Magnetic
  Fields page, with its octahedral and tetrahedral sites, demagnetising shapes
  and a measured magnetisation.
- :doc:`/user_guide/examples/mnsi`: the MnSi helimagnet, an incommensurate
  structure whose field distribution and polarisation spectrum are calculated.
- :doc:`/user_guide/examples/alpha_n2`: solid nitrogen, the Quantum
  Corrections numbers and analysis window for a muon bound to a molecular
  crystal, from the real CASTEP outputs of a published study.
- :doc:`/user_guide/examples/gdru2si2`: GdRu₂Si₂, energy barriers between two
  muon sites from the real CASTEP outputs of a published study.

Application shell
-----------------

- With no project open, the welcome page fills the window: create a project
  (``Create new project``), open one (``Open existing project``) or reopen one of the last five
  (``Recent projects``, each shown by name and parent folder, with the full path
  in its tooltip). The project navigator and the ``Job Dashboard`` appear once a
  project is open, and keyboard focus starts in the navigator (in the page
  while the navigator is hidden).
- On Windows, the project folder name including ``.mufinder`` must fit in 255
  UTF-16 code units. Choose a short location to leave room for job folders and
  files on systems that limit the length of the full path.
- The ``File`` menu creates (``New project…``), opens (``Open project…``),
  reopens (``Open recent``) and saves (``Save project``) projects, and holds
  ``Import CASTEP relaxations…`` and ``Remove imported relaxations…`` (see
  :doc:`/user_guide/relaxation_import`). ``New project…``, ``Open project…``, ``Save
  project`` and ``Quit`` (``Exit`` on Windows) have the platform's usual
  shortcuts: Ctrl+N, Ctrl+O, Ctrl+S and Ctrl+Q, with Cmd on macOS. Windows has no
  standard key for ``Exit``, so there it closes with Alt+F4. ``Save project`` and
  the two relaxation actions are available with a project open. ``Open recent``
  ends with ``Clear recent projects``, which asks first and then empties the
  list on the menu and the welcome page; no project or file is deleted. A recent
  project that can no longer be opened is taken off the list when chosen, with
  a warning saying so.
- The ``Setup`` menu configures the local CASTEP installation and keyword
  catalogue (``CASTEP…``, see :doc:`/getting_started/castep_setup`) and the
  cluster profiles (``HPC clusters…``, see
  :doc:`/getting_started/running_jobs`).
- ``View > Project navigator`` (Ctrl+B, Cmd+B on macOS) hides the project
  navigator to give the page the window's full width, and shows it again with
  keyboard focus in it. The navigator appears whenever you create or open a project.
  MuFinder remembers its width.
- ``View > Job Dashboard`` shows or hides the ``Job Dashboard``. It is
  available with a project open.
- ``View > Site catalogue…`` (Ctrl+L, Cmd+L on macOS) opens the ``Site
  catalogue``, which lists the project's muon sites (see
  :ref:`Browsing the sites <browsing-the-sites>`). It is available with a
  project open.
- ``View > Appearance`` switches between ``Light``, ``Dark`` and ``System``
  themes. MuFinder bundles its own fonts, icons and control styling, so it looks
  the same on macOS, Windows and Linux.
- ``View > Seasonal decorations`` appears in winter releases, except any made
  without decorations. Snow lies along the top of the ``Job Dashboard`` and
  falls for a few seconds after a project opens. ``Decorations only`` keeps the
  snow without the animation, and ``Off`` removes both. The season is that of
  the release (December to February is winter), not of today's date, so snow in
  summer means a newer version of MuFinder is probably available.
- The ``Help`` menu opens the documentation site (``User guide``) and shows the
  installed version with links to the documentation and source code
  (``About MuFinder``).
- Alt and a menu's underlined letter opens it (Alt+F opens ``File``), and the
  underlined letter of an entry then chooses it. macOS has no such letters.
- The project navigator, under the project's name, starts with ``Project
  Home`` and ``Journal``, then lists the workflow stages under three phase
  headings: ``Prepare`` (``Host Structure``, ``Convergence Testing`` with
  ``Cutoff Energy`` and ``K-Point Grid``, ``Pristine Relaxation``), ``Find
  sites`` (``UEP``, ``Muon Sites`` with ``Generation``, ``Relaxations`` and
  ``Analysis``) and ``Interpret`` (``Hyperfine Coupling``, ``Magnetic Fields``,
  ``Quantum Corrections``, ``Energy Barriers``). Each stage's page is
  titled with the stage's name, at the same place on every page, with a line
  under the title saying what the page is for. Saved
  comparison tables and analysis workspaces are listed one step in under their
  stage; an analysis workspace's row opens its tab of the ``Analysis`` page. Each stage shows a seal: a dotted ring
  when not started, a half-filled seal when under way and a gold seal with a
  tick when complete; its tooltip says when it is complete. ``Convergence
  Testing`` and ``Muon Sites`` are complete once every stage under them is.
  ``Pristine Relaxation`` and ``UEP``, which the main workflow does not pass
  through, have greyed names until they start. ``Host Structure`` names the
  active host on a second, muted line (``Relaxed — relax_1``; see
  :doc:`/user_guide/host_structure`). The arrow keys move between
  rows and step over the headings. Dragging the navigator's right edge resizes
  it, and MuFinder remembers the width; a name too long for it is shortened,
  with the full name in its tooltip. Comparison-table and analysis-workspace
  rows have a right-click delete action; no other row has a context menu.
  Below the list, ``Site catalogue…`` opens the ``Site catalogue``, as
  ``View > Site catalogue…`` does; Tab reaches it after the list.
- The ``Job Dashboard`` tray at the bottom of the window lists the jobs that
  need attention (see `Jobs and execution`_). Its header strip collapses and
  expands it (Ctrl+J, Cmd+J on macOS) and counts the listed jobs by state;
  clicking a count lists only the jobs in that state. Each project starts
  with the strip visible and the table collapsed, even with active jobs.
- A page's main action has a coloured outline and bold text: on a job page
  ``Run all on cluster``, on Magnetic Fields ``Calculate all`` and on Site
  Generation ``Create relaxation jobs…``. In a dialog the default button, the
  one Enter presses, is filled.
- Every table is one stop on the way round a page or dialog with Tab, however
  many rows it has. Tab goes from the table to the buttons, boxes and fields in
  the current row's cells, then on to the next control after the table;
  Shift+Tab comes back the same way, and from the table goes to the control
  before it. The arrow keys move between cells. While you edit a cell, Tab
  keeps the edit and moves on to edit the next cell; Escape then stops editing
  and leaves that cell as it was.
- The workflow tables, the host's atom table, the Muon Sites table and the
  project home's site table share one rule for their columns. Every column is
  at least as wide as its contents while the window has room. A long text,
  such as an imported label, claims only about 240 px of that: when the table
  has no more room to give it, the text is shortened with ``…``, and a cell
  without a tooltip of its own shows the whole text in its tooltip. The spare width goes to the table's main
  column, its label, and the other columns of text grow by at most half their
  width, so a status stays near its contents; columns of buttons and boxes keep
  their width. A table with no main column, such as a convergence sweep or the
  atom table, shares the spare width in proportion to the columns' contents. In a
  window too narrow for every column, the table scrolls sideways. Drag a
  column's header edge to set its width; the table keeps it. Columns of single
  numbers, with their headers, are right-aligned, and so is a number you type
  beside them, such as an atom's spin, while you edit it; labels,
  IDs, grids such as ``4×4×4``, triples of numbers and a sweep's values stay
  left-aligned.
- The 3D structure viewer is used with the mouse and is not a Tab stop; Tab
  reaches the boxes and buttons above it.
- Tab moves through every dialog and page in screen order, panel by panel: it
  finishes one panel, such as a form column, a viewer's controls or a scrolling
  list, before the next, and inside a panel goes top to bottom, then left to
  right along a row. Shift+Tab goes back the same way. A set of round option
  buttons you choose one of, such as the sample shape in ``Samples…``, is one
  stop: Tab stops on the chosen option, or, while it cannot be chosen, on the
  first option that can, and the arrow keys move the choice. In a dialog, Enter
  presses the filled default button, also from a helper button such as
  ``Browse…`` or ``Reset`` (Space presses the focused button), and Escape cancels; Enter in the
  cluster submission dialog's queue box keeps the queue name you typed, and the
  Magnetic Structure Builder closes on Enter only from a focused button.
- In a CASTEP parameter dialog, Tab goes through the controls
  above the parameter table, including the search box, then each shown
  parameter row from top to bottom, left to right along the row (its choice
  button, the info button beside its name, which Space presses to open what the
  parameter means while Enter still presses the default button, its value,
  remove button and ``Reset``), then ``+ Add parameter``, anything below
  it, and the dialog's buttons. ``Reset`` shows only on a row you have changed
  from its default, and puts back the project's value, or else the keyword's.
  Rows the search hides are skipped, and the order is kept as parameters are
  added and removed. An either-or pair, such as ``Basis precision`` or
  ``Cutoff energy``, is one row with a choice of which to set; only the chosen
  option's choice button is a stop, or, while it cannot be changed, the first
  option that can; the arrow keys move the choice. In a read-only dialog
  with more rows than fit, the table itself is a stop, so the arrow and page
  keys can scroll it.
- A message box marks information, a warning, an error or a question with
  MuFinder's own icon, in the theme's colours, on every platform. A box with
  more to say has ``Show details…``: Space or a click opens the details, which
  wrap and scroll, and ``Hide details`` closes them; Enter still presses the
  box's default button, and the open box stays on the screen.
- The project home reminds you what the project has found and where you left
  off: the host and its convergence defaults, the stage of the latest activity,
  the pinned muon sites beside a survey of the host cell, the later workflows'
  results and the newest Journal entries (see :doc:`/user_guide/project_home`).
- The window title shows the open project's name.
- Durable project and job state is autosaved. Analysis layouts and viewer
  choices are kept until ``Save project`` or the next autosave. Closing the window
  asks to save only when layouts or viewer choices changed since then; otherwise
  it writes anything still waiting for an autosave and closes. An upgrade that
  cannot be written, on a read-only folder say, does not stop it closing.
- While jobs are being sent to a cluster, the ``Submitting to cluster`` dialog
  stays open until the submission has finished, so no other project can be
  opened meanwhile. ``Cancel``, or Escape, stops the jobs not yet sent and
  cancels the one being sent once the cluster has taken it; the dialog then
  reads ``Cancelling…`` until that job has answered, at most about three
  minutes.
- Closing never waits more than a few seconds for the cluster connection. If a
  cluster job check, download or submission is still talking to the cluster,
  a ``Closing the cluster connection…`` dialog shows while MuFinder gives it a
  moment to finish, then closes the connection under it. A result that arrives
  in that time is saved. A job a submission had already sent is recorded with
  what the cluster said about it even if you choose ``Don't save``, so it can
  still be checked; your other unsaved changes are dropped. Jobs
  on the cluster are left running. A job whose
  submission was cut off without an answer keeps no scheduler job ID, and its
  status tooltip says the submission was cut off while MuFinder was closing
  and that it may be running on its cluster. ``Check now`` or ``Refresh
  queue`` reads its folder, and completes it if its output is there. Nothing
  else of the submission opens after the window has closed: a job the cluster
  refused, or one MuFinder closed before sending, shows as failed with the
  reason when you next open the project, and jobs not yet sent (such as the
  second charge state of a muon relaxation) stay as they were.

Workflow stages
---------------

Host Structure
~~~~~~~~~~~~~~

A project starts from a host crystal structure imported with ``Load structure…``
from a CIF, magnetic CIF (``.mcif``) or CASTEP ``.cell``
file. The source file is copied into the project, and MCIF magnetic metadata
(propagation vectors and atom-site moments) becomes the project magnetic
structure and the host's per-atom spins. The ``Host Structure`` panel switches
between imported hosts, edits per-atom spins in units of ``ħ/2`` and the
propagation vector in reciprocal-lattice units, and shows the structure in the
:doc:`/user_guide/structure_viewer` that every workflow uses. The viewer's camera
button opens :doc:`/user_guide/photo_mode`, which lays a structure out as a figure.

See :doc:`/user_guide/host_structure`, and :doc:`/user_guide/structure_files` for
what each format reads. :doc:`/user_guide/examples/cof2` starts
from a CoF₂ host with antiparallel Co spins.

Supercell Editor
~~~~~~~~~~~~~~~~

The ``Supercell editor`` saves named, reusable supercells of the active host,
from a diagonal ``Nx``/``Ny``/``Nz`` scaling or a full 3×3 integer matrix, with
a preview before saving. ``Suggest…`` proposes diagonal supercells by their
minimum periodic-image distance and recommends the cheapest one that reaches
10 Å under 200 atoms. A supercell already frozen into a configured calculation
is never rewritten: editing its matrix saves a new copy.

Each workflow chooses its own simulation cell, the host unit cell or a saved
supercell, and a configured calculation keeps the cell it was configured with.

See :doc:`/user_guide/supercells`. :doc:`/user_guide/examples/cof2` saves a
2x2x2 CoF₂ supercell, and its ``Suggest…`` shows why production cells are
larger.

Convergence Testing
~~~~~~~~~~~~~~~~~~~

``Convergence Testing`` sweeps ``CUT_OFF_ENERGY`` (``Cutoff Energy``) and then
``KPOINT_MP_GRID`` (``K-Point Grid``) in single-point CASTEP calculations on
the host unit cell or a saved supercell. Cutoffs are listed by hand or
generated from a range; k-point grids are listed by hand or generated as every
distinct grid CASTEP produces down to a minimum spacing. An examiner judges
the energy per atom, the maximum force and, optionally, the maximum stress
against the finest point of the sweep, checks with a power-law fit that a
cutoff sweep reaches its converged limit, plots the results, and recommends a
value. The ``Convergence Testing``
overview page shows both adopted defaults with the plots pinned when they were
adopted.

A project carries three calculation defaults that later workflows inherit: the
XC functional, the plane-wave cutoff energy and the Monkhorst-Pack k-point
grid. Adopting an examiner recommendation sets the cutoff or grid and the
functional it was converged with; all three can also be set or cleared by hand
in the ``Project defaults`` dialog. Every workflow tab that uses them shows the
same ``Project defaults`` strip, which flags a cutoff or grid converged with a
different functional from the current one. Supercell rows rescale the default
grid to the same reciprocal-space sampling density. Quantum Corrections and
Energy Barriers rows take their functional, cutoff, grid and spin treatment
from the relaxation they start from instead. Every change to a default is
recorded in the Journal.

See :doc:`/user_guide/convergence_testing` (Adopting a result as a project
default), :doc:`/user_guide/quantum_corrections` and
:doc:`/user_guide/energy_barriers`. How the examiner judges a sweep is in
:doc:`/user_guide/convergence_criteria`. For the grid and spacing round trip, see
:doc:`/castep/kpoint_spacing_convention`. :doc:`/user_guide/examples/cof2`
sweeps and adopts a cutoff and a grid for CoF₂.

Pristine Relaxation
~~~~~~~~~~~~~~~~~~~

The optional ``Pristine Relaxation`` stage relaxes the host without a muon. Each
labelled row chooses its own unit cell or saved supercell, whether the cell is
fixed (``FIX_ALL_CELL``), and its CASTEP parameters. Completed rows show the
relaxed ``a``, ``b`` and ``c``, each with its change against the host; a run
whose geometry optimisation did not converge is marked failed, and each
successful run adds a relaxed structure to the project.

``Generate comparison table…`` compares one or more relaxed structures with
the experimental host, with supercell-aware atom matching: the lattice
parameters with their change against experiment, the RMSD and maximum
displacement of the matched atoms, and the space group of each structure and
whether they match; the parameter differences between the selected jobs; and
CSV export.
Each table is saved as a renamable child of ``Pristine Relaxation``.

See :doc:`/user_guide/pristine_relaxation` and, for the method,
:doc:`/user_guide/comparison_table`. :doc:`/user_guide/examples/cof2` compares a
relaxed CoF₂ cell with the host.

UEP
~~~

The ``UEP`` stage runs CASTEP single-point source calculations for the host
charge density and then analyses the unperturbed electrostatic potential: full
cell potential grids with isosurface and slice views, random-start batch
searches for potential minima, grouped automatically into distinct sites by
symmetry, with a harmonic zero-point energy for each. One representative of each
site is offered to muon-site generation.

See :doc:`/user_guide/uep_workflow`. :doc:`/user_guide/examples/cof2` runs a
batch search in a model CoF₂ density.

Muon Sites: Generation
~~~~~~~~~~~~~~~~~~~~~~

``Muon Sites > Generation`` commits initial muon positions to the project by
four methods: symmetry-aware random filling (by muon-muon separation or by a
target number of positions, with ``Max attempts`` under ``Advanced``), placement
around atoms of a chosen element (default 1 muon per atom and 1.0 Å minimum
muon-atom distance), manual fractional or Cartesian coordinates, and UEP sites.
Selected rows can be moved to the symmetry-equivalent position closest to an
anchor (``Cluster positions…``) or removed before relaxation jobs are created.
The ``State`` column shows ``Generated``, ``Staged (μ⁺)``, ``Staged (Mu)``, or
``Staged (μ⁺, Mu)``; ``Create relaxation jobs…`` stages all unstaged starts for
the active host when nothing is selected, switching to ``Create jobs from
selected…`` when rows are selected. Staging asks for the charge state (positive
muon, muonium, or both), adds a new charge state cleanly, and offers
``Skip existing`` (default) or ``Create duplicate rows`` when a site is already
staged in that charge state.

The symmetry-aware random method follows the initial-position algorithm of
Huddart *et al.*, ``MuFinder: A program to determine and analyse muon stopping
sites``, *Computer Physics Communications* **280**, 108488 (2022), DOI:
``10.1016/j.cpc.2022.108488``.

See :doc:`/user_guide/site_generation`. :doc:`/user_guide/examples/cof2` stages
four F-attached and six random starts, and :doc:`/user_guide/examples/gdru2si2`
generates random starts under the paper's rules and enters the paper's two sites
as custom coordinates.

Muon Sites: Relaxations
~~~~~~~~~~~~~~~~~~~~~~~

``Muon Sites > Relaxations`` holds one fixed-cell CASTEP geometry optimisation
per staged position, in separate ``Positive muon`` and ``Muonium`` tabs. MuFinder
sets the CASTEP charge from the tab, writes muonium rows spin-polarised by
default, defaults newly staged rows to the last supercell used on the active
host (falling back to ``Unit cell``), and lets each row override its supercell
and parameters. ``Create analysis workspace from selection`` enables once at
least one selected row on the active tab has completed. Relaxations run outside
MuFinder can be imported as read-only rows.

A completed, failed, stopped or cancelled pristine or muon relaxation can be
continued from its CASTEP checkpoint with ``Continue relaxation…``, which edits
the row's parameters in place and resumes the same job in the same directory.
A completed relaxation's relaxed supercell can be saved as CIF or CASTEP
``.cell`` with ``Export relaxed structure`` in its row menu.

See :ref:`muon-relaxations` in :doc:`/user_guide/site_generation`,
:ref:`continue-relaxation`, :ref:`export-relaxed-structures` and
:doc:`/user_guide/relaxation_import`.
:doc:`/user_guide/examples/cof2` relaxes ten starts as positive muons and as
muonium.

Muon Sites: Analysis
~~~~~~~~~~~~~~~~~~~~

``Muon Sites -> Analysis`` collects completed relaxations of one charge state
into named workspaces. A workspace orders the relaxed sites by energy, clusters
them (connected components, hierarchical or k-means) into distinct sites with
fitted Wyckoff labels, analyses the host displacements around a site, and
exports the relaxed positions as CIF. ``Pin to summary`` copies a workspace's
distinct sites to the ``Muon Sites`` summary page, which shows one card per
charge state with a ranked site table, a 3D preview, links back into the
analysis, and CIF export of the pinned sites. Downstream workflows (Hyperfine
Coupling, Magnetic Fields, Quantum Corrections and Energy Barriers) pick sites
from the shared Site catalogue, where pinned sites appear with their summary
names alongside unpinned relaxed sites, UEP estimates and transition states.

See :doc:`/user_guide/structural_relaxation_analysis`.
:doc:`/user_guide/examples/cof2` clusters its relaxations into three sites,
:doc:`/user_guide/examples/alpha_n2` finds one site and its displacements in
solid nitrogen, and :doc:`/user_guide/examples/gdru2si2` pins two sites for
its energy barriers.

Hyperfine Coupling
~~~~~~~~~~~~~~~~~~

``Hyperfine Coupling`` runs one spin-polarised CASTEP ``MAGRES`` hyperfine job
for each relaxed muon site and reports the muon's PAW-reconstructed isotropic
and dipolar hyperfine couplings and its contact field. A result's coupling can
be handed to the Magnetic Fields rows for its site (or pulled in from each
row's ``Configure…`` dialog). See
:doc:`/user_guide/hyperfine_coupling` and
:doc:`/user_guide/hyperfine_coupling_theory`.

Magnetic Fields
~~~~~~~~~~~~~~~

The ``Magnetic Fields`` workflow hosts two tabs under a shared header with
``Magnetic structures…`` and ``Samples…``: ``Local fields`` (a unified
``Field calculations`` table pairing candidate muon sites with saved magnetic
structures and optional demagnetising samples) and ``Polarisation`` (a
``Polarisation simulations`` table simulating :math:`P(t)` and Fourier spectra
from completed local field rows). Magnetic structures use the propagation-vector
formalism, including host-spin conversion and skyrmion or custom Fourier
textures that report their topological charge per magnetic cell and
moment-magnitude map.
Components can be edited, duplicated and disabled without deleting them, with a
shared propagation-vector basis and guided helix/conical/cycloid/SDW presets.
Each calculation row computes:

- the dipolar field of commensurate structures, one row per translation with a
  distinct magnetic phase up to period 12, optionally corrected for the
  host-ion displacements in a relaxed muon supercell at the site and its
  symmetry-equivalent sites, and the field distribution of incommensurate
  ones and of longer periods, with automatic exact-phase grid or scrambled
  Sobol sampling and convergence checks for samples and histogram bins;
  commensurate results list their dipolar, Lorentz, contact,
  demagnetising, distortion and applied terms;
- demagnetising-field corrections for spherical, plate, ellipsoidal and
  rectangular-prism samples and for plates outlined in a photograph, from the
  model's bulk magnetisation or a measured one in μB per formula unit;
- muon-induced distortion corrections of the dipolar and contact fields, from
  the relaxed structure, for commensurate fields and distributions;
- dipolar tensors for selected magnetic ions;
- nuclear dipolar second moments in zero and transverse field, for single
  crystals and polycrystals, from bundled natural-abundance isotope data, with
  an optional muon-induced distortion correction.

Muon sites are added from the shared Site catalogue (relaxed sites and
unrelaxed UEP estimates) or as manual fractional coordinates; fields, dipolar
tensors and nuclear widths computed at an unrelaxed UEP site are marked as
estimates. Magnetic structures, samples, calculation rows and each row's latest
results are stored as durable project entities, and completed rows open in
non-modal results windows for side-by-side comparison.

See :doc:`/user_guide/magnetic_fields`. :doc:`/user_guide/examples/cof2`
calculates the distortion-corrected field of an antiferromagnet and its nuclear
width, :doc:`/user_guide/examples/fe` the field of a ferromagnet at two
interstitial sites, and :doc:`/user_guide/examples/mnsi` the field distribution
of an incommensurate helix.

Polarisation (tab in Magnetic Fields)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``Polarisation`` tab inside ``Magnetic Fields`` simulates the muon
polarisation :math:`P(t)` and its Fourier spectrum from completed ``Local
fields`` rows, weighted and combined via a three-stage configuration dialog: in
zero, longitudinal or transverse field, for a single crystal in a chosen
orientation or a polycrystal, with static nuclear dipolar fields and
phenomenological or strong-collision dynamics. Every simulation is kept in the
project, opens in a non-modal results window for side-by-side comparison, is
marked stale when its fields are recalculated or removed, and can be exported.
See :doc:`/user_guide/polarisation`.

Quantum Corrections
~~~~~~~~~~~~~~~~~~~

``Quantum Corrections`` lists every successfully relaxed muon site and runs one
Gamma-point CASTEP phonon calculation for each, with explicit muon mass and
gyromagnetic ratio (finite displacement by default, with optional task
farming). Completed results give
the muon zero-point energy, covariance and correlation tensors, ``w1`` /
``w2`` witnesses, the harmonic widths of the muon modes and each site's energy
corrected by its zero-point energy (``Δ(E + ZPE)`` once at least two comparable
sites have results), shown on the page and in an
interactive analysis window. Together they say how much zero-point energy each
site carries, how far the muon spreads, and whether its motion is entangled
with the host, which decides how far a harmonic estimate can be trusted.

See :doc:`/user_guide/quantum_corrections` and
:doc:`/user_guide/quantum_corrections_theory`. :doc:`/user_guide/examples/alpha_n2`
reads the zero-point energy, widths and witnesses of a muon in solid nitrogen
from its analysis window; :doc:`/user_guide/examples/cof2` does the same for the
F–μ–F complex, and :doc:`/user_guide/examples/gdru2si2` compares the zero-point
energies of two sites with a barrier.

Energy Barriers
~~~~~~~~~~~~~~~

``Energy Barriers`` is one page built around the hop: a ``Hops`` table filled
by ``Add hops…`` (Site catalogue endpoint pickers and symmetry-distinct hop
generation, including same-site hops with an optional maximum length), a
structure viewer, and a step card showing what the hop's direct saddle route
and NEB route have done. From the card, the ``Choose transition state``
window's interactive 3D explorer discovers
symmetry loci and corridor saddle candidates along a hop, previews clearance
and optional UEP profiles, saves transition states to the Site catalogue, and
hands them directly to ``Muon Sites > Relaxations`` and ``Quantum Corrections``
(Muon-only Hessian) to verify first-order saddle modes, nudge off higher-order
ridges, or reclassify false saddles. Hops can link a
shared transition state (reporting direct classical and zero-point-corrected
``Fwd + ΔZPE`` barriers once relaxed, and seeding ``POSITIONS_FRAC_INTERMEDIATE``)
or run climbing-image NEB from ``Auto (IDPP)``, with per-row configuration and
task farming, an interactive reaction profile on the card linked to the 3D viewer,
and promotion of completed NEB peaks to transition states.

See :doc:`/user_guide/energy_barriers`. :doc:`/user_guide/examples/gdru2si2`
follows a real nudged elastic band between two muon sites and compares its
barrier with the zero-point energy; :doc:`/user_guide/examples/cof2` lists the
hops between 4c sites.

Journal
~~~~~~~

The ``Journal`` is a curated, day-grouped narrative of the project's
provenance: structure import, workflow configuration, project defaults, site
generation, job submissions, continuations and outcomes, comparison tables and
imported relaxations. It exports as plain text or Markdown.

See :doc:`/user_guide/journal`.

Across the workflows
--------------------

CASTEP relaxation import
~~~~~~~~~~~~~~~~~~~~~~~~

``File > Import CASTEP relaxations…`` finds the finished CASTEP geometry
optimisations in a folder and imports the ones with a muon as read-only
relaxation rows, so they can be used in relaxation analysis, Quantum Corrections and Energy Barriers.
``File > Remove imported relaxations…`` removes an import batch that nothing
downstream still uses.

See :doc:`/user_guide/relaxation_import`.

Saving exports
~~~~~~~~~~~~~~

Every export (the Journal, comparison tables, relaxed structures, muon-site
CIFs, UEP grids, field distributions, polarisation data and reaction profiles)
asks where to save through a save dialog. A folder typed there that does not
exist yet is created, with any missing folders above it, and the file is saved
in it. When the folder cannot be created or the file cannot be written, an
``Export failed`` message names the file and the reason, such as a file in the
way of the folder or no permission.

Jobs and execution
~~~~~~~~~~~~~~~~~~

Every workflow table runs its ready rows on this computer or on an HPC cluster
and shares one set of table behaviours:

- the same right-click row menu, multi-row targeting with a three-way prompt
  for in-row controls, and a confirmation for every remove, cancel, dismiss
  or delete;
- local runs in the background with sequential or parallel execution and
  core-count guidance;
- cluster profiles for SLURM and ``addqueue`` schedulers, including built-in
  SCARF and Redwood presets, SSH jump hosts and host-key trust on first use,
  several named queues (partitions) per profile with per-queue walltime,
  cores, memory, executable and template overrides, a queue choice on every
  submission, and queue polling and automatic output retrieval;
- a ``Job Dashboard`` of the jobs that still need attention, with every action
  on its row in three fixed slots (``Cancel`` or ``Resubmit…``, ``Inspect…`` or
  ``Check now``, and ``✕`` to dismiss), a right-click menu that adds ``Open in
  <stage>`` and acts on a selection, ``Show dismissed`` to list dismissed jobs again, double-click to open a job's page, a failure cause on each failed
  or stopped row, the geometry-optimisation progress of each running relaxation
  (the step reached in its status, with a plot of every criterion against its
  tolerance), and safeguards that keep no job stuck in an active state;
- ``Resubmit…`` runs a job's workflow row again with inputs rebuilt from the
  row, so a failed, stopped or cancelled row can be edited first; when the job
  has a checkpoint, a choice between continuing from it and starting again.

See :doc:`/getting_started/running_jobs`, in particular Job tables and
selections, Running jobs, :ref:`geometry-optimisation-progress`,
:ref:`job-failure-reasons` and :ref:`resubmit-continue-or-start-again`.

CASTEP input and parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every workflow configures CASTEP through the same metadata-driven parameter
dialog: job-type-aware basic and advanced parameters, typed controls, help
from the keyword metadata, a search filter, and one dialog for several rows in
which values that differ are marked ``mixed`` and kept unless edited (see
:doc:`/user_guide/parameter_dialog`). The keyword metadata comes
from a CASTEP keyword catalogue generated from a local or cluster CASTEP, or
imported (see :doc:`/getting_started/castep_setup`). Workflows expand into
resolved job specifications that are rendered into deterministic ``.cell`` and
``.param`` files.

For developers
--------------

:doc:`/architecture` describes how projects are stored and saved (Domain model
and persistence), how the cross-platform appearance is achieved (Cross-platform
appearance), the Project defaults surface, and the CASTEP parameter dialogs,
Calculation job generation and Workflow parameter surface policy.
:doc:`/castep_keyword_catalog` and ``docs/castep/keyword_catalog.yaml`` define
the keyword metadata. The repository is organised for development by coding
agents; see :doc:`/agent_harness` and :doc:`/quality_and_automation` (Agent
harness checks).
