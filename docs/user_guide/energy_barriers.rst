Energy Barriers
===============

Energy Barriers guides the user from two completed relaxed muon endpoints to
symmetry-guided transition states, direct classical and zero-point-corrected
barriers, and climbing-image nudged elastic band (NEB) calculations. The
workflow compares already-relaxed MuFinder equilibrium stopping sites that
belong to the same host and muon charge state.

Scientific intent
-----------------

This workflow answers how a muon moves between two established local minima
rather than where it stops. You begin from two completed equilibrium stopping
sites in the Site catalogue and enumerate the symmetry-distinct hops between
them. From there, MuFinder supports two complementary routes in one two-tab
workspace:

1. **Symmetry-guided transition states (``Transition states`` tab).** For
   high-symmetry hops, crystal (or collinear magnetic) symmetry often restricts
   the saddle to a 0D point, 1D line, or 2D plane. Exploring those loci in 3D,
   relaxing a saved transition state under symmetry or muon-fixed constraints,
   and checking its Muon-only Hessian in :doc:`/user_guide/quantum_corrections`
   verifies whether the stationary point is a true first-order saddle (one
   imaginary mode) and provides direct classical and zero-point-corrected
   barriers without needing a full NEB band.
2. **Climbing-image NEB (``Paths & barriers`` tab).** For curved or
   low-symmetry pathways, or to confirm a transition-state geometry, MuFinder
   builds a climbing-image NEB calculation seeded either from a linked
   transition state or from IDPP interpolation.

Both routes report classical barriers and, when comparable phonon results are
available, effective zero-point-corrected barriers following Ito *et al.*
(*Phys. Rev. B* **108**, 224301 (2023)):

.. math::

   \Delta E_{\mathrm{eff}} = \Delta E_{\mathrm{cl}} + \mathrm{ZPE}_{\mathrm{TS}} - \mathrm{ZPE}_{\mathrm{IS}}

where :math:`\mathrm{ZPE}_{\mathrm{TS}}` sums only the real (positive-frequency)
modes at the first-order saddle. Because the muon's zero-point energy often
falls on passing through a saddle, :math:`\Delta E_{\mathrm{eff}}` can be
smaller than :math:`\Delta E_{\mathrm{cl}}` or even negative (indicating
barrierless quantum delocalisation in the harmonic approximation); MuFinder
preserves the signed value rather than clamping it to zero and records
provenance notes whenever harmonic ZPE exceeds the classical barrier or phonon
scopes differ.

Before a band has run, MuFinder shows the hop (and any linked saddle marker) in
the matching undistorted pristine supercell, so the start and end muon positions
are not mixed with host distortions from two separately relaxed defect cells.

Before you start
----------------

Energy Barriers needs:

- **Two completed relaxed equilibrium stopping sites** of the same host and
  charge state. Run the structural relaxations under
  ``Muon Sites > Relaxations`` first (:doc:`/user_guide/site_generation`), and
  optionally cluster and pin them in
  :doc:`/user_guide/structural_relaxation_analysis`. The ``Initial`` and
  ``Final`` endpoint pickers open the shared Site catalogue in single-select
  equilibrium mode (transition states cannot be chosen as endpoints). To
  generate same-site hops, choose the same site for both endpoints.
- **Project defaults, ideally.** The NEB rows start from the project's
  convergence defaults (:doc:`/user_guide/convergence_testing`) and are then
  overridden by the settings of the reactant endpoint's relaxation (see
  `Configuration UI`_).
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalog (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

1. **Choose the endpoints.** In the shared header above the tabs, click
   ``Change…`` beside ``Initial`` and ``Final`` to pick equilibrium stopping
   sites from the Site catalogue.
2. **Cap the path length (optional).** Set ``Max length`` to limit the hop
   length for this generation pass, in Å. Leave it blank, shown as ``Auto``, to
   use MuFinder's automatic cutoff.
3. **Generate the paths.** Click ``Generate paths`` to enumerate
   symmetry-distinct muon paths for that ordered pair only, including
   symmetry-equivalent hops of the same relaxed site when the same endpoint is
   selected twice. Each path becomes a row of the ``Paths`` table on
   ``Paths & barriers`` and a hop option on ``Transition states``.
4. **Explore and validate transition states (optional, ``Transition states`` tab).**
   Select a generated hop, inspect its 0D/1D/2D symmetry loci and geometric
   corridor candidates in 3D alongside live host-clearance and optional UEP
   profiles, slide free coordinates or snap to maximum clearance / UEP saddle,
   and click ``Save as transition state``. In ``Saved transition states`` below,
   hand a saved transition state directly to ``Stage relaxation…``
   (``Muon Sites > Relaxations``), ``Run muon Hessian…``
   (``Quantum Corrections`` in Muon-only mode), ``Open modes`` (for a completed
   Hessian), ``Nudge off ridge…`` (to step off a higher-order saddle along a
   transverse imaginary mode), ``Mark as stopping site`` (if a relaxed candidate
   turns out to be a local minimum), or ``Site catalogue…``.
5. **Link a saddle or seed NEB (optional, ``Paths & barriers`` tab).** Select
   one or more rows in ``Paths`` and click ``Choose saddle / seed…`` to link a
   saved transition state (relaxed or unrelaxed, of matching charge state) or
   reset to ``Auto (IDPP)``. A single transition state can be linked to several
   hops. Once a linked transition state has a comparable completed relaxation,
   the path's status reads ``linked saddle`` and its ``Forward``,
   ``Fwd + ΔZPE`` and ``Reverse`` columns populate immediately without running
   NEB.
6. **Look at a hop (optional).** Select a row on ``Paths & barriers``:
   ``Selected path`` below the table shows the hop in the pristine supercell
   (with a diamond marker for any linked saddle and the acute angle between a
   completed Hessian's imaginary mode and the hop tangent).
7. **Remove paths you do not need.** Use a row's ``✕`` button,
   ``Remove selected``, the row menu's ``Remove`` entry, or the ``Delete`` /
   ``Backspace`` shortcuts on ``Paths & barriers``. Removing a path removes its
   NEB job from the project, and the confirmation says when a job is still
   queued or running and will be cancelled; such a job stays on the Job
   Dashboard until its cancellation is confirmed (see :ref:`removed-row-jobs`).
   When the job's folder holds files, the removal also asks what to do with
   them, path by path in table order: ``Delete files`` deletes them,
   ``Move files`` moves them into a ``removed_from_workflow`` folder, and
   ``Cancel`` (the default, which Enter and Escape choose) keeps the path. When
   several paths go, each question says which of them it is about
   (``1 of 3 being removed``); when more than one folder may be asked about it
   adds ``Delete all`` and ``Move all``, which answer for that folder and every
   one still to be asked about. Every question is answered before anything
   changes: only then are jobs cancelled, files deleted or moved and paths
   removed, and ``Cancel`` at any question leaves the table as it was,
   selection included, running jobs still running. A queued or running job's
   folder is checked before the job is cancelled: a folder MuFinder has no
   permission to delete or move keeps its path, with a warning that says why,
   and its job keeps running; the other paths still go. If the files still
   cannot be deleted or moved once the job is cancelled (a file another program
   holds open), the path stays with a warning and shows its job cancelled.
   After a removal the table has the keyboard focus, on the path that took the
   place of the first path removed.
8. **Configure the NEB jobs.** Click a row's ``Configure…`` button, or select
   several paths and click ``Configure…`` below the table (see
   `Configuration UI`_).
9. **Run them.** Click ``Run all locally`` or ``Run all on cluster``; the
   buttons read ``Run selected …`` when rows are selected. MuFinder builds and
   submits the NEB jobs (see :doc:`/getting_started/running_jobs`), snapshotting
   each job's seeding mode and linked saddle identity into job and result
   provenance so later live edits never relabel a completed band.
10. **Read results and promote peaks.** When an NEB job completes, its barriers
    fill its row and selecting the row shows its band (see
    `Outputs and interpretation`_). For a completed NEB band with a strict
    interior peak, ``Save peak as transition state`` promotes the peak image to
    a transition-state record in the Site catalogue while preserving its
    distorted supercell structure for follow-up relaxation or Hessian checks.

.. figure:: ../_generated/screenshots/gdru2si2_energy_barrier_paths.webp
   :alt: The Energy Barriers Paths & barriers tab with GdRu2Si2 site 1 and site 2
         as endpoints. The Paths table lists two site 1 to site 1 hops, along c
         and along [1 -1 0], ready, and the site 1 to site 2 hop, completed with
         4 farms and Forward 495 meV and Reverse 213 meV. The hop along c is
         selected, and the pristine supercell below shows its arrow.

   The paths of the GdRu₂Si₂ worked example (:doc:`/user_guide/examples/gdru2si2`),
   on ``Paths & barriers`` with one hop that has not run selected.

The Energy Barriers page
------------------------

The page combines a shared header above two tabs:

Shared header
  ``Initial`` and ``Final`` equilibrium stopping-site pickers (each with
  ``Change…`` opening the Site catalogue in single-select equilibrium mode),
  ``Max length``, ``Generate paths``, and the symmetry note. Site names come
  directly from the project's ``StoppingSite`` records (including pinned
  summary labels such as ``8g · site 1`` and custom names), with relative
  energy in meV when comparable. A site relaxed in both charge states appears
  once per charge state, and paths in each charge state stay separate.
  Generated paths stay in ``Paths`` when the endpoint pickers change.

``Transition states`` tab
  Hosts ``Symmetry and saddle explorer`` (hop selector, ranked candidate loci,
  3D corridor viewer with symmetry planes/axes/points and optional UEP
  isosurface, live clearance and UEP profile plot, dimension-adaptive locus
  sliders and fractional edits, ``Snap to max clearance``, ``Snap to UEP saddle``
  and ``Save as transition state``) above ``Saved transition states`` (showing
  locus, relaxation status, comparable ``ΔE``, pre-constraint ``|F_μ|``,
  Hessian verdict, ``ZPE``, and the hand-off actions).

``Paths & barriers`` tab
  Holds the ``Paths`` table (showing up to five rows when the window has room,
  always holding at least three without scrolling) above ``Selected path``
  (showing the selected hop or finished NEB band, or ``No path selected`` when
  nothing is selected).

Path generation and assumptions
-------------------------------

MuFinder uses the pristine host symmetry and the two relaxed endpoint
structures to enumerate distinct muon paths. The current implementation:

- requires the two endpoint structures to share the same simulation cell;
- requires the same atom count and species ordering in both endpoints;
- requires exactly one muon in each endpoint structure;
- constructs a pristine supercell matching the relaxed endpoint cell;
- enumerates symmetry-equivalent muon start and end positions in that supercell;
- measures each candidate hop from a start position to the nearest periodic
  image of an end position, which is the shortest hop in hexagonal and other
  skewed cells too (the NEB intermediate image and the endpoint alignment use
  the same nearest image);
- optionally filters candidates by a user-specified maximum path length;
- discards zero-length self-maps before returning any same-site or cross-site
  path candidates;
- groups the candidate hops by full symmetry operations and keeps one hop per
  group.

Two hops are equivalent only when one symmetry operation maps the start of one
onto the start of the other and its end onto the other's end. When both
endpoints are the same relaxed site, a hop and its reverse are also
equivalent. Equal length alone is not enough: from the 4c site of CoF₂ two
families of 3.32 Å hops pass the nearest fluorine at very different
distances, and they are generated as two paths. Every hop in a group has the
same length.

The symmetry respects the host's collinear magnetic order. When the host
carries per-atom spins (``atomic_spins``) and no non-collinear moments, the
operations used are the crystal operations in the endpoint supercell that keep
the spin pattern or flip every spin together. A collinear spin-polarised
calculation without spin-orbit coupling gives the same energy for a pattern and
its global flip, so such an operation relates hops with the same barrier. Two
spins count as equal when they differ by at most 5 % of the largest spin, so
spins read from calculated populations (2.97 and −2.96) still form one
pattern. The
same operations give the symmetry-equivalent muon positions and align the
endpoints onto the chosen path when the NEB inputs are built. For a
two-sublattice antiferromagnet such as CoF₂ every crystal operation keeps or
flips the pattern, so the paths are those of the crystal. Where some operations
map the spins onto neither pattern (a ferrimagnet with unequal moments, or a
stripe order), hops that the crystal relates can be distinct, and positions
that the crystal relates but the magnetic order does not are not endpoints of
this relaxed site: relax such a site separately and choose it as the other
endpoint. Building the NEB inputs for a stored path whose endpoint is related to
the relaxed site only by such an operation stops with a message saying so.
Without spins, or with non-collinear moments, paths use the crystal
symmetry.

Below ``Generate paths`` the page states which symmetry the paths from the
selected initial endpoint use: "Paths use the crystal symmetry." or "Paths
use the magnetic order's symmetry, which is lower than the crystal symmetry."

Generating a pair again replaces its rows, with two exceptions that keep NEB
jobs and settings with the hop they were made for. A generated path
symmetry-equivalent to a stored one keeps that row's number and key; a stored
path no longer generated (for example after a shorter ``Max length``, or
after the grouping changed) stays when it has an NEB job or saved settings.
Newly distinct paths take the next path numbers after those kept.

If no valid symmetry-distinct path can be constructed, the workflow does not
generate a row.

The ``Paths`` table has these columns:

- ``Hop``, the two sites named from their ``StoppingSite`` records
  (``8g · site 1 → 16m · site 2``), with the charge state when the page holds
  more than one. Rows that would share a name also give the hop's direction in
  the host's axes when it tells them apart (``along c``, ``along [1 -1 0]``,
  with the components scaled to a largest value of 1 when they are no simple
  ratio);
- ``Length``, the straight-line unwrapped hop distance in Å;
- ``Saddle / seed``, the linked transition state (or snapshotted seed for a
  completed NEB band), or ``Auto (IDPP)``;
- ``Farms``, the configured task-farm count (``Off`` when farming is disabled);
- ``Status``, the NEB job's status in the colours of every workflow table,
  ``linked saddle`` when direct barriers come from a linked relaxed transition
  state without an NEB job, or ``stale`` when an endpoint or linked saddle was
  reclassified;
- ``Forward``, ``Fwd + ΔZPE`` and ``Reverse``, see `Outputs and interpretation`_.
  They read ``–`` until a comparable linked relaxed saddle or finished NEB band
  is available; ``*`` on ``Fwd + ΔZPE`` marks provenance caveats (such as mixed
  ``Full cell`` and ``Muon only`` phonon scopes or harmonic ZPE exceeding the
  classical barrier), explained in the row tooltip and ``Selected path``;
- ``Parameters``, per-row ``Configure…`` (or ``Configured…`` / inspect);
- ``✕``, per-row path removal.

Right-clicking selected rows offers the shared row actions (``Run local``,
``Run on cluster``, ``Cancel``, ``Inspect failure``, ``Configure…``,
``Remove``), ``Choose saddle / seed…``, ``Save peak as transition state``,
``Open containing folder`` and ``Export inputs/outputs…`` for a row with a job;
the tooltip of a row summarizes its direct/NEB barriers, ``Reverse + ΔZPE``,
endpoint ``ΔE``, provenance caveats, and any ``.ts`` trajectory path.

Generated path rows remain in the table after the endpoint pickers change, so
hops generated earlier stay available for inspection and submission while the
user prepares another pair. Stale endpoints (reclassified to a transition state)
or stale linked saddles (reclassified to an equilibrium stopping site) are
flagged on the row and blocked from NEB submission until resolved.

A hop before its band
---------------------

Selecting a row that has no finished band shows, under ``Selected path``, the hop's
endpoints, length and charge state, and the undistorted pristine supercell that
matches the relaxed endpoint cell. Markers show the initial and final muon positions
and an arrow joins them, from the start to the nearest periodic image of the end, so
the migration direction is clear without relaxed host distortions. When a
transition state is linked, a diamond marker shows its symmetry-mapped position
near the hop midpoint, and the heading reports the acute angle (in degrees)
between a completed Hessian's leading imaginary mode and the hop tangent. Atoms
can hide the arrow; ``Along:`` and dragging turn the view.

What MuFinder writes
--------------------

Each NEB job runs in its own folder under the project's
``files/energy_barriers_neb`` folder. For NEB jobs, MuFinder prepares aligned
reactant and product structures for the selected path and writes CASTEP inputs
with ``TASK : TRANSITIONSTATESEARCH`` and ``TSSEARCH_METHOD : NEB`` locked by
the workflow. CASTEP additionally requires an intermediate image
(``POSITIONS_FRAC_INTERMEDIATE``) between the two endpoints: when the path links
a transition state, MuFinder carries the relaxed transition-state supercell
(or unrelaxed transition-state seed) onto the hop's nearest symmetry image;
otherwise it synthesises the intermediate image by IDPP interpolation (falling
back to a minimum-image linear midpoint). Submission snapshots ``seeding_mode``,
``seeded_saddle_site_id`` and ``seeded_saddle_run_id`` into job and result
provenance so later live edits to the path's saddle link never relabel a
completed band.

Configuration UI
----------------

The first line of the configuration dialog names the paths it is for as the
table does, each in single quotes and with its length as the ``Length`` column
gives it (``Included paths: '8g · site 1 → 16m · site 2' · 1.719 Å``). When the
page holds both charge states the name carries the charge state too
(``Included paths: '4c · site 1 → 4c · site 1 · positive muon' · 1.59 Å``), and
hops the page tells apart by their direction name it. For more than three paths the line names the
first three and counts the rest; its tooltip names them all.
Its rows start with the settings
shared by every workflow, then the three a band usually needs:

- the precision and cutoff controls, the electronic energy tolerance and the
  Monkhorst-Pack grid;
- ``Images`` (``TSSEARCH_MAX_PATH_POINTS``, default 11). It counts the
  intermediate images only, so the finished band holds two more: the reactant
  and the product. An even value is rounded up to the next odd number, because
  climbing image is locked on and CASTEP would otherwise add the image itself;
- ``Force tolerance (eV/Å)`` (``TSSEARCH_FORCE_TOL``), with CASTEP's own
  0.05 eV/Å default pre-filled;
- ``Farms``, the CASTEP task-farm count (see `Task farming`_).

The exchange-correlation functional and the spin treatment follow, and then the
rows the workflow locks: ``TS Search Method`` (``NEB``) and ``Climbing image``
(``TRUE``), with ``TASK`` above the table.

The other NEB controls are behind the searchable ``Add parameter`` flow, as is
the rest of the CASTEP surface: ``Spring constant (eV/Å²)``, ``Tangent``,
``NEB method``, ``Max iterations`` and ``Normed``. CASTEP uses its own default
for any of them that is not added, and a value set on a path stays in that
path's dialog as an added row.

.. figure:: ../_generated/screenshots/gdru2si2_neb_configuration.webp
   :alt: The Configure NEB parameters dialog for the GdRu2Si2 site 1 to site 2
         path: 1000 eV, a 3 x 3 x 3 grid, 41 images, a force tolerance of
         0.08 eV/A, 4 task farms, PBE, spin polarised, and the locked TS search
         method and climbing image.

   The NEB settings of the GdRu₂Si₂ band. The 40 images entered are rounded up
   to 41, the count CASTEP runs with climbing image on.

Default values are layered. The project's convergence defaults
(``CUT_OFF_ENERGY`` and ``KPOINT_MP_GRID``) apply first; when the selected
path uses a supercell-sized relaxed endpoint, MuFinder remaps the inherited
k-point grid to preserve equivalent reciprocal-space sampling density relative
to the project's recommended reference lattice. The settings of the reactant
endpoint's relaxation then override them where its output ``.cell`` and
``.param`` are available: its k-point grid, cut-off energy, exchange-correlation
functional, and spin treatment (read from the source files as for
:doc:`/user_guide/quantum_corrections`), so the band is computed on the same numerical
footing as the structures it connects. A spin-polarised band writes the
reactant relaxation's per-atom ``SPIN=`` values on every image. Row-level configuration remains
authoritative, so a specific path can still override any of these without
affecting the rest of the project.

Task farming
------------

A NEB band is embarrassingly parallel across its images: each image's SCF is
independent within a sweep. CASTEP exposes this as *task farming*, enabled with
the ``NUM_FARMS`` parameter, which splits the MPI ranks into that many
independent farms and gives each a contiguous block of images. A sweep then
costs ``ceil(images / farms)`` SCFs instead of ``images``.

Task farming is configured **per path**, in the ``Farms`` control of the
NEB configuration dialog, and defaults to 1 (disabled). It is a per-path
setting rather than a submission-time one because ``NUM_FARMS`` is written into
the job's ``.param`` when the job directory is generated, before any runtime is
chosen. Only NEB supports it: CASTEP resets ``NUM_FARMS`` to 1 for any other
``TSSEARCH_METHOD``. The control goes up to 999, the most CASTEP accepts; a
project saved with a count above 999 reads it as 999.

Two rules govern the choice, and they differ in severity:

- **Farms must not exceed MPI ranks.** CASTEP stops immediately when they do.
  MuFinder therefore refuses to submit such a job, in both the local and cluster
  submission dialogs.
- **Ranks should divide evenly by farms.** Each farm receives
  ``floor(ranks / farms)`` ranks, and the remainder is assigned to no farm and
  idles for the whole run. MuFinder warns but allows this.

The relationship to the image count is an efficiency question only. Because
climbing-image NEB requires an odd ``TSSEARCH_MAX_PATH_POINTS``, a perfectly
balanced split needs an odd farm count that divides it. At MuFinder's default of
11 images, 2, 3, 4 or 6 farms all reach 92% balance (11 of the 12 farm-image
slots per sweep are busy), while 5 farms wastes over a quarter of the
allocation. The
configuration dialog shows the resulting split and balance live, so a poor
pairing is visible before submission. Up to eight farms it lists each farm's
images (``3/3/3/2 per farm``); with more farms, or more than 999 images on a farm,
it counts the farms by load (``11 farms with 1 image, 988 with none``), so the
hint wraps within the dialog at any farm count. The image count itself is left entirely to
the user — it is a physical resolution choice, not a scheduling one.

.. figure:: ../_generated/screenshots/gdru2si2_neb_task_farms.webp
   :alt: The Farms row of the NEB dialog set to 4, reading 41 images over
         4 farms, 11/10/10/10 per farm, 93% balance, and that the job needs at
         least 4 MPI ranks, ideally a multiple of 4.

   The farm split of the GdRu₂Si₂ band: 41 images over 4 farms.

The farm count can only be changed while a path has no NEB job yet, or while
its job has not been submitted (the row reads ``ready``) — the same rule that governs every
other NEB parameter. This matters more for farming than for the rest: the
configured count also tells MuFinder which output filenames to read, so it must
not drift away from the ``NUM_FARMS`` already written into a submitted job's
``.param``. To change it after a job has run, delete the job and rebuild it.

Outputs and interpretation
--------------------------

.. figure:: ../_generated/screenshots/gdru2si2_neb_analysis.webp
   :alt: The Energy Barriers Paths & barriers tab with the completed GdRu2Si2
         site 1 to site 2 path selected: Forward 495 meV and Reverse 213 meV in
         the table, and below it the reaction profile against distance along the
         band, and the transition-state image 23 of 42 in the viewer.

   The real CASTEP band from GdRu₂Si₂ site 1 to site 2 (Huddart *et al.*
   2025), with its transition state in the viewer.

MuFinder keeps the generated CASTEP files of completed NEB jobs and the parsed
transition-state path data needed for later review. A path row with a completed
NEB band or a comparable linked relaxed transition state gives, in whole meV:

- ``Forward``, the saddle or peak energy minus the initial site energy;
- ``Fwd + ΔZPE``, the zero-point-corrected forward barrier
  :math:`\Delta E_{\mathrm{cl}} + \mathrm{ZPE}_{\mathrm{TS}} - \mathrm{ZPE}_{\mathrm{IS}}`
  when comparable phonon results confirm the current geometries (with ``*``
  marking provenance caveats, and signed negative values preserved);
- ``Reverse``, the saddle or peak energy minus the final site energy.

``Reverse + ΔZPE``, endpoint ``ΔE``, and full comparability/scope notes appear
in the row tooltip and in ``Selected path``. When both a linked relaxed
transition state and a completed NEB band exist for the same path, the table
reports the completed NEB band while preserving direct-saddle details in the
tooltip. A finished band whose path has gone, or whose endpoints are no longer
eligible, keeps a row of its own, named by its sites or its job.

For a completed NEB band with a strict interior energy maximum, ``Save peak as
transition state`` promotes the peak image into the Site catalogue as a
transition-state record, storing the full distorted supercell geometry of that
image so follow-up relaxation or Muon-only Hessian calculations start from the
relaxed host distortion around the saddle rather than an undistorted host.

Selecting a finished row shows its band under ``Selected path``, headed by the hop,
its length and the number of images. On the left is the reaction profile: ``E − E₀``
in meV against the distance along the band in Å. Energies are relative to the initial
image, so the axis stays readable despite the large absolute CASTEP energies. A
diamond marks the transition state, the highest image, with a dashed guide up from the
initial energy and the forward barrier above it, which is the row's ``Forward``.
A band that never rises above its initial image has no such mark.

The distance along the band is cumulative. Each step between consecutive images is the
Euclidean norm, over all atoms together, of their minimum-image displacements, so it
includes the relaxation of the host around the muon. This is the length CASTEP
normalises its reaction coordinate by: the distance divided by the band's total is that
coordinate. It is longer than the hop's straight-line ``Length`` and than the path of
the muon alone. In the GdRu₂Si₂ band below the band is 2.02 Å long, the muon travels
1.88 Å along it and the hop is 1.72 Å.

The plot is the primary scrub surface: click or drag to select the nearest image,
click the plot and use the Left/Right arrow keys to step, or use the
``◀ Image n / N ▶`` stepper under the plot. A larger circle marks the selected image. The
readout beside the heading gives its distance along the band and energy. The button in
the plot's corner opens it in its own window with zoom, pan and save tools. The
structure viewer follows the selected image and preserves the current camera
orientation and zoom while scrubbing along the band; the view only resets when
another path is selected. CASTEP writes the ``.ts`` file in atomic units (Hartree,
Bohr and Hartree/Bohr); the parser converts every image to eV, Å and eV/Å on read,
so the viewer shows each image's cell and atoms at the same scale as every other
structure in the project.

``Pop out viewer`` moves the structure viewer into its own resizable window while it
stays linked to the page, which is useful for larger supercells on small screens.
The window floats above the main window and, for a band, carries its own image
stepper, so the band can be scrubbed either from the page or from the popped-out viewer without hiding
it. Closing the window (or clicking ``Restore viewer``) docks it back.

Because the workflow is anchored to a user-selected ordered endpoint pair, the
reported barrier is a barrier for that specific hop definition. It should not be
read as a complete diffusion network unless the relevant competing paths have
also been generated and compared.

The Energy Barriers stage counts as complete in the workflow navigator and on
the project home once the project holds at least one NEB result. Until then its
summary counts the stage's jobs, or reads ``No barrier calculations yet``.

Each completed NEB job adds an ``Energy barrier calculated`` entry to the
:doc:`/user_guide/journal`.

Exporting the profile
---------------------

``Export profile…``, beside ``Pop out viewer`` in the heading of ``Selected path``,
saves the reaction profile of the band shown as whitespace-separated ``.dat`` text or
as ``.csv``. It is available only while a finished band is shown. The suggested file
name comes from the hop (``8g_site_1_16m_site_2_profile.dat``). The file has one row
per image, with these columns:

``image``
  The image number along the band, 1 for the initial endpoint, as the stepper counts.
``distance_A``
  The distance along the band, in Å.
``E_minus_E0_meV``
  ``E − E₀``, in meV, the value the profile plots.
``E_eV``
  The image's total energy from CASTEP, in eV.

The numbers are the plotted ones, written so that they read back as the same values.
Every header line starts with ``#``, so ``numpy.loadtxt`` reads the numbers alone (with
``delimiter=","`` for ``.csv``). The header gives the project's name, the NEB job, the
time written, the hop as the page names it, that ``E₀`` is the energy of image 1, and
each column's unit. The names are the ones in use when you export, so a renamed
job or stopping site is written as the page shows it then::

    # MuFinder NEB reaction profile export
    # Project: GdRu2Si2
    # Source jobs: barrier_Manual_Site_1_to_Manual_Site_2_path1_neb (id 899e5fd1-…)
    # Exported: 2026-11-23T07:02:14+00:00
    # Path: 8g · site 1 → 16m · site 2
    # E_minus_E0_meV is each image's energy minus that of image 1, the initial endpoint, as the reaction profile plots it.
    # Columns: image distance_A E_minus_E0_meV E_eV
    # Units: - Å meV eV
    1 0 0 -69185.30055728927
    2 0.056940174106823664 -0.8163415768649429 -69185.30137363085

An image whose energy CASTEP did not give as a number is a gap in the plot and
``nan`` in the file. When that image is image 1, ``E₀`` itself is missing: the plot
is empty and every ``E_minus_E0_meV`` is ``nan``, while ``E_eV`` keeps the other
images' energies. A band whose file cannot be read shows no profile, so there is
nothing to export.

Current scope and limitations
-----------------------------

- Path generation is explicit and pair-scoped; MuFinder does not automatically
  generate path networks for all relaxed sites.
- Only endpoints with matching charge state are accepted in the page workflow.
- A hop before its band is drawn in the pristine supercell geometry, not the
  distorted relaxed endpoint structures.
- The workflow supports symmetry-guided saddle discovery, direct saddle
  barriers, and NEB generation and inspection on its page, but it is not a
  general-purpose reaction-network editor.

References
----------

- T. U. Ito, A. Koda, K. Shimomura, W. Higemoto, T. Matsuzaki, Y. Kobayashi,
  and H. Kageyama, Quantum delocalization of muons in crystalline solids,
  Phys. Rev. B **108**, 224301 (2023),
  https://doi.org/10.1103/PhysRevB.108.224301.
