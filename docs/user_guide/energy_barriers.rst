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
them. From there, MuFinder supports two complementary routes for each hop, one
page built around the hop:

1. **The direct saddle route.** For
   high-symmetry hops, crystal (or collinear magnetic) symmetry often fixes a
   0D point, 1D line, or 2D plane that a symmetric route between the two sites
   must cross, a natural place to look for the saddle (it does not have to be
   there: see `Transition-state candidates`_). Exploring those loci in 3D,
   relaxing a saved transition state under symmetry or muon-fixed constraints,
   and checking its Muon-only Hessian in :doc:`/user_guide/quantum_corrections`
   counts its unstable modes with the host fixed (a saddle has one, though
   the count does not show which sites it joins) and provides direct
   classical and zero-point-corrected barriers without needing a full NEB
   band.
2. **The NEB route.** For curved or
   low-symmetry pathways, or to confirm a transition-state geometry, MuFinder
   builds a climbing-image NEB calculation seeded either from a linked
   transition state or from IDPP interpolation.

Both routes report classical barriers and, when comparable phonon results are
available, effective zero-point-corrected barriers following Ito *et al.*
(*Phys. Rev. B* **108**, 224301 (2023)):

.. math::

   \Delta E_{\mathrm{eff}} = \Delta E_{\mathrm{cl}} + \mathrm{ZPE}_{\mathrm{TS}} - \mathrm{ZPE}_{\mathrm{IS}}

where :math:`\mathrm{ZPE}_{\mathrm{TS}}` sums only the real (positive-frequency)
modes at the saddle. Because the muon's zero-point energy often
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
  under ``Setup``, and load a keyword catalogue (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

1. **Add hops.** Click ``Add hops…`` below the ``Hops`` table. In the ``Add hops`` dialog, click ``Change…`` beside
   ``Initial`` and ``Final`` to pick equilibrium stopping sites from the Site
   catalogue. Each pick is kept as soon as it is made, so it is still there
   when the dialog is opened again, even after ``Cancel``. Set ``Max length``
   to limit the hop length, in Å, or leave it blank, shown as ``Auto``, to use
   MuFinder's automatic cutoff. Click ``Add hops`` to enumerate the
   symmetry-distinct hops for that ordered pair only, including
   symmetry-equivalent hops of the same relaxed site when the same endpoint is
   selected twice. The dialog closes once hops are added, and stays open, with
   the reason, when none could be.
2. **Pick a hop.** Each hop is a row of the ``Hops`` table. The selected row is
   the current hop: the viewer frames it and the step card beside the viewer
   shows what each route has done for it (see `The Energy Barriers page`_).
3. **Find a transition state (optional).** Click ``Choose…`` on the card's
   ``Candidate`` line. The ``Choose transition state`` window opens beside the
   page with the hop selected: inspect its 0D/1D/2D symmetry loci and
   geometric corridor candidates in 3D, each labelled with what the pristine
   host's symmetry says about it (see `How candidates are judged`_), alongside live host-clearance and
   optional UEP profiles, slide free coordinates or snap to maximum clearance /
   UEP saddle, and click ``Save transition state``. Saving does not link it: in
   ``Saved transition states``, select it and click ``Link to this hop``. A
   catalogued stopping site at a candidate may really be a saddle:
   ``Reclassify site as transition state…`` makes it a transition state, which
   is then linked the same way (see `Reclassifying a catalogued site`_).
4. **Validate it (optional).** The card's ``Relaxation``, ``Saddle Hessian`` and
   ``Result`` lines take the linked transition state on:
   the ``Relaxation`` line stages, configures, runs, cancels and inspects its
   relaxation (see `The Energy Barriers page`_), ``Run missing Hessians…``
   runs a Muon-only Hessian in ``Quantum Corrections`` for the saddle and each
   endpoint that has none yet, each Hessian line runs, cancels and inspects its
   own Hessian, ``Open modes`` opens a completed one, ``Nudge off ridge…``
   steps off a ridge (a Hessian with 2 or more unstable modes) along a
   transverse imaginary mode and links
   the new transition state to the hop, and ``Mark as stopping site`` takes a
   relaxed candidate that turns out to be a local minimum. ``Stage relaxation`` takes its
   calculation settings from the hop's initial endpoint, so the relaxed saddle
   compares with that hop, while the endpoint's folder still holds its own
   inputs (otherwise the row takes the project's defaults, and the card says
   so). Each saved transition state in the
   ``Choose transition state`` window has ``Stage relaxation`` (which stages
   without leaving the window, and is greyed out once ``Muon Sites >
   Relaxations`` has the row or the transition state is relaxed), ``Run muon Hessian…``, ``Open modes``,
   ``Nudge off ridge…`` and ``Mark as stopping site``; configuring, running,
   cancelling and inspecting the relaxation are on the card. Once the
   linked transition state has a comparable completed relaxation, the hop's
   ``Forward``, ``Fwd + ΔZPE`` and ``Reverse`` fill in and ``Method`` reads
   ``direct``, without running NEB.
5. **Seed the NEB (optional).** ``Choose saddle / seed…`` on the card's ``Seed``
   line, or on the row menu for several hops at once, links a saved transition
   state (relaxed or unrelaxed, of matching charge state) or resets to
   ``Auto (IDPP)``. A single transition state can be linked to several hops.
   While a hop's NEB job is queued or running, its transition state and seed
   stay as they are: ``Unlink`` and the seed actions are disabled, and
   ``Link to this hop`` says to wait for the job. That transition state can
   be neither marked as a stopping site nor removed, from the card or the
   ``Choose transition state`` window, until the job ends. The window's
   ``Nudge off ridge…`` stays, as it saves a new transition state and leaves
   the link alone; the card's, which links the new one to the hop, waits for
   the job like ``Unlink``. The row keeps the job's status and ``Cancel`` while the job is
   queued or running, even if the link goes stale meanwhile (the reason shows
   in the row's tooltip). Once the job ends, a row whose job left no band
   reads ``stale saddle``, and a finished band reads ``completed`` and keeps
   its result.
6. **Remove hops you do not need.** Use a row's ``x`` button,
   ``Remove selected``, the row menu's ``Remove`` entry, or the ``Delete`` /
   ``Backspace`` shortcuts in the table. Removing a hop removes its
   NEB job from the project, and the confirmation says when a job is still
   queued or running and will be cancelled; such a job stays on the Job
   Dashboard until its cancellation is confirmed (see :ref:`removed-row-jobs`).
   When the job's folder holds files, the removal also asks what to do with
   them, hop by hop in table order: ``Delete files`` deletes them,
   ``Move files`` moves them into a ``removed_from_workflow`` folder, and
   ``Cancel`` (the default, which Enter and Escape choose) keeps the hop. When
   several hops go, each question says which of them it is about
   (``1 of 3 being removed``); when more than one folder may be asked about it
   adds ``Delete all`` and ``Move all``, which answer for that folder and every
   one still to be asked about. Every question is answered before anything
   changes: only then are jobs cancelled, files deleted or moved and hops
   removed, and ``Cancel`` at any question leaves the table as it was,
   selection included, running jobs still running. A queued or running job's
   folder is checked before the job is cancelled: a folder MuFinder has no
   permission to delete or move keeps its hop, with a warning that says why,
   and its job keeps running; the other hops still go. If the files still
   cannot be deleted or moved once the job is cancelled (a file another program
   holds open), the hop stays with a warning and shows its job cancelled.
   After a removal the table has the keyboard focus, on the hop that took the
   place of the first hop removed.
7. **Configure the NEB jobs.** Click a row's ``Configure…`` button or the
   card's, or select several hops and click ``Configure…`` below the table
   (see `Configuration UI`_ and :doc:`/user_guide/parameter_dialog`).
8. **Run them.** Click ``Run all locally`` or ``Run all on cluster``; the
   buttons read ``Run selected …`` when rows are selected. The card's ``Band``
   line runs the current hop alone. MuFinder builds and submits the NEB jobs
   (see :doc:`/getting_started/running_jobs`), snapshotting each job's seeding
   mode and linked saddle identity into job and result provenance so later
   live edits never relabel a completed band.
9. **Read results and promote peaks.** When an NEB job completes, its barriers
   fill its row, ``Method`` reads ``NEB``, and selecting the row shows its band
   (see `Outputs and interpretation`_). For a completed NEB band with a strict
   interior peak, ``Save peak as transition state`` promotes the peak image to
   a transition-state record in the Site catalogue while preserving its
   distorted supercell structure for follow-up relaxation or Hessian checks.
   The climbing image of a converged band is saved as a converged NEB peak,
   which needs no relaxation of its own before a Muon-only Hessian (see
   `Reading a Hessian verdict`_).

.. figure:: ../_generated/screenshots/gdru2si2_energy_barrier_paths.webp
   :alt: The Energy Barriers page for GdRu2Si2. The Hops table lists two site 1
         to site 1 hops, along c and along [1 -1 0], ready, and the site 1 to
         site 2 hop, completed, with Forward +495 meV, Reverse +213 meV and
         Method NEB. The hop along [1 -1 0] is selected: the viewer below shows
         its arrow over the atoms within 4 A of it, the rest of the pristine
         supercell ghosted, and the step card beside it shows its direct saddle
         route and NEB route.

   The hops of the GdRu₂Si₂ worked example (:doc:`/user_guide/examples/gdru2si2`),
   with one hop that has not run selected.

The Energy Barriers page
------------------------

The page has no tabs. Under its title, the ``Hops`` table runs across the top,
with the structure viewer below it on the left and the step card for the
current hop on the right. Drag the divider between the viewer and the card to
widen either; the card's width is remembered, and the viewer keeps at least
560 px of width however wide the card is dragged, wherever the page has room
for both. The card's heading stays in place while its steps scroll when they do
not fit.

The ``Hops`` table
  One row per hop, sorted by its sites as the ``Hop`` column names them,
  then by length, with a finished band whose hop is no
  longer generated listed after them (see `Path generation and assumptions`_
  for the columns). ``Add hops…``, ``Configure…`` and ``Remove selected`` sit
  below it, with ``Run all locally`` and ``Run all on cluster`` at the right
  of the same row. This page has no ``Run jobs`` box: one under the table
  would take height from the viewer whenever the Job Dashboard lists jobs.

The viewer
  Shows the current hop: before its band, the pristine supercell framed on the
  hop (see `A hop before its band`_); with a finished band, the selected image
  of the band, with the ``◀ Image n / N ▶`` stepper at the end of the viewer's
  controls, beside ``Pop out`` where the row has room and on a row of its
  own otherwise. Either way the camera looks across the hop, with the hop
  running left to right across the middle of the view with its own length,
  and never less than 1.5 Å, of host on each side, so a hop of 1.5 Å or more spans
  a third of the view and the nearest atoms show. The
  view widens only to keep the saddle and the band's track inside it. The hop's
  markers are drawn over the atoms so no atom hides them. The ``?`` at the end of the
  viewer's controls lists the mouse actions. With no hops
  the viewer is blank and only the card speaks.

  ``View hop`` looks across the hop again, as when it was first shown, after the view
  was turned, moved, zoomed or reset; ``Reset view`` frames the whole cell. The
  band's image and ``Clip`` stay as they are.

  ``Clip`` (Clip to hop), ticked when the page opens, shows at full strength only the
  atoms within 4 Å of the hop: of the straight hop, of the hop through its linked
  saddle, or of the band's muon track. Periodic images count, so an atom of the
  next cell near a hop that crosses the cell's boundary is drawn there, outside
  the cell outline. The rest of the supercell is ghosted: drawn faint, with no
  bonds or spin arrows, and not selectable. Bonds and spin arrows show for the
  kept atoms only. A band keeps every atom that comes within 4 Å of the track in
  any of its images, so no atom appears or vanishes as you step it, and the host
  atoms still move; each atom of a band is drawn on the side of the cell
  boundary where the band starts it. A hop with no atom within 4 Å shows every
  atom ghosted. Clipping leaves the camera and its zoom where they are. The choice holds
  until MuFinder closes, in the popped-out viewer too; with no hop shown the box
  is unavailable.

  ``Show copies``, after ``Pop out`` (on a line of its own where the row has no
  room), is off when the page opens. Ticked, it also draws the hop's symmetry
  copies as thin, faint arrows under the hop's own. A copy is the hop, start to
  end in that order, moved by one of the operations that group the hops (see
  `Which symmetry is used`_), so a hop run the other way is a copy only when an
  operation reverses it. Only copies with both ends inside the displayed
  supercell are drawn, each once; the hop itself is not counted. The box's
  tooltip gives the count, for example "12 copies of this hop". A hop Add hops
  found is not a hop under the symmetry has no copies. With a band, the copies
  are of its hop, straight from start to end. ``Clip`` keeps the atoms near the
  hop only, not near its copies. The copies are found when the hop is first
  shown with the box ticked; after the host's spins change or Add hops flags the
  hop, show another hop and come back to find them again. Like ``Clip``, the
  choice holds until MuFinder closes.

The step card
  Names the current hop in full, with its length and its charge state beside
  the name (or under it when the card is narrow), then shows what each route
  has done, one line per step. A line's caption, status and buttons share a row
  where they fit; buttons that do not fit go on a row under the line's details.
  A button keeps keyboard focus when it moves between rows. On the card,
  Delete and Backspace leave the selected hop in place.
  There is no overall status. The two routes are alternatives that reach the
  same barrier: either can be run on its own, or both, to compare them, as the
  muted line under the card's heading says; hovering a route's heading says so too.
  Each caveat or note shows once on the card,
  under the first line it applies to. The current
  hop is the table's current row while it is selected, and otherwise the
  first selected row; with no row selected the card asks for one, and with no
  hops at all it points to ``Add hops…`` below the table.

  ``Direct saddle route``
    ``Candidate``, the linked transition state (``Auto (no saddle linked)``
    when there is none), with ``Choose…`` and ``Unlink``;
    ``Relaxation``, where ``Muon Sites > Relaxations`` stands on relaxing it
    (``not staged``, ``staged, not submitted``, the job's status, ``failed``
    or ``cancelled``, or ``relaxed (2×2×2)`` with the cell it relaxed in) and
    its pre-constraint muon force, shown only when a relaxation of the
    transition state measured it (a force a muon Hessian measured shows only in
    the ``|F_μ|`` column of ``Saved transition states``). Its buttons drive the relaxation's row in
    ``Muon Sites > Relaxations`` without leaving the page, through that page's
    own dialogs and questions, and the row shows there as the card left it:
    ``Stage relaxation`` when it has no row (a row the transition state already
    has in its charge state is used, never a second one); ``Configure…``,
    ``Run local``, ``Run on cluster`` and ``Remove row`` when it is staged
    (``Remove row`` asks the page's removal question, which names the
    transition state);
    ``Cancel`` while its job is queued or running, which asks first and names
    the other hops that link the same transition state; and for a job that
    failed, stopped or was cancelled, ``Inspect failure`` (failed or stopped)
    with ``Configure…``, ``Run local`` and ``Run on cluster`` to run it again.
    A completed relaxation is not run again from the card. Whenever the
    transition state has a row, the link ``Muon Sites →`` says where it is and
    opens the row on Muon Sites > Relaxations, which its tooltip names. It sits
    at the right end of the status's row when it fits there beside the status
    and any buttons, and otherwise on its own row under the status. While the
    row is staged it is always under the status, so it never takes the place
    ``Stage relaxation`` has just left. It is not one of the line's buttons, so
    the buttons keep their places. The line
    follows the job as its state changes (queued, running, finished, failed or
    cancelled), as the Job Dashboard and the Muon Sites row do. A
    transition state that several hops share has one relaxation: when its row
    is staged, running or ran with a supercell, cut-off, basis or k-points
    that this hop's initial endpoint did not use, the line says which in the
    warning colour (``Staged with a 2×2×2 supercell; this hop's endpoints use
    the unit cell: energies will not be comparable.``, or ``Running with …``
    and ``Ran with …`` once it is submitted) and the row is left as it is. A
    staged row is compared by what it would run with (its own values over the
    page's and the project's defaults), whichever hop staged it, and a
    submitted one by what its job ran with. Several settings are listed
    (``a 2×2×2 supercell, a cut-off of 1000 eV and a 5×5×3 k-point grid``). A
    row that took a setting from the project's defaults because the initial
    site's input file that gives it was not found names those settings and the
    file: ``Staged with the project's default cut-off and basis precision: the
    initial site's parameter file was not found.``, or ``Staged with the
    project's default settings: the initial site's input files were not
    found.`` when neither file was found. After a card button's action the
    keyboard focus moves to the line's next button; after a dismissed dialog
    (``Configure…`` closed with Escape or ``Cancel``) it stays on the button
    that opened it. A button that acts on the
    page's row does nothing, and says so in the status bar, when the page does
    not list this transition state's row under that name (another site's row
    took it, or the row is in an earlier configuration); ``Remove row`` also
    keeps a row whose name an earlier configuration gives to another site's
    job;
    ``Saddle Hessian``, where ``Quantum Corrections`` stands on its Muon-only
    Hessian, then its verdict (``One unstable mode with the host fixed``,
    ``Pre-screen: 1 unstable mode with the host fixed``; see `Reading a
    Hessian verdict`_) and its ZPE, with ``Open modes``;
    ``Initial Hessian`` and ``Final Hessian``, the endpoints' Hessians in
    ``Quantum Corrections`` (one ``Endpoint Hessian`` line for a hop between
    two images of one site), each with ``Open modes`` once it has a result,
    current or not. ``Open modes`` is available once the result records its
    mode file; for a result that does not, it is greyed out and its tooltip
    says so;
    ``Run missing Hessians…``, on a row of its own under the Hessian lines, runs, in one
    submission to ``Quantum Corrections``, a Muon-only Hessian for every one of
    the hop's Hessian lines that page has neither a row nor a job for, and its
    label counts them (``Run 2 missing Hessians…``). Where a cluster is set up
    it asks once where to run them. An unrelaxed saddle gets ``Quantum
    Corrections``' own pre-screen question, asked once: with other Hessians to
    run, ``Skip pre-screen`` leaves the saddle out and runs the rest. A saddle
    that is a converged NEB peak gets that page's ``Run muon-only Hessian at
    NEB peak?`` instead, where ``Skip Hessian`` does the same. A
    Hessian with a result or a job is never run again by it, and one that got
    a job, stopped being the hop's site or was relaxed again while the dialogs
    were open is left out. The status bar says what became of each in one sentence
    (``Submitted 2 muon Hessians; skipped the saddle: not relaxed``). The
    button shows only while a Hessian is missing and the hop is neither stale
    nor result-only. Because it has a row of its own, the ``Cancel`` buttons a
    submission puts on the Hessian lines never come under the pointer that
    clicked it. Each Hessian line then offers what ``Quantum Corrections``
    offers for its row: ``Configure…``, ``Run local`` and ``Run on cluster``
    while it is staged; ``Cancel`` while its job is queued or running, which
    asks first and names the site and the other hops that use the same
    Hessian (three of them, then how many more; a job ``Quantum Corrections`` no longer shows under its row is
    cancelled from the Job Dashboard, which the status bar says); ``Inspect
    failure`` for a job that failed or stopped; and the
    link ``Quantum Corrections →``, which opens the row on that page, for a
    line with a row or a job that is not running and has no usable result
    (a running job is in the Job Dashboard, and a usable result offers ``Open
    modes`` instead). The link sits at the right end of the status's row
    where it fits there beside the status and any buttons, and otherwise on
    its own row under the status, as ``Muon Sites →`` does. The saddle's line keeps
    ``Run muon Hessian…`` for a result from an earlier geometry, a full-cell
    result or a job that did not finish: it runs the saddle's Muon-only
    Hessian again through ``Quantum Corrections``, which asks before it
    replaces a result. The lines follow the jobs as they start and end, as
    the Relaxation line does;
    ``Result``, the direct ``Forward`` and ``Reverse`` barriers, followed by
    ``Fwd + ΔZPE``, ``Reverse + ΔZPE`` and the endpoint ``ΔE`` when known,
    with a note naming the verdict of any Hessian whose ZPE was left out;
    and last ``Direct energy difference; connection unverified``, because a
    direct barrier does not show that the saddle connects the two sites.
    ``Nudge off ridge…`` and ``Mark as stopping site`` sit here. The card's
    ``Nudge off ridge…`` shows for a current Hessian, with its mode file, that
    finds 2 or more unstable muon modes, displaces along the mode most transverse to this
    hop, saves the new transition state (recording its parent) and links it
    to this hop in place of its parent, which keeps its links to other hops;
    its question names the hop on which the new transition state replaces it. If the link, the
    saddle's geometry or its Hessian changes while the question is open,
    nothing is created and a message says to nudge again.
    If the hop refuses the new link, the new transition state stays saved,
    the parent stays linked and the status bar says both. Negative
    energies carry a true minus sign (``−10 meV``).

    Each Hessian line reads the job ``Quantum Corrections`` binds for the site
    now, so a failed or running rerun shows rather than an earlier result:
    ``not run``, ``staged · full cell`` or ``staged · muon only`` (listed but
    not yet run), the job's status with its Mode (``running · muon only``),
    ``completed, no readable result``, or the result. The Mode is the one
    ``Quantum Corrections`` gives the row or job: a row staged on that page for
    a stopping site runs in the full cell, while ``Run missing Hessians…``
    runs muon only. An endpoint
    line keeps to one row where the card's width allows: its verdict in a
    word and its ZPE (``Minimum · ZPE 600 meV`` or ``Unstable · ZPE 600 meV``)
    beside ``Open modes``; hovering the status gives the full verdict, which
    reads as a minimum only in the scope it was computed in (``Minimum with
    the host fixed`` for Muon-only, ``Minimum in the full cell``), and its ZPE.
    A Hessian the saddle line would call a pre-screen reads ``Pre-screen`` here.
    A full-cell result that cannot check the host's own modes reads
    ``Unconfirmed ⚠`` (not confirmed as a minimum in the full cell), and one
    with unstable host modes ``Host unstable ⚠``. The statuses of both routes
    start in one column, as wide as the captions the hop shows need. A result computed
    for an earlier relaxation of the site, or one that does not record which
    relaxation, adds ``(earlier geometry)`` or ``(unconfirmed geometry)`` to
    the saddle line's status and its ZPE, and ``(earlier)`` or
    ``(unconfirmed)`` to an endpoint's. A full-cell result on the saddle line
    says it is not a Muon-only Hessian. While a relaxation runs or has failed
    after an earlier one finished, the ``Relaxation`` line's force is labelled
    ``Previous relaxation``. While the direct barriers lack a ZPE
    correction, ``Result`` gives the barrier evaluation's reason for a ZPE it
    left out, and names any other Hessian it needs, for example
    ``ΔZPE needs a usable final Hessian.``
  ``NEB route``
    ``Seed``, ``Linked saddle (relaxed)`` or ``Linked saddle (unrelaxed)`` when
    the band starts from the linked transition state, ``Linked saddle (stale)``
    when that link is stale, or ``Auto (IDPP)``, with ``Choose saddle / seed…``
    and ``Reset to 'Auto'``; a band submitted with a seed that reads differently,
    another saddle or the same one in another relaxation state, adds
    ``Submitted with: <name> (relaxed)`` or ``(unrelaxed)``. ``Band``, the NEB
    job's status, the active configuration's job or else the hop's finished
    band (a band an earlier configuration of the hop ran adds
    ``This band ran with an earlier configuration of the hop.``, a band from an
    earlier job than the one the status follows adds
    ``The band shown is from an earlier NEB job of this hop.``, and a job an
    earlier configuration still holds is named with its status), with
    ``Configure…``, ``Run local``, ``Run on cluster``, ``Cancel``, ``Inspect
    failure`` and ``Save peak as transition state``. A finished band shows its
    reaction profile under the status (see `Outputs and interpretation`_), then
    its highest sampled image's barriers once, and its farms beside the endpoint
    ``ΔE``.

  A stale hop (an endpoint or linked saddle reclassified) says why under its
  name and keeps only the actions that still apply. A hop that ``Add hops``
  found is not valid under the symmetry says why once, in amber under its
  name, whether or not it has an NEB job or band; so does a finished band
  whose hop is no longer generated, which shows what is recorded: its
  ``Seed`` is the one the band was submitted with, named with its relaxation
  state, or ``Not recorded``; it shows no direct saddle route, since what the
  catalogue now says of a saddle is not what the band recorded; and it shows
  farms only when the band's settings were kept.

The ``Choose transition state`` window
  A resizable window beside the page holding the transition-state explorer,
  which scrolls sideways when the window is narrower than the explorer:
  hop selector, candidate loci (with their ``Symmetry`` verdict, ``Distance to
  straight hop (Å)``, ``Clearance (Å)`` and ``Path bend``, the angle at the
  candidate between the directions to the two sites, 180° for a straight path; see
  `Transition-state candidates`_), a card under the list giving the selected
  candidate's verdict, and under the card two rows of locus controls: the
  dimension-adaptive sliders (or the fixed point) with ``Save transition
  state``, then the fractional edits with ``Snap to max clearance`` and ``Snap
  to UEP``. Beside that column, running its full height, are the 3D corridor
  viewer with symmetry planes/axes/points, and
  below it the live clearance and UEP profile plot (see `The UEP in the chooser`_), which keeps its height
  while the viewer takes any height the window gains (drag the divider between
  them to change that). The viewer does not move as the selected candidate
  changes between a point, a line and a plane. All of this sits
  above ``Saved transition states`` (showing locus, relaxation status worded
  as on the card's ``Relaxation`` line,
  comparable ``ΔE``, pre-constraint ``|F_μ|``, Hessian verdict in short
  (``1 imag (muon)``, ``1 imag (NEB peak)``, ``1 imag (pre-screen)``, ``host
  instability (pre-screen) ⚠``, ``0 imag ⚠``; hover the row for the card's
  wording),
  ``ZPE``, and
  the hand-off actions, the last of them ``Reclassify site as transition
  state…``, which acts on the candidate selected above rather than on this
  table). ``Link to this hop`` links the selected saved
  transition state to the hop the window shows; a transition state of
  another charge state or another host structure is refused. Candidate loci are found, and
  matched with the Site catalogue, only while the window is open, for the hop it shows; if finding them fails the
  window says why and offers ``Retry``, and does not try again by itself until
  ``Retry``, the window is opened again or the hop changes. Closing the window
  drops any search it asked for. A hop that reads ``stale endpoint`` because one
  of its sites was reclassified as a transition state lists no candidates and
  says so in their place, with no ``Retry`` and nothing to save, as a hop that is
  not valid does. When a site is reclassified or renamed while the window is
  open, the window stays on its hop and keeps the selected candidate and any
  edit to it, whichever hops' names change.

Site names come directly from the project's ``StoppingSite`` records (including
pinned summary labels such as ``8g · site 1`` and custom names), with relative
energy in meV when comparable. A site relaxed in both charge states appears
once per charge state, and hops in each charge state stay separate. Hops stay
in the table when the endpoint pickers change.

Path generation and assumptions
-------------------------------

MuFinder uses the pristine host symmetry and the two relaxed endpoint
structures to enumerate distinct muon paths. The current implementation:

- requires the two endpoint structures to share the same simulation cell;
- requires the same atom count and species ordering in both endpoints;
- requires exactly one muon in each endpoint structure;
- constructs a pristine supercell matching the relaxed endpoint cell;
- takes each relaxed muon with its own cell's rigid host drift removed (see
  `Where hop positions are`_);
- enumerates symmetry-equivalent muon start and end positions in that supercell;
- measures each candidate hop from a start position to the nearest periodic
  image of an end position, which is the shortest hop in hexagonal and other
  skewed cells too (the NEB intermediate image and the endpoint alignment use
  the same nearest image);
- optionally filters candidates by a user-specified maximum path length;
- discards zero-length self-maps before returning any same-site or cross-site
  path candidates;
- groups the candidate hops by full symmetry operations and keeps one hop per
  group: the first by length, then start, then end position, each rounded so
  floating-point round-off never picks another member of the group.

Two hops are equivalent only when one symmetry operation maps the start of one
onto the start of the other and its end onto the other's end. When both
endpoints are the same relaxed site, a hop and its reverse are also
equivalent. Equal length alone is not enough: from the 4c site of CoF₂ two
families of 3.32 Å hops pass the nearest fluorine at very different
distances, and they are generated as two paths. Every hop in a group has the
same length.

Where hop positions are
~~~~~~~~~~~~~~~~~~~~~~~

A relaxation can leave the whole host lattice translated by a small rigid
drift against the pristine host, often a few thousandths of an ångström. The
symmetry operations are the pristine host's, so they relate muon positions only
once that drift is taken out. MuFinder measures each relaxed cell's drift as the
geometric median of the shifts of its host ions against their pristine sites:
the shift nearest to all of them, summing distances. A rigid translation of
the whole cell changes it by exactly that translation, it turns with the cell,
and the few ions the muon pushes aside do not move it. Where the relaxation
around a site keeps that site's symmetry, the part of the drift along the
directions that symmetry leaves free is a convention, which other measures
put a few thousandths of an ångström elsewhere, so hop lengths carry an
uncertainty of about 0.001–0.003 Å. On this page MuFinder:

- enumerates hops, matches stored hops and judges whether a stored hop is still
  a hop with every muon taken relative to its own cell's host, so hops, their
  lengths and their order do not depend on the drift;
- gives a hop's start and end, its transition-state candidates and its catalogue
  notes in the initial endpoint cell's frame: the pristine positions moved by
  that cell's drift. A hop's start at the relaxed initial site is that site's
  relaxed muon position;
- draws a hop before its band in the pristine supercell moved by the same drift,
  so markers and candidates sit where they do against the initial cell's host;
- writes both NEB endpoints and any intermediate image in that frame too: the
  final endpoint is moved by the difference of the two cells' drifts, so a band
  never interpolates a rigid shift of the host;
- saves a transition state with the drift taken out again, since its relaxation
  starts from the pristine supercell;
- compares a band's endpoints with the endpoint relaxations, and its peak with a
  linked transition state, as given and, when they differ, with each structure's
  drift taken out, so a band from drifted cells still matches a saddle relaxed in
  the pristine supercell.

The UEP in the chooser
~~~~~~~~~~~~~~~~~~~~~~

The ``Choose transition state`` window uses the UEP (the unperturbed
electrostatic potential from the latest completed UEP source job on the host)
for the ``UEP (frozen host)`` readout on the card, ``Snap to UEP``, the
``ΔUEP`` curve on the hop profile and the UEP that discovery samples at each
candidate. It is
the potential a bare positive muon would feel in the frozen pristine host:
nothing relaxes around the muon and no electron goes with it. It is an aid
for choosing a starting geometry, not a barrier; a barrier comes from the
relaxed transition state or an NEB band.

So the window offers the UEP only:

- for a positive muon. A muonium hop, or one whose charge state is not known,
  gets none of it: the readout and the curve are absent, ``Snap to UEP`` is
  disabled and discovery runs without it;
- when the UEP is registered to the hop's supercell: the supercell is a whole
  supercell of the cell the UEP source job ran on (including any supercell its
  row asked for), to within 0.001 Å, and the job was configured on the host's
  structure or one derived from it.
  Otherwise the UEP is not used at all for the hop, rather than read at
  positions in a cell it was not calculated in.

``Snap to UEP``'s tooltip says which of the two applies. The UEP sampled along
a hop and at its candidates is read at the positions as given, without the
drift taken out.

Which symmetry is used
~~~~~~~~~~~~~~~~~~~~~~

One rule chooses the operations for everything on this page that relates muon
positions by symmetry: listing and grouping hops, matching stored hops when
hops are added again, aligning the endpoints when NEB inputs are built,
finding and judging transition-state candidates, placing a saddle seed, and
turning Hessian modes between site images. The rule depends on the host's
spins and the muon's charge state:

- **Positive muon, collinear host spins.** The crystal operations of the
  endpoint supercell that keep the spin pattern or reverse every spin together
  ("spin-preserving and spin-reversing symmetry"). A collinear spin-polarised
  calculation without spin-orbit coupling gives a pattern and its global
  reversal the same energy, so such an operation relates hops with the same
  barrier.
- **Muonium, collinear host spins.** Only the operations that keep the spin
  pattern ("spin-preserving symmetry"). Muonium's electron spin is set
  relative to the host's, so reversing every host spin gives a different
  state.
- **No usable collinear spins.** Every crystal operation ("crystal
  symmetry"). Spins are usable when the host carries one collinear spin per
  atom (``atomic_spins``, initial moments, or a collinear magnetic structure)
  and at least one of them is nonzero. A host without spins, or with every
  spin zero, has the plain label. A host whose spins cannot be used says why:
  "crystal symmetry (host spins are not collinear)" for non-collinear moments,
  or "crystal symmetry (host spins do not match its atoms)" for a spin list of
  the wrong length.

Two spins count as equal when they differ by at most 5 % of the largest spin,
so spins read from calculated populations (2.97 and −2.96) still form one
pattern. Spins are expanded to the endpoint supercell with the host's
propagation vector. For a two-sublattice antiferromagnet such as CoF₂ every
crystal operation keeps or reverses the pattern, so a positive muon's hops are
those of the crystal while muonium's are fewer. Where some operations map the
spins onto neither pattern (a ferrimagnet with unequal moments, or a stripe
order), both charge states lose them. Wyckoff labels always name the crystal's
positions.

Under the endpoints, the ``Add hops`` dialog states which operations the hops
from the selected initial endpoint use, for example "Hops use spin-preserving
symmetry, lower than the crystal symmetry." or "Hops use crystal symmetry."

Magnetic counterparts
~~~~~~~~~~~~~~~~~~~~~

When the spins leave fewer operations than the crystal has, a relaxed site has
positions that only an excluded operation reaches: crystallographically the
same site, but with the host's spins around it different. Such a position is a
*magnetic counterpart* of the site. It is not a copy of the relaxed site, so
the relaxed site's energy and geometry say nothing about it, and hops to it are
not listed from this site alone. To list hops between a site and its
counterpart, relax a muon at the counterpart and choose that site as the other
endpoint.

The ``Add hops`` dialog gives one line for each chosen endpoint site with a
counterpart that is not in the Site catalogue, for example "Site 1 has 1
magnetic counterpart at (0, 0.5, 0.5) that is not in the site catalogue. Relax
a muon there to list hops between them." The line gives each missing
counterpart's host-cell fractional position, up to three and then "and N
more". Its tooltip gives every missing counterpart's host-cell position, its
fractional position in the site's supercell (which tells apart two
counterparts a propagation vector places in different host cells) and its
distance from the site. A relaxation started from a counterpart's host-cell
position puts the muon in the first host cell of the supercell; for muonium in
a host whose magnetic cell is larger than its chemical cell, that position may
not be the counterpart, so start the relaxation from the supercell position the
tooltip gives. A counterpart is
in the catalogue when a relaxed equilibrium site of the same charge state, from
the same host and in the same supercell, lies within 0.1 Å of it or of an image
of it under the hop operations, after any rigid drift of each relaxed cell's
host lattice is removed. Counterparts are counted as the classes into
which the hop operations split the site's crystal orbit, other than the site's
own class; positions within 0.1 Å of each other are one position. When moments
that agree only within that 5 % tolerance keep operations that do not split the
orbit into classes consistently, no counterpart is reported.

Adding hops again
~~~~~~~~~~~~~~~~~

Opening a project never changes its hops: stored hop rows, keys, jobs and
results stay as saved, whatever rule listed them. The rule above applies when
the hops of a pair are added again. Each stored hop is then matched by its
ordered start and end positions under the operations of the rule:

- a newly listed hop that a stored hop matches keeps that row's number and key,
  and only one new hop takes a stored row, so an NEB band is never copied onto
  two hops. A matched row without an NEB job, result or saved settings takes
  the new hop's positions; a row with any of them keeps its own;
- a newly distinct hop takes the next free path number;
- a stored hop that is still a hop under the rule but is not listed this time
  (longer than ``Max length``, or equivalent to another row's hop) stays as it
  is when it has an NEB job, saved settings or a linked saddle, and can still
  be submitted;
- a stored hop that is no longer a hop under the rule, because its start or
  end is not an image of the relaxed site it was stored with, stays when it has
  an NEB job, saved settings or a linked saddle, and NEB submission is blocked
  for it. Every stored hop of the pair is checked, even when ``Max length``
  leaves no hop to list. Its
  reason reads, for example, "Not listed by Add hops: this hop is not valid
  under spin-preserving symmetry. Its final position is not a symmetry image of
  the relaxed final site. Relax a muon at that position separately and add the
  hop to it." A row with an NEB job keeps the job's status and gives the
  reason in its tooltip, and the step card says it once, in amber. ``Choose…``
  gives the same explanation as the hop's state, without looking for
  transition states: it offers no ``Retry`` and nothing to save. Without a job, settings or saddle the hop goes
  from every place it is stored, and its key is not given to another hop. A
  hop is judged against the stored copies in path definitions too, and an NEB
  band's hop held only there keeps its key.

A stored muonium hop whose start or end only a spin-reversing operation
reaches from the relaxed site, and that has not been checked by adding the
hops again, cannot be built: building its NEB inputs, or looking for its
transition-state candidates, stops with a message that says to add the hops
again.

If no valid symmetry-distinct hop can be constructed, no row is added and the
``Add hops`` dialog says so.

The ``Hops`` table has these columns:

- ``Hop``, the two sites named from their ``StoppingSite`` records, then the
  straight-line unwrapped hop length (``8g · site 1 → 16m · site 2 · 1.718 Å``),
  with the charge state when the page holds more than one. Rows that would
  share a name also give the hop's direction in the host's axes when it tells
  them apart (``along c``, ``along [1 -1 0]``, with the components scaled to a
  largest value of 1 when they are no simple ratio). The column takes
  most of the table's spare width and shortens a long name with ``…``; the row
  tooltip and the step card give it in full. The barriers are right-aligned;
- ``Status``, the NEB job's status in the colours of every workflow table,
  ``stale endpoint`` or ``stale saddle`` when an endpoint or linked saddle was
  reclassified, or, for a hop without a job or band, ``not valid`` when ``Add
  hops`` found it is no longer a hop under the symmetry (see `Adding hops
  again`_);
- ``Forward``, ``Fwd + ΔZPE`` and ``Reverse``, signed, see
  `Outputs and interpretation`_. They read ``–`` until a comparable linked
  relaxed saddle or finished NEB band is available; ``*`` marks provenance
  caveats (such as mixed ``Full cell`` and ``Muon only`` phonon scopes or
  harmonic ZPE exceeding the classical barrier), explained in the row tooltip
  and on the step card;
- ``Method``, where the barriers come from: ``NEB`` for a finished band, which
  takes precedence, ``direct`` for a linked relaxed transition state, or
  ``–``;
- ``Parameters``, per-row ``Configure…`` (or ``Configured…`` / inspect);
- ``x``, per-row hop removal.

The table shows three rows and scrolls for more. The row tooltip gives the full
hop name, the length, the linked saddle or NEB seed (``Saddle / seed``), the
task-farm count (``Farms``, ``Off`` when farming is disabled), the direct and
NEB barriers, ``Reverse + ΔZPE``, endpoint ``ΔE``, provenance caveats, and any
``.ts`` trajectory path.

Right-clicking selected rows offers the shared row actions (``Run local``,
``Run on cluster``, ``Cancel``, ``Inspect failure``, ``Configure…``,
``Remove``), ``Choose saddle / seed…``, ``Save peak as transition state``,
``Open containing folder`` and ``Export inputs/outputs…`` for a row with a job.

Hop rows remain in the table after the endpoint pickers change, so hops added
earlier stay available for inspection and submission while the user prepares
another pair. Stale endpoints (reclassified to a transition state) or stale
linked saddles (reclassified to an equilibrium stopping site) are flagged on
the row and on the card and blocked from NEB submission until resolved.

Transition-state candidates
---------------------------

The ``Choose transition state`` window looks for candidate transition-state
positions in a corridor around the straight hop. Five methods find them:

- **Symmetry locus.** The pristine host's operations (those of `Which
  symmetry is used`_, as for the hops) that leave both endpoint muon positions in
  place, or swap them, are taken onto this hop's own endpoints rather than a
  periodic image of them. MuFinder takes the points, lines and planes they
  leave in place and, on a line or plane, the point of largest clearance from
  the host atoms inside the corridor.
- **Wyckoff position.** Unoccupied special positions of the host in the
  corridor.
- **Voronoi aperture.** Shared faces, edges and cavities of the host atoms'
  Voronoi/Delaunay construction in the corridor.
- **IDPP midpoint.** The central image of an IDPP interpolation of the hop, or
  the linear midpoint when IDPP fails or brings the muon closer to the host
  (``linear midpoint (IDPP fell back)``).
- **Catalogued site.** A relaxed site in the Site catalogue at a position the
  hop's symmetry swaps its ends at (see `Catalogued sites at a candidate`_).

Positions found by more than one method within 0.001 Å, at the same point of
the hop, are one candidate, which lists every method that found it in its
``Symmetry`` tooltip. A periodic image of a kept point, a cell away along the
hop, is dropped without adding its method.

A line at the top of the window states the model every verdict rests on:
``Symmetry predictions use the pristine host's spin-preserving symmetry and
the selected site images. Host relaxation can lower this symmetry.``, naming
the operations described in `Which symmetry is used`_. The ``How candidates are judged``
link at the end of the ``Hop`` row opens the next section.

How candidates are judged
~~~~~~~~~~~~~~~~~~~~~~~~~

Each candidate is judged by the operations of the pristine host (the same
operations that find the hops, see `Which symmetry is used`_) that
leave the candidate in place. Each such operation is taken once as the affine
map that fixes the hop's own unwrapped candidate, and that same map is applied
to the hop's unwrapped initial and final sites. It then fixes both sites,
swaps them, fixes one of them, or sends the pair to a different pair. A
direct saddle here means a stationary point with one unstable direction whose
two downhill paths end at the selected sites. Every operation that leaves such
a point in place maps the point and its two downhill paths onto themselves, so
it must keep the pair of sites. The verdicts follow from that and from one
more fact: the force on the muon at the candidate lies along the line or
plane the operations leave in place, and is zero at a point they leave alone.

The ``Symmetry`` column shows the verdict; the card under the list shows it
as a title, with the live clearance, path bend and UEP beside it and the sentence
below. A bar down the card's left edge is green for a symmetry constraint
(the first five verdicts below), grey for a geometric seed and amber for
``Symmetry undetermined`` and ``Not a direct saddle``. The card keeps room for three lines of sentence, so moving between
rows does not move the list; a longer text makes the card taller rather than
being cut. The verdict cell's tooltip gives the
same sentence, then the methods that found the candidate (once a candidate has
been moved, the methods it started from):

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Verdict
     - When
     - Sentence
   * - ``Zero force at midpoint``
     - an operation swaps the sites and the operations leave only this point
     - Symmetry makes the muon force zero here in all directions. Check the
       muon modes with the host fixed.
   * - ``Exchange axis``
     - a rotation about an axis through the candidate swaps the sites
     - A rotation about this axis swaps the sites. The force along the
       straight hop is zero everywhere on the axis.
   * - ``Exchange plane``
     - a mirror through the candidate swaps the sites
     - This mirror swaps the sites. The force along the straight hop is zero
       throughout the plane.
   * - ``Line through both sites``
     - every operation fixes both sites, they leave a line, and the candidate
       lies between the sites
     - Both sites lie on this line. The transverse force vanishes. Scan
       between the sites for possible barriers.
   * - ``Plane through both sites``
     - every operation fixes both sites and they leave a plane
     - Both sites lie in this plane. The normal force vanishes. An in-plane
       band tests one possible route.
   * - ``Geometric seed``
     - only the identity leaves the candidate in place
     - Only the identity fixes this position.
   * - ``Symmetry undetermined``
     - the operations, or where they send the sites, could not be
       established at the working tolerance
     - The site symmetry could not be established at the working tolerance.
   * - ``Not a direct saddle``
     - an operation sends the pair of sites to a different pair; the
       candidate coincides with a site; or, on a line that every operation
       leaves in place with both sites, the candidate lies beyond a site
     - The operation, named, maps these sites to a different pair. An ordinary
       saddle here cannot descend directly to both selected sites. Or: This
       position coincides with the initial (final) site. Or: Both sites lie on
       the same side of this point on the symmetry line.

``Symmetry undetermined`` is decided first, then ``Not a direct saddle``, then
the rest. A ``Not a direct saddle`` sentence goes on with the force symmetry
still gives, when it gives one: ``Symmetry makes the muon force zero here in
all directions.`` or ``The force along the straight hop is zero here.`` A
verdict says nothing about a route through several steps or one that breaks
the symmetry. Notes follow the sentence: a mirror or axis that contains only
one of the sites is named (``This mirror contains the initial site.``), the
initial site's before the final site's, and a
candidate at a special point that also lies on a line or plane through both
sites says so (``It also lies on a plane through both sites.``).

The verdict is about a smooth energy surface with the pristine host's
symmetry, and nothing in it is measured. A host that distorts around the muon
can lower the symmetry; a relaxation on a line or plane stays on it and finds
a stationary point there, but which one, and whether it is this hop's saddle,
symmetry does not say. Measuring the muon modes takes a Muon-only Hessian
(host fixed), and showing that a point connects the sites takes a converged
band.

Moving a candidate, by dragging, a snap or a coordinate edit, judges the new
position again: the verdict, the card, the Wyckoff label and the site
symmetry saved with the transition state follow the position (while dragging,
the verdict follows each step and the Wyckoff label once the drag pauses or the
transition state is saved), while the
constraint used to relax it and the methods that found it stay the
candidate's. A moved IDPP or Voronoi seed is named by the Wyckoff position it
is now on, and its tooltip keeps the method it started from. Where the site
symmetry cannot be established, at a moved position or for any candidate of a
hop whose symmetry could not be detected, no Wyckoff label is shown, a general
position is named by its coordinates alone (not ``General``), and the
saved transition state records its stabiliser order and endpoint exchange as
unknown.

Order and the clearance floor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Candidates are listed clear of the host first, then, within each tier, the
ones that coincide with a site (within 0.05 Å, whether or not their symmetry
is known) last. Then come the verdicts in the order
``Zero force at midpoint``, ``Exchange axis``, ``Exchange plane``, ``Line
through both sites``, ``Plane through both sites``, ``Geometric seed``,
``Symmetry undetermined`` and ``Not a direct saddle``, then ``Distance to
straight hop (Å)``, the distance from the candidate to the straight hop
between the unwrapped sites (to the nearer site beyond either end), then
position. The distance is compared to 0.0001 Å and the fractional position to
1e-6, so rounding noise never decides between two equal-looking candidates.
The order is a search preference, not an energy ranking or a likelihood.

Clear means at least 0.8 Å from every host atom: below typical muon–anion bond
lengths of about 1.0 Å, so a candidate bonded to an anion is not demoted. A
candidate closer than that, or on a host atom (only the IDPP seed can be),
ranks last; its ``Clearance (Å)`` tooltip, its ``Symmetry`` tooltip and the
card say ``Closer than 0.8 Å to a host atom: ranked last.``, and it can still
be selected. The selected row's ``Clearance (Å)`` is measured live in the
pristine host, and its notes follow that value: a candidate that discovery
ranked last but that is clear there says ``Ranked last: discovery measured it
closer than 0.8 Å to a host atom.``, and one that is clear by discovery's
measure but not live says ``Closer than 0.8 Å to a host atom.`` The floor only orders the list: no candidate is removed.
``Clearance (Å)``, the distance to the nearest host atom, measures collisions,
not energy.

Voronoi apertures and Wyckoff positions judged ``Geometric seed`` or
``Symmetry undetermined`` wait under a collapsed ``Details (N geometric
candidates)`` toggle beside the list's heading; any other verdict, or a
catalogued site at the position (see `Catalogued sites at a candidate`_), keeps
them in the list.
When they are all there is, or every other candidate is closer than 0.8 Å to
a host atom, judged ``Not a direct saddle`` or on a site while one of them is
clear of the host, they are listed in order with no ``Details`` toggle. The candidate's locus (``0D point``, ``1D
line``, ``2D plane`` or ``3D general``, with its site symmetry) is in the
``Candidate`` tooltip.

A line above the list counts what the sampled positions show:

- ``N sampled positions have zero force along the straight hop by
  symmetry.``: the candidates judged ``Zero force at midpoint``, ``Exchange
  axis`` or ``Exchange plane``;
- ``N sampled positions lie on a line or plane through both sites.``: the
  candidates judged ``Line through both sites`` or ``Plane through both
  sites``. When both kinds are present, both sentences are shown;
- ``Only the identity was found at the sampled positions.``: every candidate
  is a geometric seed;
- ``Symmetry could not be determined.``: the host's symmetry could not be
  detected, and every candidate is ``Symmetry undetermined``. This needs both
  relaxed endpoint muons already on the hop's ends (within ten times the
  symmetry tolerance, 0.01 Å by default). A hop to a symmetry image of a
  relaxed site needs the symmetry to map its endpoints onto the hop, so there
  the chooser shows the failure with ``Retry`` instead.

Only verdicts are counted: a ``Not a direct saddle`` candidate is not, even
when its sentence says the force along the hop is zero there. A hop with none
of these verdicts that is not identity-only shows no line. The positions
counted are only those MuFinder sampled, so a candidate listed only for a
catalogued site (see `Catalogued sites at a candidate`_) is not counted, and the
line stays the one the sampled positions give: a point MuFinder did not try is
not ruled out.

Catalogued sites at a candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A candidate whose position is within 0.1 Å of a relaxed site in the Site
catalogue, or of a symmetry copy of one under the operations the hop's search
used, says so. A grouped site is compared through its representative
relaxation, as the catalogue lists it. Only sites relaxed from the same host in the hop's charge state,
in the same supercell, are compared, using the relaxed muon position; stopping
sites and relaxed transition states alike, the hop's own sites included.

On the card, the nearest matched site is one short note after the verdict's
sentence: ``Catalogued stopping site 'Site 2' is here.``, ``Catalogued
transition state 'TS 1' is here.``, ``A symmetry copy of catalogued transition
state 'TS 1' is here.``, ``The final site is here.`` or ``A symmetry copy of
the final site is here.`` (``initial site`` or ``hop's site`` likewise). "Here"
means within 0.1 Å. The card keeps its three lines: a long site name is cut
short with ``…`` to fit them, and a note that does not fit even so is left to
the tooltip. A candidate on one of the hop's own sites does not repeat that
site.

The card's tooltip, and the ``Symmetry`` cell's, give the longer note:
``Catalogued stopping site 'Site 2' is within 0.03 Å of here.``, or for one of
the hop's own sites ``A symmetry copy of the final site is within 0.01 Å of
here, 0.78 Å from the straight hop.``, with distances rounded up to the next
0.01 Å. Further matches add ``N more catalogued sites are within 0.1 Å of here
too.``. On a candidate judged ``Zero force at midpoint``, ``Exchange axis`` or
``Exchange plane`` whose matched site has no muon Hessian result and none under way, the note ends
``It may be a saddle: run a muon Hessian.``.

The tooltips then list every matched site by its full name with how close it is
(``at its own position`` for an exact match, else its own position or a
symmetry copy and the distance to 0.01 Å),
whether it is the site's own position or a symmetry copy, its kind and charge
state, the relaxation and whether it fixed the muon or held it by symmetry, its
muon Hessian as the step card words it and, when the relaxations are
comparable (see `Outputs and interpretation`_) and the initial site has not been
relaxed again since the hop was added, its energy against the hop's initial
site (``ΔE +50 meV from the initial site``).

A match records a position only. The verdict, its title, its colour and the
candidate's place in the list stay as the symmetry gives them; no barrier is
computed, and a match by itself reclassifies and links nothing (see
`Reclassifying a catalogued site`_). The note describes the position
discovery found: once the candidate is moved, the card and tooltip drop it.
The notes follow the catalogue while the window is open, without looking for
the candidates again.

A compared site, or a symmetry copy of it, whose own position is judged ``Zero
force at midpoint``, ``Exchange axis`` or ``Exchange plane`` for the hop is a
candidate itself, found by ``catalogued site``. Each copy is taken at the
periodic image nearest the straight hop and judged there, against the hop's
own ends; every such copy inside the search corridor is listed, and one on
either of the hop's ends is not. A copy within 0.1 Å of a candidate already
found adds ``catalogued site`` to that candidate's methods, and the candidate
keeps its position. Any other copy is a new candidate at the site's relaxed
muon position with the cells' rigid host drift taken out (the site cell's
removed, the hop cell's added), named after the site until it is moved:
``'TS 1' · 48j`` at its own position and ``Copy of 'TS 1' · 48j`` at a symmetry
copy, without the Wyckoff label for a site already named by it (``'16m · site
2'``). A long name is cut short with ``…`` so the ``Candidate`` column is no
wider than for a sampled candidate. It carries the note above. It takes its
place in the list by the usual order and is never under ``Details``; like any
other candidate, it is ranked last when closer than 0.8 Å to a host atom.
These candidates come and go with the catalogue while the window is open,
keeping the selected candidate and any edit to it. A saved one records
``catalogued site`` as the method that found it.

Reclassifying a catalogued site
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A stopping site found at a transition-state candidate may be a saddle rather
than a minimum. ``Reclassify site as transition state…``, the last button
under ``Saved transition states``, makes it a transition state in two steps
kept apart: this button reclassifies the site, and ``Link to this hop`` then
links it. It acts on the candidate selected in the list above, whatever is
selected in ``Saved transition states``, and its tooltip names the site:

- it acts on the first catalogued stopping site among the candidate's matches,
  the order the tooltip lists them in (the site the card names, unless a
  transition state is nearer);
- it is greyed out, its tooltip saying why, when the candidate has no
  catalogued stopping site at it, has been moved (only the position discovery
  found is matched), has only transition states at it (``Catalogued site
  'TS 1' at the candidate selected above is already a transition state.``),
  when the Site catalogue would refuse (its reason is the tooltip), and when
  the hop is not valid or stale;
- for one of the hop's own sites (``A symmetry copy of the final site is
  here.``) it is offered too, and says whether the hop then goes stale or keeps
  its NEB job and its status (a hop with a job in the page's active NEB
  definition, or a finished band), by the rule its row follows.

It uses the Site catalogue's ``Mark as transition state`` (see
:doc:`/user_guide/structural_relaxation_analysis`): the question, ``Reclassify
'Site 2' as a transition state?`` with ``Reclassify as transition state`` and
``Cancel`` (the default, which Escape chooses), lists the same changes, and
says when the hop the window shows goes stale itself (``The hop shown will go
stale.``): a hop needs a stopping site at each end, so a hop from or to a site
reclassified as a transition state reads stale unless it keeps its NEB job.
``Cancel`` changes nothing. Once it is accepted, the site keeps its record, its
custom name and notes, its classification in the other charge state and its
completed results; sibling sites of its grouping become ungrouped relaxations,
each keeping its notes, any custom name and the rows that use it, hops to or
from them included; every page that shows it follows, and the window stays on
the hop with the same candidate selected. The card's note then reads
``Catalogued transition state 'Site 2' is here.``, the site is listed and
selected under ``Saved transition states``, and ``Link to this hop`` links it.
A hop with a job in the active NEB definition, or a finished band, keeps it and
its status when its own site is reclassified; any other hop from or to the site
reads ``stale endpoint``, and
``Link to this hop`` is greyed out for it, as for any hop that is not valid.
If autosave fails, its message stays in the status bar.

A hop before its band
---------------------

Selecting a hop that has no finished band shows, in the viewer, the undistorted
pristine supercell that matches the relaxed endpoint cell, moved by the initial
endpoint cell's rigid host drift (see `Where hop positions are`_), framed on
the hop.
Markers show the initial and final muon positions and an arrow joins them, from
the start to the nearest periodic image of the end, so the migration direction
is clear without relaxed host distortions. When a transition state is linked, a
diamond marker shows its symmetry-mapped position near the hop midpoint. The
markers and the arrow are drawn over the atoms, and the camera looks across the
hop, so both ends are in view; ``a``, ``b``, ``c`` and dragging turn the view. With a
finished band the endpoints stay marked and the muon's track through the images
replaces the arrow, with the selected image's muon drawn over the atoms too. A hop whose
structure cannot be shown says why in the viewer's place.

What MuFinder writes
--------------------

Each NEB job runs in its own folder under the project's
``files/energy_barriers_neb`` folder. For NEB jobs, MuFinder prepares aligned
reactant and product structures for the selected path and writes CASTEP inputs
with ``TASK : TRANSITIONSTATESEARCH`` and ``TSSEARCH_METHOD : NEB`` locked by
the workflow. It also writes the total charge of the cell from the hop's charge
state: ``CHARGE : 1`` for a positive muon and ``CHARGE : 0`` for muonium,
whatever the host's magnetism, the spin treatment, the seed or the farm count.
The dialog does not offer ``CHARGE``, and a stored value for it is ignored. A
hop whose charge state is not known, or does not match those of its endpoint
relaxations, cannot be submitted; a notice names the hop and says why.
CASTEP additionally requires an intermediate image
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

The first line of the configuration dialog names the hops it is for as the
``Hop`` column does, each in single quotes with its length
(``Included paths: '8g · site 1 → 16m · site 2 · 1.718 Å'``). When the
page holds both charge states the name carries the charge state too
(``Included paths: '4c · site 1 → 4c · site 1 · positive muon · 1.59 Å'``), and
hops the page tells apart by their direction name it. For more than three hops the line names the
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
rows the workflow locks: ``TS search method`` (``NEB``) and ``Climbing image``
(``TRUE``), with ``TASK`` above the table.

The other NEB controls are behind ``+ Add parameter`` (see
:doc:`/user_guide/parameter_dialog`), as is
the rest of the CASTEP surface: ``Spring constant (eV/Å²)``, ``Tangent``,
``NEB method``, ``Max iterations`` and ``Normed``. CASTEP uses its own default
for any of them that is not added, and a value set on a path stays in that
path's dialog as an added row.

.. figure:: ../_generated/screenshots/gdru2si2_neb_configuration.webp
   :alt: The Configure NEB parameters dialog for the GdRu2Si2 site 1 to site 2
         path: 1000 eV, a 3 x 3 x 3 grid, 41 images, a force tolerance of
         0.08 eV/Å, 4 task farms, PBE, spin polarised, and the locked TS search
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

Use ``Farms`` in the NEB configuration dialog to request parallel work on
the band's images. The default of 1 disables farming. If the selected paths
have different counts, ``Farms`` opens blank with a ``mixed`` mark. Leave it
blank to keep each path's count or enter a value to apply it to all selected
paths. MuFinder writes ``NUM_FARMS`` in the job's ``.param`` for counts above 1.
The control stops at 999 and reads higher saved counts as 999.

- **Request at least one MPI rank per farm.** Both submission dialogs block
  jobs with more farms than ranks. CASTEP 26.11 rejected such NEB and phonon
  inputs in single-rank tests.
- **Prefer a multiple of the farm count.** An uneven split gives a warning
  but still allows submission. A local CASTEP 26.11 NEB run with two farms
  and three ranks reported one process per farm.

Choose the image count for the path resolution you need. The dialog then
**estimates** the split by distributing the intermediate images as evenly as
possible and treating each as equal work. It calculates balance as
``images / (farms × largest estimated image count per farm)``. For the
default 11 images, 4 farms give ``3/3/3/2 per farm`` (11/12, or 92% balance)
and 5 farms give ``3/2/2/2/2 per farm`` (11/15, or 73%). With more than eight
farms or more than 999 images on one farm, the hint groups farms by load.
The estimate does not predict image placement, CPU use or runtime.

.. figure:: ../_generated/screenshots/gdru2si2_neb_task_farms.webp
   :alt: The Farms row of the NEB dialog set to 4, reading 41 images over
         4 farms, 11/10/10/10 per farm, 93% balance, and that the job needs at
         least 4 MPI ranks, ideally a multiple of 4.

   The estimated split of the GdRu₂Si₂ band's 41 images over 4 farms.

The farm count follows the other NEB parameters. For example, you can
edit it after a job fails, stops or is cancelled. Running the row again
writes the new count and uses it to choose the output filenames.

For a farmed band MuFinder prefers the first farm's log
(``<seed>_farm001.castep``) and looks for the band in ``<seed>_farm001.ts``.
It ignores a bare ``<seed>.ts`` because the file may belong to another run.
A path file, a timing summary or a zero exit status alone does not establish
that the band converged.

Outputs and interpretation
--------------------------

.. figure:: ../_generated/screenshots/gdru2si2_neb_analysis.webp
   :alt: The Energy Barriers page with the completed GdRu2Si2 site 1 to site 2
         hop selected: Forward +495 meV and Reverse +213 meV in the table, the
         transition-state image 23 of 42 in the viewer, and the reaction
         profile against distance along the band on the step card's NEB route.

   The real CASTEP band from GdRu₂Si₂ site 1 to site 2 (Huddart *et al.*
   2025), with its transition state in the viewer.

MuFinder keeps the generated CASTEP files of completed NEB jobs and the parsed
transition-state path data needed for later review. A hop with a completed
NEB band or a comparable linked relaxed transition state gives, in signed whole meV:

- ``Forward``, the saddle or peak energy minus the initial site energy;
- ``Fwd + ΔZPE``, the zero-point-corrected forward barrier
  :math:`\Delta E_{\mathrm{cl}} + \mathrm{ZPE}_{\mathrm{TS}} - \mathrm{ZPE}_{\mathrm{IS}}`
  when comparable phonon results confirm the current geometries (with ``*``
  marking provenance caveats, and signed negative values preserved);
- ``Reverse``, the saddle or peak energy minus the final site energy.

Direct barriers need relaxations run with the same settings. Spin polarisation
is compared as CASTEP applied it: when some rows leave ``Spin polarised``
unspecified and others set it, MuFinder reads each relaxation's own ``.param``
and ``.cell``. ``SPIN_POLARIZED`` decides when present; otherwise a non-zero net
``SPIN`` or any non-zero ``SPIN=`` on an atom means spin-polarised. The runs
compare as equal only when the files settle the same treatment for every one of
them and agree with the rows' settings. When a file needed to settle it is
missing, unreadable or since rewritten by a newer job, gives its positions in
``POSITIONS_ABS`` (whose spins MuFinder does not read) or sets a spin in a form
MuFinder does not read, the difference stands and no direct barrier is given. An
imported relaxation's rendered ``.cell`` leaves out the run's ``SPIN=`` values, so
only its ``.param`` can settle its spin treatment.

``Reverse + ΔZPE``, endpoint ``ΔE``, and full comparability/scope notes appear
in the row tooltip and on the step card. When both a linked relaxed transition
state and a completed NEB band exist for the same hop, the table reports the
completed NEB band (``Method`` reads ``NEB``), and the card shows both: the
direct barriers on the ``Result`` line and the band's on the ``Band`` line. A
finished band whose hop has gone, or whose endpoints are no longer eligible,
keeps a row of its own after the hops, named by its sites or its job.

Reading a Hessian verdict
~~~~~~~~~~~~~~~~~~~~~~~~~

The page words a Gamma-point Hessian by what it counts and nothing more; the
card, the saved table, the Hops tooltip and the barrier notes use the same
words.

- **A count, not a connection.** ``One unstable mode with the host fixed`` is
  a curvature count in the muon's three coordinates with the host held fixed;
  ``One unstable mode in the full cell`` also finds every host mode beyond the
  three acoustic modes real. Neither shows which sites the geometry joins:
  only a converged band shows that. ``No unstable mode … ⚠`` means the
  geometry is not a saddle in that scope; ``2 unstable modes … ⚠`` marks a
  ridge to nudge off and relax again.
- **Converged NEB peak.** The climbing image of a converged band is already
  relaxed along the band to the NEB run's own tolerance, so its Hessian is no
  pre-screen: the count reads as a relaxed saddle's does, with ``At the
  converged NEB peak.``, and its ZPE enters the correction under the same mode
  checks, with a note that names the peak. Convergence of the band does not
  itself show a first-order saddle: check that the Hessian has one unstable
  mode and that it follows the reaction coordinate.
- **Pre-screen.** The count is a pre-screen, written in digits (``Pre-screen:
  1 unstable mode with the host fixed``), when the geometry is neither a
  relaxation result nor a converged NEB peak, when its unconstrained muon force
  exceeds the tolerance, or when no such force is recorded (a muon fixed at a position, a run that
  did not converge, or one that does not record its constraint). Without its
  full spectrum, an unrelaxed full-cell result counts its muon modes alone
  (``Pre-screen: 2 unstable muon modes ⚠``); a relaxed one reads
  ``Incomplete full Hessian ⚠`` whatever its force, as that check comes
  first. A pre-screen whose force is only missing still gives its ZPE to
  ``Fwd + ΔZPE`` and ``Rev + ΔZPE`` when its count allows, so those values are
  pre-screens too. A force over the tolerance leaves out the ZPE of a relaxed
  transition state but not of an unrelaxed one, where a residual force is
  expected; a note says that ZPE comes from an unrelaxed pre-screen.
- **Held by symmetry.** A converged relaxation that held the muon on a
  symmetry element records no unconstrained force but counts as checked: the
  force across the element is zero by symmetry, provided the host kept that
  symmetry, which is assumed and not checked. Only the constraint the run's
  own result records counts, never the row's settings or the hop's symmetry
  now; the ``Relaxation`` line, the ``|F_μ|`` cell and the catalogue notes
  read the same one. A force over the tolerance keeps a pre-screen whatever
  the constraint.
- **Left-out ZPE.** The saddle's ZPE enters the correction only from a
  Hessian with exactly one unstable mode and two real muon modes, an
  endpoint's from three real muon modes; a note names the verdict of any
  Hessian whose ZPE was left out.

For a completed NEB band with a strict interior energy maximum, ``Save peak as
transition state`` promotes the peak image into the Site catalogue as a
transition-state record, storing the full distorted supercell geometry of that
image so follow-up relaxation or Muon-only Hessian calculations start from the
relaxed host distortion around the saddle rather than an undistorted host.

The saved peak is a converged NEB peak when the ``.castep`` file beside the
band's ``.ts`` file shows, in its last run, that the band converged and that the
saved image was the climbing image. A completed job is not enough. When the file
is missing, does not report both, or names another image, the peak is an
unrelaxed transition state like one placed by hand. The file is read when the
peak is saved, so a peak saved without it stays unrelaxed; saving the peak again
once the file is there adds a second transition state, which is a converged NEB
peak. The band's ``Force tolerance`` is recorded from the ``.param`` file in the
same folder, when it gives one, and the largest Cartesian component of the
Hessian's muon force is judged against it, as CASTEP judges a band by its
largest force component. The two forces differ: the band converged on forces
projected along it, while the Hessian run reports the physical force left on the
muon. A relaxed transition state is judged on the magnitude ``|F_μ|``. The Site catalogue shows ``Converged NEB peak``. Moving or nudging the
site makes it unrelaxed, and relaxing it makes it a relaxed transition state;
a Hessian already run keeps the name of the geometry it ran on.

Selecting a finished row shows its band: the viewer shows the selected image, and
the step card's ``NEB route`` adds the reaction profile under the ``Band`` status: ``E − E₀``
in meV against the distance along the band in Å. Energies are relative to the initial
image, so the axis stays readable despite the large absolute CASTEP energies. A
diamond marks the transition state, the highest image, with a dashed guide up from the
initial energy and the signed forward barrier above it (``Forward +495 meV``), which is the row's ``Forward``.
A band that never rises above its initial image has no such mark.

The distance along the band is cumulative. Each step between consecutive images is the
Euclidean norm, over all atoms together, of their minimum-image displacements, so it
includes the relaxation of the host around the muon. This is the length CASTEP
normalises its reaction coordinate by: the distance divided by the band's total is that
coordinate. It is longer than the hop's straight-line length and than the path of
the muon alone. In the GdRu₂Si₂ band below the band is 2.02 Å long, the muon travels
1.88 Å along it and the hop is 1.72 Å.

The plot is the primary scrub surface: click or drag to select the nearest image,
click the plot and use the Left/Right arrow keys to step, or use the
``◀ Image n / N ▶`` stepper among the viewer's controls. A larger circle marks the selected
image, and the line under the plot, beside ``Export profile…``, gives its distance along
the band and energy. The plot grows into the room a tall card leaves. The
plot keeps its tick labels in view however narrow the card is made, and the barrier
label stays inside the plot. The button in the plot's corner opens it in its own window,
``Energy Barriers - Reaction profile``, with zoom, pan and save tools. The
structure viewer follows the selected image and preserves the current camera
orientation and zoom while scrubbing along the band; the view only resets when
another hop is selected. CASTEP writes the ``.ts`` file in atomic units (Hartree,
Bohr and Hartree/Bohr); the parser converts every image to eV, Å and eV/Å on read,
so the viewer shows each image's cell and atoms at the same scale as every other
structure in the project. The band stays readable when the project moves to another
folder, computer or operating system. When its file is missing, or several files
could be it, the viewer says so and names the file.

``Pop out`` moves the structure viewer into its own resizable window,
``Energy Barriers - Structure viewer``, while it
stays linked to the page, which is useful for larger supercells on small screens.
The window floats above the main window and takes the image stepper with it, so the
band can be scrubbed from the popped-out viewer, or from the profile on the card,
without hiding it. Closing the window (or clicking ``Restore viewer``) docks it back.

Because the workflow is anchored to a user-selected ordered endpoint pair, the
reported barrier is a barrier for that specific hop definition. It should not be
read as a complete diffusion network unless the relevant competing hops have
also been generated and compared.

The Energy Barriers stage counts as complete in the workflow navigator and on
the project home once the project holds at least one NEB result. Until then its
summary counts the stage's jobs, or reads ``No barrier calculations yet``.

Each completed NEB job adds an ``Energy barrier calculated`` entry to the
:doc:`/user_guide/journal`.

Exporting the profile
---------------------

``Export profile…``, beside the line under the reaction profile on the step card, saves the reaction profile of the band shown as whitespace-separated ``.dat`` text or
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
